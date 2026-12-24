#pragma once
// Wave-26S: the residual of the INT8 prefill hyper-connection chain (qwen4_hc_int8_prefill_fast.hpp) as FP16 with one
// FP32 scale per row, between two layers that need it as FP32. combine reads and writes it, so half of its bytes go.
//
// Only combine reads the residual: down and up of Wave-26O work from the bytes of Xn, so they are unchanged.
//
// Layout, inside the FP32 residual buffer [M, 8192]: row m keeps its place. The first half of its 32 KiB holds the 8192
// halves, the next FP32 is the scale, the rest is unused. A row is converted in place by the one work-group that owns
// it, in both directions, so no row can overwrite another one that is still unread and no second buffer is needed.
//   scale = 2^(floor(log2 top) - 14), top = max |row|: halves within +-32768, and the scaling itself is exact.
//   top == 0: scale 0. top < 2^-99: the scale stays at 2^-113, so 1 / scale is finite and rows down to 1e-38 keep bits.
//   Inf or NaN in a row: scale NaN, so the whole row reads as NaN from then on (the FP32 chain gets there one mix later:
//   its RMSNorm of that row is NaN, and with it every column of the next block output).
// Values below top * 2^-29 lose bits. Not bit-identical to the FP32 residual. B70_QWEN4_HC_RES_FP16=0 restores it.
#include "device.hpp"
#include "qwen4_hc_int8_prefill_fast.hpp"
#include <cstdlib>
#include <cstring>

#ifndef B70_XE_LPG
namespace b70::qwen4_hc::res16 {

inline constexpr int kTeam = 16, kCols = kE / kTeam;   // a work-group is one row; a thread owns 128 columns of each stream
static_assert(kCols == int8::kXnG);

inline bool enabled() {
    static const bool on = [] {
        const char* e = std::getenv("B70_QWEN4_HC_RES_FP16");
        if (!e || !*e) return true;
        char buf[8]{};
        size_t n = 0;
        for (; e[n] && n + 1 < sizeof(buf); ++n) {
            const unsigned char ch = static_cast<unsigned char>(e[n]);
            buf[n] = (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch + 32) : static_cast<char>(ch);
        }
        if (e[n] != '\0') return true;
        return !(std::strcmp(buf, "0") == 0 || std::strcmp(buf, "false") == 0 ||
                 std::strcmp(buf, "off") == 0 || std::strcmp(buf, "no") == 0);
    }();
    return on;
}

// The caller has checked the INT8 chain itself (Qwen4Graph::hc_prefill_fast and HcXn::int8).
inline bool applicable(const sycl::queue& q, const void* res, const void* block, const void* inject, const void* xn, int M, int cap) {
    const auto al = [](const void* p) { return p && (reinterpret_cast<uintptr_t>(p) & 63u) == 0; };
    return enabled() && q.is_in_order() && M >= kMinRows && M <= cap && al(res) && al(block) && al(inject) && al(xn) &&
           q.get_device().get_info<sycl::info::device::local_mem_size>() >= static_cast<size_t>(kTeam) * 32;
}

// Four streams x 128 columns of row `row`, as FP32.
template <bool PACKED>
SYCL_ESIMD_FUNCTION inline void load_res(const float* row, int c, es::simd<float, kCols> (&v)[kHc]) {
    constexpr auto al = es::properties{es::alignment<64>};
    if constexpr (PACKED) {
        const hf* h = reinterpret_cast<const hf*>(row);
        const float scale = es::block_load<float, 1>(row + kXnK / 2)[0];
        #pragma unroll
        for (int s = 0; s < kHc; ++s) {
            const es::simd<hf, kCols> x = es::block_load<hf, kCols>(h + s * kE + c, al);
            v[s] = es::simd<float, kCols>(x) * scale;
        }
    } else {
        #pragma unroll
        for (int s = 0; s < kHc; ++s) v[s] = es::block_load<float, kCols>(row + s * kE + c, al);
    }
}

// v[s] += block * 2 sigmoid(inject[s])
SYCL_ESIMD_FUNCTION inline void add_block_out(const float* block, const float* inject, int m, int c, es::simd<float, kCols> (&v)[kHc]) {
    const es::simd<float, kHc> i = es::block_load<float, kHc>(inject + static_cast<size_t>(m) * kHc);
    const es::simd<float, kHc> e = es::exp(es::simd<float, kHc>(-i));
    const es::simd<float, kHc> g = 2.0f / es::simd<float, kHc>(1.0f + e);
    const es::simd<float, kCols> b = es::block_load<float, kCols>(block + static_cast<size_t>(m) * kE + c, es::properties{es::alignment<64>});
    #pragma unroll
    for (int s = 0; s < kHc; ++s) v[s] += b * float(g[s]);
}

template <int N>
SYCL_ESIMD_FUNCTION inline uint32_t top_bits(es::simd<float, N> x) {   // NaN > Inf > every number
    return es::hmax<uint32_t>(es::simd<uint32_t, N>(x.template bit_cast_view<uint32_t>() & 0x7fffffffu));
}

// res += block * 2 sigmoid(inject), written packed; Xn = rmsnorm(res) * w as int8::XnRows.
// PACKED: what res holds before, packed rows or FP32.
template <bool PACKED>
struct CombineNormPackedKernel {
    float* res;
    const float *block, *inject, *w_norm;
    int8::XnRows xn;
    float eps;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return grf128(); }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kTeam * 32>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int m = static_cast<int>(it.get_group(0)), t = static_cast<int>(it.get_local_id(0)), c = t * kCols;
        float* row = res + static_cast<size_t>(m) * kXnK;

        es::simd<float, kCols> v[kHc];
        load_res<PACKED>(row, c, v);
        add_block_out(block, inject, m, c, v);

        // [thread]: four sums of squares, the largest |v|. This store needs every load above, so after the barrier no
        // thread of the row still reads res and the packed row may go over the FP32 one.
        es::simd<float, 8> part = 0.0f;
        uint32_t top = 0;
        #pragma unroll
        for (int s = 0; s < kHc; ++s) {
            part[s] = es::reduce<float>(es::simd<float, kCols>(v[s] * v[s]), std::plus<>());
            top = std::max(top, top_bits<kCols>(v[s]));
        }
        part.template bit_cast_view<uint32_t>()[4] = top;
        es::slm_block_store<float, 8>(static_cast<uint32_t>(t) * 32u, part, es::properties{es::alignment<32>});
        es::barrier();
        es::simd<float, kTeam * 8> all;
        all.template select<64, 1>(0)  = es::slm_block_load<float, 64>(0u, al);
        all.template select<64, 1>(64) = es::slm_block_load<float, 64>(256u, al);
        es::simd<float, kHc> tot;
        #pragma unroll
        for (int s = 0; s < kHc; ++s) tot[s] = es::reduce<float>(es::simd<float, kTeam>(all.template select<kTeam, 8>(s)), std::plus<>());
        const es::simd<float, kHc> inv = es::rsqrt(es::simd<float, kHc>(tot * (1.0f / kE) + eps));
        es::simd<uint32_t, kTeam> tops = all.template bit_cast_view<uint32_t>().template select<kTeam, 8>(4);
        top = es::hmax<uint32_t>(tops);

        const uint32_t e = std::max(top >> 23, 28u) - 14u;   // biased exponent of the scale, 14 .. 241
        const float down = sycl::bit_cast<float>((254u - e) << 23);
        const uint32_t sb = top >= 0x7f800000u ? int8::kNanBits : top == 0u ? 0u : e << 23;
        hf* h = reinterpret_cast<hf*>(row);
        if (t == 0) es::block_store<float, 1>(row + kXnK / 2, es::simd<float, 1>(sycl::bit_cast<float>(sb)));

        #pragma unroll
        for (int s = 0; s < kHc; ++s) {
            // e == 240: finite |v| in [3.4019929e38, FLT_MAX] scales to [32752, 32768), which rounds to +-32768.0h
            // and unpacks as +-2^128 = +-Inf. Clamp to +-32752.0f (max FP16 below 32768) so finite rows stay finite.
            es::simd<float, kCols> scaled = v[s] * down;
            if (e == 240u) scaled = es::min<float>(es::max<float>(scaled, -32752.0f), 32752.0f);
            es::block_store<hf, kCols>(h + s * kE + c, es::simd<hf, kCols>(scaled), al);
            es::simd<float, kCols> n = v[s] * float(inv[s]) * es::block_load<float, kCols>(w_norm + s * kE + c, al);
            const uint32_t nt = top_bits<kCols>(n);
            const bool nan = nt > 0x7f800000u;
            const float mag = std::max(sycl::bit_cast<float>(std::min(nt, kHalfMaxBits)), int8::kMinTop);
            const float mul = nan ? 0.0f : 127.0f / mag;
            n = es::min<float>(es::max<float>(es::rnde<float>(es::simd<float, kCols>(n * mul)), -127.0f), 127.0f);
            es::block_store<int8_t, kCols>(xn.x + static_cast<size_t>(m) * kXnK + s * kE + c, es::simd<int8_t, kCols>(n), al);
            es::block_store<float, 1>(xn.scale + static_cast<size_t>(m) * int8::kXnGroups + s * kTeam + t,
                                      es::simd<float, 1>(nan ? sycl::bit_cast<float>(int8::kNanBits) : mag * (1.0f / 127.0f)), es::properties{es::alignment<4>});
        }
    }
};

// Packed rows back to FP32 in place. COMBINE adds block * 2 sigmoid(inject) first (launch_hc_post_combine).
template <bool COMBINE>
struct CombineUnpackKernel {
    float* res;
    const float *block, *inject;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return grf128(); }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kTeam * 32>();
        const int m = static_cast<int>(it.get_group(0)), t = static_cast<int>(it.get_local_id(0)), c = t * kCols;
        float* row = res + static_cast<size_t>(m) * kXnK;
        es::simd<float, kCols> v[kHc];
        load_res<true>(row, c, v);
        // The FP32 columns of this thread lie over halves of other threads. One value of every load goes to SLM, so all
        // loads of the row are back when the barrier opens.
        es::simd<float, 8> seen = 0.0f;
        #pragma unroll
        for (int s = 0; s < kHc; ++s) seen[s] = float(v[s][0]);
        es::slm_block_store<float, 8>(static_cast<uint32_t>(t) * 32u, seen, es::properties{es::alignment<32>});
        es::barrier();
        if constexpr (COMBINE) add_block_out(block, inject, m, c, v);
        #pragma unroll
        for (int s = 0; s < kHc; ++s) es::block_store<float, kCols>(row + s * kE + c, v[s], es::properties{es::alignment<64>});
    }
};

// packed: the residual is packed already; otherwise FP32. Afterwards it is packed. Returns the event, like the launchers
// of the INT8 chain; pass it to prof_emit().
inline sycl::event launch_combine_norm(sycl::queue& q, float* res, bool packed, const float* block, const float* inject,
                                       const float* w_norm, void* xn, int M, float eps) {
    const sycl::nd_range<1> nd(static_cast<size_t>(M) * kTeam, kTeam);
    const int8::XnRows rows(xn, M);
    if (packed) return q.parallel_for(nd, CombineNormPackedKernel<true>{res, block, inject, w_norm, rows, eps});
    return q.parallel_for(nd, CombineNormPackedKernel<false>{res, block, inject, w_norm, rows, eps});
}
inline sycl::event launch_combine_unpack(sycl::queue& q, float* res, const float* block, const float* inject, int M) {
    return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * kTeam, kTeam), CombineUnpackKernel<true>{res, block, inject});
}
inline sycl::event launch_unpack(sycl::queue& q, float* res, int M) {
    return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * kTeam, kTeam), CombineUnpackKernel<false>{res, nullptr, nullptr});
}

} // namespace b70::qwen4_hc::res16
#endif // B70_XE_LPG
