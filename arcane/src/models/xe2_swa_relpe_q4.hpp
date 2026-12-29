#pragma once
// Wave-25Z. Lossy, opt-in Inkling wide KV. The device and WR layouts both
// consume 19 dwords per 128 channels, per K or V head. Each group of 16 has
// an unsigned scale d and a nibble z. A scale byte stores bits 13:6 of
// an FP16 step (other bits zero). The two grids alternate by half a step
// to fit the group more closely without paying for another bit.
//   z = 4..11: x = (q - z - (d odd ? 0.25 : -0.25)) * step
//   otherwise: q = 0..14 covers [-7,7] steps. Code 15 represents a peak
//   at +(3 + 9 * 2^z) steps if z < 4, or -(3 + 9 * 2^(15-z)) if z > 11.
// This second grid keeps a single large channel from setting a coarse
// spacing for the other 15. The all-zero group has d = 0.
//
// Device: [slot][head][position / 16][19][position % 16]. The first 16
// planes hold two dwords per group. Each dword interleaves even/odd channels
// in its low/high halves, ready for the VNNI pairs of Q.K. The next two
// planes hold four scales each, the last holds eight z codes. Every plane is
// one cache line. WR is [position][head][19], transposed without conversion.
#include <climits>
#include <cstddef>
#include <cstdint>

namespace b70::swa_relpe_q4 {
inline constexpr int words = 19, heads = 8, tile = 16;
inline constexpr size_t side_bytes = heads * words * sizeof(uint32_t);
struct Cache {
    uint32_t *key = nullptr, *value = nullptr;
    int vld = 0;
    bool ring9 = false;

    constexpr size_t offset(int slot, int head, int p) const {
        int cp = ring9 ? p % 1152 : p;
        return (((size_t(slot) * heads + head) * vld + (cp & ~15)) * words + (cp & 15));
    }
};

template<bool Pack>
struct Transfer {
    Cache kv;
    uint32_t *k, *v;
    int slot, pos;
    void copy(size_t i) const {
        const size_t w = i % words, row = i / words;
        const size_t j = kv.offset(slot, int(row % heads), pos + int(row / heads)) + w * tile;
        if constexpr (Pack) {
            k[i] = kv.key[j]; v[i] = kv.value[j];
        } else {
            kv.key[j] = k[i]; kv.value[j] = v[i];
        }
    }
};
} // namespace b70::swa_relpe_q4

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#include <algorithm>
#include <cmath>
#include <functional>
#include <sycl/ext/intel/esimd.hpp>
#include "xe2_swa_relpe_q8_xmx.hpp"

namespace b70::swa_relpe_q4 {
namespace sr = b70::swa_relpe;
namespace es = sycl::ext::intel::esimd;
using hf = sycl::half;
using sr::detail::need;
using sr::detail::aligned_to;
using sr::HD;
static_assert(HD == 128 && sr::RING9 == 1152 && sr::PVB == 128);

namespace detail {
inline void check(const sycl::queue &q, Cache kv) {
    need(q.is_in_order() && kv.key && kv.value && kv.vld > 0 && kv.vld % tile == 0 &&
         aligned_to(kv.key, 16) && aligned_to(kv.value, 16) &&
         (!kv.ring9 || kv.vld == sr::RING9), "Inkling wide Q4", "invalid cache or queue");
}

template<bool Pack>
struct CopyK : swa_relpe_q8::xmxd::Props {
    Transfer<Pack> x;
    void operator()(sycl::id<1> id) const { x.copy(id[0]); }
};
template<bool Pack>
inline void transfer(sycl::queue &q, Cache kv, int slot, int pos, int n, void *k, void *v) {
    check(q, kv);
    need(k && v && aligned_to(k, 4) && aligned_to(v, 4) && slot >= 0 && pos >= 0 && n > 0 && pos <= INT_MAX - n &&
         n <= kv.vld && (kv.ring9 || pos + n <= kv.vld), "Inkling wide Q4", "invalid WR range");
    ::b70::prof_emit(q.parallel_for(sycl::range<1>(size_t(n) * heads * words),
        CopyK<Pack>{{}, {kv, static_cast<uint32_t*>(k), static_cast<uint32_t*>(v), slot, pos}}));
}

// For prompt storage x is a rounded half, s is a positive step with
// at most five significant bits. One reciprocal serves both divisions.
// Correct the rounded product with its FMA residual before grid rounding.
inline float quotient(float x, float s, float inv) {
    const float y = x * inv;
    return sycl::fma(sycl::fma(-y, s, x), inv, y);
}

// One subgroup per head. Each lane supplies one channel in each group.
// Search the nearby representable steps for least squared reconstruction
// error. Use the stored (rounded) step when encoding, also for a flat row.
template<bool FastGrid = false>
inline void store(sycl::sub_group sg, int lane, const float (&x)[8], uint32_t *dst) {
    uint32_t scales = 0, zeros = 0;
#pragma unroll 1
    for (int g = 0; g < 8; ++g) {
        const float lo = sycl::fmin(0.f, sycl::reduce_over_group(sg, x[g], sycl::minimum<float>()));
        const float hi = sycl::fmax(0.f, sycl::reduce_over_group(sg, x[g], sycl::maximum<float>()));
        const float step = (hi - lo) * (1.f / 15);
        const int base = (sycl::bit_cast<uint16_t>(hf(step)) + 32) >> 6;
        float best = INFINITY;
        uint32_t code = 0, sc = 0, zp = 0;
#pragma unroll
        for (int j = -3; j <= 2; ++j) {
            const int d = sycl::clamp(base + j, 1, 255);
            const float s = float(sycl::bit_cast<hf>(uint16_t(d << 6)));
            const float inv = FastGrid ? quotient(1.f, s, sycl::native::recip(s)) : 0.f;
            const float shift = d & 1 ? 0.25f : -0.25f;
            const float half_inv = FastGrid ? 0.5f * inv : 0.5f / s;
            const float z = sycl::clamp(sycl::rint(7.5f - (hi + lo) * half_inv - shift), 4.f, 11.f) + shift;
            const float scaled = FastGrid ? quotient(x[g], s, inv) : x[g] / s;
            const float u = sycl::clamp(sycl::rint(scaled + z), 0.f, 15.f);
            const float e = (u - z) * s - x[g];
            const float loss = sr::detail::sg_sum(sg, e * e);
            if (loss < best) {
                best = loss; code = uint32_t(u); sc = d; zp = uint32_t(z - shift);
            }
        }
        const bool neg = -lo > hi;
        const float peak = sycl::fmax(-lo, hi);
        if (peak > 2.5f || lo == 0.f || hi == 0.f) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float level = float((9 << j) + 3);
                const int d = sycl::clamp((sycl::bit_cast<uint16_t>(hf(peak / level)) + 32) >> 6, 1, 255);
                const float s = float(sycl::bit_cast<hf>(uint16_t(d << 6)));
                const float val = neg ? -x[g] : x[g];
                const bool high = val > s * ((level + 7) * 0.5f);
                const float u = high ? level : sycl::clamp(sycl::rint(
                    FastGrid ? quotient(val, s, sycl::native::recip(s)) : val / s), -7.f, 7.f);
                const float e = u * s - val;
                const float loss = sr::detail::sg_sum(sg, e * e);
                if (loss < best) {
                    best = loss; sc = d; zp = neg ? 15 - j : j;
                    code = high ? 15u : uint32_t(7.f + (neg ? -u : u));
                }
            }
        }
        if (peak == 0.f) sc = 0;
        uint32_t bits = code << ((lane & 1) * 16 + (lane % 8 / 2) * 4);
#pragma unroll
        for (int i = 1; i <= 4; i *= 2) bits |= sycl::permute_group_by_xor(sg, bits, i);
        if ((lane & 7) == 0) dst[(2 * g + lane / 8) * tile] = bits;
        scales |= sc << ((g % 4) * 8);
        zeros |= zp << (g * 4);
        if (g % 4 == 3) {
            if (!lane) dst[(16 + g / 4) * tile] = scales;
            scales = 0;
        }
    }
    if (!lane) dst[18 * tile] = zeros;
}

// Use WidePrepK's Q and RelPE clipping. Prompt rows read the preceding raw
// projections in this step before reaching back into the entry state.
// Only the last row writes the next state, even when the window is chunked.
template<bool Prompt>
struct AppendK : sr::detail::WidePrepK<4, false> {
    Cache cache;
    int first;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id()), id = int(it.get_global_id(0)) / 16;
        const int t = first + id / 64, r = id % 64;
        if (r < 24) { q_row(sg, lane, t * 24 + r); return; }
        if (r < 48) { r_row(sg, lane, t * 24 + r - 24); return; }
        const bool v = r >= 56;
        const int h = r % heads;
        const auto rw = a.rows[t];
        const float *raw = v ? a.Vr : a.Kr, *conv = v ? a.v_conv : a.k_conv;
        const auto *dyn = v ? a.dynV : a.dynK;
        const size_t off = a.st_app + (v ? 3 * kd : 0);
        const float *si = a.st + (size_t(rw.par) * a.slots + rw.slot) * a.st_slot + off;
        float *so = a.st + (size_t(rw.par ^ 1) * a.slots + rw.slot) * a.st_slot + off;
        float x[8], tot = 0;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int c = h * HD + g * 16 + lane;
            float w[4], s = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int j = (Prompt ? t : 0) + i - 3;
                w[i] = j < 0 ? si[c * 3 + j + 3] : raw[size_t(Prompt ? j : t) * kvld + c];
                s = sr::detail::mac(s, w[i], conv[c * 4 + i]);
            }
            if (a.full)
#pragma unroll
                for (int i = 0; i < 4; ++i) s += w[3 - i] * dyn[(t * heads + h) * 4 + i];
            if (!Prompt || t == a.nrows - 1)
#pragma unroll
                for (int i = 0; i < 3; ++i) so[c * 3 + i] = w[i + 1];
            x[g] = (w[3] + s) * a.kv_scale;
            tot += sr::detail::sg_sum(sg, x[g] * x[g]);
        }
        const float f = v ? 1.f / sycl::sqrt(tot / HD + a.eps) : sr::detail::clip_factor(tot, a.qk_clip);
#pragma unroll
        for (int g = 0; g < 8; ++g) x[g] = float(hf(x[g] * f));
        store(sg, lane, x, (v ? cache.value : cache.key) + cache.offset(rw.slot, h, rw.pos));
    }
};

// Expand 16 positions x 16 channels. K feeds DPAS as its VNNI operand,
// V as the row operand. In both cases each value is unpacked only once
// for the three query heads. No dequantized history is materialized.
template<bool Key>
ESIMD_INLINE es::simd<hf, 256> expand(es::simd<uint32_t, 32> q, es::simd<uint32_t, 16> scales,
                                      es::simd<uint32_t, 16> zeros) SYCL_ESIMD_FUNCTION {
    es::simd<uint16_t, 16> d = (scales & 255u) << 6;
    es::simd<hf, 16> s = d.bit_cast_view<hf>();
    es::simd<int16_t, 16> z = zeros & 15u;
    auto special = (z < 4) | (z > 11);
    const auto j = es::min(z, es::simd<int16_t, 16>(15 - z)) & 3;
    es::simd<int16_t, 16> level = 3 + (es::simd<int16_t, 16>(9) << j);
    level.merge(-level, z > 11);
    // Fold the fractional zero into the integer arithmetic (quarter steps).
    es::simd<int16_t, 16> shift = es::simd<int16_t, 16>(scales & 1u) * 2 - 1;
    z = z * 4 + shift;
    level *= 4;
    level.merge(es::simd<int16_t, 16>(60) - z, !special);
    z.merge(28, special);
    s *= hf(0.25f);
    es::simd<int16_t, 32> ext = level.replicate_vs_w_hs<16, 1, 2, 0>(0);
    es::simd<hf, 32> ss = s.replicate_vs_w_hs<16, 1, 2, 0>(0);
    es::simd<int16_t, 32> zz = z.replicate_vs_w_hs<16, 1, 2, 0>(0);
    es::simd<hf, 256> out;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        es::simd<uint16_t, 32> pair = q.bit_cast_view<uint16_t>().select<32, 1>((i / 4) * 32);
        es::simd<int16_t, 32> u = (pair >> (4 * (i % 4))) & uint16_t(15);
        es::simd<int16_t, 32> y = u * 4 - zz;
        y.merge(ext, u == 15);
        es::simd<hf, 32> x = es::simd<hf, 32>(y) * ss;
        if constexpr (Key) out.select<32, 1>(i * 32) = x;
        else {
            out.select<16, 1>(i * 32) = x.select<16, 2>(0);
            out.select<16, 1>(i * 32 + 16) = x.select<16, 2>(1);
        }
    }
    return out;
}

constexpr int bp = 64;
ESIMD_INLINE es::simd<float, 48> score(const uint32_t *k, const float *q, float scale,
                                       const float *rc, const float *bias, int dist) SYCL_ESIMD_FUNCTION {
    es::simd<float, 64> acc = 0.f;
    auto meta = es::block_load<uint32_t, 48>(k + 16 * tile);
#pragma unroll 1
    for (int g = 0; g < 8; ++g) {
        auto codes = es::block_load<uint32_t, 32>(k + g * 32);
        es::simd<uint32_t, 16> scales = meta.select<16, 1>((g / 4) * 16);
        es::simd<uint32_t, 16> zeros = meta.select<16, 1>(32);
        auto b = expand<true>(codes, scales >> (8 * (g % 4)), zeros >> (4 * g));
        es::simd<hf, 64> a = hf(0);
#pragma unroll
        for (int h = 0; h < 3; ++h)
            a.select<16, 1>(h * 16) = es::simd<hf, 16>(es::block_load<float, 16>(q + h * HD + g * 16));
        acc = es::xmx::dpas<8, 4, float>(acc, b, a);
    }
    es::simd<float, 48> val = acc.select<48, 1>(0);
    val *= scale;
    if (dist < 1024 + 15 && dist >= 0) {
        es::simd<hf, 256> r = hf(0);
        auto pairs = r.bit_cast_view<uint32_t>();
#pragma unroll
        for (int h = 0; h < 3; ++h) {
            es::simd<hf, 16> x = es::block_load<float, 16>(rc + h * 16);
            pairs.select<8, 16>(h) = x.bit_cast_view<uint32_t>();
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int start = dist - t * 8 - 7;
            es::simd<hf, 128> b;
            if (start >= 0 && start + 7 < 1024) {
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    b.select<64, 1>(j * 64) = es::simd<hf, 64>(es::block_load<float, 64>(bias + (start + 4 * j) * 16));
            } else {
#pragma unroll 1
                for (int j = 0; j < 8; ++j) {
                    es::simd<hf, 16> row = hf(0);
                    if (start + j >= 0 && start + j < 1024)
                        row = es::block_load<float, 16>(bias + (start + j) * 16);
                    b.select<16, 1>(j * 16) = row;
                }
            }
            const auto rb = es::xmx::dpas<8, 8, float>(es::simd<float, 128>(0.f), r, b);
#pragma unroll
            for (int h = 0; h < 3; ++h)
#pragma unroll
                for (int j = 0; j < 8; ++j) val[h * 16 + t * 8 + j] += rb[(7 - j) * 16 + h];
        }
    }
    return val;
}

// One work-group per row/head for SWA, or per row/head/128-key block
// for full attention. Adjacent threads split the softmax and P.V over
// 64-position spans. Full attention leaves unnormalized parts in the
// original WideFlashFoldK layout (fold owns sink, normalization and gate).
template<bool Window>
struct AttentionK : swa_relpe_q8::xmxd::Props {
    static constexpr int nt = Window ? 17 : 2;
    static constexpr uint32_t mx_off = 0, sum_off = nt * 16, pv_off = 2 * nt * 16;
    static constexpr uint32_t slm = pv_off + nt * 3 * HD * sizeof(float);
    sr::WideAttnArgs a;
    Cache cache;
    int first, b0, blocks;
    float *part, *pml;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<slm>();
        const int tid = int(it.get_local_id(0)), group = int(it.get_group(0));
        const int block = group % blocks, head = group / blocks % heads;
        const int t = first + group / blocks / heads;
        const int slot = a.rows[t].slot, pos = a.rows[t].pos;
        const int lo = Window && pos >= 1024 ? pos - 1023 : 0;
        const int base = Window ? lo / bp * bp : (b0 + block) * 128;
        if (base > pos) return;
        const int kb = base + tid * bp;
        const int row = t * 24 + head * 3;
        const size_t offset = cache.offset(slot, head, kb);
        es::simd<float, 3 * bp> scores = -INFINITY;
#pragma unroll 1
        for (int i = 0; i < bp; i += tile) {
            if (kb + i > pos) break;
            auto v = score(cache.key + offset + i * words, a.Q + row * HD, a.scale,
                           a.Rc + row * 16, a.rel_bias, pos - kb - i);
            const es::simd<int, 16> p(kb + i, 1);
#pragma unroll
            for (int h = 0; h < 3; ++h) {
                es::simd<float, 16> x = v.select<16, 1>(h * 16);
                x.merge(-INFINITY, (p < lo) | (p > pos));
                scores.select<16, 1>(h * bp + i) = x;
            }
        }
        es::slm_block_store<float, 4>(mx_off + tid * 16, swa_relpe_q8::xmxd::max3(scores));
        es::barrier();
        es::simd<float, 4> sink = -INFINITY;
        if constexpr (Window) {
#pragma unroll
            for (int h = 0; h < 3; ++h) sink[h] = a.sink[row + h];
        }
        es::simd<float, 4> mx = sink;
        for (int i = 0; i < nt; ++i) mx = es::max(mx, es::slm_block_load<float, 4>(mx_off + i * 16));
        es::simd<float, 4> sum = 0.f;
#pragma unroll
        for (int h = 0; h < 3; ++h) {
            const es::simd<float, bp> e = es::exp(es::simd<float, bp>(scores.select<bp, 1>(h * bp)) - float(mx[h]));
            sum[h] = es::reduce<float>(e, std::plus<>());
            scores.select<bp, 1>(h * bp) = e;
        }
        es::slm_block_store<float, 4>(sum_off + tid * 16, sum);
        es::barrier();
        es::simd<float, 4> den = 0.f;
        if constexpr (Window) den = es::exp(sink - mx);
        for (int i = 0; i < nt; ++i) den += es::slm_block_load<float, 4>(sum_off + i * 16);
        const size_t result = size_t((t - first) * 24 + head * 3) * blocks + block;
        if constexpr (!Window) {
            if (!tid)
#pragma unroll
                for (int h = 0; h < 3; ++h) {
                    pml[(result + h * blocks) * 2] = mx[h];
                    pml[(result + h * blocks) * 2 + 1] = den[h];
                }
        }
        if (kb <= pos) {
            // Unnormalized P <= 1. Lift by 2^14 for the FP16 DPAS operand.
            es::simd<hf, bp * 16> p = hf(0);
            auto pp = p.bit_cast_view<uint32_t>();
#pragma unroll
            for (int h = 0; h < 3; ++h) {
                es::simd<hf, bp> e = es::simd<float, bp>(scores.select<bp, 1>(h * bp)) * 16384.f;
                pp.select<bp / 2, 16>(h) = e.bit_cast_view<uint32_t>();
            }
#pragma unroll 1
            for (int g = 0; g < 8; ++g) {
                es::simd<float, 256> acc = 0.f;
#pragma unroll
                for (int j = 0; j < bp / tile; ++j) {
                    if (kb + j * tile <= pos) {
                        const uint32_t *v = cache.value + offset + j * tile * words;
                        auto codes = es::block_load<uint32_t, 32>(v + g * 32);
                        auto scales = es::block_load<uint32_t, 16>(v + (16 + g / 4) * tile);
                        auto zeros = es::block_load<uint32_t, 16>(v + 18 * tile);
                        auto vals = expand<false>(codes, scales >> (8 * (g % 4)), zeros >> (4 * g));
                        es::simd<hf, 256> prob = p.select<256, 1>(j * 256);
#pragma unroll
                        for (int r = 0; r < 2; ++r)
                            acc.select<128, 1>(r * 128) = es::xmx::dpas<8, 8, float>(
                                es::simd<float, 128>(acc.select<128, 1>(r * 128)), prob,
                                es::simd<hf, 128>(vals.select<128, 1>(r * 128)));
                    }
                }
#pragma unroll
                for (int h = 0; h < 3; ++h)
                    es::slm_block_store<float, 16>(pv_off + ((tid * 3 + h) * HD + g * 16) * 4,
                                                   es::simd<float, 16>(acc.select<16, 16>(h)));
            }
        }
        es::barrier();
        const int spans = (pos - base) / bp + 1, live = spans < nt ? spans : nt;
        for (int i = tid; i < 24; i += nt) {
            const int h = i / 8, c = (i % 8) * 16;
            es::simd<float, 16> y = 0.f;
            for (int j = 0; j < live; ++j)
                y += es::slm_block_load<float, 16>(pv_off + ((j * 3 + h) * HD + c) * 4);
            y *= 1.f / 16384.f;
            if constexpr (Window) {
                const size_t o = (row + h) * HD + c;
                y /= float(den[h]) * (1.f + es::exp(-es::block_load<float, 16>(a.gate + o)));
                es::block_store<float, 16>(a.out + o, y);
            } else {
                es::block_store<float, 16>(part + (result + h * blocks) * HD + c, y);
            }
        }
    }
};
} // namespace detail

inline void pack_kv_q4(sycl::queue &q, Cache kv, int slot, int pos, int n, void *k, void *v) {
    detail::transfer<true>(q, kv, slot, pos, n, k, v);
}
inline void unpack_kv_q4(sycl::queue &q, Cache kv, int slot, int pos, int n, void *k, void *v) {
    detail::transfer<false>(q, kv, slot, pos, n, k, v);
}

// As for WidePrepK, the graph validates the device row table before upload.
// Decode has distinct slots. Prompt rows have one slot and parity, ascending
// positions, and the same raw tensor bases for all slices of the step.
inline void append_kv_q4(sycl::queue &q, Cache kv, const sr::WidePrepArgs &a, int first, int n, bool prompt) {
    detail::check(q, kv);
    need(a.nkvh == heads && a.nh == 24 && a.nr == 16 && a.ktaps == 4 && a.full != kv.ring9 &&
         a.q_ld == 0 && a.r_ld == 0 && a.kv_ld == 0 && first >= 0 && n > 0 && a.nrows >= n && first <= a.nrows - n &&
         (!prompt || !kv.ring9 || n <= sr::RING9 - 1024) &&
         a.rows && a.Q && a.q_clip && a.R && a.Rc && a.rel_clip && a.Kr && a.Vr && a.k_conv && a.v_conv &&
         a.slots > 0 && a.st && a.st_app <= a.st_slot && a.st_slot - a.st_app >= 6 * heads * HD &&
         (!a.full || (a.tau && a.dynK && a.dynV)), "append_kv_q4", "invalid Inkling geometry or tensors");
    const sr::detail::WidePrepK<4, false> base{a, 0, 0, 0, 24 * HD, heads * HD, 24 * 16, heads * HD};
    const sycl::nd_range<1> nd(size_t(n) * 64 * 16, 128);
    if (prompt) ::b70::prof_emit(q.parallel_for(nd, detail::AppendK<true>{base, kv, first}));
    else ::b70::prof_emit(q.parallel_for(nd, detail::AppendK<false>{base, kv, first}));
}

inline void attention(sycl::queue &q, Cache kv, const sr::WideAttnArgs &a, const sr::Workspace &ws,
                      int first, int n, int max_pos) {
    detail::check(q, kv);
    need(a.nh == 24 && a.nkvh == heads && a.nr == 16 && a.ext == 1024 && a.win == (kv.ring9 ? 1024 : 0) &&
         !a.q_ld && !a.sink_ld && a.rows && a.Q && a.Rc && a.rel_bias && a.gate && a.sink && a.out &&
         aligned_to(a.Q, 16) && aligned_to(a.Rc, 16) && aligned_to(a.rel_bias, 16) &&
         aligned_to(a.gate, 16) && aligned_to(a.out, 16) &&
         first >= 0 && n > 0 && a.nrows >= n && first <= a.nrows - n && max_pos >= 0 &&
         max_pos <= INT_MAX - 128 && (kv.ring9 || max_pos < kv.vld),
         "Q4 attention", "invalid Inkling geometry or tensors");
    if (kv.ring9) {
        using K = detail::AttentionK<true>;
        ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(n) * heads * K::nt, K::nt),
            K{{}, a, kv, first, 0, 1, nullptr, nullptr}));
        return;
    }
    using K = detail::AttentionK<false>;
    const int blocks = max_pos / 128 + 1, step = std::min(blocks, 128);
    const int rows = int(std::min<size_t>(n, ws.part_rows_blocks / (24 * step)));
    need(ws.part && ws.pml && aligned_to(ws.part, 16) && rows > 0 && (blocks == step || (ws.st && ws.st_rows >= size_t(rows) * 24)),
         "Q4 attention", "insufficient fold workspace");
    for (int t = first; t < first + n; t += rows) {
        const size_t count = std::min(rows, first + n - t);
        for (int b = 0; b < blocks; b += step) {
            const int nb = std::min(step, blocks - b);
            ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(count * heads * nb * K::nt, K::nt),
                K{{}, a, kv, t, b, nb, ws.part, ws.pml}));
            ::b70::prof_emit(q.submit([&](sycl::handler &h) {
                using Local = sycl::local_accessor<float, 1>;
                sr::detail::WideFlashFoldK fold{a, Local(HD, h), Local(HD, h), Local(HD, h), Local(8, h),
                    ws.part, ws.pml, ws.st, nb, b, t, b != 0, b + nb < blocks, 24};
                h.parallel_for(sycl::nd_range<1>(count * 24 * HD, HD), fold);
            }));
        }
    }
}

namespace detail {
// Each subgroup handles one (position, head, K/V) row. The two grids
// below decode to exact FP16 values (the step has only four mantissa bits).
template<bool Commit>
struct RingK {
    Cache kv;
    sr::CacheView stage;
    int slot, lo;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id()), id = int(it.get_global_id(0)) / 16;
        const int p = lo + id / (2 * heads), h = id % heads, cp = p & (stage.vld - 1);
        const bool v = id / heads % 2;
        uint32_t *row = (v ? kv.value : kv.key) + kv.offset(slot, h, p);
        hf *base = v ? stage.Vt + cp : stage.K + size_t(cp) * heads * HD;
        const int stride = v ? stage.vld : 1;
        float x[8];
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            hf &elem = base[(h * HD + g * 16 + lane) * stride];
            if constexpr (Commit) x[g] = float(elem);
            else {
                const int d = (row[(16 + g / 4) * tile] >> (8 * (g % 4))) & 255;
                const int z = (row[18 * tile] >> (4 * g)) & 15;
                const int shift = (lane & 1) * 16 + (lane % 8 / 2) * 4;
                const int u = (row[(2 * g + lane / 8) * tile] >> shift) & 15;
                const float step = float(sycl::bit_cast<hf>(uint16_t(d << 6)));
                const int level = z < 4 ? 3 + (9 << z) : -(3 + (9 << (15 - z)));
                const float val = z >= 4 && z <= 11 ? float(u - z) - (d & 1 ? 0.25f : -0.25f)
                                                    : float(u == 15 ? level : u - 7);
                elem = hf(val * step);
            }
        }
        if constexpr (Commit) store<true>(sg, lane, x, row);
    }
};

template<bool Commit>
inline void ring_transfer(sycl::queue &q, Cache kv, int slot, sr::CacheView stage, int lo, int hi) {
    check(q, kv);
    need(kv.ring9 && slot >= 0 && stage.K && stage.Vt && stage.map == sr::CacheMap::mask &&
         stage.vld == 2048 && stage.K != stage.Vt && lo >= 0 && hi >= lo && hi - lo <= sr::RING9,
         "Inkling Q4 ring transfer", "invalid ring or positions");
    if (lo == hi) return;
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(hi - lo) * 2 * heads * 16, 128),
                                    RingK<Commit>{kv, stage, slot, lo}));
}

// Same Q/R rows as FP16 prep. The four-tap convolution uses the entry
// state for negative indices only. Quantize after rounding to FP16, just
// as AppendK does, directly into the selected slot's linear history.
struct PrepFullK : sr::detail::PrepK<8, 4> {
    Cache kv;
    int slot;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id()), row = int(it.get_global_id(0)) / 16;
        if (row < nq) { q_row(sg, lane, row); return; }
        if (row >= nq + 2 * nk) { r_row(sg, lane, row - nq - 2 * nk); return; }
        const bool v = row >= nq + nk;
        const int t = (row - nq - (v ? nk : 0)) / heads, h = row % heads;
        const float *raw = v ? a.Vr : a.Kr, *conv = v ? a.v_conv : a.k_conv;
        const float *dyn = (v ? a.dynV : a.dynK) + (t * heads + h) * 4;
        float x[8], tot = 0;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int c = h * HD + 16 * g + lane, off = ((v ? kd : 0) + c) * 3;
            float w[4], s = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int j = t + i - 3;
                w[i] = j < 0 ? a.st_in[off + j + 3] : raw[size_t(j) * kvld + c];
                s = sr::detail::mac(s, w[i], conv[c * 4 + i]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) s += w[3 - i] * dyn[i];
            if (t == a.ntok - 1)
#pragma unroll
                for (int i = 0; i < 3; ++i) a.st_out[off + i] = w[i + 1];
            x[g] = (w[3] + s) * a.kv_scale;
            tot += sr::detail::sg_sum(sg, x[g] * x[g]);
        }
        const float f = v ? 1.f / sycl::sqrt(tot / HD + a.eps) : sr::detail::clip_factor(tot, a.qk_clip);
#pragma unroll
        for (int g = 0; g < 8; ++g) x[g] = float(hf(x[g] * f));
        store<true>(sg, lane, x, (v ? kv.value : kv.key) + kv.offset(slot, h, a.pos0 + t));
    }
};

// Convert sixteen rows of sixteen halves to the right operand of DPAS.
ESIMD_INLINE es::simd<hf, 256> transpose_pairs(es::simd<hf, 256> rows) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 128> pairs;
#pragma unroll
    for (int k = 0; k < 8; ++k)
        pairs.select<16, 1>(16 * k) = rows.bit_cast_view<uint32_t>().select<16, 8>(k);
    return pairs.bit_cast_view<hf>();
}

// One thread scores 16 queries against 16 keys. Their 31 distinct
// distances fit two DPAS tiles. Shift each row to its causal diagonal.
ESIMD_INLINE es::simd<float, 256> prompt_bias(uint32_t rc_off, const float *bias, int dist)
    SYCL_ESIMD_FUNCTION {
    es::simd<float, 512> rel;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        es::simd<hf, 256> rows = hf(0);
        const int first = dist - b * 16;
        if (first >= 0 && first <= 1024 - 16) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                es::simd<hf, 64> v = es::block_load<float, 64>(bias + (first + j * 4) * 16);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    rows.select<16, 1>((15 - j * 4 - k) * 16) = v.select<16, 1>(k * 16);
            }
        } else {
#pragma unroll 1
            for (int j = 0; j < 16; ++j) {
                const int d = first + 15 - j;
                if (d >= 0 && d < 1024)
                    rows.select<16, 1>(16 * j) = es::simd<hf, 16>(es::block_load<float, 16>(bias + d * 16));
            }
        }
        auto packed = transpose_pairs(rows);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            auto dots = es::xmx::dpas<8, 8, float>(es::simd<float, 128>(0.f), packed,
                                                  es::slm_block_load<hf, 128>(rc_off + i * 256));
#pragma unroll
            for (int r = 0; r < 8; ++r)
                rel.select<16, 1>((i * 8 + r) * 32 + b * 16) = dots.select<16, 1>(r * 16);
        }
    }
    es::simd<float, 256> result;
#pragma unroll
    for (int r = 0; r < 16; ++r) result.select<16, 1>(r * 16) = rel.select<16, 1>(r * 32 + 15 - r);
    return result;
}

// Eight threads per (16 queries, query head). In each 128-key block
// a thread owns 16 positions for Q.K, two rows for online softmax, then
// 16 output channels for P.V. Keep the unnormalized result in registers.
struct FlashTileK : swa_relpe_q8::xmxd::Props {
    sr::AttnArgs a;
    Cache kv;
    int slot;
    static constexpr uint32_t rc_off = 16 * HD * 2, score_off = rc_off + 16 * 16 * 2;
    static constexpr uint32_t prob_off = score_off + 16 * 128 * 4, scale_off = prob_off + 16 * 128 * 2;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<scale_off + 64>();
        const int tid = int(it.get_local_id(0)), wg = int(it.get_group(0));
        const int head = wg % 24, t0 = wg / 24 * 16, left = a.ntok - t0;
        const int pf = a.pos0 + t0, pl = pf + (left < 16 ? left : 16) - 1;
        es::simd<float, 2> mx, den = 1.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = tid + i * 8;
            const int row = (t0 + (r < left ? r : left - 1)) * 24 + head;
#pragma unroll
            for (int g = 0; g < 8; ++g)
                es::slm_block_store<hf, 16>((g * 16 + r) * 32,
                    es::simd<hf, 16>(es::block_load<float, 16>(a.Q + row * HD + g * 16)));
            es::slm_block_store<hf, 16>(rc_off + r * 32,
                es::simd<hf, 16>(es::block_load<float, 16>(a.Rc + row * 16)));
            mx[i] = a.sink[row];
        }
        es::simd<float, 256> acc = 0.f;
        es::barrier();
        for (int base = 0; base <= pl; base += 128) {
            const int kb = base + tid * tile;
            const size_t offset = kv.offset(slot, head / 3, base);
            es::simd<float, 256> score = -INFINITY;
            if (kb <= pl) {
                const uint32_t *k = kv.key + offset + tid * tile * words;
                auto meta = es::block_load<uint32_t, 48>(k + 16 * tile);
                score = 0.f;
#pragma unroll 2
                for (int g = 0; g < 8; ++g) {
                    auto codes = es::block_load<uint32_t, 32>(k + g * 32);
                    es::simd<uint32_t, 16> scales = meta.select<16, 1>((g / 4) * tile);
                    es::simd<uint32_t, 16> zeros = meta.select<16, 1>(32);
                    auto keys = expand<true>(codes, scales >> (8 * (g % 4)), zeros >> (4 * g));
#pragma unroll
                    for (int i = 0; i < 2; ++i)
                        score.select<128, 1>(i * 128) = es::xmx::dpas<8, 8, float>(
                            es::simd<float, 128>(score.select<128, 1>(i * 128)), keys,
                            es::slm_block_load<hf, 128>((g * 2 + i) * 256));
                }
                score *= a.scale;
                if (pf - kb < 1024 + 15)
                    score += prompt_bias(rc_off, a.rel_bias, pf - kb);
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    es::simd<float, 16> v = score.select<16, 1>(r * 16);
                    v.merge(-INFINITY, es::simd<int, 16>(kb, 1) > pf + r);
                    score.select<16, 1>(r * 16) = v;
                }
            }
#pragma unroll
            for (int r = 0; r < 16; ++r)
                es::slm_block_store<float, 16>(score_off + (r * 8 + tid) * 64,
                    es::simd<float, 16>(score.select<16, 1>(r * 16)));
            es::barrier();
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r = tid + i * 8;
                auto s = es::slm_block_load<float, 128>(score_off + r * 512);
                const float mb = es::hmax<float>(s), prev = mx[i], next = mb > prev ? mb : prev;
                const float alpha = es::exp(es::simd<float, 1>(prev - next))[0];
                mx[i] = next;
                // The sink initializes (mx, den). A fully masked block thus
                // contributes zero even for queries before this block.
                auto e = es::exp(s - next);
                den[i] = float(den[i]) * alpha + es::reduce<float>(e, std::plus<>());
                es::slm_block_store<float, 1>(scale_off + r * 4, es::simd<float, 1>(alpha));
                // As in decode, scale the FP16 probabilities by 2^14.
                // Cancel it once at normalization.
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    es::slm_block_store<hf, 16>(prob_off + (j * 16 + r) * 32,
                        es::simd<hf, 16>(es::simd<float, 16>(e.select<16, 1>(j * 16)) * 16384.f));
            }
            es::barrier();
            auto al = es::slm_block_load<float, 16>(scale_off);
#pragma unroll
            for (int r = 0; r < 16; ++r) acc.select<16, 1>(r * 16) *= float(al[r]);
#pragma unroll 2
            for (int j = 0; j < 8 && base + j * tile <= pl; ++j) {
                const uint32_t *v = kv.value + offset + j * tile * words;
                auto codes = es::block_load<uint32_t, 32>(v + tid * 32);
                auto scales = es::block_load<uint32_t, 16>(v + (16 + tid / 4) * tile);
                auto zeros = es::block_load<uint32_t, 16>(v + 18 * tile);
                auto vals = expand<false>(codes, scales >> (8 * (tid % 4)), zeros >> (4 * tid));
                auto packed = transpose_pairs(vals);
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    acc.select<128, 1>(i * 128) = es::xmx::dpas<8, 8, float>(
                        es::simd<float, 128>(acc.select<128, 1>(i * 128)), packed,
                        es::slm_block_load<hf, 128>(prob_off + (j * 2 + i) * 256));
            }
            es::barrier();
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
            es::slm_block_store<float, 1>(scale_off + (tid + i * 8) * 4, es::simd<float, 1>(float(den[i]) * 16384.f));
        es::barrier();
        const auto norm = es::slm_block_load<float, 16>(scale_off);
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < left) {
                const int o = ((t0 + r) * 24 + head) * HD + tid * 16;
                es::simd<float, 16> y = acc.select<16, 1>(r * 16);
                y /= float(norm[r]) * (1.f + es::exp(-es::block_load<float, 16>(a.gate + o)));
                es::block_store<float, 16>(a.out + o, y);
            }
        }
    }
};
} // namespace detail

inline void gather_q4_to_f16(sycl::queue &q, Cache kv, int slot, sr::CacheView stage, int lo, int hi) {
    detail::ring_transfer<false>(q, kv, slot, stage, lo, hi);
}
inline void commit_f16_to_q4(sycl::queue &q, sr::CacheView stage, Cache kv, int slot, int lo, int hi) {
    detail::ring_transfer<true>(q, kv, slot, stage, lo, hi);
}

inline void prep_full_q4(sycl::queue &q, Cache kv, int slot, const sr::PrepArgs &a) {
    detail::check(q, kv);
    need(!kv.ring9 && slot >= 0 && a.full && a.pos0 >= 0 && a.ntok > 0 && a.ntok <= 2048 &&
         a.pos0 <= kv.vld - a.ntok && a.nh == 24 && a.nkvh == heads && a.nr == 16 && a.ktaps == 4 &&
         !a.q0 && !a.q_ld && !a.r_ld && !a.kv_ld && !a.st_tok && !a.Kx && !a.Vx && !a.tab &&
         a.st_in && a.st_out && a.st_in != a.st_out && a.Q && a.q_clip && a.R && a.Rc && a.rel_clip &&
         a.Kr && a.Vr && a.k_conv && a.v_conv && a.dynK && a.dynV && a.tau,
         "prep_full_q4", "invalid Inkling prompt geometry or tensors");
    const int nr = a.ntok * 64;
    detail::PrepFullK k{{a, a.ntok * 24, a.ntok * heads, nr, nr / 8, 0, 24 * HD, heads * HD, 24 * 16, heads * HD},
                        kv, slot};
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(nr) * 16, 128), k));
}

inline void attn_full_q4(sycl::queue &q, Cache kv, int slot, const sr::AttnArgs &a) {
    detail::check(q, kv);
    need(!kv.ring9 && slot >= 0 && !a.win && a.pos0 >= 0 && a.ntok > 0 && a.ntok <= 2048 &&
         a.pos0 <= kv.vld - a.ntok && a.pos0 <= INT_MAX - 128 - a.ntok &&
         a.nh == 24 && a.nkvh == heads && a.nr == 16 && a.ext == 1024 && !a.q_ld && !a.sink_ld && !a.tab &&
         a.Q && a.Rc && a.rel_bias && a.sink && a.gate && a.out && aligned_to(a.Q, 16) && aligned_to(a.Rc, 16) &&
         aligned_to(a.rel_bias, 16) && aligned_to(a.gate, 16) && aligned_to(a.out, 16),
         "attn_full_q4", "invalid Inkling prompt geometry or tensors");
    const size_t groups = size_t((a.ntok + 15) / 16) * 24;
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(groups * 8, 8), detail::FlashTileK{{}, a, kv, slot}));
}
} // namespace b70::swa_relpe_q4
#endif
