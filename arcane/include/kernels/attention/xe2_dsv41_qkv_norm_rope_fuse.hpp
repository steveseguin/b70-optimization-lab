#pragma once
// Exact fusion of DSV4.1 QA RMSNorm (+ optional FP16/per-32 sums), KV RMSNorm,
// and the final 64-column forward RoPE. Compile with precise FP and no FMA.
// Wave-22E: optional pos_dev [M] (DSpark DDTree verify, rope_last64_inplace_f32's pos_dev) gives KV row m the
// position pos_dev[m] instead of pos0 + m; Q RoPE runs in wq_b (or its own pass) with the same pos_dev.
// Wave-28X: optional qr_i8_x [M, 1280] and qr_i8_s [pad32(M)] take the rounded rows of dsv41_q8p_int8::QuantKernel over
// qr, bit for bit, so the INT8 wq_b needs no quantization launch. The FP32 qr is still written (select_topk reads it).
#include "xe2_dsv41_attn.hpp"

namespace b70::dsv41_attn {
namespace detail {

inline size_t qkv_pad32(int M) noexcept { return (size_t(M) + 31) / 32 * 32; }

inline bool valid_qkv_norm_rope_io(const void* qa, const void* q_a_norm, const void* qr,
                                   const void* kv_raw, const void* kv_norm, const void* kv,
                                   int M, int pos0, int ratio, float eps,
                                   const void* qr_hf = nullptr, const void* qr_sx = nullptr,
                                   const void* pos_dev = nullptr,
                                   const void* qr_i8_x = nullptr, const void* qr_i8_s = nullptr) noexcept {
    if ((qr_i8_x == nullptr) != (qr_i8_s == nullptr) || (qr_i8_x && (qr_hf || qr_sx))) return false;
    if (!qa || !q_a_norm || !qr || !kv_raw || !kv_norm || !kv || M <= 0 || pos0 < 0 ||
        pos0 > INT32_MAX - M || ratio < 0 || ratio > 2 || !valid_eps(eps)) return false;
    if ((uintptr_t(qa) | uintptr_t(q_a_norm) | uintptr_t(qr) | uintptr_t(kv_raw) |
         uintptr_t(kv_norm) | uintptr_t(kv) | uintptr_t(qr_hf) | uintptr_t(qr_sx) |
         uintptr_t(qr_i8_x) | uintptr_t(qr_i8_s)) & 63u) return false;
    if (uintptr_t(pos_dev) & 3u) return false;
    if (size_t(M) > (size_t(1) << 30) || size_t(M) > SIZE_MAX / size_t(kQLora) / sizeof(float)) return false;
    const size_t nq = size_t(M) * size_t(kQLora), nk = size_t(M) * size_t(kHeadDim);
    struct Range { const void* p; size_t bytes; };
    const Range reads[] = {{qa, nq * 4u}, {q_a_norm, size_t(kQLora) * 4u},
                           {kv_raw, nk * 4u}, {kv_norm, size_t(kHeadDim) * 4u},
                           {pos_dev, pos_dev ? size_t(M) * 4u : 0u}};
    const Range writes[] = {{qr, nq * 4u}, {kv, nk * 4u}, {qr_hf, qr_hf ? nq * 2u : 0u},
                            {qr_sx, qr_sx ? nq / 32u * 4u : 0u}, {qr_i8_x, qr_i8_x ? nq : 0u},
                            {qr_i8_s, qr_i8_s ? qkv_pad32(M) * 4u : 0u}};
    for (const auto& r : reads)
        if (r.bytes > UINTPTR_MAX - uintptr_t(r.p)) return false;
    for (const auto& w : writes) {
        if (!w.p) {
            if (w.bytes) return false;
            continue;
        }
        if (w.bytes > UINTPTR_MAX - uintptr_t(w.p)) return false;
    }
    const auto overlap = [](const Range& a, const Range& b) {
        if (!a.bytes || !b.bytes) return false;
        const uintptr_t ab = uintptr_t(a.p), bb = uintptr_t(b.p);
        return ab < bb + b.bytes && bb < ab + a.bytes;
    };
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < i; ++j)
            if (overlap(writes[i], writes[j])) return false;
        for (int j = 0; j < 5; ++j) {
            const bool exact_inplace = (i == 0 && j == 0 && qr == qa) ||
                                       (i == 1 && j == 2 && kv == kv_raw);
            if (!exact_inplace && overlap(writes[i], reads[j])) return false;
        }
    }
    return true;
}

#ifndef B70_SHARED_HOST_ONLY
// PosDev (Wave-22E): KV row m rotates at pos_dev[m]; the linear instantiation never reads pos_dev.
// QuantI8 (Wave-28X): the INT8 rows of qr too; the other instantiation keeps its arguments and code.
template <bool QuantI8> struct QkvInt8Out {};
template <> struct QkvInt8Out<true> {
    int8_t* qr_i8_x;
    float* qr_i8_s;
};
template <bool PosDev = false, bool QuantI8 = false>
struct Dsv41QkvNormRopeFuseKernel : QkvInt8Out<QuantI8> {
    const float* qa;
    const float* q_a_norm;
    float* qr;
    const float* kv_raw;
    const float* kv_norm;
    float* kv;
    int M, pos0;
    Rope rope;
    float eps;
    sycl::half* qr_hf;
    float* qr_sx;
    LocalFloats partial;
    const int32_t* pos_dev = nullptr;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    static sycl::half pack_half(float v) {
        const sycl::vec<float, 1> x(sycl::clamp(v, -65504.0f, 65504.0f));
        return x.convert<sycl::half, sycl::rounding_mode::rte>()[0];
    }

    void operator()(sycl::nd_item<1> it) const {
        const int group = int(it.get_group(0));
        const int local = int(it.get_local_linear_id());
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        if (group < M) {
            const int m = group;
            const size_t off = size_t(m) * size_t(kQLora);
            float v[5];
            float ss = 0.0f;
#pragma unroll
            for (int k = 0; k < 5; ++k) {
                v[k] = qa[off + size_t(local + k * 256)];
                ss += v[k] * v[k];
            }
            const float r = 1.0f / sycl::sqrt(sum256(it, partial, ss) / kQLora + eps);
            if constexpr (QuantI8) {
                // The largest |y| as bits, NaN > Inf > every number: sub-groups meet in partial[16, 32).
                uint32_t top = 0;
#pragma unroll
                for (int k = 0; k < 5; ++k) {
                    const int col = local + k * 256;
                    v[k] = (v[k] * r) * q_a_norm[col];
                    qr[off + size_t(col)] = v[k];
                    top = sycl::max(top, sycl::bit_cast<uint32_t>(v[k]) & 0x7fffffffu);
                }
                top = sycl::reduce_over_group(sg, top, sycl::maximum<uint32_t>());
                if (lane == 0) partial[16 + sg.get_group_linear_id()] = sycl::bit_cast<float>(top);
                it.barrier(sycl::access::fence_space::local_space);
                top = sycl::reduce_over_group(sg, sycl::bit_cast<uint32_t>(partial[16 + lane]), sycl::maximum<uint32_t>());
                // The rules of QuantKernel: Inf and values beyond 65504 count as 65504, NaN rows get the scale NaN.
                const bool nan = top > 0x7f800000u;
                const float mag = sycl::bit_cast<float>(sycl::min(top, 0x477fe000u));
                const bool zero = nan || mag < 1e-30f;
                const float inv = zero ? 0.0f : 127.0f / mag;
                if (local == 0) {
                    this->qr_i8_s[m] = nan ? sycl::bit_cast<float>(0x7fc00000u) : zero ? 0.0f : mag * (1.0f / 127.0f);
                    if (m == M - 1)
                        for (size_t t = size_t(M); t < qkv_pad32(M); ++t) this->qr_i8_s[t] = 0.0f;
                }
                const float mul = ((local >> 5) & 1) ? -inv : inv;   // 256 is a multiple of 64: the same for every k
#pragma unroll
                for (int k = 0; k < 5; ++k) {
                    int8_t b = 0;
                    if (!zero) b = int8_t(sycl::fmin(sycl::fmax(sycl::rint(v[k] * mul), -127.0f), 127.0f));
                    // One 16-byte block write per sub-group.
                    namespace sx = sycl::ext::oneapi::experimental;
                    sx::group_store(sg, b, this->qr_i8_x + off + size_t(local - lane + k * 256),
                                    sx::properties{sx::data_placement_blocked, sx::contiguous_memory, sx::full_group,
                                                   sx::alignment<16>});
                }
                return;
            }
            if (!qr_hf && !qr_sx) {
#pragma unroll
                for (int k = 0; k < 5; ++k) {
                    const int col = local + k * 256;
                    qr[off + size_t(col)] = (v[k] * r) * q_a_norm[col];
                }
                return;
            }
            // RmsNormPackF16SumKernel: subgroup sg owns blocks sg, sg+16, sg+32.
            for (int blk = int(sg.get_group_linear_id()); blk < kQLora / 32; blk += 16) {
                const int col = blk * 32 + lane;
                const size_t i = off + size_t(col);
                const float lo = (qa[i] * r) * q_a_norm[col];
                const float hi = (qa[i + 16] * r) * q_a_norm[col + 16];
                qr[i] = lo;
                qr[i + 16] = hi;
                if (qr_hf) {
                    qr_hf[i] = pack_half(lo);
                    qr_hf[i + 16] = pack_half(hi);
                }
                if (qr_sx) {
                    float sum32 = lo + hi;
#pragma unroll
                    for (int d = 1; d < 16; d *= 2) {
                        const float other = sycl::shift_group_left(sg, sum32, d);
                        sum32 = sum32 + other;
                    }
                    if (lane == 0) qr_sx[off / 32u + size_t(blk)] = sum32;
                }
            }
            return;
        }

        const int m = group - M;
        const size_t off = size_t(m) * size_t(kHeadDim);
        const float v0 = kv_raw[off + size_t(local)];
        const float v1 = kv_raw[off + size_t(local + 256)];
        float ss = v0 * v0;
        ss += v1 * v1;
        const float r = 1.0f / sycl::sqrt(sum256(it, partial, ss) / kHeadDim + eps);
        const float out0 = (v0 * r) * kv_norm[local];
        const float out1 = (v1 * r) * kv_norm[local + 256];
        kv[off + size_t(local)] = out0;
        if (local < 192) {
            kv[off + size_t(local + 256)] = out1;
            return;
        }
        const float other = sycl::permute_group_by_xor(sg, out1, 1u);
        const bool odd = (local & 1) != 0;
        const float x = odd ? other : out1;
        const float y = odd ? out1 : other;
        const int pair = (local - 192) / 2;
        const int pos = PosDev ? int(pos_dev[m]) : pos0 + m;
        const float theta = rope.angle(pos, pair);
        const float c = sycl::cos(theta) * rope.magnitude;
        const float s = sycl::sin(theta) * rope.magnitude;
        kv[off + size_t(local + 256)] = odd ? x * s + y * c : x * c - y * s;
    }
};
#endif
} // namespace detail

#ifndef B70_SHARED_HOST_ONLY
inline void launch_dsv41_qa_kv_norm_rope(
    sycl::queue& q,
    const float* qa, const float* q_a_norm, float* qr,
    const float* kv_raw, const float* kv_norm, float* kv,
    int M, int pos0, int ratio, float eps,
    sycl::half* qr_hf_out = nullptr,
    float* qr_sx_out = nullptr,
    const int32_t* pos_dev = nullptr,
    void* qr_i8_x = nullptr, void* qr_i8_s = nullptr) {
    detail::ordered(q);
    detail::require(detail::valid_qkv_norm_rope_io(qa, q_a_norm, qr, kv_raw, kv_norm, kv,
                                                   M, pos0, ratio, eps, qr_hf_out, qr_sx_out, pos_dev,
                                                   qr_i8_x, qr_i8_s),
                    "DSV41 invalid fused QA/KV norm+RoPE");
    const size_t nq = detail::product(M, kQLora), nk = detail::product(M, kHeadDim);
    detail::check_buffers({{qr, nq}, {kv, nk}, {qr_hf_out, qr_hf_out ? nq : 0},
                           {qr_sx_out, qr_sx_out ? nq / 32u : 0},
                           {static_cast<const int8_t*>(qr_i8_x), qr_i8_x ? nq : 0},
                           {static_cast<const float*>(qr_i8_s), qr_i8_s ? detail::qkv_pad32(M) : 0}},
                          {{qa, qa == qr ? 0 : nq}, {q_a_norm, size_t(kQLora)},
                           {kv_raw, kv_raw == kv ? 0 : nk}, {kv_norm, size_t(kHeadDim)},
                           {pos_dev, pos_dev ? size_t(M) : 0}});
    const auto rope = detail::resolve_rope(ratio);
    q.submit([&](sycl::handler& h) {
        detail::LocalFloats partial(qr_i8_x ? 32 : 16, h);
        const sycl::nd_range<1> range{size_t(M) * 512u, 256u};
        const auto go = [&]<bool PosDev, bool QuantI8>(detail::QkvInt8Out<QuantI8> i8) {
            h.parallel_for(range, detail::Dsv41QkvNormRopeFuseKernel<PosDev, QuantI8>{
                                      i8, qa, q_a_norm, qr, kv_raw, kv_norm, kv, M, pos0, rope, eps, qr_hf_out, qr_sx_out,
                                      partial, pos_dev});
        };
        const detail::QkvInt8Out<true> i8{static_cast<int8_t*>(qr_i8_x), static_cast<float*>(qr_i8_s)};
        if (qr_i8_x && pos_dev) go.template operator()<true, true>(i8);
        else if (qr_i8_x) go.template operator()<false, true>(i8);
        else if (pos_dev) go.template operator()<true, false>({});
        else go.template operator()<false, false>({});
    });
}
#endif
} // namespace b70::dsv41_attn
