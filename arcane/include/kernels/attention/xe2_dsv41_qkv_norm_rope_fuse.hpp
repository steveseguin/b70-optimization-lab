#pragma once
// Exact fusion of DSV4.1 QA RMSNorm (+ optional FP16/per-32 sums), KV RMSNorm,
// and the final 64-column forward RoPE. Compile with precise FP and no FMA.
// Wave-22E: optional pos_dev [M] (DSpark DDTree verify, rope_last64_inplace_f32's pos_dev) gives KV row m the
// position pos_dev[m] instead of pos0 + m; Q RoPE runs in wq_b (or its own pass) with the same pos_dev.
#include "xe2_dsv41_attn.hpp"

namespace b70::dsv41_attn {
namespace detail {

inline bool valid_qkv_norm_rope_io(const void* qa, const void* q_a_norm, const void* qr,
                                   const void* kv_raw, const void* kv_norm, const void* kv,
                                   int M, int pos0, int ratio, float eps,
                                   const void* qr_hf = nullptr, const void* qr_sx = nullptr,
                                   const void* pos_dev = nullptr) noexcept {
    if (!qa || !q_a_norm || !qr || !kv_raw || !kv_norm || !kv || M <= 0 || pos0 < 0 ||
        pos0 > INT32_MAX - M || ratio < 0 || ratio > 2 || !valid_eps(eps)) return false;
    if ((uintptr_t(qa) | uintptr_t(q_a_norm) | uintptr_t(qr) | uintptr_t(kv_raw) |
         uintptr_t(kv_norm) | uintptr_t(kv) | uintptr_t(qr_hf) | uintptr_t(qr_sx)) & 63u) return false;
    if (uintptr_t(pos_dev) & 3u) return false;
    if (size_t(M) > SIZE_MAX / size_t(kQLora) / sizeof(float)) return false;
    const size_t nq = size_t(M) * size_t(kQLora), nk = size_t(M) * size_t(kHeadDim);
    struct Range { const void* p; size_t bytes; };
    const Range reads[] = {{qa, nq * 4u}, {q_a_norm, size_t(kQLora) * 4u},
                           {kv_raw, nk * 4u}, {kv_norm, size_t(kHeadDim) * 4u},
                           {pos_dev, pos_dev ? size_t(M) * 4u : 0u}};
    const Range writes[] = {{qr, nq * 4u}, {kv, nk * 4u}, {qr_hf, qr_hf ? nq * 2u : 0u},
                            {qr_sx, qr_sx ? nq / 32u * 4u : 0u}};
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
    for (int i = 0; i < 4; ++i) {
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
template <bool PosDev = false>
struct Dsv41QkvNormRopeFuseKernel {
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
    const int32_t* pos_dev = nullptr) {
    detail::ordered(q);
    detail::require(detail::valid_qkv_norm_rope_io(qa, q_a_norm, qr, kv_raw, kv_norm, kv,
                                                   M, pos0, ratio, eps, qr_hf_out, qr_sx_out, pos_dev),
                    "DSV41 invalid fused QA/KV norm+RoPE");
    const size_t nq = detail::product(M, kQLora), nk = detail::product(M, kHeadDim);
    detail::check_buffers({{qr, nq}, {kv, nk}, {qr_hf_out, qr_hf_out ? nq : 0},
                           {qr_sx_out, qr_sx_out ? nq / 32u : 0}},
                          {{qa, qa == qr ? 0 : nq}, {q_a_norm, size_t(kQLora)},
                           {kv_raw, kv_raw == kv ? 0 : nk}, {kv_norm, size_t(kHeadDim)},
                           {pos_dev, pos_dev ? size_t(M) : 0}});
    const auto rope = detail::resolve_rope(ratio);
    q.submit([&](sycl::handler& h) {
        detail::LocalFloats partial(16, h);
        const sycl::nd_range<1> range{size_t(M) * 512u, 256u};
        if (pos_dev)
            h.parallel_for(range, detail::Dsv41QkvNormRopeFuseKernel<true>{
                                      qa, q_a_norm, qr, kv_raw, kv_norm, kv, M, pos0, rope, eps, qr_hf_out, qr_sx_out,
                                      partial, pos_dev});
        else
            h.parallel_for(range, detail::Dsv41QkvNormRopeFuseKernel<false>{
                                      qa, q_a_norm, qr, kv_raw, kv_norm, kv, M, pos0, rope, eps, qr_hf_out, qr_sx_out,
                                      partial});
    });
}
#endif
} // namespace b70::dsv41_attn
