#pragma once
#include <cstdint>
// Lossless head-grouped MLA for DeepSeek-V4.1. Include after xe2_dsv41_attn.hpp.
// Compile with the reference header's -fp-model=precise -ffp-contract=off flags.

#ifdef B70_SHARED_HOST_ONLY
namespace sycl { class queue; class half; }
namespace b70::dsv41_attn {
struct RawWindowCache;
inline bool try_launch_attend_and_update_window_lossless_fast(
    sycl::queue&, RawWindowCache&, const float*, const float*, const float*, const sycl::half*,
    const std::int32_t*, int, int, int, int, sycl::half*, float*, bool = true) {
    return false;
}
} // namespace b70::dsv41_attn
#else

namespace b70::dsv41_attn {
namespace detail {

struct Dsv41LosslessMlaStageWindowKernel {
    const sycl::half* ring;
    const float* kv_rot;
    sycl::half* scratch;
    size_t n;
    int pos0, prev;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t base = it.get_global_linear_id() * 4u;
        if (base >= n) return;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const size_t i = base + size_t(v);
            if (i >= n) break;
            const int t = int(i / kHeadDim), d = int(i % kHeadDim);
            if (t < prev) {
                const int slot = (pos0 - prev + t) % kSwa;
                scratch[i] = ring[slot * kHeadDim + d];
            } else {
                // Keep the reference's float -> FP16 RTE conversion for every element.
                scratch[i] = sycl::half(kv_rot[i - size_t(prev) * kHeadDim]);
            }
        }
    }
};

struct Dsv41LosslessMlaUpdateRingKernel {
    sycl::half* ring;
    const sycl::half* scratch;
    size_t n;
    int pos0, prev, first_m;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t base = it.get_global_linear_id() * 4u;
        if (base >= n) return;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const size_t i = base + size_t(v);
            if (i >= n) break;
            const int m = first_m + int(i / kHeadDim), d = int(i % kHeadDim);
            ring[((pos0 + m) % kSwa) * kHeadDim + d] =
                scratch[(size_t(prev + m) * kHeadDim) + size_t(d)];
        }
    }
};

// One work-group owns H_PER_WG heads of one token. Each whole SG16 computes a
// dot, and every head's softmax still uses the reference's full 256-thread sum256.
template<int H_PER_WG, int TILE_J = 8>
struct Dsv41LosslessMlaHGroupKernel {
    static_assert((H_PER_WG == 4 && TILE_J == 8) || (H_PER_WG == 8 && TILE_J == 8) ||
                  (H_PER_WG == 16 && (TILE_J == 16 || TILE_J == 24 || TILE_J == 32)),
                  "unsupported head/tile group");
    static constexpr bool REGISTER_LOGITS = H_PER_WG == 16 && TILE_J == 24;
    static constexpr int LOGITS_PER_HEAD = REGISTER_LOGITS ? TILE_J : kSwa + kTopK;
    static constexpr int SG_PER_HEAD = 16 / H_PER_WG;
    static constexpr size_t SLM_BYTES = size_t(H_PER_WG) * LOGITS_PER_HEAD * sizeof(float) +
                                        size_t(TILE_J) * kHeadDim * sizeof(sycl::half) +
                                        size_t(kTopK) * sizeof(int32_t) +
                                        size_t(H_PER_WG) * (16 + 2) * sizeof(float);
    static_assert(SLM_BYTES <= (H_PER_WG == 16 && !REGISTER_LOGITS ? 98304 : 32768),
                  "lossless MLA SLM budget");

    const float* q_rot;
    const sycl::half* scratch;
    const float* sinks;
    const sycl::half* comp_rows;
    const int32_t* topk;
    float* out;
    int selected, pos0, M, ratio, prev;
    detail::Rope rope;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int group = int(it.get_group(0));
        const int m = group / (kHeads / H_PER_WG);
        const int h0 = (group % (kHeads / H_PER_WG)) * H_PER_WG;
        const int lane = int(it.get_local_linear_id());
        const auto sg = it.get_sub_group();
        const int sg_id = int(sg.get_group_linear_id());
        const int sg_lane = int(sg.get_local_linear_id());
        const int hh = sg_id / SG_PER_HEAD;
        const int sg_part = sg_id % SG_PER_HEAD;
        const int pos = pos0 + m;
        const int visible = ratio ? (pos + 1) / ratio : 0;
        const int len = sycl::min(kSwa, pos + 1), count = len + selected;
        const auto* raw = scratch + size_t(prev + m + 1 - len) * kHeadDim;

        for (int j = lane; j < kTopK; j += 256) {
            int id = -1;
            if (j < selected) {
                id = topk[size_t(m) * selected + j];
                if (id < 0 || id >= visible) id = -1;
            }
            rows[j] = id;
        }
        it.barrier(sycl::access::fence_space::local_space);

        const float* query = q_rot + (size_t(m) * kHeads + h0 + hh) * kHeadDim;
        float q_reg[32];
#pragma unroll
        for (int t = 0; t < 32; ++t) q_reg[t] = query[sg_lane + 16 * t];
        const float sink = sinks[h0 + hh];
        float mx = sink;

        const auto global_value = [&](int j) -> const sycl::half* {
            if (j < len) return raw + size_t(j) * kHeadDim;
            const int id = rows[j - len];
            return id < 0 ? nullptr : comp_rows + size_t(id) * kCompRowHalfs;
        };
        auto* kv_tile = reinterpret_cast<sycl::half*>(
            kv_tile_u4.template get_multi_ptr<sycl::access::decorated::no>().get());
        const auto load_tile = [&](int j0, int tile_count) {
            if constexpr (REGISTER_LOGITS) {
                static_assert((kHeadDim % 8) == 0 && (kCompRowHalfs % 8) == 0, "uint4 alignment");
                // Scratch rows (1024 B) and comp_rows (1280 B) are 16-byte aligned; uint4 moves eight FP16 values.
#pragma unroll
                for (int i = lane; i < TILE_J * (kHeadDim / 8); i += 256) {
                    const int jj = i / (kHeadDim / 8), d = (i % (kHeadDim / 8)) * 8;
                    if (jj < tile_count) {
                        const auto* v = global_value(j0 + jj);
                        if (v) {
                            const auto packed = *reinterpret_cast<const sycl::uint4*>(v + d);
                            kv_tile_u4[jj * (kHeadDim / 8) + d / 8] = packed;
                        }
                    }
                }
            } else {
#pragma unroll 4
                for (int i = lane; i < TILE_J * kHeadDim; i += 256) {
                    const int jj = i / kHeadDim, d = i % kHeadDim;
                    if (jj < tile_count) {
                        const auto* v = global_value(j0 + jj);
                        if (v) kv_tile[jj * kHeadDim + d] = v[d];
                    }
                }
            }
        };

        float w_reg[REGISTER_LOGITS ? H_PER_WG : 1][3];
        for (int j0 = 0; j0 < count; j0 += TILE_J) {
            const int tile_count = sycl::min(TILE_J, count - j0);
            load_tile(j0, tile_count);
            it.barrier(sycl::access::fence_space::local_space);
            for (int jj = sg_part; jj < tile_count; jj += SG_PER_HEAD) {
                const int j = j0 + jj;
                float score = detail::neg_inf;
                if (j < len || rows[j - len] >= 0) {
                    float dot = 0.0f;
#pragma unroll
                    for (int t = 0; t < 32; ++t)
                        dot += q_reg[t] * float(kv_tile[jj * kHeadDim + sg_lane + 16 * t]);
                    score = detail::sum16(sg, dot) * scale;
                }
                if (sg_lane == 0) {
                    const int index = REGISTER_LOGITS ? hh * TILE_J + jj : hh * LOGITS_PER_HEAD + j;
                    logits[index] = score;
                }
                mx = sycl::fmax(mx, score);
            }
            if constexpr (REGISTER_LOGITS) {
                it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                for (int h = 0; h < H_PER_WG; ++h) {
#pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        const int j = lane + r * 256;
                        if (j >= j0 && j < j0 + tile_count)
                            w_reg[h][r] = logits[h * TILE_J + j - j0];
                    }
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
        }
        mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
        if (sg_lane == 0) max_parts[sg_id] = mx;
        it.barrier(sycl::access::fence_space::local_space);
        if (lane < H_PER_WG) {
            float head_max = sinks[h0 + lane];
            for (int p = 0; p < SG_PER_HEAD; ++p)
                head_max = sycl::fmax(head_max, max_parts[lane * SG_PER_HEAD + p]);
            head_mx[lane] = head_max;
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Give each head its own partial[16]. This is exactly sum256's two
        // sum16 trees, but all heads share the two required barriers.
#pragma unroll
        for (int h = 0; h < H_PER_WG; ++h) {
            const float head_max = head_mx[h];
            float sum = 0.0f;
            if constexpr (REGISTER_LOGITS) {
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const int j = lane + r * 256;
                    if (j < count) {
                        const float weight = sycl::exp(w_reg[h][r] - head_max);
                        w_reg[h][r] = weight;
                        sum += weight;
                    }
                }
            } else {
                for (int j = lane; j < count; j += 256) {
                    const float weight = sycl::exp(logits[h * LOGITS_PER_HEAD + j] - head_max);
                    logits[h * LOGITS_PER_HEAD + j] = weight;
                    sum += weight;
                }
            }
            const float subtotal = detail::sum16(sg, sum);
            if (sg_lane == 0) max_parts[h * 16 + sg_id] = subtotal;
        }
        it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
        for (int h = 0; h < H_PER_WG; ++h) {
            const float inv = 1.0f / (detail::sum16(sg, max_parts[h * 16 + sg_lane]) +
                                      sycl::exp(sinks[h0 + h] - head_mx[h]));
            if (lane == 0) inv_slm[h] = inv;
        }
        it.barrier(sycl::access::fence_space::local_space);

        float lo[H_PER_WG] = {}, hi[H_PER_WG] = {};
        for (int j0 = 0; j0 < count; j0 += TILE_J) {
            const int tile_count = sycl::min(TILE_J, count - j0);
            load_tile(j0, tile_count);
            it.barrier(sycl::access::fence_space::local_space);
            if constexpr (REGISTER_LOGITS) {
#pragma unroll
                for (int h = 0; h < H_PER_WG; ++h) {
#pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        const int j = lane + r * 256;
                        if (j >= j0 && j < j0 + tile_count)
                            logits[h * TILE_J + j - j0] = w_reg[h][r];
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
            }
#pragma unroll
            for (int h = 0; h < H_PER_WG; ++h) {
#pragma unroll 4
                for (int jj = 0; jj < tile_count; ++jj) {
                    const int j = j0 + jj;
                    if (j < len || rows[j - len] >= 0) {
                        const float weight = REGISTER_LOGITS ? logits[h * TILE_J + jj]
                                                             : logits[h * LOGITS_PER_HEAD + j];
                        lo[h] += weight * float(kv_tile[jj * kHeadDim + lane]);
                        hi[h] += weight * float(kv_tile[jj * kHeadDim + lane + 256]);
                    }
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
        }

        float rope_c = 0.0f, rope_s = 0.0f;
        if (lane >= 192) {
            const int pair = (lane - 192) / 2;
            const float theta = rope.angle(pos, pair);
            rope_c = sycl::cos(theta) * rope.magnitude;
            rope_s = -sycl::sin(theta) * rope.magnitude;
        }
#pragma unroll
        for (int h = 0; h < H_PER_WG; ++h) {
            const int head = h0 + h;
            const float lo_norm = lo[h] * inv_slm[h];
            const float hi_norm = hi[h] * inv_slm[h];
            float* dst = out + (size_t(m) * kHeads + head) * kHeadDim;
            dst[lane] = lo_norm;
            float high = hi_norm;
            // Converged for every lane, exactly as the fused reference path.
            const float mate_hi_norm = sycl::permute_group_by_xor(sg, hi_norm, 1u);
            if (lane >= 192) {
                high = (lane & 1) ? mate_hi_norm * rope_s + hi_norm * rope_c
                                  : hi_norm * rope_c - mate_hi_norm * rope_s;
            }
            dst[lane + 256] = high;
        }
    }

    detail::LocalFloats logits;
    detail::LocalFloats max_parts;
    detail::LocalFloats head_mx;
    detail::LocalFloats inv_slm;
    sycl::local_accessor<int32_t, 1> rows;
    sycl::local_accessor<sycl::uint4, 1> kv_tile_u4;
};

template<int H_PER_WG, int TILE_J = 8>
inline void launch_lossless_mla_fast_hgroup(
    sycl::queue& q, RawWindowCache& raw_cache, const float* q_rot_dev, const float* kv_rot_dev,
    const float* attn_sinks_dev, const sycl::half* comp_rows_f16, const int32_t* topk_sorted_dev,
    int k_sel, int pos0, int M, int ratio, sycl::half* scratch_win_f16, float* attn_derope_out_dev) {
    const int selected = ratio ? k_sel : 0;
    const int prev = std::min(pos0, kSwa - 1);
    const size_t stage_n = (size_t(prev) + M) * kHeadDim;
    q.parallel_for(sycl::nd_range<1>{((stage_n + 3) / 4 + 255) / 256 * 256, 256},
                   Dsv41LosslessMlaStageWindowKernel{raw_cache.ring_f16, kv_rot_dev, scratch_win_f16,
                                                     stage_n, pos0, prev});
    const float scale = 1.0f / std::sqrt(float(kHeadDim));
    const auto rope = detail::resolve_rope(ratio);
    q.submit([&](sycl::handler& h) {
        using Kernel = Dsv41LosslessMlaHGroupKernel<H_PER_WG, TILE_J>;
        Kernel kernel{q_rot_dev, scratch_win_f16, attn_sinks_dev, comp_rows_f16, topk_sorted_dev,
                      attn_derope_out_dev, selected, pos0, M, ratio, prev, rope, scale,
                      detail::LocalFloats(size_t(H_PER_WG) * Kernel::LOGITS_PER_HEAD, h),
                      detail::LocalFloats(H_PER_WG * 16, h), detail::LocalFloats(H_PER_WG, h),
                      detail::LocalFloats(H_PER_WG, h),
                      sycl::local_accessor<int32_t, 1>(kTopK, h),
                      sycl::local_accessor<sycl::uint4, 1>(size_t(TILE_J) * (kHeadDim / 8), h)};
        h.parallel_for(sycl::nd_range<1>{size_t(M) * (kHeads / H_PER_WG) * 256, 256}, kernel);
    });
    const int retained = std::min(M, kSwa);
    const size_t ring_n = size_t(retained) * kHeadDim;
    q.parallel_for(sycl::nd_range<1>{((ring_n + 3) / 4 + 255) / 256 * 256, 256},
                   Dsv41LosslessMlaUpdateRingKernel{raw_cache.ring_f16, scratch_win_f16, ring_n,
                                                    pos0, prev, M - retained});
}

} // namespace detail

enum class LosslessMlaFastVariant { none, h4_t8, h8_t8, h16_t16, h16_t24, h16_t32 };

// Card-5 Wave-21X two-process cold-slot ABBA: for saturated k_sel == kTopK across ratio in {1, 2},
// H8_T8 wins M=16 (1.057x-1.102x) and register-logit H16_T24 wins M=32..512 (1.316x-1.410x).
constexpr LosslessMlaFastVariant select_lossless_mla_fast_variant(int M, int ratio, int k_sel) {
    if (M < 16 || M > 512 || ratio < 1 || ratio > 2 || kHeads % 16 != 0 || k_sel != kTopK)
        return LosslessMlaFastVariant::none;
    if (M == 16) return LosslessMlaFastVariant::h8_t8;
    return M >= 32 ? LosslessMlaFastVariant::h16_t24 : LosslessMlaFastVariant::none;
}

inline bool try_launch_attend_and_update_window_lossless_fast(
    sycl::queue& q, RawWindowCache& raw_cache, const float* q_rot_dev, const float* kv_rot_dev,
    const float* attn_sinks_dev, const sycl::half* comp_rows_f16, const int32_t* topk_sorted_dev,
    int k_sel, int pos0, int M, int ratio, sycl::half* scratch_win_f16, float* attn_derope_out_dev,
    bool fast_rope = true) {
#ifdef B70_XE_LPG
    (void)q; (void)raw_cache; (void)q_rot_dev; (void)kv_rot_dev; (void)attn_sinks_dev;
    (void)comp_rows_f16; (void)topk_sorted_dev; (void)k_sel; (void)pos0; (void)M; (void)ratio;
    (void)scratch_win_f16; (void)attn_derope_out_dev; (void)fast_rope;
    return false;
#else
    (void)fast_rope; // Fused de-RoPE is bit-identical to both reference RoPE launch geometries.
    detail::ordered(q);
    detail::end_pos(pos0, M);
    detail::require(ratio >= 0 && ratio <= 2 && k_sel >= 0 && k_sel <= kTopK,
                    "DSV41 invalid attention arguments");
    const auto variant = select_lossless_mla_fast_variant(M, ratio, k_sel);
#ifdef B70_DSV41_LOSSLESS_MLA_ALL_VARIANTS
    if (variant == LosslessMlaFastVariant::none) return false;
#else
    if (variant != LosslessMlaFastVariant::h8_t8 && variant != LosslessMlaFastVariant::h16_t24)
        return false;
#endif
    const int selected = ratio ? k_sel : 0;
    const int n_comp = selected ? (pos0 + M) / ratio : 0;
    const size_t n = size_t(M) * kHeads * kHeadDim;
    detail::check_buffers({{raw_cache.ring_f16, kSwa * kHeadDim},
                           {scratch_win_f16, (size_t(M) + kSwa) * kHeadDim}, {attn_derope_out_dev, n}},
                          {{q_rot_dev, n}, {kv_rot_dev, size_t(M) * kHeadDim}, {attn_sinks_dev, kHeads},
                           {comp_rows_f16, size_t(n_comp) * kCompRowHalfs},
                           {topk_sorted_dev, size_t(M) * selected}});
    if (variant == LosslessMlaFastVariant::h16_t24 &&
        (((reinterpret_cast<uintptr_t>(scratch_win_f16) & 15u) != 0) ||
         (comp_rows_f16 && (reinterpret_cast<uintptr_t>(comp_rows_f16) & 15u) != 0)))
        return false;
#ifdef B70_DSV41_LOSSLESS_MLA_ALL_VARIANTS
    switch (variant) {
    case LosslessMlaFastVariant::h4_t8:
        detail::launch_lossless_mla_fast_hgroup<4, 8>(q, raw_cache, q_rot_dev, kv_rot_dev, attn_sinks_dev,
            comp_rows_f16, topk_sorted_dev, k_sel, pos0, M, ratio, scratch_win_f16, attn_derope_out_dev);
        break;
    case LosslessMlaFastVariant::h8_t8:
        detail::launch_lossless_mla_fast_hgroup<8, 8>(q, raw_cache, q_rot_dev, kv_rot_dev, attn_sinks_dev,
            comp_rows_f16, topk_sorted_dev, k_sel, pos0, M, ratio, scratch_win_f16, attn_derope_out_dev);
        break;
    case LosslessMlaFastVariant::h16_t16:
        detail::launch_lossless_mla_fast_hgroup<16, 16>(q, raw_cache, q_rot_dev, kv_rot_dev, attn_sinks_dev,
            comp_rows_f16, topk_sorted_dev, k_sel, pos0, M, ratio, scratch_win_f16, attn_derope_out_dev);
        break;
    case LosslessMlaFastVariant::h16_t24:
        detail::launch_lossless_mla_fast_hgroup<16, 24>(q, raw_cache, q_rot_dev, kv_rot_dev, attn_sinks_dev,
            comp_rows_f16, topk_sorted_dev, k_sel, pos0, M, ratio, scratch_win_f16, attn_derope_out_dev);
        break;
    case LosslessMlaFastVariant::h16_t32:
        detail::launch_lossless_mla_fast_hgroup<16, 32>(q, raw_cache, q_rot_dev, kv_rot_dev, attn_sinks_dev,
            comp_rows_f16, topk_sorted_dev, k_sel, pos0, M, ratio, scratch_win_f16, attn_derope_out_dev);
        break;
    case LosslessMlaFastVariant::none:
        return false;
    }
#else
    if (variant == LosslessMlaFastVariant::h16_t24) {
        detail::launch_lossless_mla_fast_hgroup<16, 24>(q, raw_cache, q_rot_dev, kv_rot_dev, attn_sinks_dev,
            comp_rows_f16, topk_sorted_dev, k_sel, pos0, M, ratio, scratch_win_f16, attn_derope_out_dev);
    } else {
        detail::launch_lossless_mla_fast_hgroup<8, 8>(q, raw_cache, q_rot_dev, kv_rot_dev, attn_sinks_dev,
            comp_rows_f16, topk_sorted_dev, k_sel, pos0, M, ratio, scratch_win_f16, attn_derope_out_dev);
    }
#endif
    return true;
#endif
}

} // namespace b70::dsv41_attn

#endif // B70_SHARED_HOST_ONLY
