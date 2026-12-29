#pragma once
#include <cstdint>
#include "dsv41_plan_types.hpp"
// Lossless head-grouped MLA for DeepSeek-V4.1. Include after xe2_dsv41_attn.hpp.
// Compile with the reference header's -fp-model=precise -ffp-contract=off flags.

namespace b70::dsv41_attn {

enum class LosslessMlaFastVariant { none, h4_t8, h8_t8, h16_t16, h16_t24, h16_t32 };

// Card-5 Wave-21X two-process cold-slot ABBA: for saturated k_sel == kTopK across ratio in {1, 2},
// H8_T8 wins M=16 (1.057x-1.102x) and register-logit H16_T24 wins M=32..512 (1.316x-1.410x).
// Unchanged Wave-21X table; B70_DSV41_LOSSLESS_MLA_W22B=0 dispatches exactly this.
constexpr LosslessMlaFastVariant select_lossless_mla_fast_variant(int M, int ratio, int k_sel) {
    constexpr int heads = 64, topk = 512;
    if (M < 16 || M > 512 || ratio < 1 || ratio > 2 || heads % 16 != 0 || k_sel != topk)
        return LosslessMlaFastVariant::none;
    if (M == 16) return LosslessMlaFastVariant::h8_t8;
    return M >= 32 ? LosslessMlaFastVariant::h16_t24 : LosslessMlaFastVariant::none;
}

// Wave-22B kernels. Separate from LosslessMlaFastVariant so Wave-21X switch statements stay exhaustive.
enum class LosslessMlaW22BVariant { none, h8_t8, h16_t24, h32_t24_wg512 };

// Wave-22B table (ratio 0..2, 0 <= k_sel <= kTopK, 1 <= M <= 512). Every variant is 0-ULP for every cell;
// a cell is enabled only where the Card-4 two-process cold-DRAM ABBA gate passed (see
// arcane/tests/test_dsv41_w22b_lossless_mla_h32_gpu.py). Anchors: M in {8,16,24,32,256,512},
// k_sel in {0,128,256,512}; an unmeasured (M, k_sel) uses the largest anchor <= it.
constexpr LosslessMlaW22BVariant select_lossless_mla_fast_variant_w22b(int M, int ratio, int k_sel) {
    constexpr int heads = 64, topk = 512;
    if (M < 8 || M > 512 || ratio < 0 || ratio > 2 || k_sel < 0 || k_sel > topk || heads % 32 != 0)
        return LosslessMlaW22BVariant::none;
    // Card-4 2026-12-16 (min of two runs vs attend_and_update_window): every arm loses at M=8 (0.31-0.68x);
    // H32_T24_WG512 is 0.72-0.78x of H16_T24 at M >= 32 for every ratio/k_sel, so it is never selected.
    if (M < 16) return LosslessMlaW22BVariant::none;
    // M=16 anchor: H8_T8 1.0546x (selected = 0, every ratio) .. 1.2922x (k=128) beats H16_T24 / H32.
    if (M < 24) return LosslessMlaW22BVariant::h8_t8;
    // M >= 24: H16_T24 1.2430x (M=24, selected=0) .. 2.0582x (M=32, k=128) on every ratio and k_sel.
    return LosslessMlaW22BVariant::h16_t24;
}

// B70_DSV41_LOSSLESS_MLA_W22B (default 1). 0 restores the exact Wave-21X selection for live A/B/B/A runs.
inline bool lossless_mla_w22b_enabled(const Dsv41Plan& plan = Dsv41Plan{}) noexcept {
    return plan.lossless_mla_w22b;
}

// B70_DSV41_LOSSLESS_MLA_W22E (default 1). When W22B is active (M >= 16), dispatches
// Dsv41LosslessMlaH16V2Kernel<24> (pass-2 jj-outer loop interchange, 0-ULP bit-exact, 2.5-3.15x).
inline bool lossless_mla_w22e_enabled(const Dsv41Plan& plan = Dsv41Plan{}) noexcept {
    return plan.lossless_mla_w22e;
}

// B70_DSV41_LOSSLESS_MLA_W22I (default 1). When W22E is active, upgrades qualifying cells to
// Dsv41LosslessMlaH16V3Kernel (register-resident logits, zero spill/PTMB, 0-ULP bit-exact vs V2<24>).
inline bool lossless_mla_w22i_enabled(const Dsv41Plan& plan = Dsv41Plan{}) noexcept {
    return plan.lossless_mla_w22i;
}

constexpr bool select_lossless_mla_w22i(int M, int ratio, int k_sel) noexcept {
    constexpr int topk = 512;
    return M >= 16 && M <= 512 && ratio >= 0 && ratio <= 2 && k_sel >= 0 && k_sel <= topk;
}

// Effective dispatch: Wave-22B table when enabled, otherwise the Wave-21X default pair (H8_T8 / H16_T24).
inline LosslessMlaW22BVariant select_lossless_mla_fast_dispatch(int M, int ratio, int k_sel, bool w22b) {
    if (w22b) return select_lossless_mla_fast_variant_w22b(M, ratio, k_sel);
    switch (select_lossless_mla_fast_variant(M, ratio, k_sel)) {
    case LosslessMlaFastVariant::h8_t8: return LosslessMlaW22BVariant::h8_t8;
    case LosslessMlaFastVariant::h16_t24: return LosslessMlaW22BVariant::h16_t24;
    default: return LosslessMlaW22BVariant::none;
    }
}

} // namespace b70::dsv41_attn

#ifdef B70_SHARED_HOST_ONLY
namespace sycl { class queue; class half; }
namespace b70::dsv41_attn {
struct RawWindowCache;
inline bool try_launch_attend_and_update_window_lossless_fast(
    sycl::queue&, RawWindowCache&, const float*, const float*, const float*, const sycl::half*,
    const std::int32_t*, int, int, int, int, sycl::half*, float*, bool = true,
    const Dsv41Plan& = Dsv41Plan{}) {
    return false;
}
} // namespace b70::dsv41_attn
#else
#include "dsv41_prompt_tiles.hpp"

namespace b70::dsv41_attn {
static_assert(kHeads == 64 && kTopK == 512, "DSV41 MLA host-only selector constants must match xe2_dsv41_attn.hpp");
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

// Wave-22B H32_T24_WG512: one 512-thread work-group owns 32 heads of one token. Both 256-thread
// halves share ONE gathered FP16 KV tile (half the scattered VRAM reads of two H16_T24 groups); each
// half is exactly H16_T24 for its 16 heads: same SG16 dot order, same max, same sum16/sum256 tree on
// its own 16 subgroups, same sequential PV order and fused de-RoPE. Valid for ratio 0..2 and
// 0 <= selected <= kTopK (count <= 640 <= 3 * 256, so w_reg[16][3] always covers every logit).
struct Dsv41LosslessMlaH32Wg512Kernel {
    static constexpr int TILE_J = 24, H_HALF = 16, H_WG = 32, WG = 512, HALF = 256;
    static constexpr size_t SLM_BYTES = size_t(H_WG) * TILE_J * sizeof(float) +      // logits 3,072
                                        size_t(H_WG) * 16 * sizeof(float) +          // max_parts 2,048
                                        2 * size_t(H_WG) * sizeof(float) +           // head_mx + inv 256
                                        size_t(kTopK) * sizeof(int32_t) +            // rows 2,048
                                        size_t(TILE_J) * kHeadDim * sizeof(sycl::half); // kv tile 24,576
    static_assert(SLM_BYTES == 32000 && SLM_BYTES <= 32768, "H32_T24_WG512 SLM budget");
    static_assert(kHeads % H_WG == 0 && kSwa + kTopK <= 3 * HALF, "H32_T24_WG512 geometry");
    static_assert((kHeadDim % 8) == 0 && (kCompRowHalfs % 8) == 0, "uint4 alignment");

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
        const int m = group / (kHeads / H_WG);
        const int lane = int(it.get_local_linear_id());
        const int half = lane / HALF, tid = lane & (HALF - 1);
        const int hs = half * H_HALF;                                  // SLM head slot base of this half
        const int h0 = (group % (kHeads / H_WG)) * H_WG + hs;          // first global head of this half
        const auto sg = it.get_sub_group();
        const int sg_id = int(sg.get_group_linear_id());               // 0..31
        const int sg_lane = int(sg.get_local_linear_id());
        const int hh = sg_id & (H_HALF - 1);                           // == (tid >> 4): one SG per head
        const int pos = pos0 + m;
        const int visible = ratio ? (pos + 1) / ratio : 0;
        const int len = sycl::min(kSwa, pos + 1), count = len + selected;
        const auto* raw = scratch + size_t(prev + m + 1 - len) * kHeadDim;

        for (int j = lane; j < kTopK; j += WG) {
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
        // 24 rows * 64 uint4 = 1,536 16-byte moves: exactly three per thread of the 512-thread group.
        const auto load_tile = [&](int j0, int tile_count) {
#pragma unroll
            for (int i = lane; i < TILE_J * (kHeadDim / 8); i += WG) {
                const int jj = i / (kHeadDim / 8), d = (i % (kHeadDim / 8)) * 8;
                if (jj < tile_count) {
                    const auto* v = global_value(j0 + jj);
                    if (v) kv_tile_u4[jj * (kHeadDim / 8) + d / 8] = *reinterpret_cast<const sycl::uint4*>(v + d);
                }
            }
        };

        float w_reg[H_HALF][3];
        for (int j0 = 0; j0 < count; j0 += TILE_J) {
            const int tile_count = sycl::min(TILE_J, count - j0);
            load_tile(j0, tile_count);
            it.barrier(sycl::access::fence_space::local_space);
            for (int jj = 0; jj < tile_count; ++jj) {
                const int j = j0 + jj;
                float score = detail::neg_inf;
                if (j < len || rows[j - len] >= 0) {
                    float dot = 0.0f;
#pragma unroll
                    for (int t = 0; t < 32; ++t)
                        dot += q_reg[t] * float(kv_tile[jj * kHeadDim + sg_lane + 16 * t]);
                    score = detail::sum16(sg, dot) * scale;
                }
                if (sg_lane == 0) logits[(hs + hh) * TILE_J + jj] = score;
                mx = sycl::fmax(mx, score);
            }
            it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
            for (int h = 0; h < H_HALF; ++h) {
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const int j = tid + r * HALF;
                    if (j >= j0 && j < j0 + tile_count) w_reg[h][r] = logits[(hs + h) * TILE_J + j - j0];
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
        }
        mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
        if (sg_lane == 0) max_parts[sg_id] = mx;
        it.barrier(sycl::access::fence_space::local_space);
        if (tid < H_HALF) head_mx[hs + tid] = sycl::fmax(sinks[h0 + tid], max_parts[hs + tid]);
        it.barrier(sycl::access::fence_space::local_space);

#pragma unroll
        for (int h = 0; h < H_HALF; ++h) {
            const float head_max = head_mx[hs + h];
            float sum = 0.0f;
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const int j = tid + r * HALF;
                if (j < count) {
                    const float weight = sycl::exp(w_reg[h][r] - head_max);
                    w_reg[h][r] = weight;
                    sum += weight;
                }
            }
            const float subtotal = detail::sum16(sg, sum);
            if (sg_lane == 0) max_parts[(hs + h) * 16 + hh] = subtotal;
        }
        it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
        for (int h = 0; h < H_HALF; ++h) {
            const float inv = 1.0f / (detail::sum16(sg, max_parts[(hs + h) * 16 + sg_lane]) +
                                      sycl::exp(sinks[h0 + h] - head_mx[hs + h]));
            if (tid == 0) inv_slm[hs + h] = inv;
        }
        it.barrier(sycl::access::fence_space::local_space);

        float lo[H_HALF] = {}, hi[H_HALF] = {};
        for (int j0 = 0; j0 < count; j0 += TILE_J) {
            const int tile_count = sycl::min(TILE_J, count - j0);
            load_tile(j0, tile_count);
#pragma unroll
            for (int h = 0; h < H_HALF; ++h) {
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const int j = tid + r * HALF;
                    if (j >= j0 && j < j0 + tile_count) logits[(hs + h) * TILE_J + j - j0] = w_reg[h][r];
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
            for (int h = 0; h < H_HALF; ++h) {
#pragma unroll 4
                for (int jj = 0; jj < tile_count; ++jj) {
                    const int j = j0 + jj;
                    if (j < len || rows[j - len] >= 0) {
                        const float weight = logits[(hs + h) * TILE_J + jj];
                        lo[h] += weight * float(kv_tile[jj * kHeadDim + tid]);
                        hi[h] += weight * float(kv_tile[jj * kHeadDim + tid + 256]);
                    }
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
        }

        float rope_c = 0.0f, rope_s = 0.0f;
        if (tid >= 192) {
            const int pair = (tid - 192) / 2;
            const float theta = rope.angle(pos, pair);
            rope_c = sycl::cos(theta) * rope.magnitude;
            rope_s = -sycl::sin(theta) * rope.magnitude;
        }
#pragma unroll
        for (int h = 0; h < H_HALF; ++h) {
            const float lo_norm = lo[h] * inv_slm[hs + h];
            const float hi_norm = hi[h] * inv_slm[hs + h];
            float* dst = out + (size_t(m) * kHeads + h0 + h) * kHeadDim;
            dst[tid] = lo_norm;
            float high = hi_norm;
            // Converged for every lane; an SG16 never straddles the two 256-thread halves.
            const float mate_hi_norm = sycl::permute_group_by_xor(sg, hi_norm, 1u);
            if (tid >= 192) {
                high = (tid & 1) ? mate_hi_norm * rope_s + hi_norm * rope_c
                                 : hi_norm * rope_c - mate_hi_norm * rope_s;
            }
            dst[tid + 256] = high;
        }
    }

    detail::LocalFloats logits;
    detail::LocalFloats max_parts;
    detail::LocalFloats head_mx;
    detail::LocalFloats inv_slm;
    sycl::local_accessor<int32_t, 1> rows;
    sycl::local_accessor<sycl::uint4, 1> kv_tile_u4;
};

inline void launch_lossless_mla_fast_h32_wg512(
    sycl::queue& q, RawWindowCache& raw_cache, const float* q_rot_dev, const float* kv_rot_dev,
    const float* attn_sinks_dev, const sycl::half* comp_rows_f16, const int32_t* topk_sorted_dev,
    int k_sel, int pos0, int M, int ratio, sycl::half* scratch_win_f16, float* attn_derope_out_dev) {
    using Kernel = Dsv41LosslessMlaH32Wg512Kernel;
    const int selected = ratio ? k_sel : 0;
    const int prev = std::min(pos0, kSwa - 1);
    const size_t stage_n = (size_t(prev) + M) * kHeadDim;
    q.parallel_for(sycl::nd_range<1>{((stage_n + 3) / 4 + 255) / 256 * 256, 256},
                   Dsv41LosslessMlaStageWindowKernel{raw_cache.ring_f16, kv_rot_dev, scratch_win_f16,
                                                     stage_n, pos0, prev});
    const float scale = 1.0f / std::sqrt(float(kHeadDim));
    const auto rope = detail::resolve_rope(ratio);
    q.submit([&](sycl::handler& h) {
        Kernel kernel{q_rot_dev, scratch_win_f16, attn_sinks_dev, comp_rows_f16, topk_sorted_dev,
                      attn_derope_out_dev, selected, pos0, M, ratio, prev, rope, scale,
                      detail::LocalFloats(size_t(Kernel::H_WG) * Kernel::TILE_J, h),
                      detail::LocalFloats(size_t(Kernel::H_WG) * 16, h), detail::LocalFloats(Kernel::H_WG, h),
                      detail::LocalFloats(Kernel::H_WG, h), sycl::local_accessor<int32_t, 1>(kTopK, h),
                      sycl::local_accessor<sycl::uint4, 1>(size_t(Kernel::TILE_J) * (kHeadDim / 8), h)};
        h.parallel_for(sycl::nd_range<1>{size_t(M) * (kHeads / Kernel::H_WG) * Kernel::WG, Kernel::WG}, kernel);
    });
    const int retained = std::min(M, kSwa);
    const size_t ring_n = size_t(retained) * kHeadDim;
    q.parallel_for(sycl::nd_range<1>{((ring_n + 3) / 4 + 255) / 256 * 256, 256},
                   Dsv41LosslessMlaUpdateRingKernel{raw_cache.ring_f16, scratch_win_f16, ring_n,
                                                    pos0, prev, M - retained});
}

using MlaV2Us8 = unsigned short __attribute__((ext_vector_type(8)));

// SIMD16 SLM block read: lane l element e = p[16 * e + l]. p must be 16-byte aligned.
inline MlaV2Us8 mla_v2_lblk_us8(const unsigned short* p) {
#ifdef __SYCL_DEVICE_ONLY__
    const auto mp = sycl::address_space_cast<sycl::access::address_space::local_space,
                                             sycl::access::decorated::yes>(p);
    return __spirv_SubgroupBlockReadINTEL<MlaV2Us8>(mp.get_decorated());
#else
    (void)p;
    return MlaV2Us8{};
#endif
}

// Wave-22E H16_T24_V2: H16 with pass-2 jj-outer / h-inner loop interchange so each KV
// element is read from SLM and converted FP16->FP32 once per jj across all 16 heads while
// keeping strictly increasing global-j FP32 reduction order per head (100% 0-ULP).
template<int TILE_J = 24>
struct Dsv41LosslessMlaH16V2Kernel {
    static_assert(TILE_J == 16 || TILE_J == 24 || TILE_J == 32);
    static constexpr int H = 16;
    static constexpr size_t SLM_BYTES = size_t(H) * TILE_J * sizeof(float) +
                                        size_t(TILE_J) * kHeadDim * sizeof(sycl::half) +
                                        size_t(kTopK) * sizeof(int32_t) +
                                        size_t(H) * 18 * sizeof(float);
    static_assert(SLM_BYTES <= 32768 || TILE_J == 32);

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
        const int m = group / (kHeads / H);
        const int h0 = (group % (kHeads / H)) * H;
        const int lane = int(it.get_local_linear_id());
        const auto sg = it.get_sub_group();
        const int hh = int(sg.get_group_linear_id());
        const int sg_lane = int(sg.get_local_linear_id());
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
        float mx = sinks[h0 + hh];

        const auto global_value = [&](int j) -> const sycl::half* {
            if (j < len) return raw + size_t(j) * kHeadDim;
            const int id = rows[j - len];
            return id < 0 ? nullptr : comp_rows + size_t(id) * kCompRowHalfs;
        };
        auto* kv_tile = reinterpret_cast<sycl::half*>(
            kv_tile_u4.template get_multi_ptr<sycl::access::decorated::no>().get());
        const auto load_tile = [&](int j0, int tile_count) {
            static_assert((kHeadDim % 8) == 0 && (kCompRowHalfs % 8) == 0, "uint4 alignment");
#pragma unroll
            for (int i = lane; i < TILE_J * (kHeadDim / 8); i += 256) {
                const int jj = i / (kHeadDim / 8), d = (i % (kHeadDim / 8)) * 8;
                if (jj < tile_count) {
                    const auto* v = global_value(j0 + jj);
                    if (v) {
                        kv_tile_u4[jj * (kHeadDim / 8) + d / 8] =
                            *reinterpret_cast<const sycl::uint4*>(v + d);
                    }
                }
            }
        };

        float w_reg[H][3];
        for (int j0 = 0; j0 < count; j0 += TILE_J) {
            const int tile_count = sycl::min(TILE_J, count - j0);
            load_tile(j0, tile_count);
            it.barrier(sycl::access::fence_space::local_space);
            for (int jj = 0; jj < tile_count; ++jj) {
                const int j = j0 + jj;
                float score = detail::neg_inf;
                if (j < len || rows[j - len] >= 0) {
                    float dot = 0.0f;
                    // Wave-24D: subgroup block read i gives lane l element e = row[128 * i + 16 * e + l],
                    // i.e. exactly kv_tile[jj * kHeadDim + sg_lane + 16 * t] for t = 8 * i + e, consumed
                    // in the same increasing-t order (16 packed GRF instead of 32 widened d16 gathers).
                    const auto* row = reinterpret_cast<const unsigned short*>(kv_tile + jj * kHeadDim);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const MlaV2Us8 v = mla_v2_lblk_us8(row + 128 * i);
#pragma unroll
                        for (int e = 0; e < 8; ++e)
                            dot += q_reg[8 * i + e] * float(sycl::bit_cast<sycl::half>(
                                                          static_cast<unsigned short>(v[e])));
                    }
                    score = detail::sum16(sg, dot) * scale;
                }
                if (sg_lane == 0) logits[hh * TILE_J + jj] = score;
                mx = sycl::fmax(mx, score);
            }
            it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
            for (int h = 0; h < H; ++h) {
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const int j = lane + r * 256;
                    if (j >= j0 && j < j0 + tile_count) w_reg[h][r] = logits[h * TILE_J + j - j0];
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
        }
        mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
        if (sg_lane == 0) max_parts[hh * 16 + hh] = mx;
        it.barrier(sycl::access::fence_space::local_space);
        if (lane < H) head_mx[lane] = sycl::fmax(sinks[h0 + lane], max_parts[lane * 16 + lane]);
        it.barrier(sycl::access::fence_space::local_space);

#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float head_max = head_mx[h];
            float sum = 0.0f;
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const int j = lane + r * 256;
                if (j < count) {
                    const float weight = sycl::exp(w_reg[h][r] - head_max);
                    w_reg[h][r] = weight;
                    sum += weight;
                }
            }
            const float subtotal = detail::sum16(sg, sum);
            if (sg_lane == 0) max_parts[h * 16 + hh] = subtotal;
        }
        it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float inv = 1.0f / (detail::sum16(sg, max_parts[h * 16 + sg_lane]) +
                                      sycl::exp(sinks[h0 + h] - head_mx[h]));
            if (lane == 0) inv_slm[h] = inv;
        }
        it.barrier(sycl::access::fence_space::local_space);

        float lo[H] = {}, hi[H] = {};
        for (int j0 = 0; j0 < count; j0 += TILE_J) {
            const int tile_count = sycl::min(TILE_J, count - j0);
            load_tile(j0, tile_count);
            it.barrier(sycl::access::fence_space::local_space);
            // Wave-24D: pass-2 weights use a [jj][h ^ (jj & 15)] layout (same H * TILE_J floats) so one
            // per-lane SLM load yields all 16 heads' weights for row jj in a single GRF; head h is then a
            // constant-lane select_from_group (a register region, no extra SLM traffic). The old [h][jj]
            // layout made the unroll-4 jj loop hoist 4 x 16 uniform weight loads (64 GRF) on top of the
            // 80 GRF w_reg/lo/hi state, which was the 2,560 B spill. The XOR swizzle keeps both the
            // scattered stores (consecutive jj across lanes) and the row loads bank-conflict free.
            static_assert(H == 16, "pass-2 weight row is one SIMD16 GRF");
#pragma unroll
            for (int h = 0; h < H; ++h) {
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const int j = lane + r * 256;
                    if (j >= j0 && j < j0 + tile_count) {
                        const int jj = j - j0;
                        logits[jj * H + (h ^ (jj & (H - 1)))] = w_reg[h][r];
                    }
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
#pragma unroll 4
            for (int jj = 0; jj < tile_count; ++jj) {
                const int j = j0 + jj;
                if (j < len || rows[j - len] >= 0) {
                    const float kv_lo = float(kv_tile[jj * kHeadDim + lane]);
                    const float kv_hi = float(kv_tile[jj * kHeadDim + lane + 256]);
                    // Lane l holds head l's weight for row jj (bit-identical value, moved not recomputed).
                    const float w_row = logits[jj * H + (sg_lane ^ (jj & (H - 1)))];
#pragma unroll
                    for (int h = 0; h < H; ++h) {
                        const float weight = sycl::select_from_group(sg, w_row, h);
                        lo[h] += weight * kv_lo;
                        hi[h] += weight * kv_hi;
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
        for (int h = 0; h < H; ++h) {
            const int head = h0 + h;
            const float lo_norm = lo[h] * inv_slm[h];
            const float hi_norm = hi[h] * inv_slm[h];
            float* dst = out + (size_t(m) * kHeads + head) * kHeadDim;
            dst[lane] = lo_norm;
            float high = hi_norm;
            const float mate_hi_norm = sycl::permute_group_by_xor(sg, hi_norm, 1u);
            if (lane >= 192)
                high = (lane & 1) ? mate_hi_norm * rope_s + hi_norm * rope_c
                                  : hi_norm * rope_c - mate_hi_norm * rope_s;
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

template<int TILE_J = 24>
inline void launch_lossless_mla_fast_h16_v2(
    sycl::queue& q, RawWindowCache& raw_cache, const float* q_rot_dev, const float* kv_rot_dev,
    const float* attn_sinks_dev, const sycl::half* comp_rows_f16, const int32_t* topk_sorted_dev,
    int k_sel, int pos0, int M, int ratio, sycl::half* scratch_win_f16, float* attn_derope_out_dev) {
    using Kernel = Dsv41LosslessMlaH16V2Kernel<TILE_J>;
    const int selected = ratio ? k_sel : 0;
    const int prev = std::min(pos0, kSwa - 1);
    const size_t stage_n = (size_t(prev) + M) * kHeadDim;
    q.parallel_for(sycl::nd_range<1>{((stage_n + 3) / 4 + 255) / 256 * 256, 256},
                   Dsv41LosslessMlaStageWindowKernel{raw_cache.ring_f16, kv_rot_dev, scratch_win_f16,
                                                     stage_n, pos0, prev});
    const float scale = 1.0f / std::sqrt(float(kHeadDim));
    const auto rope = detail::resolve_rope(ratio);
    q.submit([&](sycl::handler& h) {
        Kernel kernel{q_rot_dev, scratch_win_f16, attn_sinks_dev, comp_rows_f16, topk_sorted_dev,
                      attn_derope_out_dev, selected, pos0, M, ratio, prev, rope, scale,
                      detail::LocalFloats(size_t(Kernel::H) * TILE_J, h),
                      detail::LocalFloats(Kernel::H * 16, h), detail::LocalFloats(Kernel::H, h),
                      detail::LocalFloats(Kernel::H, h),
                      sycl::local_accessor<int32_t, 1>(kTopK, h),
                      sycl::local_accessor<sycl::uint4, 1>(size_t(TILE_J) * (kHeadDim / 8), h)};
        h.parallel_for(sycl::nd_range<1>{size_t(M) * (kHeads / Kernel::H) * 256, 256}, kernel);
    });
    const int retained = std::min(M, kSwa);
    const size_t ring_n = size_t(retained) * kHeadDim;
    q.parallel_for(sycl::nd_range<1>{((ring_n + 3) / 4 + 255) / 256 * 256, 256},
                   Dsv41LosslessMlaUpdateRingKernel{raw_cache.ring_f16, scratch_win_f16, ring_n,
                                                    pos0, prev, M - retained});
}

#ifndef B70_XE_LPG
// Wave-22I Track A: 512-thread (16 heads x 2 parities) register-resident logit kernel.
// Eliminates Pass-1 KV SLM tile, V2 3904B spill/4KiB PTMB, and softmax tile barriers while keeping
// bit-for-bit identical 0-ULP FP32 arithmetic ordering vs Dsv41LosslessMlaH16V2Kernel<24>.
using MlaV3Us8 = unsigned short __attribute__((ext_vector_type(8)));
using MlaV3Ui8 = unsigned int __attribute__((ext_vector_type(8)));

template <class V, class E>
inline V mla_v3_lblk(const E* p) {
#ifdef __SYCL_DEVICE_ONLY__
    const auto mp = sycl::address_space_cast<sycl::access::address_space::local_space,
                                             sycl::access::decorated::yes>(p);
    return __spirv_SubgroupBlockReadINTEL<V>(mp.get_decorated());
#else
    (void)p;
    return V{};
#endif
}

template <class V>
inline V mla_v3_gblk_a(uint64_t a) {
#ifdef __SYCL_DEVICE_ONLY__
    return __spirv_SubgroupBlockReadINTEL<V>(
        reinterpret_cast<const __attribute__((opencl_global)) unsigned short*>(a));
#else
    (void)a;
    return V{};
#endif
}

inline float mla_v3_h2f(unsigned short b) { return float(sycl::bit_cast<sycl::half>(b)); }

struct Dsv41LosslessMlaH16V3Kernel {
    static constexpr int H = 16, WG = 512, NB = 40, NB_SG = 20;
    static_assert(kSwa + kTopK <= NB * 16, "w_own must cover every logit");
    static_assert(kHeads % H == 0 && kHeadDim == 512 && kCompRowHalfs % 8 == 0, "geometry");
    static constexpr size_t WX_FLOATS = 2 * 2 * H * 16;  // [buf][parity][head][row] = 4 KiB
    static constexpr size_t SLM_BYTES = (WX_FLOATS + 32 + H * 16 + H) * sizeof(float);
    static_assert(SLM_BYTES <= 16384, "SLM budget");

    const float* q_rot;
    const sycl::half* scratch;
    const float* sinks;
    const sycl::half* comp_rows;
    const int32_t* topk;
    float* out;
    int selected, pos0, M, ratio, prev;
    Rope rope;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int group = int(it.get_group(0));
        const int m = group / (kHeads / H);
        const int h0 = (group % (kHeads / H)) * H;
        const auto sg = it.get_sub_group();
        const int sgi = int(sg.get_group_linear_id());
        const int l = int(sg.get_local_linear_id());
        const int hh = sgi & (H - 1), par = sgi >> 4;
        const int pos = pos0 + m;
        const int visible = ratio ? (pos + 1) / ratio : 0;
        const int len = sycl::min(kSwa, pos + 1), count = len + selected;
        const int nblk = (count + 15) >> 4;
        const auto* raw = reinterpret_cast<const unsigned short*>(scratch) + size_t(prev + m + 1 - len) * kHeadDim;
        const auto* comp = reinterpret_cast<const unsigned short*>(comp_rows);
        const int32_t* ids = topk + size_t(m) * selected;
        float* wx = wx_slm.template get_multi_ptr<sycl::access::decorated::no>().get();

        const uint64_t raw_a = reinterpret_cast<uint64_t>(raw), comp_a = reinterpret_cast<uint64_t>(comp);
        const auto row_addr = [&](int k, uint64_t& addr, int& ok) {
            const int j = 16 * k + l;
            addr = raw_a;
            ok = 0;
            if (j < len) {
                addr = raw_a + uint64_t(j) * (kHeadDim * 2);
                ok = 1;
            } else if (j < count) {
                const int id = ids[j - len];
                if (id >= 0 && id < visible) {
                    addr = comp_a + uint64_t(id) * (kCompRowHalfs * 2);
                    ok = 1;
                }
            }
        };

        // Pass 1: score 16-row blocks k == par (mod 2) into subgroup-resident w_own[20].
        const float* query = q_rot + (size_t(m) * kHeads + h0 + hh) * kHeadDim;
        float q_reg[32];
#pragma unroll
        for (int t = 0; t < 32; ++t) q_reg[t] = query[l + 16 * t];
        const float sink = sinks[h0 + hh];

        float w_own[NB_SG];
#pragma unroll
        for (int i = 0; i < NB_SG; ++i) w_own[i] = detail::neg_inf;
        const int klast = nblk - 1 - ((nblk - 1 - par) & 1);
        for (int k = klast; k >= 0; k -= 2) {
            uint64_t addr;
            int ok;
            row_addr(k, addr, ok);
            float w_cur = detail::neg_inf;
#pragma unroll 4
            for (int r = 0; r < 16; ++r) {
                const uint64_t ra = sycl::select_from_group(sg, addr, r);
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const MlaV3Us8 v = mla_v3_gblk_a<MlaV3Us8>(ra + 256u * i);
#pragma unroll
                    for (int e = 0; e < 8; ++e) dot += q_reg[8 * i + e] * mla_v3_h2f(v[e]);
                }
                const float score = detail::sum16(sg, dot) * scale;
                w_cur = (l == r) ? score : w_cur;
            }
            w_cur = ok ? w_cur : detail::neg_inf;
#pragma unroll
            for (int i = NB_SG - 1; i > 0; --i) w_own[i] = w_own[i - 1];
            w_own[0] = w_cur;
        }

        // Softmax preserving V2 exact operand pairing.
        float lm = detail::neg_inf;
#pragma unroll
        for (int i = 0; i < NB_SG; ++i) lm = sycl::fmax(lm, w_own[i]);
        const float mxp = sycl::reduce_over_group(sg, lm, sycl::maximum<float>());
        if (l == 0) mx_slm[sgi] = mxp;
        it.barrier(sycl::access::fence_space::local_space);
        const float head_max = sycl::fmax(sink, sycl::fmax(mx_slm[hh], mx_slm[hh + H]));
#pragma unroll
        for (int i = 0; i < NB_SG; ++i) w_own[i] = sycl::exp(w_own[i] - head_max);
#pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
            const int g = 2 * gi + par;
            float s = w_own[gi] + w_own[gi + 8];
            if (gi < 4) s = s + w_own[gi + 16];
            const float sub = detail::sum16(sg, s);
            if (l == 0) sub_slm[hh * 16 + g] = sub;
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (par == 0) {
            const float inv = 1.0f / (detail::sum16(sg, sub_slm[hh * 16 + l]) + sycl::exp(sink - head_max));
            if (l == 0) inv_slm[hh] = inv;
        }

        // Pass 2: each SG owns 16 dimensions D = 16*sgi + l across all 16 heads, strictly increasing j.
        const int D = 16 * sgi + l;
        float acc[H];
#pragma unroll
        for (int h = 0; h < H; ++h) acc[h] = 0.0f;
        const int nstep = (nblk + 1) >> 1;
        for (int st = 0; st < nstep; ++st) {
            float* wbuf = wx + (st & 1) * (2 * H * 16);
            wbuf[(par * H + hh) * 16 + l] = w_own[0];
#pragma unroll
            for (int i = 0; i < NB_SG - 1; ++i) w_own[i] = w_own[i + 1];
            it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int k = 2 * st + b;
                if (k >= nblk) break;
                const MlaV3Ui8 wlo = mla_v3_lblk<MlaV3Ui8>(reinterpret_cast<const uint32_t*>(wbuf + b * H * 16));
                const MlaV3Ui8 whi = mla_v3_lblk<MlaV3Ui8>(reinterpret_cast<const uint32_t*>(wbuf + b * H * 16 + 128));
                float wb[H];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    wb[e] = sycl::bit_cast<float>(wlo[e]);
                    wb[8 + e] = sycl::bit_cast<float>(whi[e]);
                }
                uint64_t addr;
                int ok;
                row_addr(k, addr, ok);
                addr += uint64_t(32 * sgi);
                const uint32_t keep = ok ? 0xffffffffu : 0u;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const uint64_t ra = sycl::select_from_group(sg, addr, r);
                    const uint32_t kr = sycl::select_from_group(sg, keep, r);
                    const float kv = sycl::bit_cast<float>(
                        sycl::bit_cast<uint32_t>(mla_v3_h2f(mla_v3_gblk_a<unsigned short>(ra))) & kr);
#pragma unroll
                    for (int h = 0; h < H; ++h) acc[h] += sycl::select_from_group(sg, wb[h], r) * kv;
                }
            }
        }

        float rope_c = 0.0f, rope_s = 0.0f;
        if (D >= 448) {
            const int pair = (D - 448) / 2;
            const float theta = rope.angle(pos, pair);
            rope_c = sycl::cos(theta) * rope.magnitude;
            rope_s = -sycl::sin(theta) * rope.magnitude;
        }
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float v = acc[h] * inv_slm[h];
            const float mate = sycl::permute_group_by_xor(sg, v, 1u);
            float o = v;
            if (D >= 448) o = (l & 1) ? mate * rope_s + v * rope_c : v * rope_c - mate * rope_s;
            out[(size_t(m) * kHeads + h0 + h) * kHeadDim + D] = o;
        }
    }

    detail::LocalFloats wx_slm;
    detail::LocalFloats mx_slm;
    detail::LocalFloats sub_slm;
    detail::LocalFloats inv_slm;
};

inline void launch_lossless_mla_fast_h16_v3(
    sycl::queue& q, RawWindowCache& raw_cache, const float* q_rot_dev, const float* kv_rot_dev,
    const float* attn_sinks_dev, const sycl::half* comp_rows_f16, const int32_t* topk_sorted_dev,
    int k_sel, int pos0, int M, int ratio, sycl::half* scratch_win_f16, float* attn_derope_out_dev) {
    using Kernel = Dsv41LosslessMlaH16V3Kernel;
    const int selected = ratio ? k_sel : 0;
    const int prev = std::min(pos0, kSwa - 1);
    const size_t stage_n = (size_t(prev) + M) * kHeadDim;
    q.parallel_for(sycl::nd_range<1>{((stage_n + 3) / 4 + 255) / 256 * 256, 256},
                   Dsv41LosslessMlaStageWindowKernel{raw_cache.ring_f16, kv_rot_dev, scratch_win_f16,
                                                     stage_n, pos0, prev});
    const float scale = 1.0f / std::sqrt(float(kHeadDim));
    const auto rope = detail::resolve_rope(ratio);
    q.submit([&](sycl::handler& h) {
        Kernel kernel{q_rot_dev, scratch_win_f16, attn_sinks_dev, comp_rows_f16, topk_sorted_dev,
                      attn_derope_out_dev, selected, pos0, M, ratio, prev, rope, scale,
                      detail::LocalFloats(Kernel::WX_FLOATS, h), detail::LocalFloats(32, h),
                      detail::LocalFloats(Kernel::H * 16, h), detail::LocalFloats(Kernel::H, h)};
        h.parallel_for(sycl::nd_range<1>{size_t(M) * (kHeads / Kernel::H) * Kernel::WG, Kernel::WG}, kernel);
    });
    const int retained = std::min(M, kSwa);
    const size_t ring_n = size_t(retained) * kHeadDim;
    q.parallel_for(sycl::nd_range<1>{((ring_n + 3) / 4 + 255) / 256 * 256, 256},
                   Dsv41LosslessMlaUpdateRingKernel{raw_cache.ring_f16, scratch_win_f16, ring_n,
                                                    pos0, prev, M - retained});
}
#endif

} // namespace detail

inline bool try_launch_attend_and_update_window_lossless_fast(
    sycl::queue& q, RawWindowCache& raw_cache, const float* q_rot_dev, const float* kv_rot_dev,
    const float* attn_sinks_dev, const sycl::half* comp_rows_f16, const int32_t* topk_sorted_dev,
    int k_sel, int pos0, int M, int ratio, sycl::half* scratch_win_f16, float* attn_derope_out_dev,
    bool fast_rope = true, const Dsv41Plan& plan = Dsv41Plan{}) {
#ifdef B70_XE_LPG
    (void)q; (void)raw_cache; (void)q_rot_dev; (void)kv_rot_dev; (void)attn_sinks_dev;
    (void)comp_rows_f16; (void)topk_sorted_dev; (void)k_sel; (void)pos0; (void)M; (void)ratio;
    (void)scratch_win_f16; (void)attn_derope_out_dev; (void)fast_rope; (void)plan;
    return false;
#else
    (void)fast_rope; // Fused de-RoPE is bit-identical to both reference RoPE launch geometries.
    detail::ordered(q);
    detail::end_pos(pos0, M);
    detail::require(ratio >= 0 && ratio <= 2 && k_sel >= 0 && k_sel <= kTopK,
                    "DSV41 invalid attention arguments");
    const bool w22b = lossless_mla_w22b_enabled(plan);
    const auto variant = select_lossless_mla_fast_variant(M, ratio, k_sel);
    const auto w22b_variant = select_lossless_mla_fast_dispatch(M, ratio, k_sel, true);
    if (w22b) {
        if (w22b_variant == LosslessMlaW22BVariant::none) return false;
    } else {
#ifdef B70_DSV41_LOSSLESS_MLA_ALL_VARIANTS
        if (variant == LosslessMlaFastVariant::none) return false;
#else
        if (variant != LosslessMlaFastVariant::h8_t8 && variant != LosslessMlaFastVariant::h16_t24)
            return false;
#endif
    }
    const bool w22e = w22b && lossless_mla_w22e_enabled(plan);
    const bool w22i = w22e && lossless_mla_w22i_enabled(plan) && select_lossless_mla_w22i(M, ratio, k_sel);
    // ratio == 0 (selected == 0): comp_rows_f16 / topk_sorted_dev may be null; both spans are empty.
    const int selected = ratio ? k_sel : 0;
    const int n_comp = selected ? (pos0 + M) / ratio : 0;
    const size_t n = size_t(M) * kHeads * kHeadDim;
    detail::check_buffers({{raw_cache.ring_f16, kSwa * kHeadDim},
                           {scratch_win_f16, (size_t(M) + kSwa) * kHeadDim}, {attn_derope_out_dev, n}},
                          {{q_rot_dev, n}, {kv_rot_dev, size_t(M) * kHeadDim}, {attn_sinks_dev, kHeads},
                           {comp_rows_f16, size_t(n_comp) * kCompRowHalfs},
                           {topk_sorted_dev, size_t(M) * selected}});
    const bool uint4_tile = w22e || (w22b ? w22b_variant != LosslessMlaW22BVariant::h8_t8
                                          : variant == LosslessMlaFastVariant::h16_t24);
    if (uint4_tile && (((reinterpret_cast<uintptr_t>(scratch_win_f16) & 15u) != 0) ||
                       (comp_rows_f16 && (reinterpret_cast<uintptr_t>(comp_rows_f16) & 15u) != 0)))
        return false;
    if (w22i) {
        detail::launch_lossless_mla_fast_h16_v3(q, raw_cache, q_rot_dev, kv_rot_dev, attn_sinks_dev,
            comp_rows_f16, topk_sorted_dev, k_sel, pos0, M, ratio, scratch_win_f16, attn_derope_out_dev);
        return true;
    }
    if (w22e) {
        detail::launch_lossless_mla_fast_h16_v2<24>(q, raw_cache, q_rot_dev, kv_rot_dev, attn_sinks_dev,
            comp_rows_f16, topk_sorted_dev, k_sel, pos0, M, ratio, scratch_win_f16, attn_derope_out_dev);
        return true;
    }
    if (w22b) {
        switch (w22b_variant) {
        case LosslessMlaW22BVariant::h8_t8:
            detail::launch_lossless_mla_fast_hgroup<8, 8>(q, raw_cache, q_rot_dev, kv_rot_dev, attn_sinks_dev,
                comp_rows_f16, topk_sorted_dev, k_sel, pos0, M, ratio, scratch_win_f16, attn_derope_out_dev);
            break;
        case LosslessMlaW22BVariant::h16_t24:
            detail::launch_lossless_mla_fast_hgroup<16, 24>(q, raw_cache, q_rot_dev, kv_rot_dev, attn_sinks_dev,
                comp_rows_f16, topk_sorted_dev, k_sel, pos0, M, ratio, scratch_win_f16, attn_derope_out_dev);
            break;
        case LosslessMlaW22BVariant::h32_t24_wg512:
            detail::launch_lossless_mla_fast_h32_wg512(q, raw_cache, q_rot_dev, kv_rot_dev, attn_sinks_dev,
                comp_rows_f16, topk_sorted_dev, k_sel, pos0, M, ratio, scratch_win_f16, attn_derope_out_dev);
            break;
        case LosslessMlaW22BVariant::none:
            return false;
        }
        return true;
    }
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

// Keep the compressor and Lightning selection at full width. Tile just
// the ordered ring updates. Later tiles retain the same compressed base.
inline void attend_and_update_window_tiled(
    sycl::queue& q, RawWindowCache& cache, const float* queries, const float* kv, const float* sinks,
    const sycl::half* comp, const int32_t* selected, int ks, int pos0, int M, int ratio,
    sycl::half* scratch, float* output, bool prefer_fast, bool fast_rope, bool fuse_derope,
    const Dsv41Plan& plan = Dsv41Plan{}) {
    if (M > dsv41_prompt_tiles::kTileRows) {
        const auto end = detail::end_pos(pos0, M);
        detail::require(ks >= 0 && ks <= kTopK && ratio >= 0 && ratio <= 2, "Invalid tiled MLA");
        const size_t n = size_t(M) * kHeads * kHeadDim;
        const int span = ratio && ks ? end / ratio : 0;
        detail::check_buffers({{cache.ring_f16, kSwa * kHeadDim}, {scratch, (size_t(M) + kSwa) * kHeadDim},
                               {output, n}},
                              {{queries, n}, {kv, size_t(M) * kHeadDim}, {sinks, kHeads},
                               {comp, size_t(span) * kCompRowHalfs}, {selected, ratio ? size_t(M) * ks : 0}});
    }
    const bool ok = dsv41_prompt_tiles::submit(M, [&](int off, int rows) {
        const size_t start = size_t(off) * kHeads * kHeadDim;
        auto* topk = ratio && ks && selected ? selected + size_t(off) * ks : nullptr;
        const auto* latent = kv + size_t(off) * kHeadDim;
        if (!(prefer_fast && try_launch_attend_and_update_window_lossless_fast(
                q, cache, queries + start, latent, sinks, comp, topk, ks, pos0 + off, rows, ratio,
                scratch, output + start, fast_rope, plan))) {
            attend_and_update_window(q, cache, queries + start, latent, sinks, comp, topk, ks, pos0 + off, rows,
                                     ratio, scratch, output + start, fast_rope, fuse_derope);
        }
        return true;
    });
    detail::require(ok, "Invalid DeepSeek attention width");
}

} // namespace b70::dsv41_attn

#endif // B70_SHARED_HOST_ONLY
