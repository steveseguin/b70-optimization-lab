#pragma once
// models/qwen4_graph.hpp — Native Xe2 Qwen4 (qwen4exp) Graph (e.g. Qwen4-35B-A3B-UD-Q4_K_XL)
// Exact mathematical match to llama.cpp/src/models/qwen4exp.cpp!
// Features:
//   - 4-stream Hyper-Connections (hc=4, low_rank=256) with fused 0-spill Xe2 kernels
//   - Lazy-mmap PLE (Per-Layer Embedding) n-gram hash (ngram=3, 16 heads x 128, IQ4_NL) + dilated causal conv1d (k=4, d=3)
//   - 3:1 Gated DeltaNet (30 layers, merged attn_qkv_gate & ssm_beta_alpha, SIGMOID output gate!)
//   - QSA Full Attention (10 trunk layers + MTP layer 40) with MQA kpool=4 indexer + direct sparse attention (<= 2048+3)
//     and zero-overhead dense fast-path when pos <= 2048
//   - 256-expert top-8 MoE (reusing b70-engine v0.8 Grouped MoE XMX DPAS prefill) + sigmoid-gated shared expert
//   - Full 1x / 2x / 4x Tensor Parallelism (including n_kv_heads=2 pair-replication on TP=4 & vocab-sharded lm_head!)
//   - Built-in Layer-40 MTP Speculative Drafting (--mtp 0..3, default 2 when blk.40 present) with exact state rollback

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include "dispatch_m.hpp"
#include "platform.hpp"
#include "../../include/loaders/ggml_types.hpp"

namespace b70::qwen4_wide {

// The slab retains FP32 capacity across live mode changes. Offsets in the
// graph are in logical state elements, never in FP32 words.
struct GdnStorage {
    // Both targets support half storage. Xe-LPG uses the generic wide kernel.
    const bool enabled = env_flag("B70_QWEN4_GDN_STATE_F16", true);
    bool half(QualityMode mode) const noexcept {
        return enabled && mode != QualityMode::Lossless;
    }
    static constexpr size_t bytes(bool half) noexcept { return half ? 2 : 4; }
    size_t reset_width(QualityMode from, QualityMode to) const noexcept {
        return half(from) == half(to) ? 0 : bytes(half(to));
    }
    static constexpr size_t capacity_words(size_t layers, size_t layer, size_t slabs) noexcept {
        // The compact FP32 workspace uses one layer per slab. Normally the
        // upper half is more than sufficient, even for the full wide ring.
        return std::max(layers * layer, layers * layer / 2 + layer) * slabs;
    }
    static constexpr int32_t cache_wire(DecodeWire wire, bool half) noexcept {
        // HostCacheKey has no model-specific field. DecodeWire uses bits 0..1.
        return static_cast<int32_t>(wire) | (half ? 0x100 : 0);
    }
};

struct MoeBatch {
    int slots, rows;
    bool wide, speculative;

    // Flattened WM verification can have 16 or 32 rows with just a few slots.
    constexpr bool plain() const noexcept {
        return wide && !speculative && rows > 8 && rows <= 32 && rows <= slots;
    }

    constexpr bool exact_decode(QualityMode mode, bool xebit4, int tp) const noexcept {
        return plain() && rows >= 16 && xebit4 && tp == 1 && mode == QualityMode::Lossless;
    }

    constexpr bool fast_hc(bool enabled, QualityMode mode, bool /*q8_kv*/, int tp, bool xebit4,
                           bool in_order, int capacity, int emb, int streams, int rank) const noexcept {
        return plain() && rows >= 16 && enabled && mode != QualityMode::Lossless &&
               tp == 1 && xebit4 && in_order && rows <= capacity &&
               emb == 2048 && streams == 4 && rank == 256;
    }

    static constexpr bool rotation_matches(int seed, int weight_seed, int block, int global_k,
                                           int offset, int k, int n) noexcept {
        return seed == weight_seed && block == 128 && global_k == 2048 && offset == 0 &&
               k == 2048 && n >= 16 && n % 16 == 0;
    }

    // Grouping packs activations to FP16. Check the live mode and keep the
    // FP32 path for short batches where the grouping cost dominates.
    constexpr bool grouped(bool enabled, QualityMode mode, bool /*q8_kv*/, int tp,
                           int emb, int ff, int experts, int top_k) const noexcept {
        return plain() && enabled && mode != QualityMode::Lossless && tp == 1 &&
               rows >= 16 && emb == 2048 && ff == 512 && experts == 256 && (top_k == 6 || top_k == 8);
    }
};

} // namespace b70::qwen4_wide

namespace b70::wide_ple {

struct RingPolicy {
    const bool enabled = env_flag("B70_QWEN4_WIDE_PLE_URING", true);
    bool use(bool ready, bool deferred, bool vram) const noexcept {
        return enabled && ready && deferred && !vram;
    }
};

// Keep the n-gram context across the split between committed history and drafts.
inline int suffix_window(int32_t* win, const int32_t* history, int pos, const int32_t* tokens,
                         int count, int first, int ngram) {
    const int pre = std::min(pos + first, ngram - 1);
    for (int i = 0; i < pre; ++i) {
        const int preceding = first - pre + i;
        win[i] = preceding < 0 ? history[pos + preceding] : tokens[preceding];
    }
    std::memcpy(win + pre, tokens + first, sizeof(int32_t) * static_cast<size_t>(count - first));
    return pre;
}

// Packed order depends on the output budget alone, even for slots that cannot propose.
template<class Emit>
int pack_anchors(const int32_t* max_new, int B, Emit emit) {
    int count = 0;
    for (int b = 0; b < B; ++b)
        if (max_new[b] > 0) emit(b, count++);
    return count;
}

// Each destination is at or to the right of its packed source. Expand from the
// end so a long early draft cannot overwrite a later slot's unread anchor.
template<class T>
void scatter_anchors(T* buf, size_t width, const int* offsets, int B, int count) {
    for (int b = B - 1; b >= 0; --b) {
        if (offsets[b] == offsets[b + 1]) continue;
        const int src = --count, dst = offsets[b];
        if (src != dst) std::memcpy(buf + dst * width, buf + src * width, width * sizeof(T));
    }
}

// Partition just the draft heads across workers, emitting ranges in final buffer order.
template<class Emit>
void suffix_ranges(const int* offsets, int B, int anchors, int heads, int part, int parts, Emit emit) {
    const int total = (offsets[B] - anchors) * heads;
    int lo = total * part / parts, hi = total * (part + 1) / parts;
    if (lo == hi) return;
    for (int b = 0; b < B && hi > 0; ++b) {
        const int start = (offsets[b] + 1) * heads;
        const int span = offsets[b + 1] * heads - start;
        if (span <= 0) continue;
        if (lo < span) emit(start + std::max(lo, 0), start + std::min(hi, span));
        lo -= span;
        hi -= span;
    }
}

} // namespace b70::wide_ple

// Split MoE gate/up experts stored in two different types (e.g. Q4_K gate with Q5_K up).
// Host-only policy; the kernels are further down.
namespace b70::qwen4_mixed_gu {

// The I-quants decoded through a 4/8-value grid table. StageIqKernel reads them, StageKernel every other type.
constexpr bool is_iq_lut_type(uint32_t t) noexcept {
    return t == GGML_IQ2_XS || t == GGML_IQ2_S || t == GGML_IQ3_XXS || t == GGML_IQ3_S;
}

// The types dot_row_sg<T> decodes, plus is_iq_lut_type(). IQ1 and IQ2_XXS have no mixed kernel, and the planar *_P and
// XeBit4 layouts interleave the rows of an expert, so none of them can be read one row at a time.
constexpr bool is_supported_split_gu_type(uint32_t t) noexcept {
    if (is_iq_lut_type(t)) return true;
    switch (t) {
        case GGML_Q2_K: case GGML_Q3_K: case GGML_Q4_K: case GGML_Q5_K: case GGML_Q6_K:
        case GGML_Q8_0: case GGML_Q4_0: case GGML_Q5_0: case GGML_IQ4_NL: case GGML_IQ4_XS:
        case GGML_BF16: case GGML_F16: case GGML_F32: case GGML_MXFP4:
            return true;
        default:
            return false;
    }
}

constexpr bool is_mixed(bool fused, uint32_t gate_type, uint32_t up_type) noexcept {
    return !fused && gate_type != up_type;
}

// Load-time check of a split pair. Tensor is TensorInfo; a template keeps the GGUF reader out of host-only builds.
template <class Tensor>
void require_gate_up_pair(const Tensor& gate, const Tensor& up, int layer) {
    if (gate.n_dims != up.n_dims || gate.ne[0] != up.ne[0] || gate.ne[1] != up.ne[1] || gate.ne[2] != up.ne[2])
        throw std::runtime_error("Mismatched ffn_gate_exps / ffn_up_exps shape on layer " + std::to_string(layer));
    if (!is_mixed(false, gate.type, up.type)) return;
    if (!is_supported_split_gu_type(gate.type) || !is_supported_split_gu_type(up.type))
        throw std::runtime_error(std::string("Unsupported mixed ffn_gate_exps / ffn_up_exps types ") +
                                 ggml_type_name(gate.type) + " / " + ggml_type_name(up.type) +
                                 " on layer " + std::to_string(layer));
}

} // namespace b70::qwen4_mixed_gu

#ifndef B70_SHARED_HOST_ONLY
#include "iquant_lut_cache.hpp"

// Self-contained, so that tests/test_qwen4_mixed_gu_iq_gpu.cpp compiles this code and not a copy of it.
namespace b70::qwen4_mixed_gu {

// The grid table of an I-quant type. IqGrid<GGML_IQ3_S> is the empty primary template, so IQ3_S is spelled out here.
template <uint32_t WType>
struct IqStageGrid : iquant_detail::IqGrid<WType> {};
template <>
struct IqStageGrid<GGML_IQ3_S> {
    using T = uint32_t;
    static constexpr int N = 512;
    static const T* global(const iquant_detail::DeviceLut* l) { return l->iq3s; }
};

// The 16 weights of a 256-element block that one lane owns, in the order of iquant_detail::visit_block_g. visit_block_g
// ignores its grid argument for IQ3_S and gathers from global memory; this IQ3_S branch has the same arithmetic but
// reads gridt. The seven-bit sign codes are expanded by arithmetic (CSIGN), so no lookup leaves the work-group.
template <uint32_t WType, class Visit>
inline void visit_iq_block(const uint8_t* blk, const iquant_detail::DeviceLut* lut,
                           const typename IqStageGrid<WType>::T* gridt, int k0, int lane, Visit&& visit) {
    if constexpr (WType == GGML_IQ3_S) {
        const int ib = lane >> 1, lbase = (lane & 1) * 2;
        const uint8_t sc = blk[106 + ib / 2];
        const int sn = (ib & 1) ? (sc >> 4) : (sc & 15);
        const float db = iquant_detail::half_float(iquant_detail::load_u16(blk)) * static_cast<float>(1 + 2 * sn);
        const uint32_t qh = blk[66 + ib];
        #pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = lbase + ll;
            const uint32_t g1 = gridt[blk[2 + ib * 8 + 2 * l] | ((qh << (8 - 2 * l)) & 256u)];
            const uint32_t g2 = gridt[blk[3 + ib * 8 + 2 * l] | ((qh << (7 - 2 * l)) & 256u)];
            const uint32_t signs = blk[74 + ib * 4 + l];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w1 = db * static_cast<float>((g1 >> (8 * j)) & 255u) * ((signs & (1u << j)) ? -1.0f : 1.0f);
                const float w2 = db * static_cast<float>((g2 >> (8 * j)) & 255u) * ((signs & (16u << j)) ? -1.0f : 1.0f);
                visit(k0 + ib * 32 + l * 8 + j, w1);
                visit(k0 + ib * 32 + l * 8 + 4 + j, w2);
            }
        }
    } else {
        iquant_detail::visit_block_g<WType, WType != GGML_IQ2_S>(blk, lut, gridt, k0, lane, visit);
    }
}

// StageKernel (further down) for the grid I-quants: the same stages, buffers and SwiGLU expression. The grid is copied
// to SLM once per work-group, and a sub-group computes R rows of one expert to spread the cost of that copy.
template <uint32_t WType, bool UP_SILU>
struct StageIqKernel {
    static_assert(is_iq_lut_type(WType));
    using Grid = IqStageGrid<WType>;
    static constexpr int SG = iquant_detail::SG;
    static constexpr int WG_SG = 8;
    static constexpr int R = 2;
    const uint8_t* W;          // [n_local_exp, FF, K]
    const float* X;            // [M, K]
    const int32_t* exp_ids;    // [M, top_k]
    float* act_out;            // [M, top_k, FF]
    const iquant_detail::DeviceLut* lut;
    size_t rb, eb, jobs;
    int jobs_per_mk, top_k, FF, K, exp_lo, exp_hi;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        // Before any early return: every work-item copies its share of the grid and reaches the barrier.
        auto* gridt = *sycl::ext::oneapi::group_local_memory_for_overwrite<typename Grid::T[Grid::N]>(it.get_group());
        const typename Grid::T* src = Grid::global(lut);
        for (int i = static_cast<int>(it.get_local_linear_id()); i < Grid::N; i += WG_SG * SG) gridt[i] = src[i];
        sycl::group_barrier(it.get_group());

        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t job = static_cast<size_t>(it.get_group(0)) * WG_SG + sg.get_group_linear_id();
        if (job >= jobs) return;
        const size_t mk = job / static_cast<size_t>(jobs_per_mk);
        const int ff0 = static_cast<int>(job % static_cast<size_t>(jobs_per_mk)) * R;
        float* out = act_out + mk * static_cast<size_t>(FF) + static_cast<size_t>(ff0);
        const int eid = exp_ids[mk];
        if (eid < exp_lo || eid >= exp_hi) {   // another rank's expert, or a negative id
            if constexpr (!UP_SILU) {
                if (lane == 0) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) if (ff0 + r < FF) out[r] = 0.0f;
                }
            }
            return;
        }
        const uint8_t* wexp = W + static_cast<size_t>(eid - exp_lo) * eb;
        const float* x = X + (mk / static_cast<size_t>(top_k)) * static_cast<size_t>(K);
        const uint8_t* wrow[R];
        float acc[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            wrow[r] = wexp + static_cast<size_t>(sycl::min(ff0 + r, FF - 1)) * rb;   // past an odd FF: reread, not stored
            acc[r] = 0.0f;
        }
        for (int b = 0; b < K / 256; ++b) {
            const size_t off = static_cast<size_t>(b) * iquant_detail::block_bytes(WType);
            #pragma unroll
            for (int r = 0; r < R; ++r)
                visit_iq_block<WType>(wrow[r] + off, lut, gridt, b * 256, lane,
                                      [&](int k, float w) { acc[r] = ::b70::mac(acc[r], w, x[k]); });
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float v = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
            if (lane == 0 && ff0 + r < FF) {
                if constexpr (UP_SILU) {
                    const float gv = out[r];
                    out[r] = (gv / (1.0f + sycl::exp(-gv))) * v;
                } else {
                    out[r] = v;
                }
            }
        }
    }
};

template <uint32_t WType, bool UP_SILU>
inline void launch_iq_stage(sycl::queue& q, const uint8_t* W, const float* X, const int32_t* exp_ids, float* act_out,
                            int M, int top_k, int ff, int K, int exp_lo, int exp_hi, size_t rb, size_t eb) {
    using Kernel = StageIqKernel<WType, UP_SILU>;
    if (M <= 0 || top_k <= 0 || ff <= 0 || K <= 0 || K % 256 != 0 || exp_lo < 0 || exp_hi < exp_lo)
        throw std::invalid_argument("Qwen4 mixed MoE gate/up: invalid I-quant stage dimensions");
    constexpr size_t max_sz = std::numeric_limits<size_t>::max();
    auto mul_checked = [max_sz](size_t a, size_t b) -> size_t {
        if (b != 0 && a > max_sz / b)
            throw std::overflow_error("Qwen4 mixed MoE gate/up: I-quant stage size product overflow");
        return a * b;
    };
    const size_t r = static_cast<size_t>(Kernel::R), wg_sg = static_cast<size_t>(Kernel::WG_SG);
    const size_t jobs_per_mk_sz = (static_cast<size_t>(ff) + r - 1u) / r;
    const size_t jobs = mul_checked(mul_checked(static_cast<size_t>(M), static_cast<size_t>(top_k)), jobs_per_mk_sz);
    if (jobs > max_sz - (wg_sg - 1u))
        throw std::overflow_error("Qwen4 mixed MoE gate/up: I-quant stage group count overflow");
    const size_t groups = (jobs + wg_sg - 1u) / wg_sg;
    constexpr size_t wg = static_cast<size_t>(Kernel::WG_SG) * Kernel::SG;
    const size_t global_range = mul_checked(groups, wg);
    const iquant_detail::DeviceLut* lut = iquant_detail::device_lut(q);
    if (!lut) throw std::runtime_error("Qwen4 mixed MoE gate/up: I-quant table allocation failed");
    prof_emit(q.parallel_for(sycl::nd_range<1>(sycl::range<1>(global_range), sycl::range<1>(wg)),
                             Kernel{W, X, exp_ids, act_out, lut, rb, eb, jobs, static_cast<int>(jobs_per_mk_sz),
                                    top_k, ff, K, exp_lo, exp_hi}));
}

} // namespace b70::qwen4_mixed_gu
#endif // !B70_SHARED_HOST_ONLY

#ifndef B70_QWEN4_MIXED_GU_IQ_ONLY   // set only by that test: nothing below is needed there
#ifndef B70_SHARED_HOST_ONLY
#include "model_sampling.hpp"
#include "qwen4_vmm_preflight.hpp"
#include "qwen4_wide_ctx.hpp"
#include "qwen35_vision.hpp"
#include "device.hpp"
#include "gemv_plan_runtime.hpp"
#include "iq3s_gu_stats_sink.hpp"
#include "kernel_plan_config.hpp"
#include "safetensors.hpp"
#include "tp_allreduce.hpp"
#include "tp_p2p_hc_fused.hpp"
#include "xebit4_int8_mode.hpp"
#include "xe2_dense_kquant_iq4xs_dpas_m8.hpp"
#include "xe2_gemv.hpp"
#include "xe2_ops.hpp"
#include "qwen4_wide_qsa.hpp"
#include "qwen4_wide_fast.hpp"
#include "qwen4_wide_verify_fast.hpp"
#include "qwen4_wide_verify_xb.hpp"
#include "qwen4_wide_verify_p3.hpp"
#include "qwen4_wide_verify_xmx.hpp"
#include "qwen4_dflash2.hpp"   // its LM head uses qwen4_wvp and qwen4_wvxmx
#include "qwen4_qsa_sparse_q8.hpp"
#include "qwen4_qsa_sparse_int8.hpp"
#include "qwen4_qsa_dense_int8.hpp"
#include "qwen4_gdn_prefill_fast.hpp"
#ifndef B70_XE_LPG
#include "qwen4_m8_fast.hpp"
#include "qwen4_xebit4_moe_fast.hpp"
#include "qwen4_xebit4_prefill_fast.hpp"
#include "qwen4_kq_prefill_fast.hpp"
#include "qwen4_hc_prefill_fast.hpp"
#include "qwen4_hc_int8_prefill_fast.hpp"
#include "qwen4_hc_res_fp16.hpp"
#include "qwen4_hc_swap_fast.hpp"
#include "qwen4_q8p_prefill_fast.hpp"
#include "qwen4_q5k_prefill_fast.hpp"
#include "qwen4_prefill_fusion_fast.hpp"
#include "qwen4_xb_prefill_fast.hpp"
#include "qwen4_gdn_step_fast.hpp"
#endif
#include "xe2_gdn_fused.hpp"
#include "xe2_gdn_ba_fused.hpp"
#include "xe2_gdn_replay_esimd.hpp"
#include "xe2_gdn_xmx.hpp"
#include "xe2_hc_dpas_m8.hpp"
#include "xe2_kquant_moe_dpas_m8.hpp"
#include "xe2_iq3_moe_dpas_m8.hpp"
#include "xe2_iq12_moe_dpas_m8.hpp"
#include "xe2_iquant_moe_small_m.hpp"
#include "xe2_q80p_shexp_dpas_m8.hpp"
#include "xe2_q8p_dpas_m8.hpp"
#include "xe2_q8p_qkv_grouped_m8.hpp"
#include "xe2_shexp_dpas_m8.hpp"
#include "xe2_xebit4_dpas_m8.hpp"
#include "ram_integrity.hpp"
#include "xe2_host_cache.hpp"
#include "prefix_lcp_tracker.hpp"
#include "xe2_qsa_decode.hpp"
#include "gdn_spans.hpp"
#include "router_quarters.hpp"
#include "long_qsa.hpp"
#if defined(B70_HAS_L0_BCS_INTEROP)
#include "xe2_vmm_kv.hpp"
#endif

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#endif // B70_SHARED_HOST_ONLY

#include <array>
#include <stdexcept>
#include <vector>
#if defined(__linux__)
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace b70::wide_ple {

// Stable compaction lets the reader reuse the front of ple_host_buf. Every
// compact index is <= its original position, so reverse expansion is safe.
struct PrefillRows {
    std::vector<int32_t> unique, source, slots;

    int compact(const int32_t* rows, int count, int64_t limit) {
        size_t capacity = 1;
        while (capacity < 2 * size_t(count)) capacity <<= 1;
        slots.assign(capacity, -1);
        source.resize(count);
        unique.clear();
        unique.reserve(count);
        for (int i = 0; i < count; ++i) {
            const int32_t row = rows[i];
            if (row < 0 || row >= limit) throw std::out_of_range("PLE hash row index out of range");
            const uint32_t h = uint32_t(row) * 2654435761u;
            size_t s = (h ^ (h >> 16)) & (capacity - 1);
            while (slots[s] >= 0 && unique[slots[s]] != row) s = (s + 1) & (capacity - 1);
            if (slots[s] < 0) {
                slots[s] = static_cast<int32_t>(unique.size());
                unique.push_back(row);
            }
            source[i] = slots[s];
        }
        return static_cast<int>(unique.size());
    }

    void expand(float* buf, size_t dim) const {
        for (size_t i = source.size(); i-- > 0;) {
            const size_t src = source[i];
            if (src == i) break;  // All earlier rows were unique.
            std::memcpy(buf + i * dim, buf + src * dim, dim * sizeof(float));
        }
    }

    // Submit just the first window before queuing the non-PLE layers.
    // The reader already handles cache hits, shards and full-window drains.
    template<class Graph>
    void submit(Graph* g, const int32_t* rows, int count) {
        const int n = compact(rows, count, g->ple_n_rows);
        g->ple_uring.submit_range(g, unique.data(), 0, std::min(n, g->ple_uring.MAX_PENDING));
    }

    template<class Graph>
    void finish(Graph* g) const {
        const int n = static_cast<int>(unique.size());
        if (n > g->ple_uring.MAX_PENDING)
            g->ple_uring.submit_range(g, unique.data(), g->ple_uring.MAX_PENDING, n);
        g->ple_uring.finish_pending(g);
        expand(g->ple_host_buf.data(), g->ple_head_dim);
    }
};

// Keep the real ring and exception guard available to host-only tests.
// Graph supplies row resolution, the optional cache and the dequant destination.
template<class Graph>
struct ReaderTypes {
    // One ring holds all 32 x 16 heads in a plain wide tick. Speculative
    // reads may append more ranges. Reap at the first PLE dependency or
    // when a longer batch fills the ring.
    struct PLEUringReader {
        static constexpr int MAX_PENDING = 512;
        static constexpr size_t SLOT_BYTES = 512u;

        struct PendingRow {
            int32_t row_id = -1;
            int dst_idx = 0;
            int32_t result = INT32_MIN;
        };
        struct DupRow {
            int dst_idx = 0;
            int src_slot = 0;
        };

        bool enabled = false;
        int file_fd = -1;
        uint64_t file_off = 0;
        size_t row_bytes = 0;
        int64_t n_rows = 0;

#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
        int ring_fd = -1;
        int teardown_reader = -1;
        uint8_t* sq_ptr = nullptr;
        uint8_t* cq_ptr = nullptr;
        struct io_uring_sqe* sqes = nullptr;
        size_t sq_sz = 0;
        size_t cq_sz = 0;
        size_t sqes_sz = 0;
        bool single_mmap = false;
        unsigned* sq_head = nullptr;
        unsigned* sq_tail = nullptr;
        unsigned* sq_mask = nullptr;
        unsigned* sq_array = nullptr;
        unsigned* cq_head = nullptr;
        unsigned* cq_tail = nullptr;
        unsigned* cq_mask = nullptr;
        struct io_uring_cqe* cqes = nullptr;
#endif
        std::vector<uint8_t> raw_buf;
        std::array<PendingRow, MAX_PENDING> pending{};
        std::array<DupRow, MAX_PENDING> dups{};
        int n_pending = 0;
        int n_dups = 0;
        unsigned accepted = 0;
        unsigned reaped = 0;

        PLEUringReader() = default;
        ~PLEUringReader() { shutdown(); }
        PLEUringReader(const PLEUringReader&) = delete;
        PLEUringReader& operator=(const PLEUringReader&) = delete;

        bool init(int fd, uint64_t foff, size_t rb, int64_t nr) {
            shutdown();
#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
            if (fd < 0 || rb == 0 || rb > SLOT_BYTES || nr <= 0) return false;
            struct io_uring_params p{};
            long rfd = syscall(__NR_io_uring_setup, static_cast<unsigned>(MAX_PENDING), &p);
            if (rfd < 0) return false;
            ring_fd = static_cast<int>(rfd);
            sq_sz = p.sq_off.array + static_cast<size_t>(p.sq_entries) * sizeof(unsigned);
            cq_sz = p.cq_off.cqes  + static_cast<size_t>(p.cq_entries) * sizeof(struct io_uring_cqe);
            single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0u;
            if (single_mmap) {
                if (cq_sz > sq_sz) sq_sz = cq_sz;
                cq_sz = sq_sz;
            }
            void* sm = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
            if (sm == MAP_FAILED) { shutdown(); return false; }
            sq_ptr = static_cast<uint8_t*>(sm);
            if (single_mmap) {
                cq_ptr = sq_ptr;
            } else {
                void* cm = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
                if (cm == MAP_FAILED) { shutdown(); return false; }
                cq_ptr = static_cast<uint8_t*>(cm);
            }
            sqes_sz = static_cast<size_t>(p.sq_entries) * sizeof(struct io_uring_sqe);
            void* qm = mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
            if (qm == MAP_FAILED) { shutdown(); return false; }
            sqes = static_cast<struct io_uring_sqe*>(qm);

            sq_head  = reinterpret_cast<unsigned*>(sq_ptr + p.sq_off.head);
            sq_tail  = reinterpret_cast<unsigned*>(sq_ptr + p.sq_off.tail);
            sq_mask  = reinterpret_cast<unsigned*>(sq_ptr + p.sq_off.ring_mask);
            sq_array = reinterpret_cast<unsigned*>(sq_ptr + p.sq_off.array);
            cq_head  = reinterpret_cast<unsigned*>(cq_ptr + p.cq_off.head);
            cq_tail  = reinterpret_cast<unsigned*>(cq_ptr + p.cq_off.tail);
            cq_mask  = reinterpret_cast<unsigned*>(cq_ptr + p.cq_off.ring_mask);
            cqes     = reinterpret_cast<struct io_uring_cqe*>(cq_ptr + p.cq_off.cqes);

            // Ring close can complete asynchronously. Its private pipe writer is released
            // at ring teardown, after outstanding requests can no longer touch raw_buf.
            int fence[2];
            if (pipe2(fence, O_CLOEXEC) < 0) { shutdown(); return false; }
            const long reg = syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_FILES, &fence[1], 1u);
            close(fence[1]);
            if (reg < 0) { close(fence[0]); shutdown(); return false; }
            teardown_reader = fence[0];
            file_fd   = fd;
            file_off  = foff;
            row_bytes = rb;
            n_rows    = nr;
            raw_buf.resize(static_cast<size_t>(MAX_PENDING) * SLOT_BYTES);
            n_pending = 0;
            n_dups    = 0;
            accepted = reaped = 0;
            enabled   = true;
            return true;
#else
            (void)fd; (void)foff; (void)rb; (void)nr;
            return false;
#endif
        }

        [[noreturn]] void fail_ring(const char* message) {
            shutdown();
            throw std::runtime_error(message);
        }

        void reap() {
#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
            while (reaped < accepted) {
                unsigned head = *cq_head;
                const unsigned tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                while (head != tail) {
                    const auto& cqe = cqes[head & *cq_mask];
                    if (cqe.user_data >= accepted || pending[cqe.user_data].result != INT32_MIN) {
                        fail_ring("PLEUringReader: invalid completion");
                    }
                    pending[cqe.user_data].result = cqe.res;
                    ++head;
                    ++reaped;
                }
                __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
                if (reaped < accepted &&
                    syscall(__NR_io_uring_enter, ring_fd, 0u, accepted - reaped,
                            IORING_ENTER_GETEVENTS, nullptr, 0u) < 0 && errno != EINTR) {
                    fail_ring("PLEUringReader: completion wait failed");
                }
            }
#endif
        }

        void drain_discard() {
            reap();
            n_pending = n_dups = 0;
            accepted = reaped = 0;
        }

        void shutdown() noexcept {
#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
            if (sqes) { munmap(sqes, sqes_sz); sqes = nullptr; }
            if (cq_ptr && !single_mmap) { munmap(cq_ptr, cq_sz); }
            cq_ptr = nullptr;
            if (sq_ptr) { munmap(sq_ptr, sq_sz); sq_ptr = nullptr; }
            if (ring_fd >= 0) { close(ring_fd); ring_fd = -1; }
            if (teardown_reader >= 0) {
                char unused;
                ssize_t rc;
                do { rc = read(teardown_reader, &unused, 1); } while (rc < 0 && errno == EINTR);
                // Only the ring held the writer. Without EOF it is unsafe to free the buffer.
                if (rc != 0) std::terminate();
                close(teardown_reader);
                teardown_reader = -1;
            }
#endif
            enabled   = false;
            file_fd   = -1;
            n_pending = 0;
            n_dups    = 0;
            accepted = reaped = 0;
        }

        void submit_range(Graph* self, const int32_t* rows, int i0, int i1) try {
#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
            if (!enabled || i1 <= i0) return;
            const bool use_cache = self->ple_cache.enabled && (row_bytes <= SLOT_BYTES);
            uint8_t raw_local[SLOT_BYTES];
            unsigned tail = *sq_tail;
            auto flush_sq = [&]() {
                const unsigned published = static_cast<unsigned>(n_pending);
                if (published == accepted) return;
                __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
                while (accepted < published) {
                    const long rc = syscall(__NR_io_uring_enter, ring_fd, published - accepted, 0u, 0u, nullptr, 0u);
                    // No SQPOLL: the acquired SQ head also accounts for progress on an interrupted enter.
                    const unsigned remaining = tail - __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
                    if (remaining > published - accepted || (rc < 0 && errno != EINTR) ||
                        (rc == 0 && remaining == published - accepted)) {
                        fail_ring("PLEUringReader: submission failed");
                    }
                    accepted = published - remaining;
                }
            };

            for (int i = i0; i < i1; ++i) {
                const int32_t row = rows[i];
                if (row < 0 || static_cast<int64_t>(row) >= n_rows) {
                    throw std::out_of_range("PLE hash row index out of range");
                }
                if (use_cache && self->ple_cache.lookup(row, raw_local)) {
                    float* dst = self->ple_host_buf.data() + static_cast<size_t>(i) * self->ple_head_dim;
                    dequant_row(self->ple_table_type, raw_local, dst, self->ple_head_dim);
                    if (self->ple_scale != 1.0f) {
                        for (int d = 0; d < self->ple_head_dim; ++d) dst[d] *= self->ple_scale;
                    }
                    continue;
                }
                int dup_slot = -1;
                for (int k = 0; k < n_pending; ++k) {
                    if (pending[k].row_id == row) { dup_slot = k; break; }
                }
                if (dup_slot >= 0 && n_dups < MAX_PENDING) {
                    dups[n_dups++] = DupRow{i, dup_slot};
                    continue;
                }
                // Longer batches drain a full chunk before reusing any raw row.
                if (n_pending >= MAX_PENDING || tail - __atomic_load_n(sq_head, __ATOMIC_ACQUIRE) > *sq_mask) {
                    flush_sq();
                    finish_pending(self);
                    tail = *sq_tail;
                }
                int fidx = 0;
                const uint64_t foff = self->ple_row_file_off(row, fidx);
                const auto* mf = self->ple_file_for_idx(fidx);
                const int slot = n_pending++;
                pending[slot] = PendingRow{row, i};
                const unsigned idx = tail & *sq_mask;
                struct io_uring_sqe& sqe = sqes[idx];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode    = IORING_OP_READ;
                sqe.fd        = (mf && mf->fd >= 0) ? mf->fd : file_fd;
                sqe.off       = foff;
                sqe.addr      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(raw_buf.data() + static_cast<size_t>(slot) * SLOT_BYTES));
                sqe.len       = static_cast<uint32_t>(row_bytes);
                sqe.user_data = static_cast<uint64_t>(slot);
                sq_array[idx] = idx;
                ++tail;
            }
            flush_sq();
#else
            (void)self; (void)rows; (void)i0; (void)i1;
#endif
        } catch (...) {
            shutdown();
            throw;
        }

        void finish_pending(Graph* self) try {
#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
            if (!enabled || n_pending == 0) return;
            if (accepted != static_cast<unsigned>(n_pending)) fail_ring("PLEUringReader: unpublished rows");
            reap();
            const bool use_cache = self->ple_cache.enabled && (row_bytes <= SLOT_BYTES);
            for (int k = 0; k < n_pending; ++k) {
                const uint8_t* src = raw_buf.data() + static_cast<size_t>(k) * SLOT_BYTES;
                if (pending[k].result != static_cast<int32_t>(row_bytes)) {
                    self->ple_read_row_pread(pending[k].row_id, raw_buf.data() + static_cast<size_t>(k) * SLOT_BYTES);
                }
                if (use_cache) self->ple_cache.insert(pending[k].row_id, src);
                float* dst = self->ple_host_buf.data() + static_cast<size_t>(pending[k].dst_idx) * self->ple_head_dim;
                dequant_row(self->ple_table_type, src, dst, self->ple_head_dim);
                if (self->ple_scale != 1.0f) {
                    for (int d = 0; d < self->ple_head_dim; ++d) dst[d] *= self->ple_scale;
                }
            }
            for (int d_i = 0; d_i < n_dups; ++d_i) {
                const uint8_t* src = raw_buf.data() + static_cast<size_t>(dups[d_i].src_slot) * SLOT_BYTES;
                float* dst = self->ple_host_buf.data() + static_cast<size_t>(dups[d_i].dst_idx) * self->ple_head_dim;
                dequant_row(self->ple_table_type, src, dst, self->ple_head_dim);
                if (self->ple_scale != 1.0f) {
                    for (int d = 0; d < self->ple_head_dim; ++d) dst[d] *= self->ple_scale;
                }
            }
            n_pending = 0;
            n_dups    = 0;
            accepted = reaped = 0;
#else
            (void)self;
#endif
        } catch (...) {
            shutdown();
            throw;
        }
    };

    /// RAII guard that drains or discards pending io_uring PLE reads if an exception unwinds after submission.
    struct PleUringGuard {
        PLEUringReader& reader;
        bool armed = false;
        PleUringGuard(PLEUringReader& r, bool on = false) noexcept : reader(r), armed(on) {}
        void disarm() noexcept { armed = false; }
        ~PleUringGuard() noexcept {
            if (armed) {
                try { reader.drain_discard(); } catch (...) { reader.shutdown(); }
            }
        }
        PleUringGuard(const PleUringGuard&) = delete;
        PleUringGuard& operator=(const PleUringGuard&) = delete;
    };
};

} // namespace b70::wide_ple

#ifndef B70_SHARED_HOST_ONLY
namespace b70 {

namespace q35_vision {

struct MropeTrig : detail::Props {
    const int32_t* pos;
    sycl::float2* table;
    int rows, rope_dim;
    float theta;
    MropeLayout layout;

    void operator()(sycl::nd_item<1> it) const {
        const int g = int(it.get_global_linear_id());
        const int half = rope_dim / 2;
        if (g >= rows * half) return;
        const int i = g % half, row = g / half;
        const int axis = mrope_axis(i, layout.s[0], layout.s[1], layout.s[2], layout.s[3], layout.interleaved);
        const float freq = sycl::pow(theta, -2.0f * float(i) / float(rope_dim));
        const float angle = float(pos[axis * rows + row]) * freq;
        table[g] = sycl::float2(sycl::cos(angle), sycl::sin(angle));
    }
};
inline void build_mrope_trig_table(sycl::queue& q, const int32_t* positions, sycl::float2* table,
                                   int rows, int rope_dim, float theta, MropeLayout layout) {
    if (!q.is_in_order()) throw std::logic_error("Qwen4 M-RoPE table needs an in-order queue");
    q.parallel_for(detail::flat_range(size_t(rows) * (rope_dim / 2)),
                   MropeTrig{{}, positions, table, rows, rope_dim, theta, layout});
}

struct MropeRotate : detail::Props {
    float* x;
    const sycl::float2* table;
    int rows, heads, head_dim, half;
    void operator()(sycl::nd_item<1> it) const {
        const size_t g = it.get_global_linear_id();
        const size_t head = g / half;
        if (head >= size_t(rows) * heads) return;
        const int i = int(g % half);
        const auto cs = table[(head / heads) * half + i];
        float* pair = x + head * head_dim + i;
        const float a = pair[0], b = pair[half];
        pair[0] = a * cs.x() - b * cs.y();
        pair[half] = a * cs.y() + b * cs.x();
    }
};
inline void apply_mrope_table(sycl::queue& q, float* x, const sycl::float2* table, int rows, int heads,
                              int head_dim, int rope_dim) {
    if (!q.is_in_order()) throw std::logic_error("Qwen4 M-RoPE rotation needs an in-order queue");
    const int half = rope_dim / 2;
    q.parallel_for(detail::flat_range(size_t(rows) * heads * half),
                   MropeRotate{{}, x, table, rows, heads, head_dim, half});
}

} // namespace q35_vision

// Gate/up of split MoE experts whose two tensors have different types. One kernel per type and stage (N + N, not N^2):
// stage 1 leaves the raw gate values in act_out, stage 2 replaces each with silu(gate) * up. No other scratch.
// Routing, expert indexing and the SwiGLU expression are those of MoeGateUpActScalarKernel.
namespace qwen4_mixed_gu {

template <uint32_t WType, bool UP_SILU>
struct StageKernel {
    static constexpr int WG_SG = 8;
    const uint8_t* W;          // [n_local_exp, FF, K]
    const float* X;            // [M, K]
    const int32_t* exp_ids;    // [M, top_k]
    float* act_out;            // [M, top_k, FF]
    size_t rb, eb, total_rows;
    int top_k, FF, K, exp_lo, exp_hi;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<B70_SG>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t out = it.get_group(0) * WG_SG + sg.get_group_linear_id();
        if (out >= total_rows) return;
        const size_t mk = out / static_cast<size_t>(FF);
        const size_t row = out % static_cast<size_t>(FF);
        const int eid = exp_ids[mk];
        if (eid < exp_lo || eid >= exp_hi) {   // another rank's expert, or a negative id
            if constexpr (!UP_SILU) {
                if (lane == 0) act_out[out] = 0.0f;
            }
            return;
        }
        const uint8_t* wrow = W + static_cast<size_t>(eid - exp_lo) * eb + row * rb;
        const float v = dot_row_sg<WType>(sg, lane, wrow, X + (mk / static_cast<size_t>(top_k)) * static_cast<size_t>(K), K);
        if (lane != 0) return;
        if constexpr (UP_SILU) {
            const float gv = act_out[out];
            act_out[out] = (gv / (1.0f + sycl::exp(-gv))) * v;
        } else {
            act_out[out] = v;
        }
    }
};

template <uint32_t WType, bool UP_SILU>
inline void launch_stage(sycl::queue& q, const uint8_t* W, const float* X, const int32_t* exp_ids, float* act_out,
                         int M, int top_k, int ff, int K, int exp_lo, int exp_hi, size_t rb, size_t eb) {
    if constexpr (is_iq_lut_type(WType)) {
        launch_iq_stage<WType, UP_SILU>(q, W, X, exp_ids, act_out, M, top_k, ff, K, exp_lo, exp_hi, rb, eb);
    } else {
        using Kernel = StageKernel<WType, UP_SILU>;
        const size_t rows = static_cast<size_t>(M) * static_cast<size_t>(top_k) * static_cast<size_t>(ff);
        constexpr size_t wg = static_cast<size_t>(Kernel::WG_SG) * B70_SG;
        const size_t groups = (rows + Kernel::WG_SG - 1) / Kernel::WG_SG;
        prof_emit(q.parallel_for(sycl::nd_range<1>(groups * wg, wg),
                                 Kernel{W, X, exp_ids, act_out, rb, eb, rows, top_k, ff, K, exp_lo, exp_hi}));
    }
}

template <uint32_t GType>
inline void launch_mixed_gu_stage_gate(sycl::queue& q, const uint8_t* W_gate, const float* X, const int32_t* exp_ids,
                                       float* act_out, int M, int top_k, int ff, int K, int exp_lo, int exp_hi,
                                       size_t rb_gate, size_t eb_gate) {
    launch_stage<GType, false>(q, W_gate, X, exp_ids, act_out, M, top_k, ff, K, exp_lo, exp_hi, rb_gate, eb_gate);
}

template <uint32_t UType>
inline void launch_mixed_gu_stage_up_silu(sycl::queue& q, const uint8_t* W_up, const float* X, const int32_t* exp_ids,
                                          float* act_out, int M, int top_k, int ff, int K, int exp_lo, int exp_hi,
                                          size_t rb_up, size_t eb_up) {
    launch_stage<UType, true>(q, W_up, X, exp_ids, act_out, M, top_k, ff, K, exp_lo, exp_hi, rb_up, eb_up);
}

template <class Run>
inline void visit_type(uint32_t type, Run&& run) {
    switch (type) {
        case GGML_Q2_K:   run(std::integral_constant<uint32_t, GGML_Q2_K>{});   break;
        case GGML_Q3_K:   run(std::integral_constant<uint32_t, GGML_Q3_K>{});   break;
        case GGML_Q4_K:   run(std::integral_constant<uint32_t, GGML_Q4_K>{});   break;
        case GGML_Q5_K:   run(std::integral_constant<uint32_t, GGML_Q5_K>{});   break;
        case GGML_Q6_K:   run(std::integral_constant<uint32_t, GGML_Q6_K>{});   break;
        case GGML_Q8_0:   run(std::integral_constant<uint32_t, GGML_Q8_0>{});   break;
        case GGML_Q4_0:   run(std::integral_constant<uint32_t, GGML_Q4_0>{});   break;
        case GGML_Q5_0:   run(std::integral_constant<uint32_t, GGML_Q5_0>{});   break;
        case GGML_IQ4_NL: run(std::integral_constant<uint32_t, GGML_IQ4_NL>{}); break;
        case GGML_IQ4_XS: run(std::integral_constant<uint32_t, GGML_IQ4_XS>{}); break;
        case GGML_IQ2_XS: run(std::integral_constant<uint32_t, GGML_IQ2_XS>{}); break;
        case GGML_IQ2_S:  run(std::integral_constant<uint32_t, GGML_IQ2_S>{});  break;
        case GGML_IQ3_XXS: run(std::integral_constant<uint32_t, GGML_IQ3_XXS>{}); break;
        case GGML_IQ3_S:  run(std::integral_constant<uint32_t, GGML_IQ3_S>{});  break;
        case GGML_BF16:   run(std::integral_constant<uint32_t, GGML_BF16>{});   break;
        case GGML_F16:    run(std::integral_constant<uint32_t, GGML_F16>{});    break;
        case GGML_F32:    run(std::integral_constant<uint32_t, GGML_F32>{});    break;
        case GGML_MXFP4:  run(std::integral_constant<uint32_t, GGML_MXFP4>{});  break;
        default: throw std::runtime_error(std::string("Unsupported mixed MoE gate/up type: ") + ggml_type_name(type));
    }
}

// Both stages. Writes FP32 [M, top_k, ff] to act_out, as launch_moe_gate_up_act does for a single type.
inline void launch_mixed_gate_up(sycl::queue& q, const DevWeight& gate, const DevWeight& up, const float* X,
                                 const int32_t* exp_ids, float* act_out, int M, int top_k, int ff, int K,
                                 int exp_lo, int exp_hi) {
    if (!q.is_in_order()) throw std::logic_error("Qwen4 mixed MoE gate/up needs an in-order queue");
    for (const DevWeight* w : {&gate, &up}) {
        const size_t rb = ggml_row_bytes(w->type, static_cast<uint64_t>(K));
        if (!w->ptr || !is_supported_split_gu_type(w->type) || w->K != K || w->N != ff ||
            w->n_experts != exp_hi - exp_lo || w->row_bytes != rb || w->expert_bytes != rb * static_cast<size_t>(ff))
            throw std::logic_error("Qwen4 mixed MoE gate/up weight does not match its layout");
    }
    visit_type(gate.type, [&](auto tag) {
        launch_mixed_gu_stage_gate<decltype(tag)::value>(q, gate.ptr, X, exp_ids, act_out, M, top_k, ff, K,
                                                         exp_lo, exp_hi, gate.row_bytes, gate.expert_bytes);
    });
    visit_type(up.type, [&](auto tag) {
        launch_mixed_gu_stage_up_silu<decltype(tag)::value>(q, up.ptr, X, exp_ids, act_out, M, top_k, ff, K,
                                                            exp_lo, exp_hi, up.row_bytes, up.expert_bytes);
    });
}

} // namespace qwen4_mixed_gu

inline bool qwen4_shexp_dpas_eligible(QualityMode mode, bool enabled, bool wide, int m, int e,
                                      bool has_shexp, bool fused, const DevWeight& gu, const DevWeight& down) {
    return mode != QualityMode::Lossless && enabled && !wide && m >= 5 && m <= 8 && e == 2048 &&
           has_shexp && fused && gu.type == GGML_XEBIT4 && down.type == GGML_XEBIT4 &&
           gu.ptr && down.ptr && gu.K == e && down.N == e &&
           (down.K == 128 || down.K == 256 || down.K == 512) && gu.N == 2 * down.K;
}

// Wave-8Y diagnostic, off by default (B70_MOE_ROUTE_STATS=1): in verify or plain wide XeBit4, copy each MoE layer's
// ids to the host (one sync per layer; never for speed runs) and count, per width M, the (row, expert) pairs
// and how many distinct experts they name. Printed to stderr (cumulative) every 2000 layer-steps and at exit. Used to
// size an expert-shared verify kernel.
namespace w8y_route_stats {
inline constexpr int max_rows = 64;
struct Stats {
    uint64_t layers[max_rows + 1] = {}, pairs[max_rows + 1] = {}, distinct[max_rows + 1] = {}, total = 0;
    ~Stats() { print(); }
    void print() const {
        for (int m = 2; m <= max_rows; ++m) {
            if (!layers[m]) continue;
            std::fprintf(stderr, "[B70_MOE_ROUTE_STATS] M=%d layer-steps=%llu pairs=%llu distinct=%llu (%.3f of pairs)\n", m,
                         static_cast<unsigned long long>(layers[m]), static_cast<unsigned long long>(pairs[m]),
                         static_cast<unsigned long long>(distinct[m]),
                         static_cast<double>(distinct[m]) / static_cast<double>(pairs[m]));
        }
    }
};
inline Stats& stats() {
    static Stats s;
    return s;
}
inline bool on() {
    static const bool v = env_flag("B70_MOE_ROUTE_STATS", false);
    return v;
}
inline void add(const std::vector<int32_t>& ids, int M, int top_k) {
    const int mi = std::min(M, max_rows);
    std::vector<int32_t> u(ids);
    std::sort(u.begin(), u.end());
    Stats& s = stats();
    s.layers[mi] += 1;
    s.pairs[mi] += static_cast<uint64_t>(M) * static_cast<uint64_t>(top_k);
    s.distinct[mi] += static_cast<uint64_t>(std::unique(u.begin(), u.end()) - u.begin());
    if (++s.total % 2000 == 0) s.print();  // cumulative; the last print before exit is the full count
}
} // namespace w8y_route_stats

// ---- R3 PLE VRAM (begin) ----
// Opt-in VRAM-resident PLE row store: --ple-vram / B70_PLE_VRAM=1 (all heads or NVMe fallback) or
// B70_PLE_VRAM=partial (as many whole heads as fit; the rest stay on NVMe). Default off: 1x behaviour and VRAM use
// are unchanged. The table's rows are uploaded once, byte for byte (GGUF BF16/IQ4_NL, XeBit4 INT8+BF16 bin or
// sharded BF16 safetensors), as segments sharded over the TP ranks by whole PLE head (each head is one contiguous
// row range). A lookup gathers the needed raw rows on the owner card with one small kernel on a side queue, copies
// them back (D2H, pageable) and runs the SAME host dequant_row() as the NVMe path into ple_host_buf, so the
// embedding uploaded to every rank is bit-identical to the NVMe path by construction for every table format.
// The table is never IPC-exported (an exported allocation holds host RAM 1:1); no malloc_host, no mlock.
enum class PleVramMode : int { Off = 0, Full = 1, Partial = 2 };

inline PleVramMode ple_vram_mode_from_env() {
    const char* v = std::getenv("B70_PLE_VRAM");
    if (!v || !*v) return PleVramMode::Off;
    std::string s(v);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "partial" || s == "2") return PleVramMode::Partial;
    if (s == "1" || s == "on" || s == "true" || s == "yes" || s == "full") return PleVramMode::Full;
    if (s != "0" && s != "off" && s != "false" && s != "no") {
        std::fprintf(stderr, "[qwen4] B70_PLE_VRAM=%s not understood (1|full|partial|0); --ple-vram stays off\n", v);
    }
    return PleVramMode::Off;
}

inline constexpr uint32_t PLE_VRAM_LOCAL_BITS = 24;               // row index inside a segment (< 16.7M rows)
inline constexpr int PLE_VRAM_MAX_SEGS_PER_RANK = 64;             // segment index in the top bits of a 32-bit code
static_assert((static_cast<uint64_t>(PLE_VRAM_MAX_SEGS_PER_RANK) << PLE_VRAM_LOCAL_BITS) <= (uint64_t(1) << 32));

struct PleVramSeg {
    int64_t row_lo = 0;     // [row_lo, row_hi): global table rows held by this segment
    int64_t row_hi = 0;
    int head = -1;
    int rank = -1;          // owner card (TP rank)
    int local = -1;         // index in the owner's segment table
    uint8_t* dev = nullptr; // (row_hi - row_lo) * row_bytes raw table bytes on the owner card
};

struct PleVramPlan {
    std::vector<PleVramSeg> segs;      // resident segments, sorted by row_lo
    std::vector<size_t> table_bytes;   // per rank: resident table bytes
    std::vector<size_t> need_bytes;    // per rank: table + gather scratch (0 when the rank holds nothing)
    size_t full_need_max = 0;          // per-rank need of the balanced all-heads plan (largest rank)
    int heads_total = 0;
    int heads_resident = 0;
    bool full() const noexcept { return heads_total > 0 && heads_resident == heads_total; }
};

// Gather scratch per owner card: cap_rows codes + cap_rows raw rows + the segment base table.
inline size_t ple_vram_scratch_bytes(size_t cap_rows, size_t row_bytes) {
    return cap_rows * (row_bytes + sizeof(uint32_t)) + static_cast<size_t>(PLE_VRAM_MAX_SEGS_PER_RANK) * sizeof(uint64_t);
}

// Pure host planner (no device calls; unit-tested by bench_w8s_ple_vram). Heads are assigned whole, in head order,
// each to the rank with the most remaining budget that can hold it (ties: lowest rank), which balances equal-sized
// heads round-robin. A head is split into segments of at most 2^24 rows and at most max_seg_bytes. avail[r] is the
// card's usable budget for table + scratch; a rank pays scratch only once it owns a head. full_need_max is computed
// with unlimited budgets so the fallback message can state what the full table needs per rank.
inline PleVramPlan ple_vram_plan(const std::vector<uint32_t>& head_offsets, const std::vector<uint32_t>& head_vocab,
                                 int n_heads, size_t row_bytes, int64_t n_rows, const std::vector<size_t>& avail,
                                 size_t max_seg_bytes, size_t scratch_bytes, bool retry_full = false) {
    PleVramPlan plan;
    const int tp = static_cast<int>(avail.size());
    plan.heads_total = n_heads;
    plan.table_bytes.assign(static_cast<size_t>(tp), 0u);
    plan.need_bytes.assign(static_cast<size_t>(tp), 0u);
    if (tp <= 0 || n_heads <= 0 || row_bytes == 0 || n_rows <= 0 ||
        static_cast<int>(head_offsets.size()) < n_heads || static_cast<int>(head_vocab.size()) < n_heads) {
        plan.heads_total = 0;
        return plan;
    }
    const int64_t rows_cap_bytes = static_cast<int64_t>(std::max<size_t>(max_seg_bytes / row_bytes, 1u));
    const int64_t seg_rows_max = std::min<int64_t>(int64_t(1) << PLE_VRAM_LOCAL_BITS, rows_cap_bytes);
    auto segs_of = [&](int h) -> int64_t {
        const int64_t v = static_cast<int64_t>(head_vocab[static_cast<size_t>(h)]);
        return (v + seg_rows_max - 1) / seg_rows_max;
    };
    auto head_bytes = [&](int h) -> size_t {
        return static_cast<size_t>(head_vocab[static_cast<size_t>(h)]) * row_bytes;
    };
    // Unlimited-budget balanced plan: what each rank would hold with every head resident.
    {
        std::vector<size_t> held(static_cast<size_t>(tp), 0u);
        for (int h = 0; h < n_heads; ++h) {
            int best = 0;
            for (int r = 1; r < tp; ++r) if (held[static_cast<size_t>(r)] < held[static_cast<size_t>(best)]) best = r;
            held[static_cast<size_t>(best)] += head_bytes(h);
        }
        for (int r = 0; r < tp; ++r) {
            const size_t need = held[static_cast<size_t>(r)] ? held[static_cast<size_t>(r)] + scratch_bytes : 0u;
            plan.full_need_max = std::max(plan.full_need_max, need);
        }
    }
    std::vector<int> segs_used(static_cast<size_t>(tp), 0);
    auto place = [&](int h, int best) {
        const uint64_t off = head_offsets[static_cast<size_t>(h)];
        const uint64_t vs = head_vocab[static_cast<size_t>(h)];
        const size_t hb = head_bytes(h);
        const int64_t hs = segs_of(h);
        const size_t add = hb + (plan.table_bytes[static_cast<size_t>(best)] == 0u ? scratch_bytes : 0u);
        plan.need_bytes[static_cast<size_t>(best)] += add;
        plan.table_bytes[static_cast<size_t>(best)] += hb;
        for (int64_t s = 0; s < hs; ++s) {
            PleVramSeg sg;
            sg.row_lo = static_cast<int64_t>(off) + s * seg_rows_max;
            sg.row_hi = std::min<int64_t>(sg.row_lo + seg_rows_max, static_cast<int64_t>(off + vs));
            sg.head = h;
            sg.rank = best;
            sg.local = segs_used[static_cast<size_t>(best)]++;
            plan.segs.push_back(sg);
        }
        ++plan.heads_resident;
    };
    for (int h = 0; h < n_heads; ++h) {
        const uint64_t off = head_offsets[static_cast<size_t>(h)];
        const uint64_t vs = head_vocab[static_cast<size_t>(h)];
        if (vs == 0 || off + vs > static_cast<uint64_t>(n_rows)) continue;   // invalid head stays on NVMe
        const size_t hb = head_bytes(h);
        const int hs = static_cast<int>(segs_of(h));
        int best = -1;
        size_t best_left = 0;
        for (int r = 0; r < tp; ++r) {
            const size_t a = avail[static_cast<size_t>(r)];
            const size_t used = plan.need_bytes[static_cast<size_t>(r)];
            const size_t add = hb + (plan.table_bytes[static_cast<size_t>(r)] == 0u ? scratch_bytes : 0u);
            if (used > a || add > a - used) continue;
            if (segs_used[static_cast<size_t>(r)] + hs > PLE_VRAM_MAX_SEGS_PER_RANK) continue;
            const size_t left = a - used - add;
            if (best < 0 || left > best_left) { best = r; best_left = left; }
        }
        if (best < 0) continue;
        place(h, best);
    }
    // Full mode can fall back to disk even when a legal whole-head packing exists.
    // Preserve every successful greedy plan and all partial-mode placements.
    if (retry_full && !plan.full() && n_heads <= 16 && tp >= 2 && tp <= 4 &&
        max_seg_bytes >= row_bytes) {
        std::array<int, 16> order{}, owner{};
        bool valid = true;
        for (int h = 0; h < n_heads; ++h) {
            order[h] = h;
            const uint64_t off = head_offsets[h], rows = head_vocab[h];
            if (!rows || off + rows > static_cast<uint64_t>(n_rows) ||
                rows > std::numeric_limits<size_t>::max() / row_bytes ||
                segs_of(h) > PLE_VRAM_MAX_SEGS_PER_RANK) {
                valid = false;
                break;
            }
        }
        if (valid) {
            std::sort(order.begin(), order.begin() + n_heads, [&](int a, int b) {
                return head_vocab[a] != head_vocab[b] ? head_vocab[a] > head_vocab[b] : a < b;
            });
            // An active rank pays scratch once. Deduct it before placing any head,
            // so capacity comparisons never add untrusted sizes together.
            std::array<size_t, 4> bytes_left{};
            std::array<int, 4> segments_left{};
            for (int r = 0; r < tp; ++r) {
                bytes_left[r] = avail[r] > scratch_bytes ? avail[r] - scratch_bytes : 0u;
                segments_left[r] = PLE_VRAM_MAX_SEGS_PER_RANK;
            }
            int visits_left = 8192;
            auto assign = [&](auto&& self, int depth) -> bool {
                if (depth == n_heads) return true;
                if (visits_left <= 0) return false;
                --visits_left;
                const int h = order[depth];
                const size_t bytes = head_bytes(h);
                const int segments = static_cast<int>(segs_of(h));
                for (int r = 0; r < tp; ++r) {
                    if (bytes > bytes_left[r] || segments > segments_left[r]) continue;
                    bool equivalent = false;
                    for (int prev = 0; prev < r; ++prev) {
                        if (bytes_left[r] == bytes_left[prev] && segments_left[r] == segments_left[prev]) {
                            equivalent = true;
                            break;
                        }
                    }
                    if (equivalent) continue;
                    bytes_left[r] -= bytes;
                    segments_left[r] -= segments;
                    owner[h] = r;
                    if (self(self, depth + 1)) return true;
                    bytes_left[r] += bytes;
                    segments_left[r] += segments;
                }
                return false;
            };
            if (assign(assign, 0)) {
                plan.segs.clear();
                std::fill(plan.table_bytes.begin(), plan.table_bytes.end(), 0u);
                std::fill(plan.need_bytes.begin(), plan.need_bytes.end(), 0u);
                std::fill(segs_used.begin(), segs_used.end(), 0);
                plan.heads_resident = 0;
                for (int h = 0; h < n_heads; ++h) place(h, owner[h]);
            }
        }
    }
    std::sort(plan.segs.begin(), plan.segs.end(),
              [](const PleVramSeg& a, const PleVramSeg& b) { return a.row_lo < b.row_lo; });
    return plan;
}

// Resident segment holding `row`, or nullptr (segs sorted by row_lo, disjoint).
inline const PleVramSeg* ple_vram_find(const std::vector<PleVramSeg>& segs, int64_t row) noexcept {
    auto it = std::upper_bound(segs.begin(), segs.end(), row,
                               [](int64_t v, const PleVramSeg& s) { return v < s.row_lo; });
    if (it == segs.begin()) return nullptr;
    --it;
    return (row < it->row_hi) ? &*it : nullptr;
}

inline uint32_t ple_vram_code(const PleVramSeg& s, int64_t row) noexcept {
    return (static_cast<uint32_t>(s.local) << PLE_VRAM_LOCAL_BITS) | static_cast<uint32_t>(row - s.row_lo);
}

// out[k] = raw row codes[k] in 16-bit units (every PLE row size is even: BF16 256 B, INT8+BF16 130 B, IQ4_NL 72 B).
// bases: the owner card's segment table in device memory (no dynamically indexed kernel-argument array, so no
// private memory). Pure copies: the gathered bytes equal the table bytes.
inline sycl::event launch_ple_vram_gather(sycl::queue& q, const uint64_t* bases, const uint32_t* codes, int n,
                                          uint32_t units16, uint16_t* out) {
    const size_t total = static_cast<size_t>(n) * units16;
    return q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> gid) {
        const size_t g = gid[0];
        const size_t k = g / units16;
        const size_t u = g - k * units16;
        const uint32_t code = codes[k];
        const uint16_t* src = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(bases[code >> PLE_VRAM_LOCAL_BITS]));
        out[g] = src[static_cast<size_t>(code & ((1u << PLE_VRAM_LOCAL_BITS) - 1u)) * units16 + u];
    });
}

#if defined(B70_HAS_L0_BCS_INTEROP)
struct VmmCopyWordsK {
    const uint32_t* src;
    uint32_t* dst;
    size_t n_words;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < n_words) dst[i] = src[i];
    }
};

struct VmmCopyBytesK {
    const uint8_t* src;
    uint8_t* dst;
    size_t n_bytes;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < n_bytes) dst[i] = src[i];
    }
};

// Native Level Zero VMM reservations require compute-kernel access rather than direct memcpy
// (see shared/xe2_vmm_kv.hpp); bounce through a regular sycl::malloc_device scratch buffer.
inline void vmm_copy_host_dev(sycl::queue& q, bool to_dev, void* vmm_ptr, void* host_ptr, size_t bytes,
                              uint8_t* scratch_dev, size_t scratch_bytes) {
    if (bytes == 0) return;
    if (!scratch_dev || scratch_bytes == 0) {
        throw std::logic_error("Qwen4: missing device scratch buffer for VMM host transfer");
    }
    constexpr size_t kWg = 256u;
    for (size_t off = 0; off < bytes; off += scratch_bytes) {
        const size_t chunk = std::min(scratch_bytes, bytes - off);
        uint8_t* vmm_c = static_cast<uint8_t*>(vmm_ptr) + off;
        uint8_t* host_c = static_cast<uint8_t*>(host_ptr) + off;
        const bool word_ok =
            (((reinterpret_cast<uintptr_t>(vmm_c) | reinterpret_cast<uintptr_t>(scratch_dev) | chunk) & 3u) == 0u);
        auto launch_k = [&](const uint8_t* s, uint8_t* d) {
            if (word_ok) {
                const size_t nw = chunk / 4u;
                const size_t glob = ((nw + kWg - 1u) / kWg) * kWg;
                q.parallel_for(sycl::nd_range<1>(glob, kWg),
                               VmmCopyWordsK{reinterpret_cast<const uint32_t*>(s), reinterpret_cast<uint32_t*>(d), nw});
            } else {
                const size_t glob = ((chunk + kWg - 1u) / kWg) * kWg;
                q.parallel_for(sycl::nd_range<1>(glob, kWg), VmmCopyBytesK{s, d, chunk});
            }
        };
        if (to_dev) {
            q.memcpy(scratch_dev, host_c, chunk);
            launch_k(scratch_dev, vmm_c);
        } else {
            launch_k(vmm_c, scratch_dev);
            q.memcpy(host_c, scratch_dev, chunk);
        }
    }
}
#endif
// Per owner card gather state (one per TP rank). The device pointers are allocations of that rank's DeviceContext.
struct PleVramCard {
    std::mutex mu;                    // one gather at a time per card (callers lock owners in ascending order)
    std::mutex err_mu;
    std::exception_ptr async_err;     // explicit async handler sink (prevents SYCL default-handler terminate)
    std::optional<sycl::queue> q;     // in-order side queue on the card's context (own events, not behind compute)
    uint64_t* d_bases = nullptr;      // [PLE_VRAM_MAX_SEGS_PER_RANK] segment base addresses
    uint32_t* d_codes = nullptr;      // [cap_rows] (segment << 24) | row-in-segment
    uint16_t* d_raw = nullptr;        // [cap_rows * row_bytes / 2] gathered raw rows
    size_t cap_rows = 0;
    std::vector<uint32_t> h_codes;    // pageable host staging (preallocated during activation; no malloc_host / mlock)
    std::vector<int> h_slot;
    std::vector<uint8_t> h_raw;
    bool active = false;              // the card holds at least one segment

    void check_async_err() {
        std::exception_ptr ep;
        {
            std::lock_guard<std::mutex> lk(err_mu);
            ep = async_err;
            async_err = nullptr;
        }
        if (ep) std::rethrow_exception(ep);
    }
};

// Caller holds vc.mu and has filled h_codes / h_slot in the original slot order.
inline int ple_vram_card_submit_prepared(PleVramCard& vc, size_t row_bytes) {
    const int n = static_cast<int>(vc.h_codes.size());
    if (n == 0) return 0;
    if (static_cast<size_t>(n) > vc.cap_rows) {
        throw std::logic_error("--ple-vram: gather of " + std::to_string(n) + " rows exceeds the " +
                               std::to_string(vc.cap_rows) + "-row scratch");
    }
    const size_t raw_bytes = static_cast<size_t>(n) * row_bytes;
    if (vc.h_raw.size() < raw_bytes) vc.h_raw.resize(raw_bytes);
    sycl::queue& q = *vc.q;
    q.memcpy(vc.d_codes, vc.h_codes.data(), static_cast<size_t>(n) * sizeof(uint32_t));
    launch_ple_vram_gather(q, vc.d_bases, vc.d_codes, n, static_cast<uint32_t>(row_bytes / 2u), vc.d_raw);
    q.memcpy(vc.h_raw.data(), vc.d_raw, raw_bytes);
    return n;
}

// Caller holds vc.mu. Enqueue on the card's side queue the gather of every slot i in [i0, i1) whose row is
// resident on card `owner`: codes H2D, gather kernel, raw rows D2H. Returns the row count (0: nothing enqueued).
inline int ple_vram_card_submit(PleVramCard& vc, const std::vector<PleVramSeg>& segs, const int32_t* rows,
                                int i0, int i1, int owner, size_t row_bytes) {
    vc.h_codes.clear();
    vc.h_slot.clear();
    for (int i = i0; i < i1; ++i) {
        const PleVramSeg* s = ple_vram_find(segs, rows[i]);
        if (!s || s->rank != owner) continue;
        vc.h_codes.push_back(ple_vram_code(*s, rows[i]));
        vc.h_slot.push_back(i);
    }
    return ple_vram_card_submit_prepared(vc, row_bytes);
}

// Caller holds vc.mu. Wait for the card's n gathered rows and dequantize them into host_buf (slot i at
// i * head_dim) with the NVMe path's own dequant_row() and ple_scale, so the floats are bit-identical.
inline void ple_vram_card_finish(PleVramCard& vc, int n, size_t row_bytes, uint32_t type, int head_dim, float scale,
                                 float* host_buf) {
    vc.q->wait_and_throw();   // in-order: codes H2D -> gather -> raw D2H all complete
    vc.check_async_err();
    for (int k = 0; k < n; ++k) {
        float* dst = host_buf + static_cast<size_t>(vc.h_slot[static_cast<size_t>(k)]) * static_cast<size_t>(head_dim);
        dequant_row(type, vc.h_raw.data() + static_cast<size_t>(k) * row_bytes, dst, head_dim);
        if (scale != 1.0f) {
            for (int d = 0; d < head_dim; ++d) dst[d] *= scale;
        }
    }
}

#if defined(__linux__)
// One contiguous file run of table rows: rows [row, row + rows) live at mf[foff ...).
struct PleVramRun {
    const MappedFile* mf = nullptr;
    uint64_t foff = 0;
    int64_t rows = 0;
};

// Upload every segment byte for byte: pread runs of <= 16 MiB (resolve(row, max_rows) never crosses a file) into
// two pageable stages, H2D on the owner card's side queue (queue_of(rank)) while the next run is read, and drop each
// run's page cache once read so the host page cache does not grow.
template <class QueueOf, class Resolve>
inline void ple_vram_upload(const std::vector<PleVramSeg>& segs, size_t row_bytes, QueueOf&& queue_of, Resolve&& resolve) {
    const int64_t run_rows_max = static_cast<int64_t>(std::max<size_t>((size_t(16) << 20) / row_bytes, 1u));
    std::vector<uint8_t> stage[2] = {std::vector<uint8_t>(static_cast<size_t>(run_rows_max) * row_bytes),
                                     std::vector<uint8_t>(static_cast<size_t>(run_rows_max) * row_bytes)};
    sycl::event ev[2];
    bool busy[2] = {false, false};
    int k = 0;
    try {
        for (const PleVramSeg& s : segs) {
            sycl::queue& q = queue_of(s.rank);
            int64_t row = s.row_lo;
            while (row < s.row_hi) {
                const PleVramRun run = resolve(row, std::min<int64_t>(s.row_hi - row, run_rows_max));
                if (!run.mf || run.mf->fd < 0 || run.rows <= 0) throw std::runtime_error("PLE table file unavailable for pread");
                const int b = k & 1;
                if (busy[b]) { ev[b].wait_and_throw(); busy[b] = false; }
                const size_t nbytes = static_cast<size_t>(run.rows) * row_bytes;
                run.mf->read_at(stage[b].data(), nbytes, run.foff);
                (void)::posix_fadvise(run.mf->fd, static_cast<off_t>(run.foff), static_cast<off_t>(nbytes), POSIX_FADV_DONTNEED);
                ev[b] = q.memcpy(s.dev + static_cast<size_t>(row - s.row_lo) * row_bytes, stage[b].data(), nbytes);
                busy[b] = true;
                row += run.rows;
                ++k;
            }
        }
        for (int b = 0; b < 2; ++b) if (busy[b]) { ev[b].wait_and_throw(); busy[b] = false; }
    } catch (...) {
        for (int b = 0; b < 2; ++b) if (busy[b]) { try { ev[b].wait(); } catch (...) {} }   // stages outlive copies
        throw;
    }
}
#endif
// ---- R3 PLE VRAM (end) ----

// K1 phase 2: a request refused before anything has changed. It stays inside this TU: see kQwen4ActiveSliceText and `refused` in
// qwen4_wide_cache_api.hpp.
struct Qwen4PrefillSliceRefused : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

class Qwen4Graph final : public ModelGraph {
public:
    static constexpr int MAX_PREFILL_CHUNK = 256;
    static constexpr int MAX_PREFILL_CHUNK_MB_TP = 512;       // default TP micro-batch (B70_TP_PIPE_MB_CAP)
    static constexpr int MAX_PREFILL_CHUNK_MB_TP_CAP = 1024;  // clamp ceiling; every mb scratch scales with prefill_mb_cap
    static constexpr int MAX_PREFILL_CHUNK_TP = 2048;
    static constexpr int MAX_PREFILL_CHUNK_1X = 2048;
    static constexpr int MAX_MTP_DRAFT = 7;
    static constexpr int MAX_WIDE_MTP_DRAFT = 3;
    static constexpr int MAX_WIDE_MTP_SLOTS = 8;
    static constexpr int MAX_LOGIT_BATCH = MAX_MTP_DRAFT + 1;
    static constexpr int MV_MAX = MAX_MTP_DRAFT + 1;  // max verify rows (anchor + 7 drafts) = DC-GDN replay slice rows
    static constexpr int kDecodeWireMaxRows = MV_MAX;  // Wave-8G BF16 decode wire: collectives of M <= 8 rows
    static_assert(MV_MAX == qdf2::B, "DFlash-2 block size must equal the verify row cap");
    static constexpr int MAX_WIDE_SLOTS = 64;
    static_assert(MAX_WIDE_MTP_SLOTS * (1 + qdf2::MAX_DRAFT) <= MAX_WIDE_SLOTS);
    static_assert(MAX_WIDE_SLOTS <= MAX_PREFILL_CHUNK && MAX_WIDE_SLOTS <= w8y_route_stats::max_rows);
    static constexpr int RAW_RING = 1024; // minimum raw ring; dynamically sized to raw_ring_cap >= prefill_chunk_cap + kpool + MAX_MTP_DRAFT

    // The layout belongs to this rank-local allocation. Keep the original GGML type
    // for the inverse permutation; generic GEMM callers must pass the whole weight.
    struct DenseWeight : DevWeight {
        using DevWeight::operator=;
        bool dense_dpas_repacked = false;

        bool raw_q5_k() const { return type == GGML_Q5_K && !dense_dpas_repacked; }

        // Packed DPAS reads FP32 directly and never produces XMX activation scratch.
        bool leaves_reusable_input_for(const DenseWeight& next) const {
            return type == next.type && !dense_dpas_repacked;
        }
    };

    struct HCWeights {
        float* norm = nullptr;            // [hc * E]
        bool fused_down_inject = false;
        DenseWeight down_inject;            // [hc*E, hc_lr + hc] when fused
        DenseWeight down;                   // [hc*E, hc_lr] when split or head mixer
        DenseWeight inject;                 // [hc*E, hc] when split (null for head mixer)
        DenseWeight up;                     // [hc_lr, hc*E]
    };

    enum class MoeReader { Raw, Kquant, Iq3, Iq12 };
    struct MoeDpasLayout {
        MoeReader gu = MoeReader::Raw;
        MoeReader down = MoeReader::Raw;
        bool uses(MoeReader reader) const { return gu == reader || down == reader; }
    };

    struct LayerShard {
        bool is_recurrent = true;
        bool is_ple = false;
        bool is_moe = false;
        bool has_qsa = false;
        int h_heads = 0;
        int kv_heads = 0;
        int moe_e_lo = 0;
        int moe_e_hi = 0;
        int moe_ff_loc = 0;
        int moe_ep_w = 1;

        HCWeights hc_attn;
        HCWeights hc_ffn;

        // PLE weights & persistent dilated conv state (blk.1)
        DenseWeight ple_key;                // [E, hc*E]
        DenseWeight ple_value;              // [E, E]
        float* ple_norm_key = nullptr;    // [hc*E]
        float* ple_norm_query = nullptr;  // [hc*E]
        float* ple_norm_conv = nullptr;   // [hc*E]
        float* ple_conv1d = nullptr;      // [hc*E, 4]
        float* ple_conv_state = nullptr;  // [n_state_slabs, hc*E, 9] (zero-copy ring pool!)

        // QSA Full-Attention weights & caches (!is_recurrent)
        DenseWeight wq, wk, wv, wo;
        float* q_norm = nullptr;
        float* k_norm = nullptr;
        sycl::half* k_f16 = nullptr;
        sycl::half* v_f16 = nullptr;
        int8_t*     k_q8  = nullptr;
        sycl::half* k_sc  = nullptr;
        int8_t*     v_q8  = nullptr;
        sycl::half* v_sc  = nullptr;

        // QSA MQA Indexer weights & caches
        DenseWeight idx_q_proj;             // [E, idx_n_head * idx_dim]
        DenseWeight idx_k_proj;             // [E, idx_dim]
        float* idx_q_norm = nullptr;      // [idx_dim]
        float* idx_k_norm = nullptr;      // [idx_dim]
        float* idx_k_raw_ring = nullptr;  // [RAW_RING, idx_dim]
        sycl::half* idx_k_pooled = nullptr; // [max_blocks, idx_dim]

        // Gated DeltaNet weights & persistent states (is_recurrent)
        bool fused_qkv_z = false;
        DenseWeight wqkv_z;                 // [E, conv_dim_loc + v_dim_loc] when fused
        DenseWeight wqkv;                   // [E, conv_dim_loc] when split
        DenseWeight wgate_z;                // [E, v_dim_loc] when split
        bool fused_ba = false;
        DenseWeight w_ba;                   // [E, 2 * hv_local] (beta then alpha) when fused
        DenseWeight w_beta;                 // [E, hv_local] when split
        DenseWeight w_alpha;                // [E, hv_local] when split
        DenseWeight ssm_out;                // [v_dim_loc, E]
        float* ssm_conv1d  = nullptr;     // [conv_dim_loc, 4]
        float* ssm_a       = nullptr;     // [hv_local]
        float* ssm_dt_bias = nullptr;     // [hv_local]
        float* ssm_norm    = nullptr;     // [S]
        int rec_idx        = -1;          // 0..n_rec_layers-1 for recurrent layers
        float* conv_state  = nullptr;     // layer slice base inside d_conv_state_slab (slab 0)

        // Dense SwiGLU FFN fallback (when !is_moe)
        DenseWeight wgate, wup, wdown;

        // MoE FFN (256x8 routed + sigmoid-gated shared expert)
        DenseWeight w_router;
        bool fused_moe_gu = false;
        MoeDpasLayout moe_layout;
        DevWeight w_gate_exps;
        DevWeight w_up_exps;
        DevWeight w_down_exps;
        bool has_shexp = false;
        bool fused_shexp_gu = false;
        DenseWeight w_gate_shexp;
        DenseWeight w_up_shexp;
        DenseWeight w_down_shexp;
        float* w_gate_inp_shexp = nullptr;

        // MTP extra weights (blk.40 only)
        bool mtp_split_eh = false;
        DenseWeight mtp_eh_proj;            // [2*E, E] (GGUF fused)
        DenseWeight mtp_fc_emb;             // [E, E] (HF split)
        DenseWeight mtp_fc_hid;             // [E, E] (HF split)
        float* mtp_enorm = nullptr;       // [E]
        float* mtp_hnorm = nullptr;       // [hc*E]
        HCWeights mtp_hc_head;
    };

    // One in-order compute queue reuses this allocation for every layer and eight-row slice.
    struct KquantMoeStorage {
        static constexpr int rows = 8, slots = rows * 8, emb = 2048, max_ff = 512;
        // On IQ3/mixed ranks the lookup tables occupy the original PackX buffer.
        // PackX uses the down slots until GU finishes, before DN writes those slots.
        // K-quant-only ranks retain Wave-15J's buffer addresses and allocation size.
        union {
            alignas(16) float slot_out[slots * emb];
            sycl::half iq3_px[rows * emb];
            int32_t grouped_meta[slots * emb];
        };
        struct Iq3Grids {
            uint32_t s[iq3_moe_dpas::iq3s_hf.size()];
            uint32_t xxs[iq3_moe_dpas::iq3xxs_hf.size()];
        };
        union {
            sycl::half px[rows * emb];
            Iq3Grids grids;
        };
        static_assert(sizeof(Iq3Grids) <= sizeof(px));
        float sx[rows * (emb / 32)];
        struct Iq12Grids {
            uint32_t s[iq12_moe_dpas::iq2s_hf.size()];
            uint32_t xs[iq12_moe_dpas::iq2xs_hf.size()];
            uint32_t xxs[iq12_moe_dpas::iq2xxs_hf.size()];
            uint32_t m[iq12_moe_dpas::iq1m_hf.size()];
        };
        // With IQ12 tables resident, paired GU/Down share the ordinary MoE activation
        // buffer as FP16. Down-only reads that buffer as FP32 and skips the FP16 writer.
        union {
            sycl::half act[slots * max_ff];
            Iq12Grids iq12;
        };
        static_assert(sizeof(Iq12Grids) <= sizeof(act));
        int32_t experts[slots], counts[slots], tokens[slots * rows], slot_ids[slots * rows], unique;

        // Grouped prefill and M8 slot reduction run at different times on the rank's
        // in-order queue. Leave IQ lookup tables resident when banks differ by layer.
        static MoeGroupPlan grouped_plan(KquantMoeStorage* s, int pairs, int lo, int hi) {
            MoeGroupPlan plan;
            plan.m_tile = rows;
            plan.total_pairs = pairs;
            plan.max_tiles = moe_max_tiles_bound(pairs, rows, lo, hi);
            const size_t ts = (size_t(plan.max_tiles) + 15) & ~size_t(15);
            const size_t ps = (size_t(pairs) + 15) & ~size_t(15);
            if (16 + 3 * (ts + ps) > slots * emb)
                throw std::length_error("Qwen4 grouped MoE plan exceeds rank scratch");
            plan.d_num_tiles = s->grouped_meta;
            plan.d_tile_exp = plan.d_num_tiles + 16;
            plan.d_tile_start = plan.d_tile_exp + ts;
            plan.d_tile_len = plan.d_tile_start + ts;
            plan.d_sorted_tok = plan.d_tile_len + ts;
            plan.d_sorted_slot = plan.d_sorted_tok + ps;
            plan.d_slot_to_pos = plan.d_sorted_slot + ps;
            return plan;
        }

        static iq3_moe_dpas::MoeIq3ScratchM8 view(KquantMoeStorage* s, bool iq3, sycl::half* external_act) {
            kquant_moe_dpas::MoeDpasScratchM8 ws{
                .d_n_unique = &s->unique, .d_u_exp = s->experts, .d_u_cnt = s->counts,
                .d_u_tok = s->tokens, .d_u_slot = s->slot_ids, .d_px = iq3 ? s->iq3_px : s->px,
                .d_sx_t = s->sx, .d_act_hf = external_act ? external_act : s->act,
                .d_down_slot = s->slot_out};
            return {ws, iq3 ? s->grids.s : nullptr, iq3 ? s->grids.xxs : nullptr};
        }
    };

    struct RankState {
#if defined(B70_HAS_L0_BCS_INTEROP)
        std::unique_ptr<VmmKvPool> vmm_kv;
        int vmm_slots_per_buffer = 1;
        // Largest safe exclusive token position across every K/V buffer for each sequence.
        std::array<int, MAX_WIDE_SLOTS> vmm_slot_committed{};
#endif
        GdnXmxWorkspace gdn_xmx_ws;  // chunk records of the S = 128 XMX GDN prefill, grown on first use
        unsigned reducer_phase = 0; // Both host reducers rendezvous before a phase can be used again.
        DevWeight tok_embd;
        DenseWeight lm_head;                // vocab-sharded [E, v_count]
        int v_start = 0;
        int v_count = 0;
        DenseWeight mtp_lm_head_short;      // compact MTP draft shortlist [E, mtp_v_count] (when enabled)
        int32_t* d_shortlist_map = nullptr; // [mtp_v_count] local shortlist idx -> global vocab token ID
        int mtp_v_start = 0;
        int mtp_v_count = 0;
        HCWeights hc_head;                // output_hc_{norm,down,up}
        std::vector<LayerShard> layers;   // size = n_layers (trunk + optional MTP blk.40)

        int32_t* d_tokens = nullptr;
        int32_t* d_slots = nullptr;          // [MAX_WIDE_SLOTS]
        int32_t* d_pos = nullptr;            // [MAX_WIDE_SLOTS]
        uint32_t* d_argmax_buf = nullptr;    // contiguous [ids[logit_batch_cap], vals[logit_batch_cap]] for 1-memcpy D2H
        int32_t* d_argmax_ids = nullptr;     // alias into d_argmax_buf[0..logit_batch_cap-1]
        float*   d_argmax_vals = nullptr;    // alias into d_argmax_buf[logit_batch_cap..2*logit_batch_cap-1]
        int32_t* d_argmax_tmp_ids = nullptr; // [logit_batch_cap * B70_ARGMAX_PARTS]
        float*   d_argmax_tmp_vals = nullptr;// [logit_batch_cap * B70_ARGMAX_PARTS]
        float*   d_argmax_tmp_sums = nullptr;// [B70_ARGMAX_PARTS] (exact softmax sum_exp for MTP draft)
        uint32_t* d_draft_prob = nullptr;    // [4]: packed (best_id, max_logit, sum_exp, pad) for 12B single-D2H!
        float* d_emb = nullptr;           // [prefill_chunk_cap, E]
        float* d_res_hc = nullptr;        // [prefill_chunk_cap, hc_dim]
        float* d_hc_xn = nullptr;         // [prefill_chunk_cap, hc_dim]
        float* d_hc_lo_inj = nullptr;     // [prefill_mb_cap, hc_lr + hc]
        float* d_hc_lo = nullptr;         // [prefill_mb_cap, hc_lr]
        bool hc_dpas_ready = false;       // rank queue and model match the M=5..8 kernels
        uint32_t* d_hc_dpas_cnt = nullptr; // one arrival counter per 16 output columns
        float* d_hc_dpas_part = nullptr;   // [column tile, K split, 8 rows, 16 columns]
        float* d_hc_inject = nullptr;     // [prefill_chunk_cap, hc]
        float* d_hc_gate = nullptr;       // [prefill_mb_cap, hc_dim]
        float* d_cur = nullptr;           // [prefill_mb_cap, E]
        float* d_partial = nullptr;       // [prefill_chunk_cap, E] (with Wave-8K P2P: always p2p_partial.cur())
        // Wave-8K direct GPU P2P allreduce: two [prefill_chunk_cap, E] phases in one allocation (tp > 1 and B70_TP_P2P);
        // every P2P allreduce flips it on all ranks together, so NEVER cache d_partial across an allreduce.
        TpP2pDoubleBuffer p2p_partial;
        uint8_t* d_partial_q16 = nullptr; // [tp_q16_bytes(prefill_chunk_cap * E) + padding]
        uint16_t* d_wire_bf16 = nullptr;  // Wave-8G BF16 decode wire [kDecodeWireMaxRows * E] (tp > 1 only)

        // PLE scratch
        float* d_ple_emb = nullptr;       // [prefill_chunk_cap, ple_emb_dim]
        float* d_ple_key = nullptr;       // [prefill_mb_cap, hc_dim]
        float* d_ple_val = nullptr;       // [prefill_mb_cap, E]
        float* d_ple_gated = nullptr;     // [prefill_mb_cap, hc_dim]
        float* d_ple_norm = nullptr;      // [prefill_mb_cap, hc_dim]

        // Vision-only position scratch. Block starts survive chunk boundaries for indexer pooling.
        int32_t* d_mrope_pos = nullptr;       // [4][prefill_chunk_cap]
        sycl::float2* d_mrope_cs_sn = nullptr; // [prefill_chunk_cap][rope_dim/2]
        int32_t* d_mrope_block_pos = nullptr; // [ceil(max_ctx/kpool)][4]

        // QSA & Indexer scratch
        float* d_qfull = nullptr;
        size_t qfull_scratch_floats = 0;
        float* d_q = nullptr;
        float* d_qgate = nullptr;
        float* d_k = nullptr;
        float* d_v = nullptr;
        float* d_attn = nullptr;
        float* d_wide_qsa_part = nullptr; // DeviceContext owns and frees this after queue drain.
        int wide_max_len = 0;
        float* d_idx_q = nullptr;         // [prefill_mb_cap, idx_n_head * idx_dim]
        float* d_idx_k_raw = nullptr;     // [prefill_mb_cap, idx_dim]
        float* d_idx_scores = nullptr;    // [prefill_mb_cap, max_blocks] (only when max_ctx > top_k)
        int32_t* d_top_blocks = nullptr;  // [prefill_mb_cap, n_top_pool]
        int qsa_sel_reuse_nv = -1;  // Wave-16L: visible blocks of the MTP draft selection in d_top_blocks row 0 (-1 = none)

        // GDN scratch
        float* d_qkvz = nullptr;          // [prefill_mb_cap, conv_dim_loc + v_dim_loc]
        float* d_ba_raw = nullptr;        // [prefill_mb_cap, 2 * hv_local]
        float* d_beta = nullptr;
        float* d_g = nullptr;
        float* d_gdn_q = nullptr;
        float* d_gdn_k = nullptr;
        float* d_gdn_v = nullptr;
        float* d_gdn_out = nullptr;
        float* d_gdn_norm = nullptr;

        // FFN / MoE scratch
        float* d_gate = nullptr;
        float* d_up = nullptr;
        float* d_act = nullptr;
        float* d_shexp_out = nullptr;
        float* d_router_logits = nullptr;
        int32_t* d_exp_ids = nullptr;
        float* d_exp_wts = nullptr;
        float* d_moe_act = nullptr;
        KquantMoeStorage* kquant_moe_storage = nullptr;
        bool has_iq3_moe_grids = false;
        bool has_iq12_moe_grids = false;

        // LM head & MTP scratch
        float* d_logits = nullptr;        // [MAX_LOGIT_BATCH, v_count]
        float* d_last_h = nullptr;        // [hc_dim]
        float* d_wide_mtp_h = nullptr;   // committed trunk hidden per slot; row 0 aliases d_last_h
        float* d_mtp_h_in = nullptr;      // [MAX_PREFILL_CHUNK, hc_dim]
        float* d_mtp_eh_cat = nullptr;    // [MAX_PREFILL_CHUNK * hc, 2 * E]
        float* d_mtp_res_hc = nullptr;    // [MAX_PREFILL_CHUNK, hc_dim]

        // Contiguous per-rank GDN recurrent state pools [state_slabs, n_rec_layers, ...]
        // Each slot owns a contiguous ring sized at startup.
        float* d_conv_state_slab = nullptr; // [state_slabs, n_rec_layers, conv_dim_loc, 3]
        float* d_ssm_state_slab  = nullptr; // [wide_slots * n_ssm_slabs, n_rec_layers, hv_local, S, S]
        float* d_gdn_replay_buf  = nullptr; // [n_rec_layers, gdn_replay_rows * (2*qk_dim + v_dim_loc + 2*hv_local)] (DC-GDN / lazy-M2 replay)
        int active_conv_slab = 0;
        int active_ssm_slab  = 0;
        int active_ple_slab  = 0;
        bool dc_used = false;               // last save_snaps verify took the DC-GDN (or legacy lazy-M2) path
        // Wave-8I DDTree verify (DFlash-2 + DC-GDN only). tree_active is set by decode_step_dflash on this rank's
        // thread for the duration of one branching verify pass (DdTreeVerifyGuard) and read by the layer code.
        float* d_gdn_tree_S = nullptr;          // [kDdTreeSlots][hv_local * S * S] GDN state save slots
        // Wave-8X fused GDN step: this rank's validated head plan (built once at init; not fusable -> unfused chain, so
        // a launch does no head census and no allocation) and the per-(row, K head) arrival counters that elect the one
        // work-group writing that K head's Q/K conv state (zero between launches; reset() clears them).
        ::b70::gdn_fused::Plan gdn_fused_plan{};
        uint32_t* d_gdn_qk_arrive = nullptr;    // [wide_slots][hk_local] (chain launches use row 0)
        size_t gdn_qk_arrive_n = 0;             // counters allocated
        sycl::half* d_idx_tree_pooled = nullptr; // [kDdTreeRows][idx_dim] per-row pooled indexer blocks
        bool tree_active = false;
        DdTreePlan tree{};
    };

    // Lightweight persistent CPU helper pool for async overlapped PLE gather/dequant (0.0% idle CPU).
    struct PLEAsyncPool {
        static constexpr int MAX_BG = 16;
        struct alignas(64) Slot {
            std::atomic<uint64_t> req_seq{0};
            std::atomic<uint64_t> done_seq{0};
            std::atomic<bool> parked{false};
            std::atomic<bool> stop{false};
            std::mutex mtx;
            std::condition_variable cv;
            void (*fn)(void*, int, int) = nullptr;
            void* ctx = nullptr;
            int idx = 0;
            int count = 1;
            std::exception_ptr err;
            std::thread thr;
        };

        std::array<std::unique_ptr<Slot>, MAX_BG> slots{};
        int n_bg = 0;
        int active_bg = 0;
        bool async_inflight = false;

        PLEAsyncPool() = default;
        ~PLEAsyncPool() { shutdown(); }
        PLEAsyncPool(const PLEAsyncPool&) = delete;
        PLEAsyncPool& operator=(const PLEAsyncPool&) = delete;

        void init(int bg_threads, const std::vector<int>& pin_cpus = {}) {
            shutdown();
            n_bg = std::max(0, std::min(bg_threads, MAX_BG));
            for (int w = 0; w < n_bg; ++w) {
                auto s = std::make_unique<Slot>();
                Slot* sp = s.get();
                const int target_cpu = (w < static_cast<int>(pin_cpus.size())) ? pin_cpus[static_cast<size_t>(w)] : -1;
                s->thr = std::thread([sp, target_cpu]() {
                    if (target_cpu >= 0) (void)tp_pin_current_thread_to_cpu(target_cpu);
                    uint64_t seen = 0;
                    for (;;) {
                        uint32_t spins = 0;
                        uint64_t cur = sp->req_seq.load(std::memory_order_acquire);
                        while (cur == seen) {
                            if (sp->stop.load(std::memory_order_acquire)) return;
                            if (spins < TP_SPIN_WORKER_ITERS) {
                                ++spins;
                                tp_cpu_pause();
                            } else {
                                std::unique_lock<std::mutex> lk(sp->mtx);
                                sp->parked.store(true, std::memory_order_seq_cst);
                                cur = sp->req_seq.load(std::memory_order_seq_cst);
                                if (cur != seen || sp->stop.load(std::memory_order_seq_cst)) {
                                    sp->parked.store(false, std::memory_order_relaxed);
                                    break;
                                }
                                sp->cv.wait(lk, [sp, seen]() {
                                    return sp->stop.load(std::memory_order_acquire) ||
                                           sp->req_seq.load(std::memory_order_acquire) != seen;
                                });
                                sp->parked.store(false, std::memory_order_relaxed);
                            }
                            cur = sp->req_seq.load(std::memory_order_acquire);
                        }
                        if (sp->stop.load(std::memory_order_acquire) && cur == seen) return;
                        sp->err = nullptr;
                        try {
                            sp->fn(sp->ctx, sp->idx, sp->count);
                        } catch (...) {
                            sp->err = std::current_exception();
                        }
                        seen = cur;
                        sp->done_seq.store(cur, std::memory_order_release);
                    }
                });
                slots[w] = std::move(s);
            }
        }

        void shutdown() noexcept {
            try { wait_async(); } catch (...) {}
            for (int w = 0; w < n_bg; ++w) {
                if (!slots[w]) continue;
                {
                    std::lock_guard<std::mutex> lk(slots[w]->mtx);
                    slots[w]->stop.store(true, std::memory_order_seq_cst);
                }
                slots[w]->cv.notify_one();
                if (slots[w]->thr.joinable()) slots[w]->thr.join();
                slots[w].reset();
            }
            n_bg = 0;
            active_bg = 0;
            async_inflight = false;
        }

        void dispatch_bg(void (*fn)(void*, int, int), void* ctx, int n_use, int idx_offset, int total_parts) {
            for (int w = 0; w < n_use; ++w) {
                Slot* sp = slots[w].get();
                sp->fn = fn;
                sp->ctx = ctx;
                sp->idx = idx_offset + w;
                sp->count = total_parts;
                const uint64_t next = sp->req_seq.load(std::memory_order_relaxed) + 1ull;
                sp->req_seq.store(next, std::memory_order_seq_cst);
                if (sp->parked.load(std::memory_order_seq_cst)) {
                    std::lock_guard<std::mutex> lk(sp->mtx);
                    sp->cv.notify_one();
                }
            }
        }

        void wait_bg(int n_use) {
            std::exception_ptr first_err;
            for (int w = 0; w < n_use; ++w) {
                Slot* sp = slots[w].get();
                const uint64_t target = sp->req_seq.load(std::memory_order_relaxed);
                uint32_t spins = 0;
                while (sp->done_seq.load(std::memory_order_acquire) != target) {
                    tp_spin_pause_n(spins, TP_SPIN_WORKER_ITERS);
                }
                if (sp->err && !first_err) first_err = sp->err;
                sp->err = nullptr;
            }
            if (first_err) std::rethrow_exception(first_err);
        }

        // Fire-and-forget on background threads ONLY (main thread continues enqueuing GPU kernels immediately!)
        void start_async(void (*fn)(void*, int, int), void* ctx, int max_threads) {
            if (async_inflight) wait_async();
            if (n_bg <= 0) {
                fn(ctx, 0, 1);
                return;
            }
            active_bg = std::max(1, std::min(n_bg, max_threads));
            dispatch_bg(fn, ctx, active_bg, 0, active_bg);
            async_inflight = true;
        }

        bool is_done() const noexcept {
            if (!async_inflight) return true;
            for (int w = 0; w < active_bg; ++w) {
                const Slot* sp = slots[w].get();
                const uint64_t target = sp->req_seq.load(std::memory_order_relaxed);
                if (sp->done_seq.load(std::memory_order_acquire) != target) return false;
            }
            return true;
        }

        void wait_async() {
            if (!async_inflight) return;
            const int n_use = active_bg;
            active_bg = 0;
            async_inflight = false;
            wait_bg(n_use);
        }

        // Synchronous parallel run across main thread + n_bg background threads (used during Layer 0 overlap!)
        void run_sync_parallel(void (*fn)(void*, int, int), void* ctx, int max_threads) {
            if (async_inflight) wait_async();
            const int n_total = std::max(1, std::min(1 + n_bg, max_threads));
            if (n_total == 1) {
                fn(ctx, 0, 1);
                return;
            }
            const int n_use = n_total - 1;
            dispatch_bg(fn, ctx, n_use, 1, n_total);
            std::exception_ptr main_err;
            try {
                fn(ctx, 0, n_total);
            } catch (...) {
                main_err = std::current_exception();
            }
            std::exception_ptr bg_err;
            try {
                wait_bg(n_use);
            } catch (...) {
                bg_err = std::current_exception();
            }
            if (main_err) std::rethrow_exception(main_err);
            if (bg_err) std::rethrow_exception(bg_err);
        }
    };

    struct PLETaskCtx {
        Qwen4Graph* self = nullptr;
        const int32_t* rows = nullptr;
        int row_start = 0;
        int row_end = 0;
        bool do_prefetch = true;   // per-row advice on cache misses (also the fallback of a part with no pages)
        bool use_pread = false;
        bool part_pages = false;   // Wave-8J: each part first advises the deduplicated pages of its own rows

        void set(Qwen4Graph* s, const int32_t* r, int rs, int re, bool pf, bool pread_mode = false,
                 bool part_pages_mode = false) noexcept {
            self = s;
            rows = r;
            row_start = rs;
            row_end = re;
            do_prefetch = pf;
            use_pread = pread_mode;
            part_pages = part_pages_mode;
        }
    };

    // Wave-8J: the page advice of a prefill gather runs per part, inside the PLE workers. It was one global
    // dedup + sort on the calling thread BEFORE Layer 0 was enqueued (1.5 ms of idle GPU at P2048 = 32,768 rows)
    // plus a spin barrier across parts. A part preads only its own rows, so advising its own pages first keeps
    // the deep async NVMe queue the advice exists for (cold 32K rows on this host: advice + pread 39-47 ms vs
    // pread alone 310 ms at 7 threads), with no barrier.
    static void ple_task_thunk(void* raw, int part_idx, int part_cnt) {
        auto* tc = static_cast<PLETaskCtx*>(raw);
        const int n_total = tc->row_end - tc->row_start;
        if (n_total <= 0) return;
        // R3 --ple-vram: part 0 (always dispatched) gathers every VRAM-resident row of the whole range in one round
        // trip per owner card; every part still reads its own slice of the non-resident rows from NVMe.
        if (part_idx == 0 && tc->self->ple_vram_on) tc->self->ple_vram_fetch(tc->rows, tc->row_start, tc->row_end, -1);
        const int lo = tc->row_start + (n_total * part_idx) / part_cnt;
        const int hi = tc->row_start + (n_total * (part_idx + 1)) / part_cnt;
        if (hi <= lo) return;
        bool row_pf = tc->do_prefetch;
        if (tc->part_pages && tc->self->advise_ple_row_pages(tc->rows + lo, hi - lo, tc->use_pread)) row_pf = false;
        tc->self->dequant_ple_range_nvme(tc->rows, lo, hi, row_pf, tc->use_pread);
    }

    ModelConfig cfg;
    int max_ctx = 8192;
    int wide_slots = 1;
    int slot_ctx = 8192;
    int logit_batch_cap = MAX_LOGIT_BATCH;
    bool q8_kv = false;
    bool has_moe = false;
    bool has_ple = false;
    int first_ple_layer_ = -1;
    bool has_mtp = false;
    int mtp_draft = 0;
    int mtp_loaded_draft_cap = 0;
    AdaptiveMtpConfig mtp_adaptive{};
    int mtp_min_nd = 1;
    int mtp_drop_tail_min_d = 1;
    int n_state_slabs = 1;
    int state_slabs = 1;
    // Wave-8B native DFlash-2 speculative decoding (--dflash <dir> --spec k). spec_max > 0 <=> drafter attached.
    int spec_max = 0;
    int n_ssm_slabs = 1;        // SSM slabs per slot used by save_snaps verify (2 with DC-GDN, else n_state_slabs)
    bool dcgdn_on = false;      // Deferred-Commit GDN for M = 2..MV_MAX (DFlash only; B70_DCGDN=0 -> legacy ring)
    // Wave-41A: the same slab pair per wide slot (DFlash or MTP; B70_WIDE_DCGDN=0 or B70_DCGDN=0 -> legacy ring).
    bool wide_dcgdn_on = false;
    bool deferred_gdn() const noexcept { return dcgdn_on || wide_dcgdn_on; }
    std::string dflash_dir;
    std::unique_ptr<qdf2::Qwen4DFlash2> df2;
    std::vector<int> df2_tap_of_layer;   // per trunk layer: tap slot 0..4 or -1
    int prefill_future_tokens = 0;       // #134: guaranteed remaining prompt tokens after current chunk (0 VRAM skip)
    struct Df2Slot {
        int valid_from = 0;          // earliest guaranteed populated row after a #134 prefill skip
        int keep_from = 0;           // first prompt row needed at decode start
        float acc_ewma = 4.0f;
        float yield = qdf2::kDf2YieldInit;
        bool widened = false;
        qdf2::Df2WidenTracker widen{};
        size_t scanned = 0;

        void observe(int accepted) noexcept {
            yield = qdf2::lookup_ewma(yield, static_cast<float>(accepted));
            acc_ewma = 0.70f * acc_ewma + 0.30f * static_cast<float>(accepted);
        }
    };
    std::array<Df2Slot, MAX_WIDE_MTP_SLOTS> df2_slots{};
    std::array<int, MAX_WIDE_MTP_SLOTS> next_prefill_end{}; // consumed at restart or first WC after WR
    bool df2_stats = false;
    float df2_pmin = 0.0f;
    long long df2_steps = 0, df2_drafted = 0, df2_accepted = 0, df2_emitted = 0;
    long long df2_tot_steps = 0, df2_tot_drafted = 0, df2_tot_accepted = 0, df2_tot_emitted = 0;
    std::array<long long, qdf2::MAX_DRAFT> df2_slot_drafted{};    // per draft slot: times drafted / accepted
    std::array<long long, qdf2::MAX_DRAFT> df2_slot_accepted{};
    std::vector<qdf2::Cand> df2_host_cands;   // [2 phases][num_slots * MAX_DRAFT][tp][TOPK] per-rank top-16 for the exact merge
    std::array<qdf2::WalkResult, 2> df2_host_walk{};   // rank 0 broadcasts the selected chain or tree
    std::array<std::array<qdf2::WalkResult, MAX_WIDE_MTP_SLOTS>, 2> df2_host_batch_walk{};
    unsigned df2_phase = 0;
    // Wave-9Q batched multi-slot DFlash-2 drafter (B70_WIDE_DF2_BATCH=1 default, 0 = sequential wide_df2_draft).
    bool wide_df2_batch_on = env_flag("B70_WIDE_DF2_BATCH", true);
    // Wave-8C adaptive draft depth (B70_DF2_ADAPTIVE=1 default, 0 = fixed spec_max). An EWMA of accepted
    // drafts per step picks the depth on the host before the rank threads start, so every rank drafts the
    // same n; greedy acceptance keeps the emitted tokens those of plain decode at any depth.
    bool df2_adaptive = true;
    bool df2_fast_adapt = true;
    bool df2_tree_adapt = false;
    float df2_tree_e5 = 0.0f;
    float df2_tree_e7 = 0.0f;
    int spec_max_attached = 0;
    // Wave-8G prompt-lookup n-gram drafter (B70_LOOKUP_N, default 4; `O lookup_n <n>`, 0 = off). Lossless: its
    // drafts are verified exactly like DFlash-2 drafts. When a >= 2-token proposal exists and the lookup yield
    // EWMA is within kLookupYieldRatio of the DFlash-2 one, the step skips the drafter pass entirely.
    qdf2::PromptLookup lookup;
    qdf2::LookupShadow lk_shadow;
    float lk_yield = qdf2::kLookupYieldInit;
    long long lk_steps = 0, lk_drafted = 0, lk_accepted = 0;              // per request
    long long lk_tot_steps = 0, lk_tot_drafted = 0, lk_tot_accepted = 0;  // session
    // Wave-8H draft LM-head shortlist (B70_DF2_SHORTLIST, default auto = rows [0, 98304) U [248000, vocab) at TP = 1
    // on a full head with an exact in-place row slice; qdf2::plan_df2_shortlist). Draft-only: the verify head is
    // always the full vocab. A request widens to the full draft head for good once its prompt or output holds a
    // token outside the shortlist (scanned incrementally from slot_token_history[0] + the anchor, and on every
    // emitted token); reset() narrows it again.
    qdf2::Df2Shortlist df2_sl{};             // fixed at attach; off when unsupported
    // Wave-8I: one byte per vocab row of the MTP draft shortlist (B70_MTP_SHORTLIST ids; empty = no compact shortlist
    // head). When the drafter scores that compact head, a request that has seen any other token widens to the
    // full target head for that slot, so CJK / rare-token prompts keep full-vocab proposals.
    std::vector<uint8_t> mtp_shortlist_in_vocab;
    long long df2_sl_steps = 0, df2_sl_wide_steps = 0;   // per request: drafter passes on the shortlist / widened
    // Wave-8I DDTree (B70_DDTREE, default 1 with DC-GDN; B70_DDTREE_TEMP / B70_DDTREE_CUT; `O ddtree 0|1`): the
    // walk builds a best-first draft tree of up to n_req nodes; a step whose tree branches is verified as a tree
    // (per-row ancestor attention / conv taps / GDN state slots) and committed along the accepted path. A step
    // whose tree is a chain runs the unchanged chain verify. Lossless: the committed tokens are serial greedy's.
    bool ddtree_supported = false;           // geometry / kernel families allow an exact tree verify (attach)
    bool ddtree_on = false;
    float ddtree_temp = 1.0f;
    float ddtree_cut = 0.0f;
    long long df2_tree_steps = 0, df2_tree_branch_wins = 0, df2_tree_nodes = 0;   // per request
    long long df2_tot_tree_steps = 0, df2_tot_tree_branch_wins = 0;               // session
    // Wave-8E speed mode. speed_topk / speed_delta are the ACTIVE values read by the rank threads
    // (0 / 0.0f in lossless and balanced = every expert, exact greedy acceptance); they change only
    // between decode calls. speed_topk_cfg / speed_delta_cfg are what `O mode 2` switches to
    // (initialized at construction; an explicit `O speed_topk 0` / `O speed_delta_milli 0` zeroes them).
    // quality_mode is the label: any active pruning / relaxed acceptance makes it Speed.
    QualityMode quality_mode = QualityMode::Lossless;
    const qwen4_wide::GdnStorage gdn_storage;
    const wide_ple::RingPolicy wide_ple_ring;

    bool gdn_state_f16() const noexcept { return gdn_storage.half(quality_mode); }
    size_t ssm_bytes() const noexcept { return gdn_storage.bytes(gdn_state_f16()); }
    size_t ssm_layer_size() const noexcept { return size_t(hv_local) * S * S; }

    static_assert(sizeof(sycl::half) == 2 && sizeof(float) == 4);
    // Resolve the layer offset at use time. A cached layer pointer would
    // otherwise retain the previous format after O mode.
    float* ssm_at(float* base, size_t elems) const noexcept {
        return gdn_state_f16() ? reinterpret_cast<float*>(reinterpret_cast<sycl::half*>(base) + elems)
                               : base + elems;
    }
    float* ssm_layer(const RankState& rk, const LayerShard& lw, size_t slab = 0) const noexcept {
        return ssm_at(rk.d_ssm_state_slab, slab * ssm_snap_stride + size_t(lw.rec_idx) * ssm_layer_size());
    }

    const bool kquant_moe_enabled = env_flag("B70_KQUANT_MOE_DPAS", true);
    const bool kquant_grouped_prefill = env_flag("B70_KQUANT_MOE_GROUPED_PREFILL", true);
    const bool iq3_moe_enabled = env_flag("B70_IQ3_MOE_DPAS", true);
    const bool iq12_moe_enabled = env_flag("B70_IQ12_MOE_DPAS", true);
    const bool iquant_moe_grouped_enabled = env_flag("B70_IQUANT_MOE_GROUPED_VERIFY", true);
    const bool iquant_moe_verify_down_enabled = env_flag("B70_IQUANT_MOE_GROUPED_VERIFY_DOWN", true);
    bool moe_layout_valid = true;
    const bool dense_dpas_enabled = env_flag("B70_DENSE_KQUANT_DPAS", true);
    const bool df2_head_dpas_enabled = env_flag("B70_DF2_LM_KQUANT_DPAS", true);
    bool dense_dpas_active = false;
    bool dense_dpas_valid = true;
    const bool hc_dpas_enabled = env_flag("B70_HC_DPAS_NONLOSSLESS", true);
    const bool hc_dpas_bf16 = env_flag("B70_HC_DPAS_BF16", false);
    const bool hc_down_noatomic = !hc_dpas_bf16 && env_flag("B70_HC_DOWN_NOATOMIC", true);
    const bool hc_up_fwht_dpas = !hc_dpas_bf16 && env_flag("B70_HC_UP_FWHT_DPAS", true);
    const bool q8p_shexp_dpas_enabled = env_flag("B70_Q8P_SHEXP_DPAS_NONLOSSLESS", true);
    const bool q8p_m8_enabled = env_flag("B70_Q8P_DPAS_M8", true);
    const bool q8p_qkv_grouped_enabled = env_flag("B70_Q8P_QKV_GROUPED_M8", true);
    const bool q8p_dpas_enabled = env_flag("B70_Q8P_DPAS_NONLOSSLESS", true);
#ifdef B70_XE_LPG
    static constexpr bool wide_fast_b32 = false;
#else
    const bool wide_fast_b32 = env_flag("B70_QWEN4_WIDE_FAST_B32", true) &&
                               env_flag("B70_XMX_PREFILL", true) && env_flag("B70_MOE_XMX", true);
#endif
    // Wide grouping and one-plane HC default on together. B70_QWEN4_WIDE_HC_B32=0 keeps grouping alone.
    const bool wide_hc_b32 = wide_fast_b32 && env_flag("B70_QWEN4_WIDE_HC_B32", true);
    const bool wide_fast_ops = wide_fast_b32 && env_flag("B70_QWEN4_WIDE_FAST_OPS", true);
    // Wave-26B: GGUF (Q8_0_P / Q6_K) counterpart, Balanced / Speed only. 0 restores the previous dispatch.
    const bool wide_gguf_on = wide_fast_b32 && env_flag("B70_QWEN4_WIDE_FAST", true);
    // Wave-26D: 32-row expert tiles for K-quant MoE prefill, Balanced / Speed only. 0 restores the 8-row tiles.
#ifndef B70_XE_LPG
    const bool prefill_fast_on = env_flag("B70_QWEN4_PREFILL_FAST", true) && env_flag("B70_XMX_PREFILL", true) &&
                                 env_flag("B70_MOE_XMX", true);
    // Wave-26N: INT8 DPAS for those tiles (Q4_K / Q5_K gate and up with a Q5_K down). 0 restores the FP16 kernels.
    const bool kq_int8_prefill_on = env_flag("B70_QWEN4_KQ_INT8_PREFILL", true);
    const int kq_fast_v2 = env_int("B70_QWEN4_KQ_FAST_V2", 1);   // 0: Wave-26N, 1: faster route plan, 2: also byte slots (lossy)
    // Wave-26F: the same for the fused XeBit4 experts. 0 restores launch_moe_ffn_xebit4_xmx.
    const bool xebit4_prefill_fast_on = env_flag("B70_QWEN4_XEBIT4_PREFILL_FAST", true) && env_flag("B70_XMX_PREFILL", true) &&
                                        env_flag("B70_MOE_XMX", true);
    // Wave-26Y: KqPlan (Wave-26U) also groups the routes of those tiles. Same results, bit for bit. 0 restores launch_moe_group_plan.
    const bool xebit4_plan_v2 = env_flag("B70_QWEN4_XB_PLAN_V2", true);
#endif
    const bool wide_qsa_splitk = env_flag("B70_QWEN4_WIDE_QSA_SPLITK", true);
    // Wave-8G TP decode wire request (auto: f32 in lossless, bf16 in balanced / speed); see use_bf16_wire().
    DecodeWire decode_wire_req = DecodeWire::Auto;
    bool in_prefill_chunk = false;   // Wave-8G: short/tail prefill chunks (M <= 8) stay FP32
    bool wide_state_dirty = false;   // Wave-8G: wide decode dirties slot KV/GDN state without advancing cur_pos
    const int prefill_layer_slice_ = env_int("B70_PREFILL_LAYER_SLICE", 0);   // K1 phase 2: trunk layers per WCS, <= 0 = off
    // Allocated by the first WCS that needs them and owned by devs[0].allocs: ~DeviceContext frees them after its drain, or
    // quarantines them if that fails, as it does with every other buffer.
    float* d_slice_res_stash = nullptr;     // [prefill_chunk_cap, hc_dim]: d_res_hc between two slices
    float* d_slice_xn_stash = nullptr;      // [prefill_chunk_cap, hc_dim]: d_hc_xn between two slices
    float* d_slice_conv_backup = nullptr;   // [conv_snap_stride] and [ssm_snap_stride]: the slot's GDN state at pos0 > 0
    float* d_slice_ssm_backup = nullptr;
    float* d_slice_ple_conv_backup = nullptr;   // [PLE layers, hc_dim, 9]: the slot's PLE conv states at pos0 > 0
    int speed_topk = 0;
    float speed_delta = 0.0f;
    int speed_topk_cfg = kSpeedTopKDefault;
    float speed_delta_cfg = kSpeedDeltaDefault;
    // Wave-8J: speed_topk_cfg came from the user (--speed-topk, `O speed_topk N`, a set_quality_mode topk >= 0)
    // rather than the default. Only the default yields to an active DFlash-2 drafter; see speed_topk_for().
    bool speed_topk_explicit = false;
    bool speed_topk_pending = false;  // set by mid-sequence `O dflash N`; applied on next reset()
    long long spec_relaxed_tot = 0;  // session drafts accepted by the relaxed rule (speed mode diagnostics)
    long long df2_relaxed = 0;       // per-request DFlash-2 drafts accepted by the relaxed rule
    bool use_mtp_shortlist = false;
    int mtp_shortlist_size = 0;
    bool tp_local_mtp = false;
    bool pipelined_prefill_enabled = false;
    bool tp_p2p_prefill = false;  // Wave-11A: flat full-chunk TP prefill over the direct GPU P2P allreduce
    int prefill_chunk_cap = MAX_PREFILL_CHUNK;
    int prefill_mb_cap = MAX_PREFILL_CHUNK;
    int raw_ring_cap = RAW_RING;
    bool router_bf16_enabled = true;
    int router_bf16_certified_layers = 0;
    int n_trunk = 40;
    int n_rec_layers = 0;
    size_t conv_snap_stride = 0;
    size_t ssm_snap_stride = 0;  // elements per logical slab, independent of storage width
    int gdn_replay_rows = 0;     // rows per sub-array of a layer's replay slice
    size_t gdn_replay_layer_stride = 0;
    int tp = 1;
    int cur_pos = 0;
    int mtp_pos = 0;

    int hc = 4;
    int hc_dim = 8192;
    int hc_lr = 256;

    int h_local = 0;
    int kv_local = 0;
    int ff_local = 0;
    int moe_ep_ways = 1;
    int moe_ff_ways = 1;
    int moe_ff_local = 0;
    int exp_local = 0;
    int shexp_ff = 0;
    int H_k = 16;
    int H_v = 32;
    int hk_local = 16;
    int hv_local = 32;
    int S = 128;
    int qk_dim_full = 2048;
    int qk_dim = 2048;
    int v_dim_loc = 4096;
    int conv_dim_loc = 8192;
    bool gdn_shard_qk = false;
    bool gdn_fuse_ba = true;
    const bool gdn_fused_v2 = env_flag("B70_GDN_FUSED_V2", true);
    bool gdn_fused_on = false;   // Wave-8X: B70_GDN_FUSED (default 1), read once at init

    int idx_n_head = 4;
    int idx_dim = 128;
    int kpool = 4;
    int top_k = 2048;
    int n_top_pool = 512;
    int max_blocks = 2049;
    bool qsa_can_trigger = false;

    // Lazy mmap / pread / io_uring PLE host table (GGUF single-blob OR HF sharded BF16 safetensors!)
    std::unique_ptr<MappedFile> ple_owned_file;
    std::vector<std::unique_ptr<MappedFile>> ple_sharded_files;
    PleShardedTable ple_sharded_tbl;
    bool ple_is_sharded = false;
    bool ple_shard_physical_order = false;
    const uint8_t* ple_table_ptr = nullptr;
    uint64_t ple_file_off = 0;
    uint32_t ple_table_type = GGML_IQ4_NL;
    size_t ple_row_bytes = 0;
    int64_t ple_n_rows = 0;
    int ple_head_dim = 128;
    int ple_emb_dim = 2048;
    float ple_scale = 1.0f;

    inline uint64_t ple_row_file_off(int32_t row, int& out_fidx) const {
        if (ple_is_sharded) {
            uint64_t foff = 0;
            if (!ple_sharded_tbl.resolve_row(static_cast<int64_t>(row), out_fidx, foff)) {
                throw std::out_of_range("PLE sharded row index out of range");
            }
            return foff;
        }
        out_fidx = 0;
        return ple_file_off + static_cast<uint64_t>(row) * static_cast<uint64_t>(ple_row_bytes);
    }

    inline const MappedFile* ple_file_for_idx(int fidx) const noexcept {
        if (ple_is_sharded) {
            return (fidx >= 0 && static_cast<size_t>(fidx) < ple_sharded_files.size())
                ? ple_sharded_files[static_cast<size_t>(fidx)].get()
                : nullptr;
        }
        return ple_owned_file.get();
    }

    inline const uint8_t* ple_row_mmap_ptr(int32_t row) const {
        if (ple_is_sharded) {
            int fidx = 0;
            const uint64_t foff = ple_row_file_off(row, fidx);
            const MappedFile* mf = ple_file_for_idx(fidx);
            return mf->data + static_cast<size_t>(foff);
        }
        return ple_table_ptr + static_cast<size_t>(row) * ple_row_bytes;
    }

    inline void ple_read_row_pread(int32_t row, uint8_t* dst) const {
        int fidx = 0;
        const uint64_t foff = ple_row_file_off(row, fidx);
        const MappedFile* mf = ple_file_for_idx(fidx);
        mf->read_at(dst, ple_row_bytes, foff);
    }

    // Per-rank host record [ids[cap], vals[cap], draft_vals[MV_MAX]] (Wave-8E: + MV_MAX relaxed-acceptance draft
    // logits); 576-byte (9 x 64 B cache-line) stride >= 2 * MAX_WIDE_SLOTS + MV_MAX (zero false sharing).
    static constexpr int ARGMAX_STRIDE = 2 * MAX_WIDE_SLOTS + 16;
    static_assert(ARGMAX_STRIDE >= 2 * MAX_WIDE_SLOTS + MV_MAX && (ARGMAX_STRIDE % 16) == 0,
                  "argmax host record must hold ids, vals and the draft logits on whole cache lines");
    static constexpr int DRAFT_PROB_STRIDE = 16; // 64-byte cache-line-aligned stride per rank for (id, max, sum_exp)

    // Thread-safe lock-free direct-mapped ordinary-pageable RAM cache for raw quantized PLE rows
    // (0 B VRAM, ZERO mlock/sycl::malloc_host, 0-ULP bit-exact, ~20 MiB pageable RAM for 262K rows!).
    struct PLERowCache {
        struct Meta {
            std::atomic<uint32_t> busy{0};
            std::atomic<int32_t> row_id{-1};
        };
        std::unique_ptr<Meta[]> meta;
        std::vector<uint8_t> data;
        size_t mask = 0;
        size_t stride = 0;
        size_t row_bytes = 0;
        bool enabled = false;

        void init(size_t requested_slots, size_t rb) {
            enabled = false;
            meta.reset();
            data.clear();
            if (requested_slots == 0 || rb == 0) return;
            size_t cap = 1024;
            while (cap < requested_slots && cap < (size_t(1) << 21)) cap <<= 1;
            mask = cap - 1;
            row_bytes = rb;
            stride = (rb + 7u) & ~size_t(7u);
            meta = std::make_unique<Meta[]>(cap);
            data.resize(cap * stride);
            enabled = true;
        }

        static inline size_t slot_of(int32_t row, size_t m) noexcept {
            const uint32_t h = static_cast<uint32_t>(row) * 2654435761u;
            return static_cast<size_t>(h ^ (h >> 16)) & m;
        }

        // Fast non-mutating advisory check to skip madvise(MADV_WILLNEED) syscalls on cached PLE rows
        bool likely_hit(int32_t row) const noexcept {
            if (!enabled) return false;
            const size_t idx = slot_of(row, mask);
            return meta[idx].row_id.load(std::memory_order_relaxed) == row;
        }

        bool lookup(int32_t row, uint8_t* out_raw) const noexcept {
            if (!enabled) return false;
            const size_t idx = slot_of(row, mask);
            Meta& m = meta[idx];
            if (m.busy.exchange(1u, std::memory_order_acquire) != 0u) return false;
            const bool hit = (m.row_id.load(std::memory_order_relaxed) == row);
            if (hit) {
                std::memcpy(out_raw, data.data() + idx * stride, row_bytes);
            }
            m.busy.store(0u, std::memory_order_release);
            return hit;
        }

        void insert(int32_t row, const uint8_t* in_raw) noexcept {
            if (!enabled) return;
            const size_t idx = slot_of(row, mask);
            Meta& m = meta[idx];
            if (m.busy.exchange(1u, std::memory_order_acquire) != 0u) return;
            m.row_id.store(row, std::memory_order_relaxed);
            std::memcpy(data.data() + idx * stride, in_raw, row_bytes);
            m.busy.store(0u, std::memory_order_release);
        }
    };

    using PLEUringReader = wide_ple::ReaderTypes<Qwen4Graph>::PLEUringReader;
    using PleUringGuard = wide_ple::ReaderTypes<Qwen4Graph>::PleUringGuard;

    // Host staging buffers, TPAllReduce, PLERowCache, PLEUringReader, & PLEAsyncPool MUST be declared BEFORE devs
    // so they always outlive every device queue (and ple_host_buf/ple_cache/ple_owned_file outlive ple_pool)!
    std::vector<std::vector<int32_t>> slot_token_history;
    std::array<int, MAX_WIDE_MTP_SLOTS> slot_active_slab{};   // conv / PLE ring, and the SSM ring without wide_dcgdn_on
    std::array<int, MAX_WIDE_MTP_SLOTS> slot_ssm_slab{};      // wide_dcgdn_on: 0 or 1, the slot's committed SSM slab
    std::array<bool, MAX_WIDE_MTP_SLOTS> slot_has_mtp_h{};
    const bool wide_host_cache_on = env_flag("B70_QWEN4_WIDE_HOST_CACHE", true);
    std::vector<int> slot_lcp_target;
    std::vector<size_t> slot_lcp_saved;
    std::vector<bool> slot_lcp_armed;

    void reset_slot_checkpoints() {
        slot_lcp_target.assign(wide_slots, 0);
        slot_lcp_saved.assign(wide_slots, 0);
        slot_lcp_armed.assign(wide_slots, false);
    }

    PrefixLcpTracker prefix_lcp_;  // Token hints survive reset. HostCacheKey still governs every restore.
    // B70_QWEN4_RAM_INTEGRITY=0: snapshots are restored unchecked. B70_RAM_INTEGRITY_STRICT=1: a damaged one is an error, not a miss.
    const bool host_ram_integrity_ = env_flag("B70_QWEN4_RAM_INTEGRITY", true);
    const bool host_ram_strict_ = env_flag("B70_RAM_INTEGRITY_STRICT", false);
    ram_integrity::HostKvChecksumSidecar host_sidecar_;  // digests of the snapshots in host_cache
    HostPrefixCache host_cache;
    bool host_cache_serve_mode = false;
    bool host_cache_prompt_only = false;
    bool host_cache_protect_prompt = true;
    bool host_cache_stats_ = false;
    size_t last_prompt_snapshot_len_ = 0;
    size_t last_lcp_snapshot_len_ = 0;
    double last_finish_keep_ms_ = 0.0;
    bool host_cache_logged = false;
    bool host_cache_warned = false;
    PrefillCacheStats last_prefill{};
    std::vector<int32_t> ple_rows_buf;
    PageAlignedBuffer<float> ple_host_buf;
    PLERowCache ple_cache;
    std::vector<PageAlignedBuffer<int32_t>> h_tok_stage;
    std::vector<PageAlignedBuffer<int32_t>> h_slot_stage;
    std::vector<PageAlignedBuffer<int32_t>> h_pos_stage;
    std::vector<PageAlignedBuffer<int32_t>> h_mtp_tok_stage;
    PageAlignedBuffer<int32_t> h_draft_stage;
    PageAlignedBuffer<int32_t> h_qsa_top_blocks;  // shared pageable [prefill_mb_cap, n_top_pool]
    PageAlignedBuffer<uint32_t> h_draft_prob;     // [2][tp][DRAFT_PROB_STRIDE]: per-rank (best_id, max_logit, sum_exp)
    PageAlignedBuffer<uint32_t> argmax_pair_host; // [2][tp][ARGMAX_STRIDE]: per-rank [ids, vals] in 1 contiguous D2H!
    TPAllReduce allreduce;
    bool tp_p2p_req = false;  // Wave-8K: tp > 1 && B70_TP_P2P (default 1): two-phase d_partial allocated
    bool tp_p2p_on = false;   // ... and every card pair mapped (TPAllReduce::init_p2p succeeded)
    const bool prefill_ple_opt = env_flag("B70_QWEN4_PREFILL_PLE_OPT", true);
    wide_ple::PrefillRows prefill_ple_rows;
    PLEUringReader ple_uring;
    PLEAsyncPool ple_pool;
    PLETaskCtx ple_async_ctx;
    int ple_n_threads = 1;
    bool ple_madvise = true;
    bool ple_use_pread = true;
    bool ple_fadvise = false;

    std::vector<DeviceContext> devs;
    std::vector<sycl::queue> q_copy; // secondary per-rank in-order copy queue (BCS overlap on TP>1 prefill; destroyed before devs!)
    // R3 --ple-vram: per-owner-card gather state, declared after devs so its side queues are destroyed first. Its
    // device memory and the table segments are devs[r] allocations (freed by ~DeviceContext or ple_vram_release()).
    struct PleVramAllocRec { int rank; void* ptr; size_t bytes; };
    std::vector<std::unique_ptr<PleVramCard>> ple_vram_ranks;
    std::vector<PleVramSeg> ple_vram_segs;                        // resident segments, sorted by row_lo
    std::vector<PleVramAllocRec> ple_vram_allocs;                 // single preallocated record per USM alloc
    bool ple_vram_on = false;
#if defined(B70_HAS_L0_BCS_INTEROP)
    TPBcsPipe bcs_pipe;              // zero-extra-thread raw Level Zero BCS pipeline (destroyed before devs!)
#endif
    std::vector<RankState> ranks;
#if defined(B70_HAS_L0_BCS_INTEROP)
    std::vector<size_t> vmm_row_bytes; // per attention layer, including the optionally unsharded blk.40
#endif
    std::vector<sycl::event> ple_upload_evs;
    std::vector<sycl::event> tok_upload_evs;
    std::vector<sycl::event> slot_upload_evs;
    std::vector<sycl::event> pos_upload_evs;
    std::vector<sycl::event> mtp_tok_upload_evs;
    std::vector<uint8_t> ple_ev_valid;
    std::vector<uint8_t> tok_ev_valid;
    std::vector<uint8_t> slot_ev_valid;
    std::vector<uint8_t> pos_ev_valid;
    std::vector<uint8_t> mtp_tok_ev_valid;

    bool prof_on = false;
    ProfAccum prof_prefill;   // without the first M > 1 chunk after a reset, which may still be cold
    ProfAccum prof_decode;
    ProfAccum prof_prefill_first{"prefill_first", prof_on};
    bool prof_prefill_first_done = false;
    ProfAccum prof_wide_decode{"wide_decode", prof_on};
    ProfAccum prof_wide_mtp{"wide_mtp", prof_on};
    ProfAccum* active_prof = nullptr;

    const MappedFile* release_if_last(const TensorInfo& ti, int r) const {
        return r == tp - 1 ? ti.file_ptr : nullptr;
    }

    // HF publishes zero-centered RMSNorm gains. GGUF encodes the effective multiplier.
    float* upload_norm(int r, const TensorInfo& ti, bool hf_layout) {
        if (!hf_layout) return devs[r].upload_f32(ti);
        SFTensorInfo raw;
        raw.name = ti.name;
        raw.ggml_type = ti.type;
        raw.host_ptr = ti.host_ptr;
        raw.nbytes = ti.nbytes;
        return devs[r].upload_sf_f32(raw, 1.0f);
    }

    template<class Weights>
    HCWeights load_hc_weights(const Weights& gguf, std::vector<uint8_t>& stage, bool hf_layout, int r,
                              const std::string& norm_n, const std::string& di_n, const std::string& d_n,
                              const std::string& inj_n, const std::string& u_n, bool need_inject) {
        HCWeights w;
        const TensorInfo& n_ti = gguf.require(norm_n);
        const TensorInfo& u_ti = gguf.require(u_n);
        w.norm = upload_norm(r, n_ti, hf_layout);
        w.up   = devs[r].upload_weight(u_ti, stage, release_if_last(u_ti, r));
        if (need_inject) {
            if (const TensorInfo* di_ti = gguf.find(di_n)) {
                w.fused_down_inject = true;
                w.down_inject = devs[r].upload_weight(*di_ti, stage, release_if_last(*di_ti, r));
            } else {
                const TensorInfo& d_ti = gguf.require(d_n);
                const TensorInfo& i_ti = gguf.require(inj_n);
                w.fused_down_inject = false;
                w.down   = devs[r].upload_weight(d_ti, stage, release_if_last(d_ti, r));
                w.inject = devs[r].upload_weight(i_ti, stage, release_if_last(i_ti, r));
            }
        } else {
            const TensorInfo& d_ti = gguf.require(d_n);
            w.fused_down_inject = false;
            w.down = devs[r].upload_weight(d_ti, stage, release_if_last(d_ti, r));
        }
        return w;
    }

    Qwen4Graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit, bool use_q8_kv,
               int req_mtp_draft = -1, int num_slots = 1, const AdaptiveMtpConfig& req_mtp_adaptive = {},
               const std::string& req_dflash_dir = "", int req_spec_k = -1)
        : cfg(gguf.cfg), q8_kv(use_q8_kv), tp(static_cast<int>(cards.size())),
          prof_on(b70_prof_enabled()),
          prof_prefill("prefill", prof_on),
          prof_decode("decode", prof_on) {
        if (tp != 1 && tp != 2 && tp != 4) {
            throw std::invalid_argument("Qwen4Graph supports TP of 1, 2, or 4 (got " + std::to_string(tp) + ")");
        }
        if (!req_dflash_dir.empty() && num_slots < 1)
            throw std::invalid_argument("Qwen4Graph: --dflash supports --slots 1..8");
        if (num_slots > MAX_WIDE_SLOTS) {
            throw std::runtime_error("Qwen4Graph supports up to " + std::to_string(MAX_WIDE_SLOTS) +
                                     " wide slots (got " + std::to_string(num_slots) + ")");
        }
        wide_slots = std::max(1, num_slots);
        logit_batch_cap = std::max(MAX_LOGIT_BATCH, wide_slots);
        slot_token_history.resize(static_cast<size_t>(wide_slots));
        reset_slot_checkpoints();
        if (cfg.hc_mult <= 1 || cfg.hc_low_rank <= 0) {
            throw std::runtime_error("Qwen4Graph missing hyper_connection metadata");
        }
        if (cfg.ssm_conv_kernel != 4) {
            throw std::runtime_error("Qwen4Graph requires ssm_conv_kernel == 4");
        }
        if (cfg.head_dim != 256) {
            throw std::runtime_error("Qwen4Graph expects attention head_dim == 256 (got " + std::to_string(cfg.head_dim) + ")");
        }
        if (cfg.rope_dim != 64) {
            throw std::runtime_error("Qwen4Graph expects rope_dim == 64 (got " + std::to_string(cfg.rope_dim) + ")");
        }
        if (cfg.vocab_size <= 0) {
            throw std::runtime_error("Qwen4Graph invalid vocab_size=" + std::to_string(cfg.vocab_size));
        }

        hc      = cfg.hc_mult;
        hc_dim  = hc * cfg.n_embd;
        hc_lr   = cfg.hc_low_rank;
        n_trunk = cfg.n_trunk_layers();
        has_moe = (cfg.expert_count > 0);
        has_ple = (cfg.ple_n_heads > 0);
        has_mtp = (cfg.nextn_predict_layers >= 1 && n_trunk < cfg.n_layers &&
                   (!gguf.mtp_override.tensors.empty() ||
                    gguf.find("blk." + std::to_string(n_trunk) + ".nextn.eh_proj.weight") != nullptr));
        mtp_draft = startup_mtp_depth(req_mtp_draft, req_mtp_adaptive.enabled, req_dflash_dir.empty());
        apply_spec_request(req_mtp_draft, req_dflash_dir, req_spec_k, !gguf.mtp_override.tensors.empty());
        mtp_adaptive = req_mtp_adaptive;
        if (mtp_draft <= 0 || wide_slots > 1) mtp_adaptive.enabled = false;
        if (mtp_adaptive.enabled) {
            const int def_min_nd = 1;
            const int def_dt_min_d = (tp > 1) ? 2 : 1;
            mtp_min_nd = std::max(1, std::min(mtp_draft, env_int("B70_MTP_MIN_ND", def_min_nd)));
            mtp_drop_tail_min_d = std::max(1, env_int("B70_MTP_DROP_TAIL_D", def_dt_min_d));
        } else {
            mtp_min_nd = 1;
            mtp_drop_tail_min_d = 1;
        }
        configure_state_slabs();
        router_bf16_enabled = env_flag("B70_ROUTER_BF16", true);
        const int mtp_shortlist_req = env_int("B70_MTP_SHORTLIST", 81920);
        use_mtp_shortlist = (((mtp_draft > 0 && has_mtp) || spec_max > 0) &&
                             mtp_shortlist_req > 0 && mtp_shortlist_req < cfg.vocab_size);
        mtp_shortlist_size = use_mtp_shortlist ? mtp_shortlist_req : 0;
        max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        tp_local_mtp = (tp > 1) && (mtp_draft > 0) && has_mtp && env_flag("B70_TP_LOCAL_MTP", true);
        configure_prefill_caps();
        if (q8_kv && (cfg.head_dim % 32 != 0)) {
            throw std::runtime_error("Q8 KV cache requires head_dim divisible by 32");
        }

        H_k = cfg.ssm_group_count;
        H_v = cfg.ssm_time_step_rank;
        S   = cfg.ssm_state_size;
        if (S != 128 && S != 64) {
            throw std::runtime_error("Qwen4Graph expects ssm_state_size 128 or 64 (got " + std::to_string(S) + ")");
        }
        if (cfg.n_heads % tp != 0 || H_v % tp != 0) {
            throw std::runtime_error("Qwen4 attention/GDN head counts not divisible by TP=" + std::to_string(tp));
        }
        if (cfg.n_kv_heads >= tp) {
            if (cfg.n_kv_heads % tp != 0)
                throw std::runtime_error("Qwen4 n_kv_heads not divisible by TP=" + std::to_string(tp));
            kv_local = cfg.n_kv_heads / tp;
        } else {
            // Pair-replicate KV heads when n_kv_heads < tp (e.g. n_kv_heads=2 on TP=4!)
            if (tp % cfg.n_kv_heads != 0)
                throw std::runtime_error("Qwen4 TP must be a multiple of n_kv_heads");
            kv_local = 1;
        }
        if (has_moe) {
            if (cfg.expert_count > 512) {
                throw std::runtime_error("Qwen4Graph MoE expert_count exceeds router limit 512 (got " + std::to_string(cfg.expert_count) + ")");
            }
            if (cfg.expert_used_count <= 0 || cfg.expert_used_count > 16 || cfg.expert_used_count > cfg.expert_count) {
                throw std::runtime_error("Qwen4Graph MoE expert_used_count out of valid range 1..16 (got " + std::to_string(cfg.expert_used_count) + ")");
            }
            if (cfg.expert_count % tp != 0) {
                throw std::runtime_error("Qwen4 MoE expert_count not divisible by TP=" + std::to_string(tp));
            }
        }
        if (!has_moe && cfg.n_ff % tp != 0) {
            throw std::runtime_error("Qwen4 dense FFN not divisible by TP=" + std::to_string(tp));
        }

        h_local      = cfg.n_heads / tp;
        moe_ep_ways  = has_moe ? tp : 1;
        moe_ff_ways  = 1;
        moe_ff_local = has_moe ? cfg.expert_ff_len : 0;
        if (has_moe && tp > 1 && env_flag("B70_MOE_FF_SPLIT", true)) {
            const int n_scan = (mtp_draft > 0 && has_mtp) ? (n_trunk + 1) : n_trunk;
            int max_down_bl = 1;
            bool all_have_down = true;
            for (int l = 0; l < n_scan; ++l) {
                std::string pre = "blk." + std::to_string(l) + ".";
                if (!gguf.find(pre + "ffn_gate_inp.weight")) continue;
                const TensorInfo* d_ti = gguf.find(pre + "ffn_down_exps.weight");
                if (!d_ti) { all_have_down = false; break; }
                max_down_bl = std::max(max_down_bl, static_cast<int>(ggml_block_elems(d_ti->type)));
            }
            if (all_have_down) {
                // Prefer maximum lossless n_ff split on exact quant block boundaries:
                //   TP=2 with FF=512, Q5_K/Q6_K (bl=256) -> ff_ways=2, ep_ways=1 (FF_local=256, 0% expert skew!)
                //   TP=4 with FF=512, Q5_K/Q6_K (bl=256) -> ff_ways=2, ep_ways=2 (2x2 Hybrid: halves skew!)
                for (int ff_w = tp; ff_w >= 2; ff_w /= 2) {
                    if (tp % ff_w != 0) continue;
                    const int ep_w = tp / ff_w;
                    if (cfg.expert_ff_len % ff_w != 0) continue;
                    const int ff_loc = cfg.expert_ff_len / ff_w;
                    if (ff_loc < 32 || (ff_loc % max_down_bl) != 0) continue;
                    if (cfg.expert_count % ep_w != 0) continue;
                    moe_ff_ways  = ff_w;
                    moe_ep_ways  = ep_w;
                    moe_ff_local = ff_loc;
                    break;
                }
            }
        }
        ff_local     = has_moe ? moe_ff_local : (cfg.n_ff / tp);
        exp_local    = has_moe ? (cfg.expert_count / moe_ep_ways) : 0;
        shexp_ff     = has_moe ? cfg.expert_shared_ff_len : 0;
        hv_local     = H_v / tp;
        // Shard GDN Q/K heads across TP when H_v is an integer multiple of H_k, H_k divides cleanly by tp,
        // and each contiguous Q/K-group V-head block (hk_local * S) aligns to 256 (all GGML quant block sizes).
        gdn_shard_qk = (tp > 1) && (H_v % H_k == 0) && (H_k % tp == 0) && (((H_k / tp) * S) % 256 == 0);
        hk_local     = gdn_shard_qk ? (H_k / tp) : H_k;
        qk_dim_full  = H_k * S;
        qk_dim       = hk_local * S;
        v_dim_loc    = hv_local * S;
        conv_dim_loc = 2 * qk_dim + v_dim_loc;

        idx_n_head = cfg.indexer_n_head > 0 ? cfg.indexer_n_head : 4;
        idx_dim    = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : 128;
        kpool      = cfg.indexer_kpool > 0 ? cfg.indexer_kpool : 4;
        top_k      = cfg.indexer_top_k > 0 ? cfg.indexer_top_k : 2048;
        if (idx_dim != 128) {
            throw std::runtime_error("Qwen4Graph expects indexer_head_dim == 128 (got " + std::to_string(idx_dim) + ")");
        }
        if (kpool <= 0 || top_k <= 0 || (top_k % kpool) != 0) {
            throw std::runtime_error("Qwen4Graph invalid QSA indexer kpool=" + std::to_string(kpool) +
                                     " / top_k=" + std::to_string(top_k));
        }
        configure_slot_context();
        n_top_pool = top_k / kpool;
        max_blocks = max_ctx / kpool + 1;
        raw_ring_cap = std::max(RAW_RING, prefill_mb_cap + kpool + MAX_MTP_DRAFT + 64);

        // Setup lazy-mmap PLE table (re-open its own MappedFile so it outlives the temporary GGUFFile!)
        if (has_ple) {
            if (cfg.ple_conv_kernel != 4 || cfg.ple_ngram_size != 3) {
                throw std::runtime_error("Qwen4Graph PLE expects conv_kernel==4, ngram_size==3");
            }
            const TensorInfo* ple_ti = gguf.find("per_layer_token_embd.weight");
            if (!ple_ti) {
                throw std::runtime_error("Missing per_layer_token_embd.weight (pass --ple <shard2.gguf> or place shard 2 alongside shard 1)");
            }
            ple_head_dim = cfg.n_embd_per_layer > 0 ? cfg.n_embd_per_layer : static_cast<int>(ple_ti->ne[0]);
            ple_emb_dim  = ple_head_dim * cfg.ple_n_heads;
            ple_table_type = ple_ti->type;
            ple_row_bytes  = ggml_row_bytes(ple_ti->type, ple_ti->ne[0]);
            ple_n_rows     = static_cast<int64_t>(ple_ti->ne[1]);
            validate_ple_metadata(
                cfg.ple_ngram_size, cfg.ple_heads_per_ngram, cfg.ple_n_heads,
                ple_head_dim, ple_ti->ne[0], ple_n_rows,
                cfg.ple_layer_multipliers, cfg.ple_head_offsets, cfg.ple_head_vocab_sizes
            );
            if (const TensorInfo* ps_ti = gguf.find("per_layer_token_embd.scale")) {
                ple_scale = rd_f32(ps_ti->host_ptr);
            }
            // Re-open persistent lazy mmap on the exact shard holding per_layer_token_embd.weight
            const size_t ple_byte_off = static_cast<size_t>(ple_ti->host_ptr - ple_ti->file_ptr->data);
            ple_owned_file = std::make_unique<MappedFile>(ple_ti->file_ptr->path, /*random_access=*/true);
            if (ple_byte_off > ple_owned_file->size || ple_ti->nbytes > ple_owned_file->size - ple_byte_off) {
                throw std::runtime_error("PLE shard mmap size mismatch");
            }
            ple_file_off  = static_cast<uint64_t>(ple_byte_off);
            ple_table_ptr = ple_owned_file->data + ple_byte_off;
            ple_owned_file->advise_random(ple_table_ptr, ple_ti->nbytes);
            ple_rows_buf.resize(static_cast<size_t>(prefill_chunk_cap) * cfg.ple_n_heads);
            ple_host_buf.resize(static_cast<size_t>(prefill_chunk_cap) * ple_emb_dim);
            const int req_cache_rows = env_int("B70_PLE_CACHE_ROWS", 262144);
            if (req_cache_rows > 0) {
                ple_cache.init(static_cast<size_t>(req_cache_rows), ple_row_bytes);
            }
            ple_upload_evs.resize(tp);
            ple_ev_valid.assign(tp, 0);
            ple_madvise = env_flag("B70_PLE_MADVISE", true);
#ifndef _WIN32
            ple_use_pread = env_flag("B70_PLE_PREAD", true);
            ple_fadvise   = env_flag("B70_PLE_FADVISE", false);
            if (env_flag("B70_PLE_URING", true) && ple_owned_file && ple_owned_file->fd >= 0) {
                (void)ple_uring.init(ple_owned_file->fd, ple_file_off, ple_row_bytes, ple_n_rows);
            }
#else
            ple_use_pread = false;
            ple_fadvise   = false;
#endif
        }

        h_tok_stage.resize(tp);
        h_slot_stage.resize(tp);
        h_pos_stage.resize(tp);
        h_mtp_tok_stage.resize(tp);
        for (int r = 0; r < tp; ++r) {
            h_tok_stage[r].resize(prefill_chunk_cap);
            h_slot_stage[r].resize(MAX_WIDE_SLOTS);
            h_pos_stage[r].resize(MAX_WIDE_SLOTS);
            h_mtp_tok_stage[r].resize(MAX_PREFILL_CHUNK);
        }
        h_draft_stage.resize(MAX_MTP_DRAFT);
        h_draft_prob.resize(2u * tp * DRAFT_PROB_STRIDE);
        argmax_pair_host.resize(2u * tp * ARGMAX_STRIDE);
        tok_upload_evs.resize(tp);
        slot_upload_evs.resize(tp);
        pos_upload_evs.resize(tp);
        mtp_tok_upload_evs.resize(tp);
        tok_ev_valid.assign(tp, 0);
        slot_ev_valid.assign(tp, 0);
        pos_ev_valid.assign(tp, 0);
        mtp_tok_ev_valid.assign(tp, 0);

        auto gpus = enumerate_intel_gpus();
        // On non-profiled runs, enable SYCL discard_events on primary in-order queues (eliminates ~4,000
        // sycl::event alloc/free + UR mutex contentions/step on 4x decode = -0.5..1.0 ms/step, 100% bit-exact!).
        const bool want_discard_ev = !prof_on && env_flag("B70_DISCARD_EVENTS", true) &&
                                     (tp == 1 || (env_flag("B70_TP_RAW_L0", true) && env_flag("B70_TP_RAW_BCS", true)));
        devs.reserve(tp);
        for (size_t i = 0; i < cards.size(); ++i) {
            const int c = cards[i];
            if (c < 0 || c >= static_cast<int>(gpus.size())) {
                throw std::runtime_error("Invalid GPU card index " + std::to_string(c));
            }
            for (size_t j = 0; j < i; ++j) {
                if (cards[j] == c) {
                    throw std::runtime_error("Duplicate GPU card index " + std::to_string(c) + " in --cards");
                }
            }
            devs.emplace_back(gpus[c], c, want_discard_ev);
        }
        apply_vram_caps_from_env(devs);   // B70_VRAM_CAP_MIB, by rank order. The prefill caps below read total_mem().
        reconfigure_prefill_caps_for_devices();
        if (tp > 1) {
            // Bind secondary copy queues directly to each card's hardware Blitter Copy Engine (BCS)
            // via Level Zero immediate-command-list interop while primary devs[r].q stays on pure CCS
            // (UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1) -> fastest decode AND 100% BCS || CCS overlap!
            q_copy.reserve(tp);
            for (int r = 0; r < tp; ++r) {
                q_copy.emplace_back(make_bcs_copy_queue(devs[r], prof_on));
            }
        }
        ranks.resize(tp);
        if (tp > 1) {
            allreduce.init(tp, static_cast<size_t>(prefill_mb_cap) * cfg.n_embd);
            (void)allreduce.init_l0(devs);
#if defined(B70_HAS_L0_BCS_INTEROP)
            if (pipelined_prefill_enabled) {
                (void)bcs_pipe.init(devs);
            }
#endif
        }

        // Initialize background PLEAsyncPool for ALL tp >= 1:
        // On tp == 1, 7 bg threads overlap per-draft pread() PLE with Draft/Layer 0;
        // On tp > 1, round-robin pin 12 PLE workers onto spare CPUs disjoint from TPWorkerPool's L3 CCX so
        // concurrent pread() drives NVMe at QD=12 across Layer 0 with ZERO contention on TP ranks!
        if (has_ple) {
            const int hw_thr = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
            const int def_thr = (tp == 1) ? std::max(4, std::min(16, hw_thr)) : 12;
            const int req_thr = env_int("B70_PLE_THREADS", def_thr);
            if (tp == 1) {
                ple_n_threads = std::max(1, std::min({req_thr, hw_thr, 1 + PLEAsyncPool::MAX_BG}));
                const int bg = (req_thr <= 0) ? 0 : std::max(1, std::min(PLEAsyncPool::MAX_BG, std::max(1, ple_n_threads - 1)));
                if (bg > 0) ple_pool.init(bg);
            } else if (req_thr > 0) {
                std::vector<int> used_cpus;
                if (allreduce.pool.rank0_cpu >= 0) used_cpus.push_back(allreduce.pool.rank0_cpu);
                for (int w = 0; w < allreduce.pool.n_workers; ++w) {
                    if (allreduce.pool.slots[w] && allreduce.pool.slots[w]->target_cpu >= 0) {
                        used_cpus.push_back(allreduce.pool.slots[w]->target_cpu);
                    }
                }
                const auto allowed = tp_query_allowed_cpus();
                std::vector<int> spare_non0, spare_zero;
                for (int c : allowed) {
                    bool in_use = false;
                    for (int u : used_cpus) if (u == c) { in_use = true; break; }
                    if (in_use) continue;
                    if (c == 0) spare_zero.push_back(c);
                    else        spare_non0.push_back(c);
                }
                std::vector<int> spare_cpus = spare_non0;
                for (int c : spare_zero) spare_cpus.push_back(c);
                const int max_bg = std::min(PLEAsyncPool::MAX_BG, req_thr);
                if (max_bg > 0 && !spare_cpus.empty()) {
                    std::vector<int> bg_cpus(static_cast<size_t>(max_bg));
                    for (int w = 0; w < max_bg; ++w) {
                        bg_cpus[static_cast<size_t>(w)] = spare_cpus[static_cast<size_t>(w) % spare_cpus.size()];
                    }
                    ple_n_threads = max_bg;
                    ple_pool.init(max_bg, bg_cpus);
                }
            }
        }

        std::vector<uint8_t> stage(16u * 1024u * 1024u);

        const TensorInfo& emb_ti = gguf.require("token_embd.weight");
        require_embed_lookup_supported(emb_ti.name, emb_ti.type);
        const TensorInfo* out_w_ti = gguf.find("output.weight");
        const TensorInfo& lm_ti = out_w_ti ? *out_w_ti : emb_ti;
        const int total_layers_to_load = (mtp_draft > 0 && has_mtp) ? (n_trunk + 1) : n_trunk;

        // Build lossless MTP draft shortlist IDs (sorted ascending: lowest BPE IDs + all control/special tokens)
        std::vector<int32_t> shortlist_ids;
        if (use_mtp_shortlist) {
            std::vector<int32_t> specials = cfg.control_token_ids;
            if (cfg.bos_id >= 0) specials.push_back(cfg.bos_id);
            if (cfg.eos_id >= 0) specials.push_back(cfg.eos_id);
            if (cfg.eot_id >= 0) specials.push_back(cfg.eot_id);
            if (cfg.ple_eos_token_id >= 0) specials.push_back(cfg.ple_eos_token_id);
            shortlist_ids = build_mtp_shortlist_ids(cfg.vocab_size, mtp_shortlist_size, specials);
            if (static_cast<int>(shortlist_ids.size()) < tp) {
                use_mtp_shortlist = false;
                mtp_shortlist_size = 0;
            } else {
                mtp_shortlist_size = static_cast<int>(shortlist_ids.size());
            }
        }
        // Wave-8I: DFlash-2 drafts on this compact head -> keep its membership table for auto-widening.
        mtp_shortlist_in_vocab.clear();
        if (spec_max > 0 && use_mtp_shortlist && !shortlist_ids.empty())
            mtp_shortlist_in_vocab = qdf2::build_shortlist_membership(shortlist_ids.data(), shortlist_ids.size(), cfg.vocab_size);

        for (int r = 0; r < tp; ++r) {
            ranks[r].tok_embd = devs[r].upload_weight(emb_ti, stage, release_if_last(emb_ti, r));
            if (use_mtp_shortlist) {
                ranks[r].mtp_v_start = (mtp_shortlist_size * r) / tp;
                int mv_end           = (mtp_shortlist_size * (r + 1)) / tp;
                ranks[r].mtp_v_count = mv_end - ranks[r].mtp_v_start;
                ranks[r].mtp_lm_head_short = devs[r].upload_weight_row_indices(
                    lm_ti, shortlist_ids.data() + ranks[r].mtp_v_start, ranks[r].mtp_v_count, stage
                );
                ranks[r].d_shortlist_map = devs[r].alloc_dev<int32_t>(static_cast<size_t>(ranks[r].mtp_v_count));
                devs[r].q.memcpy(ranks[r].d_shortlist_map,
                                 shortlist_ids.data() + ranks[r].mtp_v_start,
                                 static_cast<size_t>(ranks[r].mtp_v_count) * sizeof(int32_t));
                devs[r].q.wait();
            }
            ranks[r].v_start  = (cfg.vocab_size * r) / tp;
            int v_end         = (cfg.vocab_size * (r + 1)) / tp;
            ranks[r].v_count  = v_end - ranks[r].v_start;
            ranks[r].lm_head  = (tp == 1)
                ? devs[r].upload_weight(lm_ti, stage, release_if_last(lm_ti, r))
                : devs[r].upload_weight_row_slice(lm_ti, ranks[r].v_start, ranks[r].v_count, stage, release_if_last(lm_ti, r));
            ranks[r].hc_head  = load_hc_weights(gguf, stage, false, r, "output_hc_norm.weight", "", "output_hc_down.weight", "", "output_hc_up.weight", false);
            ranks[r].layers.resize(total_layers_to_load);
        }

        init_vmm_kv(total_layers_to_load);
        const bool external_mtp = !gguf.mtp_override.tensors.empty();
        const int native_end = external_mtp ? std::min(n_trunk, total_layers_to_load) : total_layers_to_load;
        load_canonical_layers(gguf, stage, 0, native_end, false);
        if (native_end < total_layers_to_load)
            load_canonical_layers(gguf.mtp_override, stage, native_end, total_layers_to_load,
                                  gguf.mtp_override.hf_layout);

        // Load-time lossless Q8_0 -> GGML_Q8_0_P planar repacking (0 extra permanent VRAM, ~10 ms total!)
        if (env_flag("B70_Q8_PLANAR", true)) {
            for (int r = 0; r < tp; ++r) {
                uint8_t* tmp_repack = nullptr;
                size_t tmp_cap = 0;
                auto rp = [&](DevWeight& w) { repack_q8_0_dev_weight(devs[r], w, tmp_repack, tmp_cap); };
                auto rp_hc = [&](HCWeights& hw) {
                    rp(hw.down_inject); rp(hw.down); rp(hw.inject); rp(hw.up);
                };
                rp_hc(ranks[r].hc_head);
                for (auto& lw : ranks[r].layers) {
                    rp_hc(lw.hc_attn);
                    rp_hc(lw.hc_ffn);
                    rp(lw.ple_key); rp(lw.ple_value);
                    rp(lw.wq); rp(lw.wk); rp(lw.wv); rp(lw.wo);
                    rp(lw.idx_q_proj); rp(lw.idx_k_proj);
                    // Planar Q8_0_P on wqkv_z enables ESIMD decode (540 GB/s M=1, 524 GB/s M=3) & GRF128 pre-scaled FP16 XMX (-1.3 ms P256!)
                    rp(lw.wqkv_z);
                    rp(lw.wqkv); rp(lw.wgate_z);
                    rp(lw.w_ba); rp(lw.w_beta); rp(lw.w_alpha); rp(lw.ssm_out);
                    rp(lw.wgate); rp(lw.wup); rp(lw.wdown);
                    rp(lw.w_gate_shexp); rp(lw.w_up_shexp); rp(lw.w_down_shexp);
                    rp(lw.mtp_eh_proj);
                    rp_hc(lw.mtp_hc_head);
                }
                if (tmp_repack) {
                    devs[r].q.wait();
                    sycl::free(tmp_repack, devs[r].ctx);
                }
            }
        }

        // Load-time lossless In-Place Planar K-Quants (Q6_K/Q5_K/Q4_K -> Q6_K_P/Q5_K_P/Q4_K_P, 0 B extra permanent VRAM!)
        // Skip MoE experts with K < 512 (nb == 1 under TP=2/4 n_ff-split): 1-block planar scatters a single 210B block
        // across 4 non-contiguous streams, whereas K >= 512 (1x MoE nb=2, lm_head/mtp_lm_head nb=8) is a solid win!
        if (env_flag("B70_KQUANT_PLANAR", true)) {
            // Wave-8M: keep raw Q6_K by default when B70_GGUF_FAST_ESIMD=1 so Q6_K MoE down layers
            // hit XMX prefill (+24.5% P2048) and MoeDownQ6KEsimdKernel (1 launch/layer), and Q6_K
            // lm_head / df2_lm_head hit Q6KSmallMEsimdKernel (2.31x faster df2_lm_head).
            const bool allow_q6k = env_flag("B70_Q6K_PLANAR", !env_flag("B70_GGUF_FAST_ESIMD", true));
            const bool allow_q5k = env_flag("B70_Q5K_PLANAR", false);
            const bool allow_q4k = env_flag("B70_Q4K_PLANAR", false);
            const bool allow_lm  = env_flag("B70_LM_HEAD_PLANAR", true);
            const int  min_moe_k = env_int("B70_MOE_PLANAR_MIN_K", 512);
            for (int r = 0; r < tp; ++r) {
                uint8_t* tmp_repack = nullptr;
                size_t tmp_cap = 0;
                auto rpk = [&](DevWeight& w) {
                    repack_kquant_dev_weight(devs[r], w, tmp_repack, tmp_cap, allow_q6k, allow_q5k, allow_q4k);
                };
                for (auto& lw : ranks[r].layers) {
                    // The mixed gate/up kernels read raw rows.
                    const bool mixed_gu = qwen4_mixed_gu::is_mixed(lw.fused_moe_gu, lw.w_gate_exps.type, lw.w_up_exps.type);
                    if (!mixed_gu && lw.w_gate_exps.K >= min_moe_k) rpk(lw.w_gate_exps);
                    if (!mixed_gu && lw.w_up_exps.K   >= min_moe_k) rpk(lw.w_up_exps);
                    if (lw.w_down_exps.K >= min_moe_k) rpk(lw.w_down_exps);
                }
                // Planar K-quant overwrites the allocation and tags it _P. Keep the full
                // target head in original GGML order for lossless, even when DPAS is off.
                // An independent draft head can use planar if it will never use dense DPAS.
                if (allow_lm && !(dense_dpas_enabled && df2_head_dpas_enabled && !dflash_dir.empty() &&
                                  is_dense_dpas_eligible(ranks[r].mtp_lm_head_short)))
                    rpk(ranks[r].mtp_lm_head_short);
                if (tmp_repack) {
                    devs[r].q.wait();
                    sycl::free(tmp_repack, devs[r].ctx);
                }
            }
        }

        finish_init_runtime_buffers(total_layers_to_load);
        attach_dflash();
        ple_vram_init();
        init_host_cache();
    }

    bool is_recurrent_layer(int l) const {
        return l < static_cast<int>(cfg.layer_is_recurrent.size()) ? cfg.layer_is_recurrent[l]
            : (l < n_trunk && (l + 1) % cfg.full_attn_interval != 0);
    }

    int layer_kv_heads(int l) const {
        return tp_local_mtp && l >= n_trunk ? cfg.n_kv_heads : kv_local;
    }

    void init_vmm_kv(int layer_count) {
        const char* env = std::getenv("B70_VMM_KV");
        std::string mode = env && *env ? env : "auto";
        for (char& c : mode) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (mode == "0" || mode == "false" || mode == "off") return;
        const bool forced = mode == "1" || mode == "true" || mode == "on";
        if (!forced && mode != "auto") {
            std::fprintf(stderr, "[Qwen4] unknown B70_VMM_KV=%s; using static KV\n", env);
            return;
        }
#if defined(B70_HAS_L0_BCS_INTEROP)
        std::vector<int> layers;
        size_t static_bytes = 0, max_row = 0;
        for (int l = 0; l < layer_count; ++l) {
            if (is_recurrent_layer(l)) continue;
            const size_t dim = static_cast<size_t>(layer_kv_heads(l)) * cfg.head_dim;
            const size_t row = dim * (q8_kv ? sizeof(int8_t) : sizeof(sycl::half));
            layers.push_back(l);
            vmm_row_bytes.push_back(row);
            max_row = std::max(max_row, row);
            const size_t scale_row = q8_kv ? dim / 32 * sizeof(sycl::half) : 0;
            static_bytes += 2 * qwen4_wide_ctx::extent(wide_slots, slot_ctx, row + scale_row);
        }
        if (layers.empty() || (!forced && static_bytes < (256ULL << 20))) return;
        for (const auto& d : devs) {
            if (!vmm_supported(d.q) || !d.q.is_in_order() || !d.dev.has(sycl::aspect::ext_intel_free_memory)) {
                std::fprintf(stderr, "[Qwen4] VMM KV unavailable on card %d; using static KV on all ranks\n", d.card_idx);
                return;
            }
        }

        const int buffers = 2 * static_cast<int>(layers.size());
        const size_t stride = qwen4_wide_ctx::extent(1, slot_ctx, max_row);
        const bool same_width = std::all_of(vmm_row_bytes.begin(), vmm_row_bytes.end(),
                                             [max_row](size_t row) { return row == max_row; });
        // Reserve every rank before publishing any pointers. Failure on one rank falls back on all
        // — or fails fast at boot when static KV cannot fit or B70_VMM_KV=1 is forced (Issue #528).
        const bool run_preflight = b70::qwen4_vmm::preflight_enabled();
        int active_rank = 0;
        size_t active_va_bytes = 0;
        try {
            for (int r = 0; r < tp; ++r) {
                active_rank = r;
                active_va_bytes = 0;
                auto& rk = ranks[r];
                auto& d = devs[r];
                const size_t limit = d.vram_limit();
                const size_t reserve = d.vmm_reserve_bytes();
                auto make_pool = [&](int slots_per_buffer) {
                    return std::make_unique<VmmKvPool>(d.q, buffers * slots_per_buffer,
                        stride * (wide_slots / slots_per_buffer), limit, reserve);
                };
                // Independent wide slots must have exactly the stride the existing kernels use.
                // Mixed TP widths or a rounded stride use one flat reservation per K or V instead.
                if (wide_slots > 1 && same_width && stride % vmm_detail::min_page == 0) {
                    rk.vmm_kv = make_pool(wide_slots);
                    if (rk.vmm_kv->slot_va_size() == stride) rk.vmm_slots_per_buffer = wide_slots;
                    else rk.vmm_kv.reset();
                }
                if (!rk.vmm_kv) rk.vmm_kv = make_pool(1);
                active_va_bytes = rk.vmm_kv->slot_va_size() * static_cast<size_t>(buffers) *
                                  static_cast<size_t>(rk.vmm_slots_per_buffer);
                if (run_preflight) {
                    b70::qwen4_vmm::preflight_vmm_pool(*rk.vmm_kv, buffers * rk.vmm_slots_per_buffer);
                }
            }
        } catch (const std::exception& e) {
            const int fail_card = devs[active_rank].card_idx;
            for (auto& rk : ranks) {
                rk.vmm_kv.reset();
                rk.vmm_slots_per_buffer = 1;
            }
            size_t fail_reserve = 0;
            size_t fail_free = 0;
            try {
                fail_reserve = devs[active_rank].total_mem() - devs[active_rank].vram_limit();
                size_t min_usable = std::numeric_limits<size_t>::max();
                for (int r = 0; r < tp; ++r) {
                    const size_t res_r = devs[r].total_mem() - devs[r].vram_limit();
                    const size_t free_r = devs[r].dev.has(sycl::aspect::ext_intel_free_memory)
                        ? devs[r].effective_free_mem(vmm_physical_bytes(r))
                        : 0;
                    const size_t usable_r = free_r > res_r ? (free_r - res_r) : 0;
                    if (usable_r < min_usable) {
                        min_usable = usable_r;
                        fail_free = free_r;
                        fail_reserve = res_r;
                    }
                }
            } catch (...) {
                fail_free = 0;
            }
            if (b70::qwen4_vmm::should_fail_fast_on_vmm_error(forced, static_bytes, fail_free, fail_reserve)) {
                throw std::runtime_error(b70::qwen4_vmm::format_boot_error(
                    fail_card, active_va_bytes, static_bytes, fail_free, fail_reserve, e.what()));
            }
            std::fprintf(stderr, "[Qwen4] VMM KV reservation/preflight failed (%s); using static KV on all ranks\n", e.what());
            return;
        }
        for (int r = 0; r < tp; ++r) {
            auto& rk = ranks[r];
            const int n = rk.vmm_slots_per_buffer;
            for (size_t a = 0; a < layers.size(); ++a) {
                auto& lw = rk.layers[layers[a]];
                const int first = 2 * static_cast<int>(a) * n;
                void* k = rk.vmm_kv->slot_ptr(first);
                void* v = rk.vmm_kv->slot_ptr(first + n);
                if (q8_kv) {
                    lw.k_q8 = static_cast<int8_t*>(k);
                    lw.v_q8 = static_cast<int8_t*>(v);
                } else {
                    lw.k_f16 = static_cast<sycl::half*>(k);
                    lw.v_f16 = static_cast<sycl::half*>(v);
                }
            }
            constexpr double mib = 1048576.0;
            std::fprintf(stderr, "[Qwen4] VMM Paged KV active (reserved=%.2f MiB VA, physical=%.2f MiB, "
                         "page=%g MiB) on card %d\n", rk.vmm_kv->slot_va_size() * buffers * n / mib,
                         rk.vmm_kv->total_physical_allocated_bytes() / mib, rk.vmm_kv->page_size() / mib,
                         devs[r].card_idx);
        }
#else
        (void)layer_count;
        if (forced) std::fprintf(stderr, "[Qwen4] Level Zero VMM unavailable; using static KV\n");
#endif
    }

    void alloc_layer_kv(int r, LayerShard& lw) {
        const size_t elems = qwen4_wide_ctx::extent(wide_slots, slot_ctx,
                                                    static_cast<size_t>(lw.kv_heads) * cfg.head_dim);
        if (q8_kv) {
            if (!lw.k_q8) lw.k_q8 = devs[r].alloc_dev<int8_t>(elems);
            lw.k_sc = devs[r].alloc_dev<sycl::half>(elems / 32);
            if (!lw.v_q8) lw.v_q8 = devs[r].alloc_dev<int8_t>(elems);
            lw.v_sc = devs[r].alloc_dev<sycl::half>(elems / 32);
        } else if (!lw.k_f16) {
            lw.k_f16 = devs[r].alloc_dev<sycl::half>(elems);
            lw.v_f16 = devs[r].alloc_dev<sycl::half>(elems);
        }
    }

    // GGUF and external MTP on either base format share the same tensor-type dispatch and TP slicing.
    template<class Weights>
    void load_canonical_layers(const Weights& gguf, std::vector<uint8_t>& stage, int first_layer,
                               int end_layer, bool hf_layout) {
        const int q_dim_loc = h_local * cfg.head_dim;
        const int kv_dim_loc = kv_local * cfg.head_dim;
        const int ranks_per_kv = (cfg.n_kv_heads < tp) ? (tp / cfg.n_kv_heads) : 1;

        for (int l = first_layer; l < end_layer; ++l) {
            std::string pre = "blk." + std::to_string(l) + ".";
            const bool is_rec = is_recurrent_layer(l);
            bool is_ple_l = (l < static_cast<int>(cfg.layer_is_ple.size())) && cfg.layer_is_ple[l];
            const bool local_mtp_layer = tp_local_mtp && (l >= n_trunk);
            const int r_end = tp;

            for (int r = 0; r < r_end; ++r) {
                auto& lw = ranks[r].layers[l];
                lw.is_recurrent = is_rec;
                lw.is_ple = is_ple_l;
                lw.hc_attn = load_hc_weights(gguf, stage, hf_layout, r, pre + "hc_attn_norm.weight",
                                             pre + "hc_attn_down_inject.weight",
                                             pre + "hc_attn_down.weight",
                                             pre + "hc_attn_inject.weight",
                                             pre + "hc_attn_up.weight", true);
                lw.hc_ffn  = load_hc_weights(gguf, stage, hf_layout, r, pre + "hc_ffn_norm.weight",
                                             pre + "hc_ffn_down_inject.weight",
                                             pre + "hc_ffn_down.weight",
                                             pre + "hc_ffn_inject.weight",
                                             pre + "hc_ffn_up.weight", true);
            }

            if (is_ple_l) {
                const TensorInfo& pk_ti = gguf.require(pre + "ple_key.weight");
                const TensorInfo& pv_ti = gguf.require(pre + "ple_value.weight");
                const TensorInfo& nk_ti = gguf.require(pre + "ple_norm_key.weight");
                const TensorInfo& nq_ti = gguf.require(pre + "ple_norm_query.weight");
                const TensorInfo& nc_ti = gguf.require(pre + "ple_norm_conv.weight");
                const TensorInfo& cv_ti = gguf.require(pre + "ple_conv1d.weight");
                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    lw.ple_key        = devs[r].upload_weight(pk_ti, stage, release_if_last(pk_ti, r));
                    lw.ple_value      = devs[r].upload_weight(pv_ti, stage, release_if_last(pv_ti, r));
                    lw.ple_norm_key   = devs[r].upload_f32(nk_ti);
                    lw.ple_norm_query = devs[r].upload_f32(nq_ti);
                    lw.ple_norm_conv  = devs[r].upload_f32(nc_ti);
                    lw.ple_conv1d     = devs[r].upload_f32(cv_ti);
                    lw.ple_conv_state = devs[r].alloc_dev<float>(static_cast<size_t>(state_slabs) * hc_dim * 9);
                }
            }

            if (!is_rec) {
                const TensorInfo& wq_ti = gguf.require(pre + "attn_q.weight");
                const TensorInfo& wk_ti = gguf.require(pre + "attn_k.weight");
                const TensorInfo& wv_ti = gguf.require(pre + "attn_v.weight");
                const TensorInfo& wo_ti = gguf.require(pre + "attn_output.weight");
                const TensorInfo* qn_ti = gguf.find(pre + "attn_q_norm.weight");
                const TensorInfo* kn_ti = gguf.find(pre + "attn_k_norm.weight");

                const TensorInfo* iqk_ti = gguf.find(pre + "indexer.qk_proj.weight");
                const TensorInfo* iqp_ti = gguf.find(pre + "indexer.q_proj.weight");
                const TensorInfo* ikp_ti = gguf.find(pre + "indexer.k_proj.weight");
                const TensorInfo* iqn_ti = gguf.find(pre + "indexer.q_norm.weight");
                const TensorInfo* ikn_ti = gguf.find(pre + "indexer.k_norm.weight");
                const int n_idx_tensors = 2 * (iqk_ti != nullptr) + (iqp_ti != nullptr) + (ikp_ti != nullptr) +
                                          (iqn_ti != nullptr) + (ikn_ti != nullptr);
                const bool expects_qsa = (l < static_cast<int>(cfg.compress_ratios.size()) && cfg.compress_ratios[l] > 0) || (l >= n_trunk && n_idx_tensors > 0);
                if ((n_idx_tensors > 0 && n_idx_tensors < 4) || (expects_qsa && n_idx_tensors != 4)) {
                    throw std::runtime_error("Incomplete QSA indexer tensor group on layer " + std::to_string(l));
                }
                bool layer_qsa = (n_idx_tensors == 4 && expects_qsa && qsa_can_trigger);

                for (int r = 0; r < r_end; ++r) {
                    auto& lw = ranks[r].layers[l];
                    const bool unsharded = (tp == 1) || local_mtp_layer;
                    lw.h_heads  = unsharded ? cfg.n_heads    : h_local;
                    lw.kv_heads = layer_kv_heads(l);
                    int kv_head_start = (cfg.n_kv_heads >= tp) ? (r * kv_local) : (r / ranks_per_kv);
                    int kv_row0 = kv_head_start * cfg.head_dim;

                    if (unsharded) {
                        lw.wq = devs[r].upload_weight(wq_ti, stage, release_if_last(wq_ti, r));
                        lw.wk = devs[r].upload_weight(wk_ti, stage, release_if_last(wk_ti, r));
                        lw.wv = devs[r].upload_weight(wv_ti, stage, release_if_last(wv_ti, r));
                        lw.wo = devs[r].upload_weight(wo_ti, stage, release_if_last(wo_ti, r));
                    } else {
                        lw.wq = devs[r].upload_weight_row_slice(wq_ti, r * 2 * q_dim_loc, 2 * q_dim_loc, stage, release_if_last(wq_ti, r));
                        lw.wk = devs[r].upload_weight_row_slice(wk_ti, kv_row0, kv_dim_loc, stage, release_if_last(wk_ti, r));
                        lw.wv = devs[r].upload_weight_row_slice(wv_ti, kv_row0, kv_dim_loc, stage, release_if_last(wv_ti, r));
                        lw.wo = devs[r].upload_weight_col_slice(wo_ti, r * q_dim_loc, q_dim_loc, stage, release_if_last(wo_ti, r));
                    }
                    if (qn_ti) lw.q_norm = upload_norm(r, *qn_ti, hf_layout);
                    if (kn_ti) lw.k_norm = upload_norm(r, *kn_ti, hf_layout);

                    alloc_layer_kv(r, lw);

                    if (layer_qsa) {
                        lw.has_qsa = true;
                        if (iqk_ti) {
                            lw.idx_q_proj = devs[r].upload_weight_row_slice(*iqk_ti, 0, idx_n_head * idx_dim, stage);
                            lw.idx_k_proj = devs[r].upload_weight_row_slice(*iqk_ti, idx_n_head * idx_dim, idx_dim,
                                                                          stage, release_if_last(*iqk_ti, r));
                        } else {
                            lw.idx_q_proj = devs[r].upload_weight(*iqp_ti, stage, release_if_last(*iqp_ti, r));
                            lw.idx_k_proj = devs[r].upload_weight(*ikp_ti, stage, release_if_last(*ikp_ti, r));
                        }
                        lw.idx_q_norm = upload_norm(r, *iqn_ti, hf_layout);
                        lw.idx_k_norm = upload_norm(r, *ikn_ti, hf_layout);
                        lw.idx_k_raw_ring = devs[r].alloc_dev<float>(static_cast<size_t>(raw_ring_cap) * idx_dim);
                        lw.idx_k_pooled   = devs[r].alloc_dev<sycl::half>(static_cast<size_t>(max_blocks) * idx_dim);
                    }
                }
            } else {
                const TensorInfo* wqkvz_ti = gguf.find(pre + "attn_qkv_gate.weight");
                const TensorInfo* wqkv_ti  = wqkvz_ti ? nullptr : &gguf.require(pre + "attn_qkv.weight");
                const TensorInfo* wga_ti   = wqkvz_ti ? nullptr : &gguf.require(pre + "attn_gate.weight");
                const TensorInfo* wba_ti   = gguf.find(pre + "ssm_beta_alpha.weight");
                const TensorInfo* wb_ti    = wba_ti ? nullptr : &gguf.require(pre + "ssm_beta.weight");
                const TensorInfo* wa_ti    = wba_ti ? nullptr : &gguf.require(pre + "ssm_alpha.weight");
                const TensorInfo& wout_ti  = gguf.require(pre + "ssm_out.weight");
                const TensorInfo& conv_ti  = gguf.require(pre + "ssm_conv1d.weight");
                const TensorInfo& sa_ti    = gguf.require(pre + "ssm_a");
                const TensorInfo& dt_ti    = gguf.require(pre + "ssm_dt.bias");
                const TensorInfo& sn_ti    = gguf.require(pre + "ssm_norm.weight");

                const int full_conv_dim = 2 * qk_dim_full + H_v * S;
                const int v_per_k = gdn_shard_qk ? (H_v / H_k) : 1;

                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    if (wqkvz_ti) {
                        lw.fused_qkv_z = true;
                        if (tp == 1) {
                            lw.wqkv_z = devs[r].upload_weight(*wqkvz_ti, stage, release_if_last(*wqkvz_ti, r));
                        } else {
                            size_t rb = ggml_row_bytes(wqkvz_ti->type, wqkvz_ti->ne[0]);
                            DevWeight w;
                            w.type = wqkvz_ti->type;
                            w.K = static_cast<int>(wqkvz_ti->ne[0]);
                            w.N = conv_dim_loc + v_dim_loc;
                            w.row_bytes = rb;
                            w.expert_bytes = rb * static_cast<size_t>(w.N);
                            w.nbytes = w.expert_bytes;
                            w.ptr = devs[r].alloc_dev<uint8_t>(w.nbytes);
                            const MappedFile* mf_r = release_if_last(*wqkvz_ti, r);
                            if (gdn_shard_qk) {
                                size_t q_b = rb * static_cast<size_t>(qk_dim);
                                // Q_loc and K_loc slices for rank r's Q/K heads
                                devs[r].upload_bytes_staged(w.ptr,       wqkvz_ti->host_ptr + static_cast<size_t>(r * qk_dim) * rb, q_b, stage, mf_r);
                                devs[r].upload_bytes_staged(w.ptr + q_b, wqkvz_ti->host_ptr + static_cast<size_t>(qk_dim_full + r * qk_dim) * rb, q_b, stage, mf_r);
                                // Grouped V_loc and Z_loc slices: g = 0..v_per_k-1, heads [g*H_k + r*hk_local .. +hk_local]
                                size_t seg_b = rb * static_cast<size_t>(hk_local * S);
                                for (int g = 0; g < v_per_k; ++g) {
                                    size_t v_row = static_cast<size_t>(2 * qk_dim_full + (g * H_k + r * hk_local) * S);
                                    size_t z_row = static_cast<size_t>(full_conv_dim   + (g * H_k + r * hk_local) * S);
                                    devs[r].upload_bytes_staged(w.ptr + 2 * q_b + static_cast<size_t>(g) * seg_b,
                                                                wqkvz_ti->host_ptr + v_row * rb, seg_b, stage, mf_r);
                                    devs[r].upload_bytes_staged(w.ptr + 2 * q_b + rb * static_cast<size_t>(v_dim_loc) + static_cast<size_t>(g) * seg_b,
                                                                wqkvz_ti->host_ptr + z_row * rb, seg_b, stage, mf_r);
                                }
                            } else {
                                size_t qk_b = rb * static_cast<size_t>(2 * qk_dim);
                                size_t v_b  = rb * static_cast<size_t>(v_dim_loc);
                                devs[r].upload_bytes_staged(w.ptr, wqkvz_ti->host_ptr, qk_b, stage, mf_r);
                                const uint8_t* v_src = wqkvz_ti->host_ptr + static_cast<size_t>(2 * qk_dim_full + r * v_dim_loc) * rb;
                                devs[r].upload_bytes_staged(w.ptr + qk_b, v_src, v_b, stage, mf_r);
                                const uint8_t* z_src = wqkvz_ti->host_ptr + static_cast<size_t>(full_conv_dim + r * v_dim_loc) * rb;
                                devs[r].upload_bytes_staged(w.ptr + qk_b + v_b, z_src, v_b, stage, mf_r);
                            }
                            lw.wqkv_z = w;
                        }
                    } else {
                        lw.fused_qkv_z = false;
                        if (tp == 1) {
                            lw.wqkv    = devs[r].upload_weight(*wqkv_ti, stage, release_if_last(*wqkv_ti, r));
                            lw.wgate_z = devs[r].upload_weight(*wga_ti,  stage, release_if_last(*wga_ti, r));
                        } else {
                            size_t rb = ggml_row_bytes(wqkv_ti->type, wqkv_ti->ne[0]);
                            DevWeight w;
                            w.type = wqkv_ti->type;
                            w.K = static_cast<int>(wqkv_ti->ne[0]);
                            w.N = conv_dim_loc;
                            w.row_bytes = rb;
                            w.expert_bytes = rb * static_cast<size_t>(conv_dim_loc);
                            w.nbytes = w.expert_bytes;
                            w.ptr = devs[r].alloc_dev<uint8_t>(w.nbytes);
                            const MappedFile* mf_r = release_if_last(*wqkv_ti, r);
                            if (gdn_shard_qk) {
                                size_t q_b = rb * static_cast<size_t>(qk_dim);
                                devs[r].upload_bytes_staged(w.ptr,       wqkv_ti->host_ptr + static_cast<size_t>(r * qk_dim) * rb, q_b, stage, mf_r);
                                devs[r].upload_bytes_staged(w.ptr + q_b, wqkv_ti->host_ptr + static_cast<size_t>(qk_dim_full + r * qk_dim) * rb, q_b, stage, mf_r);
                                size_t seg_b = rb * static_cast<size_t>(hk_local * S);
                                for (int g = 0; g < v_per_k; ++g) {
                                    size_t v_row = static_cast<size_t>(2 * qk_dim_full + (g * H_k + r * hk_local) * S);
                                    devs[r].upload_bytes_staged(w.ptr + 2 * q_b + static_cast<size_t>(g) * seg_b,
                                                                wqkv_ti->host_ptr + v_row * rb, seg_b, stage, mf_r);
                                }
                                lw.wqkv = w;

                                size_t zrb = ggml_row_bytes(wga_ti->type, wga_ti->ne[0]);
                                DevWeight wz;
                                wz.type = wga_ti->type;
                                wz.K = static_cast<int>(wga_ti->ne[0]);
                                wz.N = v_dim_loc;
                                wz.row_bytes = zrb;
                                wz.expert_bytes = zrb * static_cast<size_t>(v_dim_loc);
                                wz.nbytes = wz.expert_bytes;
                                wz.ptr = devs[r].alloc_dev<uint8_t>(wz.nbytes);
                                size_t zseg_b = zrb * static_cast<size_t>(hk_local * S);
                                const MappedFile* zmf_r = release_if_last(*wga_ti, r);
                                for (int g = 0; g < v_per_k; ++g) {
                                    size_t z_row = static_cast<size_t>((g * H_k + r * hk_local) * S);
                                    devs[r].upload_bytes_staged(wz.ptr + static_cast<size_t>(g) * zseg_b,
                                                                wga_ti->host_ptr + z_row * zrb, zseg_b, stage, zmf_r);
                                }
                                lw.wgate_z = wz;
                            } else {
                                size_t qk_b = rb * static_cast<size_t>(2 * qk_dim);
                                size_t v_b  = rb * static_cast<size_t>(v_dim_loc);
                                devs[r].upload_bytes_staged(w.ptr, wqkv_ti->host_ptr, qk_b, stage, mf_r);
                                devs[r].upload_bytes_staged(w.ptr + qk_b, wqkv_ti->host_ptr + static_cast<size_t>(2 * qk_dim_full + r * v_dim_loc) * rb, v_b, stage, mf_r);
                                lw.wqkv    = w;
                                lw.wgate_z = devs[r].upload_weight_row_slice(*wga_ti, r * v_dim_loc, v_dim_loc, stage, release_if_last(*wga_ti, r));
                            }
                        }
                    }

                    if (wba_ti) {
                        lw.fused_ba = true;
                        if (tp == 1) {
                            lw.w_ba = devs[r].upload_weight(*wba_ti, stage, release_if_last(*wba_ti, r));
                        } else {
                            size_t rb = ggml_row_bytes(wba_ti->type, wba_ti->ne[0]);
                            DevWeight w;
                            w.type = wba_ti->type;
                            w.K = static_cast<int>(wba_ti->ne[0]);
                            w.N = 2 * hv_local;
                            w.row_bytes = rb;
                            w.expert_bytes = rb * static_cast<size_t>(w.N);
                            w.nbytes = w.expert_bytes;
                            w.ptr = devs[r].alloc_dev<uint8_t>(w.nbytes);
                            const MappedFile* mf_r = release_if_last(*wba_ti, r);
                            if (gdn_shard_qk) {
                                size_t seg_b = rb * static_cast<size_t>(hk_local);
                                size_t b_b = rb * static_cast<size_t>(hv_local);
                                for (int g = 0; g < v_per_k; ++g) {
                                    size_t h0 = static_cast<size_t>(g * H_k + r * hk_local);
                                    devs[r].upload_bytes_staged(w.ptr + static_cast<size_t>(g) * seg_b,
                                                                wba_ti->host_ptr + h0 * rb, seg_b, stage, mf_r);
                                    devs[r].upload_bytes_staged(w.ptr + b_b + static_cast<size_t>(g) * seg_b,
                                                                wba_ti->host_ptr + (static_cast<size_t>(H_v) + h0) * rb, seg_b, stage, mf_r);
                                }
                            } else {
                                size_t b_b = rb * static_cast<size_t>(hv_local);
                                devs[r].upload_bytes_staged(w.ptr,       wba_ti->host_ptr + static_cast<size_t>(r * hv_local) * rb,       b_b, stage, mf_r);
                                devs[r].upload_bytes_staged(w.ptr + b_b, wba_ti->host_ptr + static_cast<size_t>(H_v + r * hv_local) * rb, b_b, stage, mf_r);
                            }
                            lw.w_ba = w;
                        }
                    } else {
                        lw.fused_ba = false;
                        if (tp == 1) {
                            lw.w_beta  = devs[r].upload_weight(*wb_ti, stage, release_if_last(*wb_ti, r));
                            lw.w_alpha = devs[r].upload_weight(*wa_ti, stage, release_if_last(*wa_ti, r));
                        } else if (gdn_shard_qk) {
                            auto upload_ba_grouped = [&](const TensorInfo& ti) -> DevWeight {
                                size_t rb = ggml_row_bytes(ti.type, ti.ne[0]);
                                DevWeight w;
                                w.type = ti.type;
                                w.K = static_cast<int>(ti.ne[0]);
                                w.N = hv_local;
                                w.row_bytes = rb;
                                w.expert_bytes = rb * static_cast<size_t>(hv_local);
                                w.nbytes = w.expert_bytes;
                                w.ptr = devs[r].alloc_dev<uint8_t>(w.nbytes);
                                size_t seg_b = rb * static_cast<size_t>(hk_local);
                                const MappedFile* mf_r = release_if_last(ti, r);
                                for (int g = 0; g < v_per_k; ++g) {
                                    size_t h0 = static_cast<size_t>(g * H_k + r * hk_local);
                                    devs[r].upload_bytes_staged(w.ptr + static_cast<size_t>(g) * seg_b,
                                                                ti.host_ptr + h0 * rb, seg_b, stage, mf_r);
                                }
                                return w;
                            };
                            lw.w_beta  = upload_ba_grouped(*wb_ti);
                            lw.w_alpha = upload_ba_grouped(*wa_ti);
                        } else {
                            lw.w_beta  = devs[r].upload_weight_row_slice(*wb_ti, r * hv_local, hv_local, stage, release_if_last(*wb_ti, r));
                            lw.w_alpha = devs[r].upload_weight_row_slice(*wa_ti, r * hv_local, hv_local, stage, release_if_last(*wa_ti, r));
                        }
                    }

                    if (tp == 1) {
                        lw.ssm_out     = devs[r].upload_weight(wout_ti, stage, release_if_last(wout_ti, r));
                        lw.ssm_conv1d  = devs[r].upload_f32(conv_ti);
                        lw.ssm_a       = devs[r].upload_f32(sa_ti);
                        lw.ssm_dt_bias = devs[r].upload_f32(dt_ti);
                    } else {
                        auto read_f32_slice = [](const TensorInfo& ti, size_t off_elems, size_t count, float* dst) {
                            if (ti.type == GGML_F32) {
                                std::memcpy(dst, ti.host_ptr + off_elems * sizeof(float), count * sizeof(float));
                            } else if (ti.type == GGML_F16) {
                                for (size_t i = 0; i < count; ++i)
                                    dst[i] = f16_bits_to_f32(rd_u16(ti.host_ptr + 2 * (off_elems + i)));
                            } else if (ti.type == GGML_BF16) {
                                for (size_t i = 0; i < count; ++i)
                                    dst[i] = bf16_bits_to_f32(rd_u16(ti.host_ptr + 2 * (off_elems + i)));
                            } else {
                                throw std::runtime_error("Expected F32/F16/BF16 tensor: " + ti.name);
                            }
                        };
                        std::vector<float> conv_buf(static_cast<size_t>(conv_dim_loc) * 4);
                        if (gdn_shard_qk) {
                            std::vector<std::pair<int, int>> out_ranges;
                            out_ranges.reserve(static_cast<size_t>(v_per_k));
                            for (int g = 0; g < v_per_k; ++g) {
                                out_ranges.emplace_back((g * H_k + r * hk_local) * S, hk_local * S);
                            }
                            lw.ssm_out = devs[r].upload_weight_col_slices(wout_ti, out_ranges, stage, release_if_last(wout_ti, r));

                            // ssm_conv1d: Q_loc, K_loc, then grouped V_loc
                            read_f32_slice(conv_ti, static_cast<size_t>(r * qk_dim) * 4,
                                           static_cast<size_t>(qk_dim) * 4, conv_buf.data());
                            read_f32_slice(conv_ti, static_cast<size_t>(qk_dim_full + r * qk_dim) * 4,
                                           static_cast<size_t>(qk_dim) * 4, conv_buf.data() + static_cast<size_t>(qk_dim) * 4);
                            for (int g = 0; g < v_per_k; ++g) {
                                size_t v_off = static_cast<size_t>(2 * qk_dim_full + (g * H_k + r * hk_local) * S);
                                read_f32_slice(conv_ti, v_off * 4, static_cast<size_t>(hk_local * S) * 4,
                                               conv_buf.data() + static_cast<size_t>(2 * qk_dim + g * hk_local * S) * 4);
                            }
                            lw.ssm_conv1d = devs[r].alloc_dev<float>(conv_buf.size());
                            devs[r].q.memcpy(lw.ssm_conv1d, conv_buf.data(), conv_buf.size() * sizeof(float));
                            devs[r].q.wait();

                            std::vector<float> sa_buf(static_cast<size_t>(hv_local));
                            std::vector<float> dt_buf(static_cast<size_t>(hv_local));
                            for (int g = 0; g < v_per_k; ++g) {
                                size_t h0 = static_cast<size_t>(g * H_k + r * hk_local);
                                read_f32_slice(sa_ti, h0, static_cast<size_t>(hk_local), sa_buf.data() + static_cast<size_t>(g * hk_local));
                                read_f32_slice(dt_ti, h0, static_cast<size_t>(hk_local), dt_buf.data() + static_cast<size_t>(g * hk_local));
                            }
                            lw.ssm_a = devs[r].alloc_dev<float>(sa_buf.size());
                            lw.ssm_dt_bias = devs[r].alloc_dev<float>(dt_buf.size());
                            devs[r].q.memcpy(lw.ssm_a, sa_buf.data(), sa_buf.size() * sizeof(float));
                            devs[r].q.memcpy(lw.ssm_dt_bias, dt_buf.data(), dt_buf.size() * sizeof(float));
                            devs[r].q.wait();
                        } else {
                            lw.ssm_out = devs[r].upload_weight_col_slice(wout_ti, r * v_dim_loc, v_dim_loc, stage, release_if_last(wout_ti, r));
                            read_f32_slice(conv_ti, 0, static_cast<size_t>(2 * qk_dim) * 4, conv_buf.data());
                            read_f32_slice(conv_ti, static_cast<size_t>(2 * qk_dim_full + r * v_dim_loc) * 4,
                                           static_cast<size_t>(v_dim_loc) * 4,
                                           conv_buf.data() + static_cast<size_t>(2 * qk_dim) * 4);
                            lw.ssm_conv1d = devs[r].alloc_dev<float>(conv_buf.size());
                            devs[r].q.memcpy(lw.ssm_conv1d, conv_buf.data(), conv_buf.size() * sizeof(float));
                            devs[r].q.wait();
                            lw.ssm_a       = devs[r].upload_f32(sa_ti, r * hv_local, hv_local);
                            lw.ssm_dt_bias = devs[r].upload_f32(dt_ti, r * hv_local, hv_local);
                        }
                    }
                    lw.ssm_norm   = devs[r].upload_f32(sn_ti);
                }
            }

            // FFN: Routed MoE + Gated Shared Expert (or Dense fallback)
            const TensorInfo* router_ti = gguf.find(pre + "ffn_gate_inp.weight");
            bool layer_moe = (has_moe && router_ti != nullptr);
            if (layer_moe) {
                const TensorInfo* gu_ti  = gguf.find(pre + "ffn_gate_up_exps.weight");
                const TensorInfo* ge_ti  = gu_ti ? nullptr : &gguf.require(pre + "ffn_gate_exps.weight");
                const TensorInfo* ue_ti  = gu_ti ? nullptr : &gguf.require(pre + "ffn_up_exps.weight");
                if (ge_ti && ue_ti) {
                    qwen4_mixed_gu::require_gate_up_pair(*ge_ti, *ue_ti, l);
                    if (ge_ti->ne[0] != static_cast<uint64_t>(cfg.n_embd) ||
                        ge_ti->ne[1] != static_cast<uint64_t>(cfg.expert_ff_len) ||
                        ge_ti->ne[2] != static_cast<uint64_t>(cfg.expert_count) ||
                        ge_ti->ne[3] != 1 || ue_ti->ne[3] != 1) {
                        throw std::runtime_error("Unexpected ffn_gate_exps / ffn_up_exps shape on layer " + std::to_string(l));
                    }
                }
                const TensorInfo& de_ti  = gguf.require(pre + "ffn_down_exps.weight");
                if (de_ti.ne[0] != static_cast<uint64_t>(cfg.expert_ff_len) ||
                    de_ti.ne[1] != static_cast<uint64_t>(cfg.n_embd) ||
                    de_ti.ne[2] != static_cast<uint64_t>(cfg.expert_count) ||
                    de_ti.ne[3] != 1) {
                    throw std::runtime_error("Unexpected ffn_down_exps shape on layer " + std::to_string(l));
                }
                int layer_ff_ways = moe_ff_ways;
                const auto down_block = ggml_block_elems(de_ti.type);
                while (layer_ff_ways > 1 && (cfg.expert_ff_len / layer_ff_ways) % down_block != 0)
                    layer_ff_ways /= 2;
                const int layer_ep_ways = tp / layer_ff_ways;
                const int layer_ff_local = cfg.expert_ff_len / layer_ff_ways;
                const int layer_exp_local = cfg.expert_count / layer_ep_ways;
                const TensorInfo* gs_ti  = gguf.find(pre + "ffn_gate_shexp.weight");
                const TensorInfo* us_ti  = gguf.find(pre + "ffn_up_shexp.weight");
                // Split a pre-fused shared projection into two row views. The existing
                // upload packs each rank's gate and up slices contiguously.
                TensorInfo gate_view, up_view;
                if (const auto* gu = gguf.find(pre + "ffn_gate_up_shexp.weight")) {
                    gate_view = *gu;
                    gate_view.ne[1] /= 2;
                    gate_view.nbytes /= 2;
                    up_view = gate_view;
                    up_view.host_ptr += gate_view.nbytes;
                    up_view.offset += gate_view.nbytes;
                    gs_ti = &gate_view;
                    us_ti = &up_view;
                }
                const TensorInfo* ds_ti  = gguf.find(pre + "ffn_down_shexp.weight");
                const TensorInfo* gis_ti = gguf.find(pre + "ffn_gate_inp_shexp.weight");
                const int n_shexp_tensors = (gs_ti != nullptr) + (us_ti != nullptr) + (ds_ti != nullptr);
                if (n_shexp_tensors > 0 && n_shexp_tensors < 3) {
                    throw std::runtime_error("Incomplete shared-expert tensor group on layer " + std::to_string(l));
                }
                const int sff_full = gs_ti ? static_cast<int>(gs_ti->ne[1]) : 0;
                if (sff_full > 0 && shexp_ff == 0) shexp_ff = sff_full;
                int shexp_ways = 1;
                if (gs_ti && us_ti && ds_ti && tp > 1 && !local_mtp_layer) {
                    const int s_bl = static_cast<int>(ggml_block_elems(ds_ti->type));
                    for (int sw = tp; sw >= 2; sw /= 2) {
                        if ((tp % sw == 0) && (sff_full % sw == 0) && ((sff_full / sw) % s_bl == 0)) {
                            shexp_ways = sw;
                            break;
                        }
                    }
                }

                for (int r = 0; r < r_end; ++r) {
                    auto& lw = ranks[r].layers[l];
                    const bool unsharded = (tp == 1) || local_mtp_layer;
                    lw.is_moe = true;
                    bool rtr_bf16 = false;
                    lw.w_router = router_bf16_enabled
                        ? devs[r].upload_weight_bf16_if_exact(*router_ti, stage, release_if_last(*router_ti, r), &rtr_bf16)
                        : devs[r].upload_weight(*router_ti, stage, release_if_last(*router_ti, r));
                    if (r == 0 && rtr_bf16) ++router_bf16_certified_layers;
                    const int ep_idx = r / layer_ff_ways;
                    const int ff_idx = r % layer_ff_ways;
                    const int exp0   = ep_idx * layer_exp_local;
                    const int ff0    = ff_idx * layer_ff_local;
                    lw.moe_e_lo   = unsharded ? 0                 : exp0;
                    lw.moe_e_hi   = unsharded ? cfg.expert_count  : (exp0 + layer_exp_local);
                    lw.moe_ff_loc = unsharded ? cfg.expert_ff_len : layer_ff_local;
                    lw.moe_ep_w   = unsharded ? 1                 : layer_ep_ways;
                    if (gu_ti) {
                        lw.fused_moe_gu = true;
                        if (unsharded) {
                            lw.w_gate_exps = devs[r].upload_weight(*gu_ti, stage, release_if_last(*gu_ti, r));
                        } else if (layer_ff_ways == 1) {
                            lw.w_gate_exps = devs[r].upload_weight_expert_slice(*gu_ti, exp0, layer_exp_local, stage, release_if_last(*gu_ti, r));
                        } else {
                            lw.w_gate_exps = devs[r].upload_weight_expert_gate_up_row_slice(
                                *gu_ti, exp0, layer_exp_local, cfg.expert_ff_len, ff0, layer_ff_local, stage, release_if_last(*gu_ti, r));
                        }
                    } else {
                        lw.fused_moe_gu = false;
                        if (unsharded) {
                            lw.w_gate_exps = devs[r].upload_weight(*ge_ti, stage, release_if_last(*ge_ti, r));
                            lw.w_up_exps   = devs[r].upload_weight(*ue_ti, stage, release_if_last(*ue_ti, r));
                        } else if (layer_ff_ways == 1) {
                            lw.w_gate_exps = devs[r].upload_weight_expert_slice(*ge_ti, exp0, layer_exp_local, stage, release_if_last(*ge_ti, r));
                            lw.w_up_exps   = devs[r].upload_weight_expert_slice(*ue_ti, exp0, layer_exp_local, stage, release_if_last(*ue_ti, r));
                        } else {
                            lw.w_gate_exps = devs[r].upload_weight_expert_row_slice(*ge_ti, exp0, layer_exp_local, ff0, layer_ff_local, stage, release_if_last(*ge_ti, r));
                            lw.w_up_exps   = devs[r].upload_weight_expert_row_slice(*ue_ti, exp0, layer_exp_local, ff0, layer_ff_local, stage, release_if_last(*ue_ti, r));
                        }
                    }
                    if (unsharded) {
                        lw.w_down_exps = devs[r].upload_weight(de_ti, stage, release_if_last(de_ti, r));
                    } else if (layer_ff_ways == 1) {
                        lw.w_down_exps = devs[r].upload_weight_expert_slice(de_ti, exp0, layer_exp_local, stage, release_if_last(de_ti, r));
                    } else {
                        lw.w_down_exps = devs[r].upload_weight_expert_col_slice(de_ti, exp0, layer_exp_local, ff0, layer_ff_local, stage, release_if_last(de_ti, r));
                    }

                    if (gs_ti && us_ti && ds_ti) {
                        // When tp==4 and shexp_ways==2 (e.g. blk.40 Q5_K), assign halves to r=0 and r=2
                        // (one per EP group) instead of r=0 and r=1 to avoid stacking shared-expert work on EP=0!
                        const bool spread_ep = (tp == 4 && shexp_ways == 2);
                        const bool rank_owns_shexp = local_mtp_layer
                            ? true
                            : ((shexp_ways == 1)
                                ? (r == 0)
                                : (spread_ep ? ((r & 1) == 0) : (r < shexp_ways)));
                        if (rank_owns_shexp) {
                            const int s_idx = (local_mtp_layer || shexp_ways == 1) ? 0 : (spread_ep ? (r >> 1) : r);
                            const int sff_loc = sff_full / shexp_ways;
                            const bool is_last_owner = local_mtp_layer ? (r == tp - 1) : (s_idx == shexp_ways - 1);
                            const MappedFile* mf_gs = is_last_owner ? gs_ti->file_ptr : nullptr;
                            const MappedFile* mf_us = is_last_owner ? us_ti->file_ptr : nullptr;
                            const MappedFile* mf_ds = is_last_owner ? ds_ti->file_ptr : nullptr;
                            lw.has_shexp = true;
                            if (gs_ti->type == us_ti->type && gs_ti->ne[0] == us_ti->ne[0]) {
                                // Fuse gate_shexp + up_shexp into a single contiguous [K, 2*sff_loc] tensor:
                                // 0 extra VRAM, 1 XMX split_x + 1 GEMM (2x WGs) on prefill, 1 fused kernel on decode!
                                DevWeight wgu;
                                wgu.type = gs_ti->type;
                                wgu.K = static_cast<int>(gs_ti->ne[0]);
                                wgu.N = 2 * sff_loc;
                                wgu.n_experts = 1;
                                wgu.row_bytes = ggml_row_bytes(gs_ti->type, gs_ti->ne[0]);
                                const size_t half_b = wgu.row_bytes * static_cast<size_t>(sff_loc);
                                wgu.expert_bytes = 2u * half_b;
                                wgu.nbytes = wgu.expert_bytes;
                                wgu.ptr = devs[r].alloc_dev<uint8_t>(wgu.nbytes);
                                const size_t row_off_b = static_cast<size_t>(s_idx * sff_loc) * wgu.row_bytes;
                                devs[r].upload_bytes_staged(wgu.ptr,          gs_ti->host_ptr + row_off_b, half_b, stage, mf_gs);
                                devs[r].upload_bytes_staged(wgu.ptr + half_b, us_ti->host_ptr + row_off_b, half_b, stage, mf_us);
                                lw.fused_shexp_gu = true;
                                lw.w_gate_shexp = wgu;
                            } else if (shexp_ways > 1) {
                                lw.w_gate_shexp = devs[r].upload_weight_row_slice(*gs_ti, s_idx * sff_loc, sff_loc, stage, mf_gs);
                                lw.w_up_shexp   = devs[r].upload_weight_row_slice(*us_ti, s_idx * sff_loc, sff_loc, stage, mf_us);
                            } else {
                                lw.w_gate_shexp = devs[r].upload_weight(*gs_ti, stage, mf_gs);
                                lw.w_up_shexp   = devs[r].upload_weight(*us_ti, stage, mf_us);
                            }
                            if (shexp_ways > 1) {
                                lw.w_down_shexp = devs[r].upload_weight_col_slice(*ds_ti, s_idx * sff_loc, sff_loc, stage, mf_ds);
                            } else {
                                lw.w_down_shexp = devs[r].upload_weight(*ds_ti, stage, mf_ds);
                            }
                            if (gis_ti) {
                                uint64_t ne = 1;
                                for (uint32_t di = 0; di < gis_ti->n_dims && di < 4; ++di) ne *= gis_ti->ne[di];
                                if (gis_ti->n_dims == 0 || ne != static_cast<uint64_t>(cfg.n_embd))
                                    throw std::runtime_error("Qwen4: unexpected ffn_gate_inp_shexp element count on layer " + std::to_string(l));
                                lw.w_gate_inp_shexp = devs[r].upload_f32(*gis_ti);
                            }
                        }
                    }
                    devs[r].q.wait();
                }
            } else {
                const TensorInfo& wg_ti = gguf.require(pre + "ffn_gate.weight");
                const TensorInfo& wu_ti = gguf.require(pre + "ffn_up.weight");
                const TensorInfo& wd_ti = gguf.require(pre + "ffn_down.weight");
                for (int r = 0; r < r_end; ++r) {
                    auto& lw = ranks[r].layers[l];
                    const bool unsharded = (tp == 1) || local_mtp_layer;
                    if (unsharded) {
                        lw.wgate = devs[r].upload_weight(wg_ti, stage, release_if_last(wg_ti, r));
                        lw.wup   = devs[r].upload_weight(wu_ti, stage, release_if_last(wu_ti, r));
                        lw.wdown = devs[r].upload_weight(wd_ti, stage, release_if_last(wd_ti, r));
                    } else {
                        lw.wgate = devs[r].upload_weight_row_slice(wg_ti, r * ff_local, ff_local, stage, release_if_last(wg_ti, r));
                        lw.wup   = devs[r].upload_weight_row_slice(wu_ti, r * ff_local, ff_local, stage, release_if_last(wu_ti, r));
                        lw.wdown = devs[r].upload_weight_col_slice(wd_ti, r * ff_local, ff_local, stage, release_if_last(wd_ti, r));
                    }
                    devs[r].q.wait();
                }
            }

            // MTP extra weights on blk.40
            if (l >= n_trunk) {
                const TensorInfo* eh_ti = gguf.find(pre + "nextn.eh_proj.weight");
                const TensorInfo& en_ti = gguf.require(pre + "nextn.enorm.weight");
                const TensorInfo& hn_ti = gguf.require(pre + "nextn.hnorm.weight");
                for (int r = 0; r < r_end; ++r) {
                    auto& lw = ranks[r].layers[l];
                    if (eh_ti) {
                        lw.mtp_eh_proj = devs[r].upload_weight(*eh_ti, stage, release_if_last(*eh_ti, r));
                    } else {
                        const auto& emb = gguf.require(pre + "nextn.fc_embedding.weight");
                        const auto& hid = gguf.require(pre + "nextn.fc_hidden.weight");
                        lw.mtp_split_eh = true;
                        lw.mtp_fc_emb = devs[r].upload_weight(emb, stage, release_if_last(emb, r));
                        lw.mtp_fc_hid = devs[r].upload_weight(hid, stage, release_if_last(hid, r));
                    }
                    lw.mtp_enorm   = upload_norm(r, en_ti, hf_layout);
                    lw.mtp_hnorm   = upload_norm(r, hn_ti, hf_layout);
                    lw.mtp_hc_head = load_hc_weights(gguf, stage, hf_layout, r,
                                                     pre + "nextn.hc_head_norm.weight", "",
                                                     pre + "nextn.hc_head_down.weight", "",
                                                     pre + "nextn.hc_head_up.weight", false);
                }
            }
        }
    }

    // Unified HuggingFace Safetensors Constructor:
    //   - Clean-Room Native XeBit4 (xebit_qwen4/1 + ngram_int8_row128.bin + lm_head_draft, 1x / 2x / 4x TP)
    //   - Pure Lossless Native BF16 (direct 128-shard BF16 PLE + 4-way n_ff MoE + fast 1-pass loader, 1x / 2x / 4x TP)
    Qwen4Graph(const SafetensorsSet& sf, const std::vector<int>& cards, int ctx_limit, bool use_q8_kv,
               int req_mtp_draft = -1, int num_slots = 1, const AdaptiveMtpConfig& req_mtp_adaptive = {},
               const std::string& req_dflash_dir = "", int req_spec_k = -1)
        : cfg(sf.cfg), q8_kv(use_q8_kv), tp(static_cast<int>(cards.size())),
          prof_on(b70_prof_enabled()),
          prof_prefill("prefill", prof_on),
          prof_decode("decode", prof_on) {
        const bool is_xe = cfg.is_xebit4_hf;
        if (is_xe && (cfg.n_embd % 8 || cfg.expert_ff_len % 8))
            throw std::runtime_error("XeBit4 dimensions must align to packed words");
        if (tp != 1 && tp != 2 && tp != 4) {
            throw std::invalid_argument(std::string("Qwen4Graph(") + (is_xe ? "XeBit4" : "BF16") +
                                        ") supports TP of 1, 2, or 4 (got " + std::to_string(tp) + ")");
        }
        if (!req_dflash_dir.empty() && num_slots < 1)
            throw std::invalid_argument("Qwen4Graph: --dflash supports --slots 1..8");
        if (num_slots > MAX_WIDE_SLOTS) {
            throw std::runtime_error("Qwen4Graph supports up to " + std::to_string(MAX_WIDE_SLOTS) +
                                     " wide slots (got " + std::to_string(num_slots) + ")");
        }
        wide_slots = std::max(1, num_slots);
        logit_batch_cap = std::max(MAX_LOGIT_BATCH, wide_slots);
        slot_token_history.resize(static_cast<size_t>(wide_slots));
        reset_slot_checkpoints();

        hc      = cfg.hc_mult;
        hc_dim  = hc * cfg.n_embd;
        hc_lr   = cfg.hc_low_rank;
        n_trunk = cfg.n_trunk_layers();
        has_moe = (cfg.expert_count > 0);
        has_ple = (sf.has_ple_bin || sf.has_ple_sharded) && (cfg.ple_n_heads > 0);
        has_mtp = (cfg.nextn_predict_layers >= 1 && n_trunk < cfg.n_layers &&
                   (!sf.mtp_override.tensors.empty() || (sf.has_xebit4("mtp.fc_embedding") && sf.has_xebit4("mtp.fc_hidden")) ||
                    (sf.find("mtp.fc_embedding.weight") != nullptr && sf.find("mtp.fc_hidden.weight") != nullptr)));
        mtp_draft = startup_mtp_depth(req_mtp_draft, req_mtp_adaptive.enabled, req_dflash_dir.empty());
        apply_spec_request(req_mtp_draft, req_dflash_dir, req_spec_k, !sf.mtp_override.tensors.empty());
        mtp_adaptive = req_mtp_adaptive;
        if (mtp_draft <= 0 || wide_slots > 1) mtp_adaptive.enabled = false;
        if (mtp_adaptive.enabled) {
            const int def_min_nd = 1;
            const int def_dt_min_d = (tp > 1) ? 2 : 1;
            mtp_min_nd = std::max(1, std::min(mtp_draft, env_int("B70_MTP_MIN_ND", def_min_nd)));
            mtp_drop_tail_min_d = std::max(1, env_int("B70_MTP_DROP_TAIL_D", def_dt_min_d));
        } else {
            mtp_min_nd = 1;
            mtp_drop_tail_min_d = 1;
        }
        configure_state_slabs();
        router_bf16_enabled = true;

        const bool has_draft_lmh = is_xe && sf.has_xebit4("lm_head_draft");
        const int mtp_shortlist_req = env_int("B70_MTP_SHORTLIST", 81920);
        const bool want_draft_head = (mtp_draft > 0 && has_mtp) || (spec_max > 0);
        const bool want_shortlist_ids = (want_draft_head && mtp_shortlist_req > 0 && mtp_shortlist_req < cfg.vocab_size);
        use_mtp_shortlist = (want_draft_head && (want_shortlist_ids || has_draft_lmh));
        mtp_shortlist_size = want_shortlist_ids ? mtp_shortlist_req : 0;

        max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        tp_local_mtp = (tp > 1) && (mtp_draft > 0) && has_mtp && env_flag("B70_TP_LOCAL_MTP", true);
        configure_prefill_caps();
        H_k = cfg.ssm_group_count;
        H_v = cfg.ssm_time_step_rank;
        S   = cfg.ssm_state_size;
        if (cfg.n_heads % tp != 0 || H_v % tp != 0) {
            throw std::runtime_error(std::string("Qwen4(") + (is_xe ? "XeBit4" : "BF16") +
                                     ") attention/GDN head counts not divisible by TP=" + std::to_string(tp));
        }
        h_local  = cfg.n_heads / tp;
        kv_local = (cfg.n_kv_heads >= tp) ? (cfg.n_kv_heads / tp) : 1;
        hv_local = H_v / tp;
        // HF grouped GDN layout: V heads [r*hv_local..(r+1)*hv_local) belong strictly to Q/K heads [r*hk_local..(r+1)*hk_local)!
        const int gdn_k_align = is_xe ? cfg.had_block : 256;
        gdn_shard_qk = (tp > 1) && (H_v % H_k == 0) && (H_k % tp == 0) && (((H_k / tp) * S) % gdn_k_align == 0);
        hk_local     = gdn_shard_qk ? (H_k / tp) : H_k;
        qk_dim_full  = H_k * S;
        qk_dim       = hk_local * S;
        v_dim_loc    = hv_local * S;
        conv_dim_loc = 2 * qk_dim + v_dim_loc;

        // MoE n_ff-split:
        //   - XeBit4 had_block=128: FF=512 splits cleanly 2-way (256%128==0) on TP=2 and 4-way (128%128==0) on TP=4!
        //   - Pure BF16 has no 256-elem K-quant block limit -> 4-way n_ff-split (128%16==0, 0.0% expert skew!) on TP=4!
        const int moe_k_align = is_xe ? cfg.had_block : 16;
        moe_ep_ways  = has_moe ? tp : 1;
        moe_ff_ways  = 1;
        moe_ff_local = has_moe ? cfg.expert_ff_len : 0;
        if (has_moe && tp > 1 && env_flag("B70_MOE_FF_SPLIT", true)) {
            for (int ff_w = tp; ff_w >= 2; ff_w /= 2) {
                if ((tp % ff_w) != 0) continue;
                const int ep_w = tp / ff_w;
                if ((cfg.expert_ff_len % ff_w) != 0 || (cfg.expert_count % ep_w) != 0) continue;
                const int ff_loc = cfg.expert_ff_len / ff_w;
                if ((ff_loc % moe_k_align) != 0) continue;
                moe_ff_ways  = ff_w;
                moe_ep_ways  = ep_w;
                moe_ff_local = ff_loc;
                break;
            }
        }
        ff_local  = has_moe ? moe_ff_local : (cfg.n_ff / tp);
        exp_local = has_moe ? (cfg.expert_count / moe_ep_ways) : 0;
        shexp_ff  = has_moe ? cfg.expert_shared_ff_len : 0;

        idx_n_head = cfg.indexer_n_head > 0 ? cfg.indexer_n_head : 4;
        idx_dim    = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : 128;
        kpool      = cfg.indexer_kpool > 0 ? cfg.indexer_kpool : 4;
        top_k      = cfg.indexer_top_k > 0 ? cfg.indexer_top_k : 2048;
        configure_slot_context();
        n_top_pool = std::max(1, top_k / kpool);
        max_blocks = (max_ctx + kpool - 1) / kpool + 1;
        raw_ring_cap = std::max(RAW_RING, prefill_mb_cap + kpool + MAX_MTP_DRAFT + 64);

        // PLE table initialization: external INT8+BF16 binary (XeBit4) OR direct 128-shard BF16 PLE (io_uring + pread + PLERowCache!)
        if (has_ple) {
            if (sf.has_ple_bin) {
                ple_is_sharded = false;
                ple_head_dim   = static_cast<int>(sf.ple_header.row_dim);
                ple_emb_dim    = ple_head_dim * cfg.ple_n_heads;
                ple_table_type = GGML_PLE_INT8_BF16;
                ple_row_bytes  = static_cast<size_t>(sf.ple_header.row_stride);
                ple_n_rows     = static_cast<int64_t>(sf.ple_header.num_rows);
                ple_scale      = 1.0f;
                validate_ple_metadata(
                    cfg.ple_ngram_size, cfg.ple_heads_per_ngram, cfg.ple_n_heads,
                    ple_head_dim, static_cast<uint64_t>(ple_head_dim), ple_n_rows,
                    cfg.ple_layer_multipliers, cfg.ple_head_offsets, cfg.ple_head_vocab_sizes
                );
                ple_owned_file = std::make_unique<MappedFile>(sf.ple_bin_path, /*random_access=*/true);
                ple_file_off   = sf.ple_header.data_offset;
                ple_table_ptr  = ple_owned_file->data + ple_file_off;
                ple_owned_file->advise_random(ple_table_ptr, static_cast<size_t>(ple_n_rows) * ple_row_bytes);
            } else {
                ple_is_sharded = true;
                ple_sharded_tbl = sf.ple_sharded;
                ple_shard_physical_order = ple_sharded_tbl.physical_order_matches_rows();
                ple_table_type = GGML_PLE_BF16_SHARDED;
                ple_head_dim = ple_sharded_tbl.row_dim;
                ple_emb_dim  = cfg.ple_n_heads * ple_head_dim;
                ple_row_bytes = ple_sharded_tbl.row_bytes;
                ple_n_rows    = ple_sharded_tbl.total_rows;
                ple_scale     = 1.0f;
                validate_ple_metadata(
                    cfg.ple_ngram_size, cfg.ple_heads_per_ngram, cfg.ple_n_heads,
                    ple_head_dim, static_cast<uint64_t>(ple_head_dim), ple_n_rows,
                    cfg.ple_layer_multipliers, cfg.ple_head_offsets, cfg.ple_head_vocab_sizes
                );
                ple_sharded_files.reserve(ple_sharded_tbl.file_paths.size());
                for (const std::string& fp : ple_sharded_tbl.file_paths) {
                    ple_sharded_files.push_back(std::make_unique<MappedFile>(fp, /*random_access=*/true));
                }
            }
            ple_rows_buf.resize(static_cast<size_t>(prefill_chunk_cap) * cfg.ple_n_heads);
            ple_host_buf.resize(static_cast<size_t>(prefill_chunk_cap) * ple_emb_dim);
            const int req_cache_rows = env_int("B70_PLE_CACHE_ROWS", 262144);
            if (req_cache_rows > 0) {
                ple_cache.init(static_cast<size_t>(req_cache_rows), ple_row_bytes);
            }
            ple_upload_evs.resize(tp);
            ple_ev_valid.assign(tp, 0);
            ple_madvise = env_flag("B70_PLE_MADVISE", true);
#ifndef _WIN32
            ple_use_pread = env_flag("B70_PLE_PREAD", true);
            ple_fadvise   = env_flag("B70_PLE_FADVISE", false);
            if (env_flag("B70_PLE_URING", true)) {
                if (!ple_is_sharded && ple_owned_file && ple_owned_file->fd >= 0) {
                    (void)ple_uring.init(ple_owned_file->fd, ple_file_off, ple_row_bytes, ple_n_rows);
                } else if (ple_is_sharded && !ple_sharded_files.empty() && ple_sharded_files[0]->fd >= 0) {
                    (void)ple_uring.init(ple_sharded_files[0]->fd, 0u, ple_row_bytes, ple_n_rows);
                }
            }
#else
            ple_use_pread = false;
            ple_fadvise   = false;
#endif
        }

        h_tok_stage.resize(tp);
        h_slot_stage.resize(tp);
        h_pos_stage.resize(tp);
        h_mtp_tok_stage.resize(tp);
        for (int r = 0; r < tp; ++r) {
            h_tok_stage[r].resize(prefill_chunk_cap);
            h_slot_stage[r].resize(MAX_WIDE_SLOTS);
            h_pos_stage[r].resize(MAX_WIDE_SLOTS);
            h_mtp_tok_stage[r].resize(MAX_PREFILL_CHUNK);
        }
        h_draft_stage.resize(MAX_MTP_DRAFT);
        h_draft_prob.resize(2u * tp * DRAFT_PROB_STRIDE);
        argmax_pair_host.resize(2u * tp * ARGMAX_STRIDE);
        tok_upload_evs.resize(tp);
        slot_upload_evs.resize(tp);
        pos_upload_evs.resize(tp);
        mtp_tok_upload_evs.resize(tp);
        tok_ev_valid.assign(tp, 0);
        slot_ev_valid.assign(tp, 0);
        pos_ev_valid.assign(tp, 0);
        mtp_tok_ev_valid.assign(tp, 0);

        auto gpus = enumerate_intel_gpus();
        const bool want_discard_ev = !prof_on && env_flag("B70_DISCARD_EVENTS", true) &&
                                     (tp == 1 || (env_flag("B70_TP_RAW_L0", true) && env_flag("B70_TP_RAW_BCS", true)));
        devs.reserve(tp);
        for (size_t i = 0; i < cards.size(); ++i) {
            const int c = cards[i];
            if (c < 0 || c >= static_cast<int>(gpus.size())) {
                throw std::runtime_error("Invalid GPU card index " + std::to_string(c));
            }
            for (size_t j = 0; j < i; ++j) {
                if (cards[j] == c) {
                    throw std::runtime_error("Duplicate GPU card index " + std::to_string(c) + " in --cards");
                }
            }
            devs.emplace_back(gpus[c], c, want_discard_ev);
        }
        apply_vram_caps_from_env(devs);   // B70_VRAM_CAP_MIB, by rank order. The prefill caps below read total_mem().
        reconfigure_prefill_caps_for_devices();
        if (is_xe) {
            bool all_neo_2644 = !devs.empty();
            for (const auto& dc : devs) {
                if (!l0_driver_at_least_neo_26_44(dc.dev)) { all_neo_2644 = false; break; }
            }
            xebit4_set_multi_gpu(tp > 1, all_neo_2644);
        }
        if (tp > 1) {
            q_copy.reserve(tp);
            for (int r = 0; r < tp; ++r) q_copy.emplace_back(make_bcs_copy_queue(devs[r], prof_on));
        }
        ranks.resize(tp);
        if (tp > 1) {
            allreduce.init(tp, static_cast<size_t>(prefill_mb_cap) * cfg.n_embd);
            (void)allreduce.init_l0(devs);
#if defined(B70_HAS_L0_BCS_INTEROP)
            if (pipelined_prefill_enabled) (void)bcs_pipe.init(devs);
#endif
        }
        if (has_ple) {
            const int hw_thr = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
            const int def_thr = (tp == 1) ? std::max(4, std::min(16, hw_thr)) : 12;
            const int req_thr = env_int("B70_PLE_THREADS", def_thr);
            if (tp == 1) {
                ple_n_threads = std::max(1, std::min({req_thr, hw_thr, 1 + PLEAsyncPool::MAX_BG}));
                const int bg = (req_thr <= 0) ? 0 : std::max(1, std::min(PLEAsyncPool::MAX_BG, std::max(1, ple_n_threads - 1)));
                if (bg > 0) ple_pool.init(bg);
            } else if (req_thr > 0) {
                std::vector<int> used_cpus;
                if (allreduce.pool.rank0_cpu >= 0) used_cpus.push_back(allreduce.pool.rank0_cpu);
                for (int w = 0; w < allreduce.pool.n_workers; ++w) {
                    if (allreduce.pool.slots[w] && allreduce.pool.slots[w]->target_cpu >= 0) {
                        used_cpus.push_back(allreduce.pool.slots[w]->target_cpu);
                    }
                }
                const auto allowed = tp_query_allowed_cpus();
                std::vector<int> spare_cpus;
                for (int c : allowed) {
                    bool in_use = false;
                    for (int u : used_cpus) if (u == c) { in_use = true; break; }
                    if (!in_use) spare_cpus.push_back(c);
                }
                const int max_bg = std::min(PLEAsyncPool::MAX_BG, req_thr);
                if (max_bg > 0 && !spare_cpus.empty()) {
                    std::vector<int> bg_cpus(static_cast<size_t>(max_bg));
                    for (int w = 0; w < max_bg; ++w) bg_cpus[static_cast<size_t>(w)] = spare_cpus[static_cast<size_t>(w) % spare_cpus.size()];
                    ple_n_threads = max_bg;
                    ple_pool.init(max_bg, bg_cpus);
                }
            }
        }

        const bool q8_hc  = is_xe && !env_flag("B70_XEBIT4_BF16_HC",  false);
        // The default LM head upload quantizes the publisher BF16 weights to Q8P.
        const bool q8_lmh = is_xe && !env_flag("B70_XEBIT4_BF16_LMH", false);
        const bool q8_ba  = is_xe && !env_flag("B70_XEBIT4_BF16_BA",  false);
        std::vector<uint8_t> stage(16u * 1024u * 1024u);
        std::vector<uint8_t> moe_src_buf;
        std::vector<std::vector<uint8_t>> moe_rank_stage;
        if (!is_xe && tp > 1 && moe_ep_ways == 1 && moe_ff_ways == tp) {
            moe_src_buf.resize(64u * 1024u * 1024u);
            moe_rank_stage.resize(static_cast<size_t>(tp));
            for (int r = 0; r < tp; ++r) moe_rank_stage[static_cast<size_t>(r)].resize(16u * 1024u * 1024u);
        }
        auto read_sf_chunk_seq = [](const SFTensorInfo& ti, size_t rel_off, size_t nbytes, uint8_t* dst) {
            ti.check_span(rel_off, nbytes);
#if defined(__linux__)
            if (ti.file_ptr && ti.file_ptr->fd >= 0) {
                const int fd = ti.file_ptr->fd;
                const uint64_t base_off = ti.file_offset + static_cast<uint64_t>(rel_off);
                size_t done = 0;
                while (done < nbytes) {
                    const ssize_t got = ::pread(fd, dst + done, nbytes - done, static_cast<off_t>(base_off + done));
                    if (got <= 0) break;
                    done += static_cast<size_t>(got);
                }
                if (done == nbytes) {
                    ::posix_fadvise(fd, static_cast<off_t>(base_off), static_cast<off_t>(nbytes), POSIX_FADV_DONTNEED);
                    return;
                }
            }
#endif
            std::memcpy(dst, ti.host_ptr + rel_off, nbytes);
            ti.release_pages(rel_off, nbytes);
        };
        auto rel_sf = [&](const SFTensorInfo& ti, int r) -> const MappedFile* {
            return (r == tp - 1) ? ti.file_ptr : nullptr;
        };
        auto upload_xe2d = [&](int r, const std::string& pfx, int n0 = 0, int nc = -1, int k0 = 0, int kc = -1) -> DevWeight {
            const auto& qt = sf.require(pfx + ".q_pack");
            const auto& ut = sf.require(pfx + ".u_pack");
            const auto& dt = sf.require(pfx + ".d_row");
            return devs[r].upload_sf_xebit4_2d(qt, ut, dt, cfg.had_seed, cfg.had_block, n0, nc, k0, kc, &stage, r == tp - 1);
        };
        auto load_sf_hc = [&](int r, const std::string& pfx, bool need_inject) -> HCWeights {
            HCWeights w;
            w.norm = devs[r].upload_sf_f32(sf.require(pfx + ".hc_norm.weight"), /*add_offset=*/1.0f);
            if (is_xe && sf.has_xebit4(pfx + ".input_mix_weight_down")) {
                w.fused_down_inject = false;
                w.down = upload_xe2d(r, pfx + ".input_mix_weight_down");
                w.up   = upload_xe2d(r, pfx + ".input_mix_weight_up");
                if (need_inject) {
                    const auto& it = sf.require(pfx + ".block_inject_weight.weight");
                    w.inject = devs[r].upload_sf_2d_bf16_or_q8p(it, false, 0, 0, stage, rel_sf(it, r));
                }
            } else if (is_xe) {
                const auto& dt = sf.require(pfx + ".input_mix_weight_down.weight");
                const auto& ut = sf.require(pfx + ".input_mix_weight_up.weight");
                w.up = devs[r].upload_sf_2d_bf16_or_q8p(ut, q8_hc, 0, 0, stage, rel_sf(ut, r));
                if (need_inject) {
                    const auto& it = sf.require(pfx + ".block_inject_weight.weight");
                    w.fused_down_inject = true;
                    w.down_inject = devs[r].upload_sf_2d_concat_bf16_or_q8p(
                        dt, 0, static_cast<int>(dt.shape.at(0)),
                        it, 0, static_cast<int>(it.shape.at(0)),
                        q8_hc, stage, rel_sf(dt, r), rel_sf(it, r));
                } else {
                    w.fused_down_inject = false;
                    w.down = devs[r].upload_sf_2d_bf16_or_q8p(dt, q8_hc, 0, 0, stage, rel_sf(dt, r));
                }
            } else {
                const auto& dt = sf.require(pfx + ".input_mix_weight_down.weight");
                const auto& ut = sf.require(pfx + ".input_mix_weight_up.weight");
                w.up = devs[r].upload_sf_bf16_2d(ut, 0, -1, 0, -1, stage, rel_sf(ut, r));
                if (need_inject) {
                    const auto& it = sf.require(pfx + ".block_inject_weight.weight");
                    w.fused_down_inject = true;
                    w.down_inject = devs[r].upload_sf_bf16_2d_concat_n({
                        {&dt, 0, static_cast<int>(dt.shape.at(0))},
                        {&it, 0, static_cast<int>(it.shape.at(0))}
                    }, stage);
                } else {
                    w.fused_down_inject = false;
                    w.down = devs[r].upload_sf_bf16_2d(dt, 0, -1, 0, -1, stage, rel_sf(dt, r));
                }
            }
            return w;
        };

        const auto& emb_ti = sf.require("model.language_model.embed_tokens.weight");
        const auto& lm_ti  = sf.require("lm_head.weight");
        emb_ti.expect("BF16", {cfg.vocab_size, cfg.n_embd});
        lm_ti.expect("BF16", {cfg.vocab_size, cfg.n_embd});
        if (has_draft_lmh)
            sf.require("lm_head_draft.q_pack").expect("I32", {cfg.n_embd / 8, cfg.vocab_size});
        const int total_layers_to_load = (mtp_draft > 0 && has_mtp) ? (n_trunk + 1) : n_trunk;

        std::vector<int32_t> shortlist_ids;
        if (want_shortlist_ids) {
            std::vector<int32_t> specials = cfg.control_token_ids;
            if (cfg.bos_id >= 0) specials.push_back(cfg.bos_id);
            if (cfg.eos_id >= 0) specials.push_back(cfg.eos_id);
            if (cfg.eot_id >= 0) specials.push_back(cfg.eot_id);
            if (cfg.ple_eos_token_id >= 0) specials.push_back(cfg.ple_eos_token_id);
            shortlist_ids = build_mtp_shortlist_ids(cfg.vocab_size, mtp_shortlist_size, specials);
            // Round down/pad to multiple of 16 per rank for clean 16-col XeBit4 ESIMD alignment
            if (has_draft_lmh && !shortlist_ids.empty()) {
                const int align_v = 16 * tp;
                const int aligned_n = (static_cast<int>(shortlist_ids.size()) / align_v) * align_v;
                if (aligned_n >= align_v) {
                    std::vector<int32_t> trimmed;
                    trimmed.reserve(static_cast<size_t>(aligned_n));
                    const int trim_drop = static_cast<int>(shortlist_ids.size()) - aligned_n;
                    int drop_start = aligned_n - static_cast<int>(specials.size());
                    if (drop_start < 0) drop_start = 0;
                    for (int i = 0; i < static_cast<int>(shortlist_ids.size()); ++i) {
                        if (i >= drop_start && i < drop_start + trim_drop) continue;
                        trimmed.push_back(shortlist_ids[static_cast<size_t>(i)]);
                    }
                    shortlist_ids.swap(trimmed);
                }
            }
            mtp_shortlist_size = static_cast<int>(shortlist_ids.size());
        }
        // Wave-8I: DFlash-2 drafts on this compact head -> keep its membership table for auto-widening.
        mtp_shortlist_in_vocab.clear();
        if (spec_max > 0 && use_mtp_shortlist && !shortlist_ids.empty() && (!is_xe || has_draft_lmh))
            mtp_shortlist_in_vocab = qdf2::build_shortlist_membership(shortlist_ids.data(), shortlist_ids.size(), cfg.vocab_size);

        for (int r = 0; r < tp; ++r) {
            ranks[r].v_start  = (cfg.vocab_size * r) / tp;
            const int v_end   = (cfg.vocab_size * (r + 1)) / tp;
            ranks[r].v_count  = v_end - ranks[r].v_start;
            if (is_xe) {
                ranks[r].tok_embd = devs[r].upload_sf_2d_bf16_or_q8p(emb_ti, false, 0, 0, stage, rel_sf(emb_ti, r));
                ranks[r].lm_head  = devs[r].upload_sf_2d_bf16_or_q8p(lm_ti, q8_lmh, ranks[r].v_start, ranks[r].v_count, stage, rel_sf(lm_ti, r));
                if (use_mtp_shortlist) {
                    if (has_draft_lmh && !shortlist_ids.empty()) {
                        ranks[r].mtp_v_start = (mtp_shortlist_size * r) / tp;
                        const int mv_end     = (mtp_shortlist_size * (r + 1)) / tp;
                        ranks[r].mtp_v_count = mv_end - ranks[r].mtp_v_start;
                        ranks[r].mtp_lm_head_short = devs[r].upload_sf_xebit4_2d_row_indices(
                            sf.require("lm_head_draft.q_pack"), sf.require("lm_head_draft.u_pack"), sf.require("lm_head_draft.d_row"),
                            shortlist_ids.data() + ranks[r].mtp_v_start, ranks[r].mtp_v_count,
                            cfg.had_seed, cfg.had_block, stage);
                        ranks[r].d_shortlist_map = devs[r].alloc_dev<int32_t>(static_cast<size_t>(ranks[r].mtp_v_count));
                        devs[r].q.memcpy(ranks[r].d_shortlist_map,
                                         shortlist_ids.data() + ranks[r].mtp_v_start,
                                         static_cast<size_t>(ranks[r].mtp_v_count) * sizeof(int32_t));
                        devs[r].q.wait();
                    } else if (has_draft_lmh) {
                        ranks[r].mtp_v_start = ranks[r].v_start;
                        ranks[r].mtp_v_count = ranks[r].v_count;
                        ranks[r].mtp_lm_head_short = upload_xe2d(r, "lm_head_draft", ranks[r].v_start, ranks[r].v_count);
                        ranks[r].d_shortlist_map = nullptr;
                    }
                }
            } else {
                ranks[r].tok_embd = devs[r].upload_sf_bf16_2d(emb_ti, 0, -1, 0, -1, stage, rel_sf(emb_ti, r));
                ranks[r].lm_head  = devs[r].upload_sf_bf16_2d(lm_ti, ranks[r].v_start, ranks[r].v_count, 0, -1, stage, rel_sf(lm_ti, r));
                if (use_mtp_shortlist && !shortlist_ids.empty()) {
                    ranks[r].mtp_v_start = (mtp_shortlist_size * r) / tp;
                    const int mv_end     = (mtp_shortlist_size * (r + 1)) / tp;
                    ranks[r].mtp_v_count = mv_end - ranks[r].mtp_v_start;
                    ranks[r].mtp_lm_head_short = devs[r].upload_sf_bf16_2d_row_indices(
                        lm_ti, shortlist_ids.data() + ranks[r].mtp_v_start, ranks[r].mtp_v_count, stage);
                    ranks[r].d_shortlist_map = devs[r].alloc_dev<int32_t>(static_cast<size_t>(ranks[r].mtp_v_count));
                    devs[r].q.memcpy(ranks[r].d_shortlist_map,
                                     shortlist_ids.data() + ranks[r].mtp_v_start,
                                     sizeof(int32_t) * static_cast<size_t>(ranks[r].mtp_v_count));
                    devs[r].q.wait();
                }
            }
            ranks[r].hc_head = load_sf_hc(r, "model.language_model.hyper_connection_mixer", false);
            ranks[r].layers.resize(total_layers_to_load);
        }

        const int q_dim_loc  = h_local * cfg.head_dim;
        const int kv_dim_loc = kv_local * cfg.head_dim;
        const int ranks_per_kv = (cfg.n_kv_heads < tp) ? (tp / cfg.n_kv_heads) : 1;

        init_vmm_kv(total_layers_to_load);
        for (int l = 0; l < total_layers_to_load; ++l) {
            const bool is_mtp_l = (l >= n_trunk);
            if (is_mtp_l && !sf.mtp_override.tensors.empty()) {
                load_canonical_layers(sf.mtp_override, stage, l, l + 1, sf.mtp_override.hf_layout);
                continue;
            }
            const std::string pfx = is_mtp_l
                ? "mtp.layers.0."
                : ("model.language_model.layers." + std::to_string(l) + ".");
            const bool is_rec   = is_recurrent_layer(l);
            const bool is_ple_l = cfg.layer_is_ple[static_cast<size_t>(l)];
            const bool local_mtp_layer = tp_local_mtp && is_mtp_l;

            for (int r = 0; r < tp; ++r) {
                auto& lw = ranks[r].layers[l];
                lw.is_recurrent = is_rec;
                lw.is_ple       = is_ple_l;
                lw.hc_attn = load_sf_hc(r, pfx + "attn_hyper_connection", true);
                lw.hc_ffn  = load_sf_hc(r, pfx + "mlp_hyper_connection", true);
            }

            if (is_ple_l) {
                const auto& pk = sf.require(pfx + "ple.key_proj.weight");
                const auto& pv = sf.require(pfx + "ple.value_proj.weight");
                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    if (is_xe) {
                        lw.ple_key   = devs[r].upload_sf_2d_bf16_or_q8p(pk, false, 0, 0, stage, rel_sf(pk, r));
                        lw.ple_value = devs[r].upload_sf_2d_bf16_or_q8p(pv, false, 0, 0, stage, rel_sf(pv, r));
                    } else {
                        lw.ple_key   = devs[r].upload_sf_bf16_2d(pk, 0, -1, 0, -1, stage, rel_sf(pk, r));
                        lw.ple_value = devs[r].upload_sf_bf16_2d(pv, 0, -1, 0, -1, stage, rel_sf(pv, r));
                    }
                    lw.ple_norm_key   = devs[r].upload_sf_f32(sf.require(pfx + "ple.norm_key.weight"), 1.0f);
                    lw.ple_norm_query = devs[r].upload_sf_f32(sf.require(pfx + "ple.norm_query.weight"), 1.0f);
                    lw.ple_norm_conv  = devs[r].upload_sf_f32(sf.require(pfx + "ple.norm_conv.weight"), 1.0f);
                    lw.ple_conv1d     = devs[r].upload_sf_f32(sf.require(pfx + "ple.conv1d.weight"), 0.0f);
                    lw.ple_conv_state = devs[r].alloc_dev<float>(static_cast<size_t>(state_slabs) * hc_dim * 9);
                }
            }

            if (!is_rec) {
                const auto* iqk = sf.find(pfx + "self_attn.indexer.index_qk_proj.weight");
                const auto* iqn = sf.find(pfx + "self_attn.indexer.q_layernorm.weight");
                const auto* ikn = sf.find(pfx + "self_attn.indexer.k_layernorm.weight");
                const bool layer_qsa = (iqk != nullptr && iqn != nullptr && ikn != nullptr && qsa_can_trigger);
                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    const bool unsharded = (tp == 1) || local_mtp_layer;
                    lw.h_heads  = unsharded ? cfg.n_heads    : h_local;
                    lw.kv_heads = layer_kv_heads(l);
                    const int kv_head_start = (cfg.n_kv_heads >= tp) ? (r * kv_local) : (r / ranks_per_kv);
                    const int kv_row0 = kv_head_start * cfg.head_dim;
                    if (is_xe) {
                        if (unsharded) {
                            lw.wq = upload_xe2d(r, pfx + "self_attn.q_proj");
                            lw.wk = upload_xe2d(r, pfx + "self_attn.k_proj");
                            lw.wv = upload_xe2d(r, pfx + "self_attn.v_proj");
                            lw.wo = upload_xe2d(r, pfx + "self_attn.o_proj");
                        } else {
                            lw.wq = upload_xe2d(r, pfx + "self_attn.q_proj", r * 2 * q_dim_loc, 2 * q_dim_loc);
                            lw.wk = upload_xe2d(r, pfx + "self_attn.k_proj", kv_row0, kv_dim_loc);
                            lw.wv = upload_xe2d(r, pfx + "self_attn.v_proj", kv_row0, kv_dim_loc);
                            lw.wo = upload_xe2d(r, pfx + "self_attn.o_proj", 0, -1, r * q_dim_loc, q_dim_loc);
                        }
                    } else {
                        const auto& wq_ti = sf.require(pfx + "self_attn.q_proj.weight");
                        const auto& wk_ti = sf.require(pfx + "self_attn.k_proj.weight");
                        const auto& wv_ti = sf.require(pfx + "self_attn.v_proj.weight");
                        const auto& wo_ti = sf.require(pfx + "self_attn.o_proj.weight");
                        if (unsharded) {
                            lw.wq = devs[r].upload_sf_bf16_2d(wq_ti, 0, -1, 0, -1, stage, rel_sf(wq_ti, r));
                            lw.wk = devs[r].upload_sf_bf16_2d(wk_ti, 0, -1, 0, -1, stage, rel_sf(wk_ti, r));
                            lw.wv = devs[r].upload_sf_bf16_2d(wv_ti, 0, -1, 0, -1, stage, rel_sf(wv_ti, r));
                            lw.wo = devs[r].upload_sf_bf16_2d(wo_ti, 0, -1, 0, -1, stage, rel_sf(wo_ti, r));
                        } else {
                            lw.wq = devs[r].upload_sf_bf16_2d(wq_ti, r * 2 * q_dim_loc, 2 * q_dim_loc, 0, -1, stage, rel_sf(wq_ti, r));
                            lw.wk = devs[r].upload_sf_bf16_2d(wk_ti, kv_row0, kv_dim_loc, 0, -1, stage, rel_sf(wk_ti, r));
                            lw.wv = devs[r].upload_sf_bf16_2d(wv_ti, kv_row0, kv_dim_loc, 0, -1, stage, rel_sf(wv_ti, r));
                            lw.wo = devs[r].upload_sf_bf16_2d(wo_ti, 0, -1, r * q_dim_loc, q_dim_loc, stage, rel_sf(wo_ti, r));
                        }
                    }
                    lw.q_norm = devs[r].upload_sf_f32(sf.require(pfx + "self_attn.q_norm.weight"), 1.0f);
                    lw.k_norm = devs[r].upload_sf_f32(sf.require(pfx + "self_attn.k_norm.weight"), 1.0f);

                    alloc_layer_kv(r, lw);
                    if (layer_qsa) {
                        lw.has_qsa = true;
                        if (is_xe) {
                            lw.idx_q_proj = devs[r].upload_sf_2d_bf16_or_q8p(*iqk, false, 0, idx_n_head * idx_dim, stage, nullptr);
                            lw.idx_k_proj = devs[r].upload_sf_2d_bf16_or_q8p(*iqk, false, idx_n_head * idx_dim, idx_dim, stage, rel_sf(*iqk, r));
                        } else {
                            lw.idx_q_proj = devs[r].upload_sf_bf16_2d(*iqk, 0, idx_n_head * idx_dim, 0, -1, stage, nullptr);
                            lw.idx_k_proj = devs[r].upload_sf_bf16_2d(*iqk, idx_n_head * idx_dim, idx_dim, 0, -1, stage, rel_sf(*iqk, r));
                        }
                        lw.idx_q_norm = devs[r].upload_sf_f32(*iqn, 1.0f);
                        lw.idx_k_norm = devs[r].upload_sf_f32(*ikn, 1.0f);
                        lw.idx_k_raw_ring = devs[r].alloc_dev<float>(static_cast<size_t>(raw_ring_cap) * idx_dim);
                        lw.idx_k_pooled   = devs[r].alloc_dev<sycl::half>(static_cast<size_t>(max_blocks) * idx_dim);
                    }
                }
            } else {
                // Gated DeltaNet: native HF grouped V-head layout (fuse in_proj_qkv + in_proj_z -> wqkv_z; in_proj_b + in_proj_a -> w_ba)
                const auto& in_b  = sf.require(pfx + "linear_attn.in_proj_b.weight");
                const auto& in_a  = sf.require(pfx + "linear_attn.in_proj_a.weight");
                const auto& c1d   = sf.require(pfx + "linear_attn.conv1d.weight");
                const auto& alog  = sf.require(pfx + "linear_attn.A_log");
                const auto& dtb   = sf.require(pfx + "linear_attn.dt_bias");
                const auto& snrm  = sf.require(pfx + "linear_attn.norm.weight");

                c1d.expect(tp > 1 ? "BF16" : c1d.dtype.c_str(),
                           {2LL * qk_dim_full + static_cast<int64_t>(H_v) * S, 1, 4});
                in_b.expect("BF16", {H_v, cfg.n_embd});
                in_a.expect("BF16", {H_v, cfg.n_embd});
                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    lw.fused_qkv_z = true;
                    lw.fused_ba    = true;
                    if (is_xe) {
                        const auto& qkv_q = sf.require(pfx + "linear_attn.in_proj_qkv.q_pack");
                        const auto& qkv_u = sf.require(pfx + "linear_attn.in_proj_qkv.u_pack");
                        const auto& qkv_d = sf.require(pfx + "linear_attn.in_proj_qkv.d_row");
                        const auto& z_q   = sf.require(pfx + "linear_attn.in_proj_z.q_pack");
                        const auto& z_u   = sf.require(pfx + "linear_attn.in_proj_z.u_pack");
                        const auto& z_d   = sf.require(pfx + "linear_attn.in_proj_z.d_row");
                        if (tp == 1) {
                            lw.wqkv_z = devs[r].upload_sf_xebit4_2d_concat_n({
                                {&qkv_q, &qkv_u, &qkv_d, 0, static_cast<int>(qkv_q.shape[1])},
                                {&z_q,   &z_u,   &z_d,   0, static_cast<int>(z_q.shape[1])}
                            }, cfg.had_seed, cfg.had_block, stage);
                            lw.w_ba = devs[r].upload_sf_2d_concat_bf16_or_q8p(
                                in_b, 0, H_v, in_a, 0, H_v, q8_ba, stage, rel_sf(in_b, r), rel_sf(in_a, r));
                            lw.ssm_out = upload_xe2d(r, pfx + "linear_attn.out_proj");
                        } else {
                            std::vector<DeviceContext::XeBit4NSegment> segs;
                            if (gdn_shard_qk) {
                                segs.push_back({&qkv_q, &qkv_u, &qkv_d, r * qk_dim, qk_dim});
                                segs.push_back({&qkv_q, &qkv_u, &qkv_d, qk_dim_full + r * qk_dim, qk_dim});
                            } else {
                                segs.push_back({&qkv_q, &qkv_u, &qkv_d, 0, 2 * qk_dim_full});
                            }
                            segs.push_back({&qkv_q, &qkv_u, &qkv_d, 2 * qk_dim_full + r * v_dim_loc, v_dim_loc});
                            segs.push_back({&z_q,   &z_u,   &z_d,   r * v_dim_loc, v_dim_loc});
                            lw.wqkv_z = devs[r].upload_sf_xebit4_2d_concat_n(segs, cfg.had_seed, cfg.had_block, stage);
                            lw.w_ba = devs[r].upload_sf_2d_concat_bf16_or_q8p(
                                in_b, r * hv_local, hv_local, in_a, r * hv_local, hv_local, q8_ba, stage, rel_sf(in_b, r), rel_sf(in_a, r));
                            lw.ssm_out = upload_xe2d(r, pfx + "linear_attn.out_proj", 0, -1, r * v_dim_loc, v_dim_loc);
                        }
                    } else {
                        const auto& qkv_ti = sf.require(pfx + "linear_attn.in_proj_qkv.weight");
                        const auto& z_ti   = sf.require(pfx + "linear_attn.in_proj_z.weight");
                        const auto& out_ti = sf.require(pfx + "linear_attn.out_proj.weight");
                        if (tp == 1) {
                            lw.wqkv_z = devs[r].upload_sf_bf16_2d_concat_n({
                                {&qkv_ti, 0, static_cast<int>(qkv_ti.shape.at(0))},
                                {&z_ti,   0, static_cast<int>(z_ti.shape.at(0))}
                            }, stage);
                            lw.w_ba = devs[r].upload_sf_bf16_2d_concat_n({
                                {&in_b, 0, H_v},
                                {&in_a, 0, H_v}
                            }, stage);
                            lw.ssm_out = devs[r].upload_sf_bf16_2d(out_ti, 0, -1, 0, -1, stage, rel_sf(out_ti, r));
                        } else {
                            std::vector<DeviceContext::SfBF16NSegment> segs;
                            if (gdn_shard_qk) {
                                segs.push_back({&qkv_ti, r * qk_dim, qk_dim});
                                segs.push_back({&qkv_ti, qk_dim_full + r * qk_dim, qk_dim});
                            } else {
                                segs.push_back({&qkv_ti, 0, 2 * qk_dim_full});
                            }
                            segs.push_back({&qkv_ti, 2 * qk_dim_full + r * v_dim_loc, v_dim_loc});
                            segs.push_back({&z_ti,   r * v_dim_loc, v_dim_loc});
                            lw.wqkv_z = devs[r].upload_sf_bf16_2d_concat_n(segs, stage);
                            lw.w_ba = devs[r].upload_sf_bf16_2d_concat_n({
                                {&in_b, r * hv_local, hv_local},
                                {&in_a, r * hv_local, hv_local}
                            }, stage);
                            lw.ssm_out = devs[r].upload_sf_bf16_2d(out_ti, 0, -1, r * v_dim_loc, v_dim_loc, stage, rel_sf(out_ti, r));
                        }
                    }

                    if (tp == 1) {
                        lw.ssm_conv1d  = devs[r].upload_sf_f32(c1d, 0.0f);
                        lw.ssm_a       = devs[r].upload_sf_f32(alog, 0.0f, /*neg_exp=*/true);
                        lw.ssm_dt_bias = devs[r].upload_sf_f32(dtb, 0.0f);
                    } else {
                        std::vector<float> conv_buf(static_cast<size_t>(conv_dim_loc) * 4u);
                        auto rd_bf16_slice = [&](size_t off_e, size_t cnt_e, float* dst) {
                            for (size_t i = 0; i < cnt_e; ++i) dst[i] = bf16_bits_to_f32(rd_u16(c1d.host_ptr + 2u * (off_e + i)));
                        };
                        if (gdn_shard_qk) {
                            rd_bf16_slice(static_cast<size_t>(r * qk_dim) * 4u, static_cast<size_t>(qk_dim) * 4u, conv_buf.data());
                            rd_bf16_slice(static_cast<size_t>(qk_dim_full + r * qk_dim) * 4u, static_cast<size_t>(qk_dim) * 4u,
                                          conv_buf.data() + static_cast<size_t>(qk_dim) * 4u);
                        } else {
                            rd_bf16_slice(0, static_cast<size_t>(2 * qk_dim) * 4u, conv_buf.data());
                        }
                        rd_bf16_slice(static_cast<size_t>(2 * qk_dim_full + r * v_dim_loc) * 4u, static_cast<size_t>(v_dim_loc) * 4u,
                                      conv_buf.data() + static_cast<size_t>(2 * qk_dim) * 4u);
                        lw.ssm_conv1d = devs[r].alloc_dev<float>(conv_buf.size());
                        devs[r].q.memcpy(lw.ssm_conv1d, conv_buf.data(), conv_buf.size() * sizeof(float));
                        devs[r].q.wait();
                        lw.ssm_a       = devs[r].upload_sf_f32(alog, 0.0f, /*neg_exp=*/true, static_cast<size_t>(r * hv_local), static_cast<size_t>(hv_local));
                        lw.ssm_dt_bias = devs[r].upload_sf_f32(dtb, 0.0f, false, static_cast<size_t>(r * hv_local), static_cast<size_t>(hv_local));
                    }
                    // linear_attn.norm.weight is DIRECT (+0.0f offset!)
                    lw.ssm_norm = devs[r].upload_sf_f32(snrm, 0.0f);
                }
            }

            // MoE FFN (256 experts + shared expert)
            const auto& rtr = sf.require(pfx + "mlp.gate.weight");
            const auto& sig = sf.require(pfx + "mlp.shared_expert_gate.weight");
            rtr.expect("BF16", {cfg.expert_count, cfg.n_embd});
            {
                int64_t sig_elems = 1;
                for (int64_t d : sig.shape) {
                    if (d <= 0 || sig_elems > std::numeric_limits<int64_t>::max() / d) { sig_elems = -1; break; }
                    sig_elems *= d;
                }
                if (sig.shape.empty() || sig_elems != static_cast<int64_t>(cfg.n_embd))
                    throw std::runtime_error("Qwen4: unexpected shared_expert_gate element count on layer " + std::to_string(l));
            }
            if (is_xe) {
                const auto& gu_q = sf.require(pfx + "mlp.experts.gate_up_proj.q_pack");
                const auto& gu_u = sf.require(pfx + "mlp.experts.gate_up_proj.u_pack");
                const auto& gu_d = sf.require(pfx + "mlp.experts.gate_up_proj.d_row");
                const auto& dn_q = sf.require(pfx + "mlp.experts.down_proj.q_pack");
                const auto& dn_u = sf.require(pfx + "mlp.experts.down_proj.u_pack");
                const auto& dn_d = sf.require(pfx + "mlp.experts.down_proj.d_row");
                const auto& sg_q = sf.require(pfx + "mlp.shared_expert.gate_proj.q_pack");
                const auto& sg_u = sf.require(pfx + "mlp.shared_expert.gate_proj.u_pack");
                const auto& sg_d = sf.require(pfx + "mlp.shared_expert.gate_proj.d_row");
                const auto& su_q = sf.require(pfx + "mlp.shared_expert.up_proj.q_pack");
                const auto& su_u = sf.require(pfx + "mlp.shared_expert.up_proj.u_pack");
                const auto& su_d = sf.require(pfx + "mlp.shared_expert.up_proj.d_row");

                gu_q.expect("I32", {cfg.expert_count, cfg.n_embd / 8, 2LL * cfg.expert_ff_len});
                dn_q.expect("I32", {cfg.expert_count, cfg.expert_ff_len / 8, cfg.n_embd});
                const int sff_full = static_cast<int>(sg_q.shape[1]);
                if (sff_full > 0 && shexp_ff == 0) shexp_ff = sff_full;
                int shexp_ways = 1;
                if (tp > 1 && !local_mtp_layer) {
                    for (int sw = tp; sw >= 2; sw /= 2) {
                        if ((tp % sw == 0) && (sff_full % sw == 0) && ((sff_full / sw) % cfg.had_block == 0)) {
                            shexp_ways = sw;
                            break;
                        }
                    }
                }
                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    const bool unsharded = (tp == 1) || local_mtp_layer;
                    lw.is_moe = true;
                    lw.fused_moe_gu = true;
                    lw.w_router = devs[r].upload_sf_2d_bf16_or_q8p(rtr, false, 0, 0, stage, rel_sf(rtr, r));
                    if (r == 0) ++router_bf16_certified_layers;

                    const int ep_idx = r / moe_ff_ways;
                    const int ff_idx = r % moe_ff_ways;
                    const int exp0   = unsharded ? 0 : (ep_idx * exp_local);
                    const int exp_c  = unsharded ? cfg.expert_count : exp_local;
                    const int ff0    = unsharded ? 0 : (ff_idx * moe_ff_local);
                    const int ff_loc = unsharded ? cfg.expert_ff_len : moe_ff_local;
                    const bool gu_split = (!unsharded) && (moe_ff_ways > 1);
                    lw.moe_e_lo   = exp0;
                    lw.moe_e_hi   = exp0 + exp_c;
                    lw.moe_ff_loc = ff_loc;
                    lw.moe_ep_w   = unsharded ? 1 : moe_ep_ways;

                    lw.w_gate_exps = devs[r].upload_sf_xebit4_3d_moe(
                        gu_q, gu_u, gu_d, cfg.had_seed, cfg.had_block,
                        exp0, exp_c, gu_split, cfg.expert_ff_len, ff0, ff_loc, 0, -1, stage, r == tp - 1);
                    lw.w_down_exps = devs[r].upload_sf_xebit4_3d_moe(
                        dn_q, dn_u, dn_d, cfg.had_seed, cfg.had_block,
                        exp0, exp_c, false, 0, 0, 0, gu_split ? ff0 : 0, gu_split ? ff_loc : -1, stage, r == tp - 1);

                    const bool spread_ep = (tp == 4 && shexp_ways == 2);
                    const bool rank_owns_shexp = local_mtp_layer
                        ? true
                        : ((shexp_ways == 1) ? (r == 0) : (spread_ep ? ((r & 1) == 0) : (r < shexp_ways)));
                    if (rank_owns_shexp) {
                        const int s_idx = (local_mtp_layer || shexp_ways == 1) ? 0 : (spread_ep ? (r >> 1) : r);
                        const int sff_loc = sff_full / shexp_ways;
                        lw.has_shexp = true;
                        lw.fused_shexp_gu = true;
                        lw.w_gate_shexp = devs[r].upload_sf_xebit4_2d_concat_n({
                            {&sg_q, &sg_u, &sg_d, s_idx * sff_loc, sff_loc},
                            {&su_q, &su_u, &su_d, s_idx * sff_loc, sff_loc}
                        }, cfg.had_seed, cfg.had_block, stage);
                        lw.w_down_shexp = upload_xe2d(r, pfx + "mlp.shared_expert.down_proj", 0, -1, s_idx * sff_loc, sff_loc);
                        lw.w_gate_inp_shexp = devs[r].upload_sf_f32(sig, 0.0f);
                    }
                    devs[r].q.wait();
                }
            } else {
                const auto& gu_ti = sf.require(pfx + "mlp.experts.gate_up_proj");
                const auto& dn_ti = sf.require(pfx + "mlp.experts.down_proj");
                const auto& sg_ti = sf.require(pfx + "mlp.shared_expert.gate_proj.weight");
                const auto& su_ti = sf.require(pfx + "mlp.shared_expert.up_proj.weight");
                const auto& sd_ti = sf.require(pfx + "mlp.shared_expert.down_proj.weight");

                gu_ti.expect("BF16", {cfg.expert_count, 2LL * cfg.expert_ff_len, cfg.n_embd});
                dn_ti.expect("BF16", {cfg.expert_count, cfg.n_embd, cfg.expert_ff_len});
                const int sff_full = static_cast<int>(sg_ti.shape.at(0));
                if (sff_full > 0 && shexp_ff == 0) shexp_ff = sff_full;
                int shexp_ways = 1;
                if (tp > 1 && !local_mtp_layer) {
                    for (int sw = tp; sw >= 2; sw /= 2) {
                        if ((tp % sw == 0) && (sff_full % sw == 0) && ((sff_full / sw) % 16 == 0)) {
                            shexp_ways = sw;
                            break;
                        }
                    }
                }

                const bool fast_1pass_moe = (tp > 1) && !local_mtp_layer && (moe_ep_ways == 1) && (moe_ff_ways == tp);
                if (fast_1pass_moe) {
                    const int E_full = cfg.expert_count;
                    const int K_gu   = static_cast<int>(gu_ti.shape[2]);
                    const int N_dn   = static_cast<int>(dn_ti.shape[1]);
                    const int ff_loc = moe_ff_local;
                    const size_t gu_src_rb    = static_cast<size_t>(K_gu) * 2u;
                    const size_t gu_src_exp_b = gu_src_rb * static_cast<size_t>(2 * cfg.expert_ff_len);
                    const size_t gu_half_b    = static_cast<size_t>(ff_loc) * gu_src_rb;
                    const size_t gu_dst_exp_b = 2u * gu_half_b;

                    const size_t dn_src_rb    = static_cast<size_t>(cfg.expert_ff_len) * 2u;
                    const size_t dn_src_exp_b = dn_src_rb * static_cast<size_t>(N_dn);
                    const size_t dn_dst_rb    = static_cast<size_t>(ff_loc) * 2u;
                    const size_t dn_dst_exp_b = dn_dst_rb * static_cast<size_t>(N_dn);

                    for (int r = 0; r < tp; ++r) {
                        auto& lw = ranks[r].layers[l];
                        lw.is_moe = true;
                        lw.fused_moe_gu = true;
                        lw.moe_e_lo   = 0;
                        lw.moe_e_hi   = E_full;
                        lw.moe_ff_loc = ff_loc;
                        lw.moe_ep_w   = 1;

                        lw.w_gate_exps.type = GGML_BF16;
                        lw.w_gate_exps.N = 2 * ff_loc;
                        lw.w_gate_exps.K = K_gu;
                        lw.w_gate_exps.n_experts = E_full;
                        lw.w_gate_exps.row_bytes = gu_src_rb;
                        lw.w_gate_exps.expert_bytes = gu_dst_exp_b;
                        lw.w_gate_exps.nbytes = gu_dst_exp_b * static_cast<size_t>(E_full);
                        lw.w_gate_exps.ptr = devs[r].alloc_dev<uint8_t>(lw.w_gate_exps.nbytes);

                        lw.w_down_exps.type = GGML_BF16;
                        lw.w_down_exps.N = N_dn;
                        lw.w_down_exps.K = ff_loc;
                        lw.w_down_exps.n_experts = E_full;
                        lw.w_down_exps.row_bytes = dn_dst_rb;
                        lw.w_down_exps.expert_bytes = dn_dst_exp_b;
                        lw.w_down_exps.nbytes = dn_dst_exp_b * static_cast<size_t>(E_full);
                        lw.w_down_exps.ptr = devs[r].alloc_dev<uint8_t>(lw.w_down_exps.nbytes);
                    }

                    moe_src_buf.resize(std::max({moe_src_buf.size(), gu_src_exp_b, dn_src_exp_b}));
                    for (auto& buf : moe_rank_stage)
                        buf.resize(std::max({buf.size(), gu_dst_exp_b, dn_dst_exp_b}));

                    // Pass 1: gate_up_proj [E_full, 2*FF, K] -> 1 contiguous 64 MiB pread + L1-hot 4-rank slice + parallel H2D!
                    const size_t gu_max_src = std::max<size_t>(1u, moe_src_buf.size() / std::max<size_t>(gu_src_exp_b, 1u));
                    const size_t gu_max_dst = std::max<size_t>(1u, moe_rank_stage[0].size() / std::max<size_t>(gu_dst_exp_b, 1u));
                    const size_t gu_max_e = std::min(gu_max_src, gu_max_dst);
                    for (int e = 0; e < E_full; ) {
                        const int cnt = static_cast<int>(std::min<size_t>(gu_max_e, static_cast<size_t>(E_full - e)));
                        read_sf_chunk_seq(gu_ti, static_cast<size_t>(e) * gu_src_exp_b,
                                          static_cast<size_t>(cnt) * gu_src_exp_b, moe_src_buf.data());
                        for (int i = 0; i < cnt; ++i) {
                            const uint8_t* esrc = moe_src_buf.data() + static_cast<size_t>(i) * gu_src_exp_b;
                            for (int r = 0; r < tp; ++r) {
                                const int ff0 = r * ff_loc;
                                uint8_t* edst = moe_rank_stage[static_cast<size_t>(r)].data() + static_cast<size_t>(i) * gu_dst_exp_b;
                                std::memcpy(edst,             esrc + static_cast<size_t>(ff0) * gu_src_rb,                       gu_half_b);
                                std::memcpy(edst + gu_half_b, esrc + static_cast<size_t>(cfg.expert_ff_len + ff0) * gu_src_rb, gu_half_b);
                            }
                        }
                        for (int r = 0; r < tp; ++r) {
                            devs[r].q.memcpy(
                                ranks[r].layers[l].w_gate_exps.ptr + static_cast<size_t>(e) * gu_dst_exp_b,
                                moe_rank_stage[static_cast<size_t>(r)].data(), static_cast<size_t>(cnt) * gu_dst_exp_b);
                        }
                        for (int r = 0; r < tp; ++r) devs[r].q.wait();
                        e += cnt;
                    }

                    // Pass 2: down_proj [E_full, N, FF] -> 1 contiguous 64 MiB pread + L1-hot row scatter + parallel H2D!
                    const size_t dn_max_src = std::max<size_t>(1u, moe_src_buf.size() / std::max<size_t>(dn_src_exp_b, 1u));
                    const size_t dn_max_dst = std::max<size_t>(1u, moe_rank_stage[0].size() / std::max<size_t>(dn_dst_exp_b, 1u));
                    const size_t dn_max_e = std::min(dn_max_src, dn_max_dst);
                    for (int e = 0; e < E_full; ) {
                        const int cnt = static_cast<int>(std::min<size_t>(dn_max_e, static_cast<size_t>(E_full - e)));
                        read_sf_chunk_seq(dn_ti, static_cast<size_t>(e) * dn_src_exp_b,
                                          static_cast<size_t>(cnt) * dn_src_exp_b, moe_src_buf.data());
                        for (int i = 0; i < cnt; ++i) {
                            const uint8_t* esrc = moe_src_buf.data() + static_cast<size_t>(i) * dn_src_exp_b;
                            for (int n = 0; n < N_dn; ++n) {
                                const uint8_t* rsrc = esrc + static_cast<size_t>(n) * dn_src_rb;
                                for (int r = 0; r < tp; ++r) {
                                    uint8_t* rdst = moe_rank_stage[static_cast<size_t>(r)].data()
                                                  + static_cast<size_t>(i) * dn_dst_exp_b
                                                  + static_cast<size_t>(n) * dn_dst_rb;
                                    std::memcpy(rdst, rsrc + static_cast<size_t>(r) * dn_dst_rb, dn_dst_rb);
                                }
                            }
                        }
                        for (int r = 0; r < tp; ++r) {
                            devs[r].q.memcpy(
                                ranks[r].layers[l].w_down_exps.ptr + static_cast<size_t>(e) * dn_dst_exp_b,
                                moe_rank_stage[static_cast<size_t>(r)].data(), static_cast<size_t>(cnt) * dn_dst_exp_b);
                        }
                        for (int r = 0; r < tp; ++r) devs[r].q.wait();
                        e += cnt;
                    }
                }

                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    const bool unsharded = (tp == 1) || local_mtp_layer;
                    lw.is_moe = true;
                    lw.fused_moe_gu = true;
                    lw.w_router = devs[r].upload_sf_bf16_2d(rtr, 0, -1, 0, -1, stage, rel_sf(rtr, r));
                    if (r == 0) ++router_bf16_certified_layers;

                    if (!fast_1pass_moe) {
                        const int ep_idx = r / moe_ff_ways;
                        const int ff_idx = r % moe_ff_ways;
                        const int exp0   = unsharded ? 0 : (ep_idx * exp_local);
                        const int exp_c  = unsharded ? cfg.expert_count : exp_local;
                        const int ff0    = unsharded ? 0 : (ff_idx * moe_ff_local);
                        const int ff_loc = unsharded ? cfg.expert_ff_len : moe_ff_local;
                        const bool gu_split = (!unsharded) && (moe_ff_ways > 1);
                        lw.moe_e_lo   = exp0;
                        lw.moe_e_hi   = exp0 + exp_c;
                        lw.moe_ff_loc = ff_loc;
                        lw.moe_ep_w   = unsharded ? 1 : moe_ep_ways;

                        lw.w_gate_exps = devs[r].upload_sf_bf16_3d_moe(
                            gu_ti, exp0, exp_c, gu_split, cfg.expert_ff_len, ff0, ff_loc, 0, -1, stage, rel_sf(gu_ti, r));
                        lw.w_down_exps = devs[r].upload_sf_bf16_3d_moe(
                            dn_ti, exp0, exp_c, false, 0, 0, 0, gu_split ? ff0 : 0, gu_split ? ff_loc : -1, stage, rel_sf(dn_ti, r));
                    }

                    const bool spread_ep = (tp == 4 && shexp_ways == 2);
                    const bool rank_owns_shexp = local_mtp_layer
                        ? true
                        : ((shexp_ways == 1) ? (r == 0) : (spread_ep ? ((r & 1) == 0) : (r < shexp_ways)));
                    if (rank_owns_shexp) {
                        const int s_idx = (local_mtp_layer || shexp_ways == 1) ? 0 : (spread_ep ? (r >> 1) : r);
                        const int sff_loc = sff_full / shexp_ways;
                        lw.has_shexp = true;
                        lw.fused_shexp_gu = true;
                        lw.w_gate_shexp = devs[r].upload_sf_bf16_2d_concat_n({
                            {&sg_ti, s_idx * sff_loc, sff_loc},
                            {&su_ti, s_idx * sff_loc, sff_loc}
                        }, stage);
                        lw.w_down_shexp = devs[r].upload_sf_bf16_2d(sd_ti, 0, -1, s_idx * sff_loc, sff_loc, stage, rel_sf(sd_ti, r));
                        lw.w_gate_inp_shexp = devs[r].upload_sf_f32(sig, 0.0f);
                    }
                    devs[r].q.wait();
                }
            }

            if (is_mtp_l) {
                if (is_xe && sf.has_xebit4("mtp.fc_embedding") && sf.has_xebit4("mtp.fc_hidden")) {
                    for (int r = 0; r < tp; ++r) {
                        auto& lw = ranks[r].layers[l];
                        lw.mtp_split_eh = true;
                        lw.mtp_fc_emb   = upload_xe2d(r, "mtp.fc_embedding");
                        lw.mtp_fc_hid   = upload_xe2d(r, "mtp.fc_hidden");
                        lw.mtp_enorm    = devs[r].upload_sf_f32(sf.require("mtp.pre_fc_norm_embedding.weight"), 1.0f);
                        lw.mtp_hnorm    = devs[r].upload_sf_f32(sf.require("mtp.pre_fc_norm_hidden.weight"), 1.0f);
                        lw.mtp_hc_head  = load_sf_hc(r, "mtp.hyper_connection_mixer", false);
                    }
                } else {
                    const auto& fce = sf.require("mtp.fc_embedding.weight");
                    const auto& fch = sf.require("mtp.fc_hidden.weight");
                    const int E = cfg.n_embd;
                    fce.expect("BF16", {E, E});
                    fch.expect("BF16", {E, E});
                    if (E <= 0 || E > std::numeric_limits<int>::max() / 2)
                        throw std::runtime_error("Invalid MTP embedding width");
                    std::vector<uint8_t> eh_host(static_cast<size_t>(E) * static_cast<size_t>(2 * E) * 2u);
                    const size_t row_e_b = static_cast<size_t>(E) * 2u;
                    for (int row = 0; row < E; ++row) {
                        uint8_t* dst = eh_host.data() + static_cast<size_t>(row) * (2u * row_e_b);
                        std::memcpy(dst,           fce.host_ptr + static_cast<size_t>(row) * row_e_b, row_e_b);
                        std::memcpy(dst + row_e_b, fch.host_ptr + static_cast<size_t>(row) * row_e_b, row_e_b);
                    }
                    for (int r = 0; r < tp; ++r) {
                        auto& lw = ranks[r].layers[l];
                        DevWeight w;
                        w.type = GGML_BF16;
                        w.N = E;
                        w.K = 2 * E;
                        w.n_experts = 1;
                        w.row_bytes = 2u * row_e_b;
                        w.expert_bytes = eh_host.size();
                        w.nbytes = eh_host.size();
                        w.ptr = devs[r].alloc_dev<uint8_t>(w.nbytes);
                        devs[r].q.memcpy(w.ptr, eh_host.data(), w.nbytes);
                        devs[r].q.wait();
                        lw.mtp_eh_proj = w;
                        lw.mtp_enorm   = devs[r].upload_sf_f32(sf.require("mtp.pre_fc_norm_embedding.weight"), 1.0f);
                        lw.mtp_hnorm   = devs[r].upload_sf_f32(sf.require("mtp.pre_fc_norm_hidden.weight"), 1.0f);
                        lw.mtp_hc_head = load_sf_hc(r, "mtp.hyper_connection_mixer", false);
                    }
                }
            }
        }

        finish_init_runtime_buffers(total_layers_to_load);
        attach_dflash();
        ple_vram_init();
        init_host_cache();
    }

private:
    void configure_slot_context() {
        // Validate before env_int's atoi, which accepts partial numbers and cannot report overflow.
        const char* value = std::getenv("B70_WIDE_SLOT_CTX");
        if (value) {
            const char* end = value + std::strlen(value);
            int parsed = 0;
            const auto [ptr, ec] = std::from_chars(value, end, parsed);
            if (ec != std::errc{} || ptr != end || parsed <= 0)
                throw std::invalid_argument("B70_WIDE_SLOT_CTX must be a positive integer");
        }
        const int wide_ctx_env = env_int("B70_WIDE_SLOT_CTX", 0);
        if (wide_slots > 1) {
            const int requested = max_ctx;
            // Issue #499: honor B70_WIDE_SLOT_CTX up to --ctx / the checkpoint limit (no fixed 128K cap).
            // K/V extents are size_t (qwen4_wide_ctx::extent); VMM commits pages on demand.
            max_ctx = std::min(max_ctx, wide_ctx_env > 0 ? wide_ctx_env : top_k);
            std::fprintf(stderr, "[Qwen4Graph] Wide-batch (slots=%d, dense): B70_WIDE_SLOT_CTX=%s, "
                         "context=%d, slot_ctx=%d (%s)\n", wide_slots, value ? value : "unset", requested, max_ctx,
                         max_ctx < requested || max_ctx < wide_ctx_env ? "clamped" : "honored");
        }
        slot_ctx = max_ctx;
        // The sparse indexer only supports a single sequence. Wide slots always use dense attention.
        qsa_can_trigger = (wide_slots == 1) && (max_ctx > top_k + kpool - 1);
    }

    // Wave-8B: --dflash <dir> --spec k request. DFlash-2 replaces blk.40 MTP.
    // A wide drafter shares its transient device scratch across slots.
    void apply_spec_request(int req_mtp_draft, const std::string& req_dflash_dir, int req_spec_k, bool mtp_weights) {
        if (req_dflash_dir.empty()) {
            if (req_spec_k > 0) throw std::runtime_error("Qwen4Graph: --spec requires --dflash <drafter dir>");
            return;
        }
        if (wide_slots > MAX_WIDE_MTP_SLOTS)
            throw std::runtime_error("Qwen4Graph: --dflash supports --slots 1..8 (got " + std::to_string(wide_slots) + ")");
        if (mtp_weights) throw std::runtime_error("Qwen4Graph: --dflash and --mtp-weights are mutually exclusive");
        if (req_mtp_draft > 0) throw std::runtime_error("Qwen4Graph: --dflash and --mtp > 0 are mutually exclusive");
        const int k = (req_spec_k < 0) ? qdf2::MAX_DRAFT : req_spec_k;
        if (k < 1 || k > qdf2::MAX_DRAFT) throw std::runtime_error("Qwen4Graph: --spec must be 1..7 (got " + std::to_string(k) + ")");
        if (!is_dflash2_dir(req_dflash_dir))
            throw std::runtime_error("Qwen4Graph: --dflash is not a DFlash-2 drafter directory: " + req_dflash_dir);
        dflash_dir = req_dflash_dir;
        spec_max = k;
        mtp_draft = 0;
    }

    int startup_mtp_depth(int requested, bool adaptive, bool warn_wide_limit) const {
        if (!has_mtp) return 0;
        if (wide_slots == 1) return requested < 0 ? (adaptive ? 5 : 2) : std::min(requested, MAX_MTP_DRAFT);
        if (wide_slots > MAX_WIDE_MTP_SLOTS) {
            if (warn_wide_limit && requested > 0)
                std::fprintf(stderr, "[Qwen4Graph] WARN: --mtp %d ignored with --slots %d; Qwen4 MTP supports "
                             "at most %d slots (effective MTP depth 0)\n", requested, wide_slots, MAX_WIDE_MTP_SLOTS);
            return 0;
        }
        return std::clamp(requested, 0, MAX_WIDE_MTP_DRAFT);
    }

    bool wide_mtp_loaded() const { return wide_slots > 1 && mtp_loaded_draft_cap > 0; }

    bool wide_df2_loaded() const { return wide_slots > 1 && spec_max > 0 && df2 != nullptr; }
    bool wide_spec_loaded() const { return wide_mtp_loaded() || wide_df2_loaded(); }
    // The allocation and its stride survive O dflash 0 / O mtp 0 and precede attach_dflash().
    bool wide_spec_layout() const { return wide_slots > 1 && n_state_slabs > 1; }

    // Conv/PLE state rings keep 1 + drafts slabs. The SSM state uses a 2-slab Deferred-Commit pair under DFlash and
    // per wide speculative slot (B70_DCGDN=1, default) and the legacy n_state_slabs ring otherwise.
    void configure_state_slabs() {
        mtp_loaded_draft_cap = mtp_draft;
        const int nd = (mtp_draft > 0) ? mtp_draft : spec_max;
        n_state_slabs = (nd > 0) ? (1 + nd) : 1;
        state_slabs = wide_slots * n_state_slabs;
        logit_batch_cap = std::max(logit_batch_cap, state_slabs);
        dcgdn_on = (wide_slots == 1 && spec_max > 0) && env_flag("B70_DCGDN", true);
        wide_dcgdn_on = (wide_slots > 1 && n_state_slabs > 1 && wide_slots <= MAX_WIDE_MTP_SLOTS) &&
                        env_flag("B70_DCGDN", true) && env_flag("B70_WIDE_DCGDN", true);
        n_ssm_slabs = (dcgdn_on || wide_dcgdn_on) ? 2 : n_state_slabs;
    }

    // A slot's active SSM slab within its own n_ssm_slabs, and its index in d_ssm_state_slab.
    int slot_ssm_active(int slot) const { return wide_dcgdn_on ? slot_ssm_slab[slot] : slot_active_slab[slot]; }
    int slot_ssm_slab_idx(int slot) const {
        return wide_spec_layout() ? slot * n_ssm_slabs + slot_ssm_active(slot) : slot;
    }

    // One recurrent layer's kept verify rows, gdn_replay_rows per sub-array.
    struct GdnReplaySlice { float *q, *k, *v, *g, *beta; };
    GdnReplaySlice gdn_replay_slice(const RankState& rk, const LayerShard& lw) const {
        const size_t rows = static_cast<size_t>(gdn_replay_rows);
        float* q = rk.d_gdn_replay_buf + static_cast<size_t>(lw.rec_idx) * gdn_replay_layer_stride;
        float* k = q + rows * qk_dim;
        float* v = k + rows * qk_dim;
        float* g = v + rows * v_dim_loc;
        return {q, k, v, g, g + rows * hv_local};
    }

    // Wave-8I: the drafter scores the compact MTP shortlist head and may widen off it (membership table present).
    bool df2_mtp_widenable() const noexcept { return !mtp_shortlist_in_vocab.empty(); }

    qdf2::Qwen4DFlash2::LmSlice df2_lm_slice(int r, int slot = 0) const {
        const auto& rk = ranks[r];
        qdf2::Qwen4DFlash2::LmSlice s;
        // Wave-8I: a widened request drafts on the full target head (rk.lm_head, this rank's vocab slice).
        const bool use_short = use_mtp_shortlist && (rk.mtp_v_count > 0) &&
                               !(df2_mtp_widenable() && df2_slots[slot].widened);
        const auto& head = use_short ? rk.mtp_lm_head_short : rk.lm_head;
        s.w = &head;
        s.dense_dpas_repacked = head.dense_dpas_repacked;
        s.v_cnt = use_short ? rk.mtp_v_count : rk.v_count;
        s.id_map = use_short ? rk.d_shortlist_map : nullptr;
        s.v_off = s.id_map ? 0 : (use_short ? rk.mtp_v_start : rk.v_start);
        // Wave-8H: df2_sl is only ever on for TP = 1 on the full head (attach_dflash checked it).
        if (!use_short && df2_sl.on() && !df2_slots[slot].widened) {
            s.prefix_n = df2_sl.prefix_n;
            s.tail_start = df2_sl.tail_start;
            s.tail_n = df2_sl.tail_n;
        }
        return s;
    }

    // Wave-8H/8I: check the history rows not seen yet (prompt / prefill rows and committed rows) plus the anchor
    // using rate hysteresis (Df2WidenTracker) so occasional rare English tokens stay on the compact shortlist while
    // CJK / multilingual prompts widen immediately. Host only, before the rank threads.
    void df2_shortlist_scan(int32_t anchor, int slot = 0) noexcept {
        auto& state = df2_slots[slot];
        if (!df2_sl.on() && !df2_mtp_widenable()) return;
        if (!state.widened) {
            const auto& h = slot_token_history[slot];
            state.widened = df2_sl.on()
                ? state.widen.scan_shortlist(df2_sl, h.data(), h.size(), anchor, state.scanned)
                : state.widen.scan_membership(mtp_shortlist_in_vocab, h.data(), h.size(), anchor, state.scanned);
        }
        if (state.widened) ++df2_sl_wide_steps;
        else ++df2_sl_steps;
    }

    // Wave-8I: nullptr when an exact DDTree verify is available on this geometry, else a short reason.
    const char* ddtree_geometry_problem() const {
        if (!dcgdn_on || n_ssm_slabs != 2) return "dcgdn";
        if (wide_slots != 1 || n_state_slabs < 1 + spec_max || spec_max + 1 > kDdTreeRows) return "slabs";
        if (cfg.head_dim != 256 || cfg.rope_dim != 64) return "qsa-geometry";
        if (S != 128 && S != 64) return "gdn-geometry";
        if (qsa_can_trigger && (idx_dim != 128 || kpool <= 0)) return "indexer";
        for (int r = 0; r < tp; ++r) {
            const auto& rk = ranks[r];
            if (n_rec_layers > 0 && rk.d_gdn_replay_buf == nullptr) return "replay";
            for (int l = 0; l < n_trunk; ++l) {
                const auto& lw = rk.layers[static_cast<size_t>(l)];
                if (lw.is_recurrent) continue;
                const int h_loc = (lw.h_heads > 0) ? lw.h_heads : h_local;
                const int kv_loc = (lw.kv_heads > 0) ? lw.kv_heads : kv_local;
                const auto ops_plan = q8_kv ? kernel_plan::ops_dispatch_plan<true>()
                                            : kernel_plan::ops_dispatch_plan<false>();
                if (!gqa_flash_decode_256_tree_usable(h_loc, kv_loc, cfg.head_dim, rk.d_qfull != nullptr,
                                                       ops_plan)) return "attn-family";
                // A full 8-row block must keep its split grid (up to 32 splits x (256 + 2) floats per row-head);
                // a smaller scratch would fall back to one split and stop matching serial decode.
                if (rk.qfull_scratch_floats < static_cast<size_t>(kDdTreeRows) * static_cast<size_t>(h_loc) * 32u * 258u)
                    return "attn-scratch";
            }
        }
        return nullptr;
    }

    void attach_dflash() {
        if (spec_max <= 0) return;
        if (n_trunk <= 0) throw std::runtime_error("Qwen4Graph: DFlash-2 needs trunk layers");
        std::vector<int> lm_rows(static_cast<size_t>(tp));
        // Wave-8I: a request may widen from the compact MTP shortlist head to the full target head, so the drafter's
        // [MAX_DRAFT][lm_cap] logits buffer must hold the wider of the two slices on every rank.
        for (int r = 0; r < tp; ++r) {
            const int v = df2_lm_slice(r).v_cnt;
            lm_rows[static_cast<size_t>(r)] = df2_mtp_widenable() ? std::max(v, ranks[r].v_count) : v;
        }
        // Wave-8Y: a pipelined TP prefill chunk (up to prefill_chunk_cap rows) is tapped in one trunk pass.
        const int rows = std::max(pipelined_prefill_enabled ? prefill_chunk_cap : prefill_mb_cap, MV_MAX);
        df2 = std::make_unique<qdf2::Qwen4DFlash2>(dflash_dir, devs, rows, lm_rows, cfg.vocab_size, cfg.n_embd, wide_slots);
        if (df2->max_tap_layer() >= n_trunk)
            throw std::runtime_error("Qwen4Graph: DFlash-2 tap layer " + std::to_string(df2->max_tap_layer()) +
                                     " is outside the " + std::to_string(n_trunk) + "-layer trunk");
        df2_tap_of_layer.assign(static_cast<size_t>(n_trunk), -1);
        int n_taps = 0;
        for (int l = 0; l < n_trunk; ++l) {
            df2_tap_of_layer[static_cast<size_t>(l)] = df2->tap_for_layer(l);
            if (df2_tap_of_layer[static_cast<size_t>(l)] >= 0) ++n_taps;
        }
        if (n_taps != qdf2::NTAP) throw std::runtime_error("Qwen4Graph: DFlash-2 tap layers are not distinct");
        df2_host_cands.assign(static_cast<size_t>(2) * static_cast<size_t>(df2->num_slots) * qdf2::MAX_DRAFT *
                                  static_cast<size_t>(tp) * qdf2::TOPK,
                              qdf2::make_sentinel_cand());
        if (const char* s = std::getenv("B70_DF2_P_MIN"); s && *s) {
            const float v = std::strtof(s, nullptr);
            df2_pmin = (std::isfinite(v) && v > 0.0f) ? std::min(v, 1.0f) : 0.0f;
        }
        df2_stats = df2_stats || env_flag("B70_DF2_STATS", false);
        df2_adaptive = env_flag("B70_DF2_ADAPTIVE", true);
        df2_fast_adapt = env_flag("B70_DF2_FAST_ADAPT", true);
        df2_tree_adapt = env_flag("B70_DF2_TREE_ADAPT", cfg.is_xebit4_hf && tp > 1);
        auto tree_threshold = [](const char* key) {
            const char* s = std::getenv(key);
            if (!s || !*s) return 0.0f;
            char* end = nullptr;
            const float v = std::strtof(s, &end);
            return *end == '\0' && std::isfinite(v) && v > 0.0f ? v : 0.0f;
        };
        df2_tree_e5 = tree_threshold("B70_DF2_TREE_E5");
        df2_tree_e7 = tree_threshold("B70_DF2_TREE_E7");
        lookup.configure(env_int("B70_LOOKUP_N", 4));
        spec_max_attached = spec_max;
        // Wave-8I DDTree: needs DC-GDN (deferred SSM commit + replay), the conv / PLE state rings (1 + spec slabs),
        // the fused head_dim 256 / rope 64 QSA prep and the flash-decode family serial decode runs. Scratch: 4 GDN
        // state slots per rank (<= 8 MiB at hv_local 32, S 128) + 8 pooled indexer rows.
        const char* tree_why = ddtree_geometry_problem();
        ddtree_supported = (tree_why == nullptr);
        ddtree_temp = qdf2::parse_ddtree_temp(std::getenv("B70_DDTREE_TEMP"));
        ddtree_cut = qdf2::parse_ddtree_cut(std::getenv("B70_DDTREE_CUT"));
        ddtree_on = ddtree_supported && env_flag("B70_DDTREE", true);
        if (ddtree_supported) {
            for (int r = 0; r < tp; ++r) {
                auto& rk = ranks[r];
                if (n_rec_layers > 0 && !rk.d_gdn_tree_S)
                    rk.d_gdn_tree_S = devs[r].alloc_dev<float>(static_cast<size_t>(kDdTreeSlots) * hv_local * S * S);
                if (qsa_can_trigger && !rk.d_idx_tree_pooled)
                    rk.d_idx_tree_pooled = devs[r].alloc_dev<sycl::half>(static_cast<size_t>(kDdTreeRows) * idx_dim);
            }
        }
        // Wave-8H draft LM-head shortlist: TP = 1, the drafter scores the full target head (not the MTP shortlist
        // copy), and the head type has an exact in-place row slice (Qwen4DFlash2::shortlist_supported). An invalid
        // explicit B70_DF2_SHORTLIST value is a configuration error (throws); an unsupported setup stays full vocab.
        char sl_desc[64];
        {
            const qdf2::Df2Shortlist plan =
                qdf2::plan_df2_shortlist(qdf2::parse_df2_shortlist_env(std::getenv("B70_DF2_SHORTLIST")), cfg.vocab_size);
            df2_sl = qdf2::Df2Shortlist{};
            const qdf2::Qwen4DFlash2::LmSlice base = df2_lm_slice(0);   // full slice: df2_sl is still off here
            const char* why = nullptr;
            if (!plan.on()) why = "off";
            else if (tp != 1) why = "tp>1";
            else if (base.id_map != nullptr || base.w != &ranks[0].lm_head) why = "mtp-shortlist";
            else if (base.v_off != 0 || base.v_cnt != cfg.vocab_size) why = "head-slice";
            else if (qdf2::Qwen4DFlash2::shortlist_supported(*base.w, base.v_cnt, plan, &why)) df2_sl = plan;
            if (df2_sl.on()) std::snprintf(sl_desc, sizeof(sl_desc), "%d+%d", df2_sl.prefix_n, df2_sl.tail_n);
            else if (why && std::strcmp(why, "off") != 0) std::snprintf(sl_desc, sizeof(sl_desc), "off(%s)", why);
            else std::snprintf(sl_desc, sizeof(sl_desc), "off");
        }
        char tree_desc[96];
        if (ddtree_on) std::snprintf(tree_desc, sizeof(tree_desc), "on(temp=%.2f cut=%.3f)", static_cast<double>(ddtree_temp),
                                     static_cast<double>(ddtree_cut));
        else std::snprintf(tree_desc, sizeof(tree_desc), "off(%s)", tree_why ? tree_why : "env");
        std::fprintf(stderr,
                     "[b70_engine] DFlash-2 attached: spec=%d dcgdn=%d ssm_slabs=%d state_slabs=%d lm_head=%s(%d/rank0) "
                     "verify_chunk=%d p_min=%.3f adaptive=%d tree_adapt=%d lookup_n=%d shortlist=%s ddtree=%s\n",
                     spec_max, deferred_gdn() ? 1 : 0, n_ssm_slabs, n_state_slabs,
                     (use_mtp_shortlist && ranks[0].mtp_v_count > 0)
                         ? (df2_mtp_widenable() ? "shortlist+widen" : "shortlist") : "full",
                     df2_lm_slice(0).v_cnt, ::b70::verify_chunk_width(), static_cast<double>(df2_pmin),
                     df2_adaptive ? 1 : 0, df2_tree_adapt ? 1 : 0, lookup.n(), sl_desc, tree_desc);
        reset();
    }

    void clear_hc_dpas_counters(int r) {
        // A plain H2D copy clears counters without a compute kernel, including during lossless resets.
        static constexpr uint32_t zeros[hc_dpas_m8::counter_count]{};
        devs[r].q.memcpy(ranks[r].d_hc_dpas_cnt, zeros, sizeof(zeros));
    }

    void finish_init_runtime_buffers(int total_layers_to_load) {
        const int q_dim_loc  = h_local * cfg.head_dim;
        const int kv_dim_loc = kv_local * cfg.head_dim;
        // Allocate contiguous zero-copy GDN recurrent state ring pools per rank [n_state_slabs, n_rec_layers, ...]
        // Commit & rollback are pure integer slab index rotations (0 bytes copied, 0.000 ms!)
        n_rec_layers = 0;
        first_ple_layer_ = -1;
        for (int l = 0; l < total_layers_to_load; ++l) {
            if (ranks[0].layers[l].is_recurrent) ++n_rec_layers;
            if (l < n_trunk && first_ple_layer_ < 0 && ranks[0].layers[l].is_ple) first_ple_layer_ = l;
        }
        // Every rank must reach the upload barrier before any rank consumes PLE.
        for (const auto& rk : ranks) {
            for (int l = 0; l < first_ple_layer_; ++l) {
                if (rk.layers[l].is_ple) throw std::logic_error("Qwen4: inconsistent first PLE layer across ranks");
            }
        }
        const size_t conv_layer_elems = static_cast<size_t>(conv_dim_loc) * 3;
        const size_t ssm_layer_elems  = static_cast<size_t>(hv_local) * S * S;
        conv_snap_stride = static_cast<size_t>(n_rec_layers) * conv_layer_elems;
        ssm_snap_stride  = static_cast<size_t>(n_rec_layers) * ssm_layer_elems;
        // Per-layer replay slice for R verify rows: Q[R*qk] + K[R*qk] + V[R*v] + g[R*hv] + beta[R*hv]. Lazy-M2 (MTP)
        // uses the first two rows of each sub-array, DC-GDN (DFlash) up to MV_MAX rows, wide DC-GDN every flattened
        // verify row of all slots (a single sequence on a wide graph still verifies up to MV_MAX rows there).
        gdn_replay_rows = wide_dcgdn_on ? std::max(wide_slots * n_state_slabs, MV_MAX) : MV_MAX;
        gdn_replay_layer_stride = static_cast<size_t>(gdn_replay_rows) * (2 * qk_dim + v_dim_loc + 2 * hv_local);
        // SSM slabs: wide slots, the MTP ring (1 + drafts) or the DC-GDN pair (2, per slot when wide).
        const size_t ssm_slabs_alloc = static_cast<size_t>(wide_slots * n_ssm_slabs);

        // Allocate activation scratch buffers per rank
        const int scratch_ff = std::max(ff_local, shexp_ff);
        // Wave-8K: the direct GPU P2P allreduce double-buffers d_partial (+prefill_chunk_cap * E * 4 B per card,
        // 16 MiB at 2048 x 2048), and exporting the 2-phase buffer holds as much host RAM as it has bytes (32 MiB per
        // card at 2048 x 2048: see TPAllReduce::init_p2p). B70_TP_P2P=0 keeps the single buffer and the host path.
        const size_t partial_elems = static_cast<size_t>(prefill_chunk_cap) * cfg.n_embd;
        tp_p2p_req = tp > 1 && tp <= TP_MAX_RANKS && tp_p2p_env_enabled();
        tp_p2p_on = false;
        gdn_fused_on = env_flag("B70_GDN_FUSED", true);
        gdn_fuse_ba = env_flag("B70_GDN_FUSE_BA", true);
        if (tp > 1 && qsa_can_trigger && env_flag("B70_TP_QSA_SHARD", true) &&
            std::all_of(devs.begin(), devs.end(), [](const DeviceContext& d) { return d.q.is_in_order(); })) {
            h_qsa_top_blocks.resize(static_cast<size_t>(prefill_mb_cap) * n_top_pool);
        }
        for (int r = 0; r < tp; ++r) {
            auto& rk = ranks[r];
            if (wide_spec_layout() && !devs[r].q.is_in_order())
                throw std::logic_error("Qwen4 wide speculation requires an in-order rank queue");
            if (n_rec_layers > 0) {
                rk.d_conv_state_slab = devs[r].alloc_dev<float>(static_cast<size_t>(state_slabs) * conv_snap_stride);
                rk.d_ssm_state_slab  = devs[r].alloc_dev<float>(
                    gdn_storage.capacity_words(n_rec_layers, ssm_layer_elems, ssm_slabs_alloc));
                if (wide_dcgdn_on || (wide_slots == 1 && (mtp_draft > 0 || spec_max > 0))) {
                    rk.d_gdn_replay_buf = devs[r].alloc_dev<float>(static_cast<size_t>(n_rec_layers) * gdn_replay_layer_stride);
                }
                // Wave-8X: B70_GDN_FUSED=0 builds no plan and allocates no counters. Counters: one row per configured
                // wide slot (a wide batch has B <= wide_slots rows; chain launches use row 0).
                rk.gdn_fused_plan = ::b70::gdn_fused::Plan{};
                if (gdn_fused_on && H_k > 0 && H_v > 0) {
                    rk.gdn_fused_plan = ::b70::gdn_fused::Plan::make(
                        S, hk_local, hv_local, gdn_shard_qk ? 0 : (r * hv_local), cfg.hf_gdn_grouped ? (H_v / H_k) : 0);
                    const size_t n_ctr = rk.gdn_fused_plan.counters_needed(wide_slots);
                    if (n_ctr > 0) {
                        rk.d_gdn_qk_arrive = devs[r].alloc_dev<uint32_t>(n_ctr);
                        rk.gdn_qk_arrive_n = n_ctr;
                        devs[r].q.memset(rk.d_gdn_qk_arrive, 0, n_ctr * sizeof(uint32_t));
                        devs[r].q.wait_and_throw();
                    }
                }
                int rec_idx = 0;
                for (int l = 0; l < total_layers_to_load; ++l) {
                    auto& lw = rk.layers[l];
                    if (!lw.is_recurrent) continue;
                    lw.rec_idx    = rec_idx;
                    lw.conv_state = rk.d_conv_state_slab + static_cast<size_t>(rec_idx) * conv_layer_elems;
                    ++rec_idx;
                }
            }
            rk.d_tokens          = devs[r].alloc_dev<int32_t>(prefill_chunk_cap);
            rk.d_slots           = devs[r].alloc_dev<int32_t>(MAX_WIDE_SLOTS);
            rk.d_pos             = devs[r].alloc_dev<int32_t>(MAX_WIDE_SLOTS);
            // [ids[cap], vals[cap], draft_vals[MV_MAX]]: the draft logits ride the argmax D2H (Wave-8E speed mode).
            rk.d_argmax_buf      = devs[r].alloc_dev<uint32_t>(2 * logit_batch_cap + MV_MAX);
            rk.d_argmax_ids      = reinterpret_cast<int32_t*>(rk.d_argmax_buf);
            rk.d_argmax_vals     = reinterpret_cast<float*>(rk.d_argmax_buf + logit_batch_cap);
            rk.d_argmax_tmp_ids  = devs[r].alloc_dev<int32_t>(static_cast<size_t>(logit_batch_cap) * B70_ARGMAX_PARTS);
            rk.d_argmax_tmp_vals = devs[r].alloc_dev<float>(static_cast<size_t>(logit_batch_cap) * B70_ARGMAX_PARTS);
            rk.d_argmax_tmp_sums = devs[r].alloc_dev<float>(static_cast<size_t>(B70_ARGMAX_PARTS));
            rk.d_draft_prob      = devs[r].alloc_dev<uint32_t>(4);
            devs[r].q.memset(rk.d_draft_prob + 3, 0, sizeof(uint32_t));
            rk.d_emb        = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_cap) * cfg.n_embd);
            rk.d_res_hc     = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_cap) * hc_dim);
            rk.d_hc_xn      = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_cap) * hc_dim);
            rk.d_hc_lo_inj  = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * (hc_lr + hc));
            rk.d_hc_lo      = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * hc_lr);
            rk.hc_dpas_ready = hc_dpas_enabled && devs[r].q.is_in_order() && hc == hc_dpas_m8::streams &&
                hc_lr == hc_dpas_m8::low_rank && cfg.n_embd == hc_dpas_m8::embedding && hc_dim == hc_dpas_m8::dimension;
            if (rk.hc_dpas_ready && !hc_down_noatomic) {
                rk.d_hc_dpas_cnt = devs[r].alloc_dev<uint32_t>(hc_dpas_m8::counter_count);
                rk.d_hc_dpas_part = devs[r].alloc_dev<float>(hc_dpas_m8::partial_count(hc_dpas_bf16));
                clear_hc_dpas_counters(r);
            }
            rk.d_hc_inject  = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_cap) * hc);
            rk.d_hc_gate    = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * hc_dim);
            rk.d_cur        = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * cfg.n_embd);
            if (tp_p2p_req) {
                rk.p2p_partial.bind(devs[r].alloc_dev<float>(2u * partial_elems), partial_elems);
                rk.d_partial = rk.p2p_partial.cur();
            } else {
                rk.d_partial = devs[r].alloc_dev<float>(partial_elems);
            }
            if (pipelined_prefill_enabled && (cfg.n_embd % static_cast<int>(TP_Q16_BLK)) == 0) {
                const size_t q16_bytes = tp_q16_bytes(static_cast<size_t>(prefill_chunk_cap) * cfg.n_embd) + 8u * 64u;
                rk.d_partial_q16 = devs[r].alloc_dev<uint8_t>(q16_bytes);
            }
            // Wave-8G: a dedicated 32 KiB (E = 2048) wire buffer. d_partial_q16 exists only with pipelined prefill,
            // and a private buffer can never alias a prefill-pipeline slot.
            if (tp > 1) {
                rk.d_wire_bf16 = devs[r].alloc_dev<uint16_t>(static_cast<size_t>(kDecodeWireMaxRows) * cfg.n_embd);
            }

            if (has_ple) {
                rk.d_ple_emb   = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_cap) * ple_emb_dim);
                rk.d_ple_key   = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * hc_dim);
                rk.d_ple_val   = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * cfg.n_embd);
                rk.d_ple_gated = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * hc_dim);
                rk.d_ple_norm  = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * hc_dim);
            }

            const int r_q_dim = tp_local_mtp ? (cfg.n_heads * cfg.head_dim) : q_dim_loc;
            const int r_kv_dim = tp_local_mtp ? (cfg.n_kv_heads * cfg.head_dim) : kv_dim_loc;
            const int r_moe_ff = (has_moe && total_layers_to_load > n_trunk)
                ? std::max(moe_ff_local, rk.layers[n_trunk].moe_ff_loc) : moe_ff_local;
            const int r_scratch_ff = tp_local_mtp
                ? std::max({scratch_ff, has_moe ? cfg.expert_ff_len : cfg.n_ff})
                : scratch_ff;

            rk.qfull_scratch_floats = static_cast<size_t>(prefill_mb_cap) * 2 * r_q_dim;
            rk.d_qfull     = devs[r].alloc_dev<float>(rk.qfull_scratch_floats);
            rk.d_q         = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * r_q_dim);
            rk.d_qgate     = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * r_q_dim);
            rk.d_k         = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * r_kv_dim);
            rk.d_v         = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * r_kv_dim);
            rk.d_attn      = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * r_q_dim);
            if (qsa_can_trigger) {
                rk.d_idx_q      = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * idx_n_head * idx_dim);
                rk.d_idx_k_raw  = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * idx_dim);
                rk.d_idx_scores = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * max_blocks);
                rk.d_top_blocks = devs[r].alloc_dev<int32_t>(static_cast<size_t>(prefill_mb_cap) * n_top_pool);
            }

            rk.d_qkvz     = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * (conv_dim_loc + v_dim_loc));
            rk.d_ba_raw   = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * (2 * hv_local));
            rk.d_beta     = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * hv_local);
            rk.d_g        = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * hv_local);
            rk.d_gdn_q    = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * qk_dim);
            rk.d_gdn_k    = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * qk_dim);
            rk.d_gdn_v    = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * v_dim_loc);
            rk.d_gdn_out  = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * v_dim_loc);
            rk.d_gdn_norm = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * v_dim_loc);

            rk.d_gate = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * (2 * r_scratch_ff));
            rk.d_up   = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * r_scratch_ff);
            rk.d_act  = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * r_scratch_ff);
            if (has_moe) {
                rk.d_router_logits = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * cfg.expert_count);
                rk.d_exp_ids       = devs[r].alloc_dev<int32_t>(static_cast<size_t>(prefill_mb_cap) * cfg.expert_used_count);
                rk.d_exp_wts       = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * cfg.expert_used_count);
                rk.d_moe_act       = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * cfg.expert_used_count * r_moe_ff);
                rk.d_shexp_out     = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_mb_cap) * cfg.n_embd);
            }

            const size_t logits_elems = std::max(
                static_cast<size_t>(logit_batch_cap) * static_cast<size_t>(rk.v_count),
                static_cast<size_t>(wide_slots) * rk.mtp_v_count
            );
            rk.d_logits = devs[r].alloc_dev<float>(logits_elems);
            if (mtp_draft > 0) {
                rk.d_last_h     = devs[r].alloc_dev<float>(static_cast<size_t>(wide_slots) * hc_dim);
                if (wide_mtp_loaded()) rk.d_wide_mtp_h = rk.d_last_h;
                rk.d_mtp_h_in   = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hc_dim);
                rk.d_mtp_eh_cat = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hc * (2 * cfg.n_embd));
                rk.d_mtp_res_hc = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hc_dim);
            }
        }
        if (tp_p2p_req) {
            std::array<float*, TP_MAX_RANKS> bufs{};
            for (int r = 0; r < tp; ++r) bufs[static_cast<size_t>(r)] = ranks[r].p2p_partial.buf[0];
            std::string why;
            tp_p2p_on = allreduce.init_p2p(devs, bufs, partial_elems, &why, /*enable_bf16_storage=*/true);
            if (tp_p2p_on) {
                std::fprintf(stderr,
                             "[b70_engine] TP=%d Direct GPU P2P AllReduce enabled (per-card contexts + Level Zero IPC "
                             "peer import, 1 barrier, double-buffered, BF16 decode transport %s; FP32 export holds %zu MiB host RAM per "
                             "card; B70_TP_P2P=0 = host path)\n",
                             tp, allreduce.p2p_bf16_would_run(cfg.n_embd, devs[0].q) ? "available" : "disabled",
                             (2u * partial_elems * sizeof(float)) >> 20);
            } else {
                std::fprintf(stderr, "[b70_engine] TP=%d Direct GPU P2P AllReduce unavailable (%s): host AVX-512F path\n",
                             tp, why.c_str());
            }
        }
        reset();
        // Before the attachments: DFlash-2 and PLE-in-VRAM size themselves by the memory that the scratch pools leave.
        try {
            warmup_prefill_kernels();
        } catch (...) {
            // If this throws, C++ skips ~Qwen4Graph(); drain all queues and close P2P imports
            // before member destruction frees devs[] so no peer read outlives its backing allocation.
            for (auto& qc : q_copy) { try { qc.wait(); } catch (...) {} }
            for (auto& d : devs) { try { d.q.wait(); } catch (...) {} }
            sync_and_release_bcs_pipe(false);
            allreduce.release_p2p();
            allreduce.release_l0();
            throw;
        }
    }

    void sync_and_release_bcs_pipe(bool interrupted = false) noexcept {
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (!bcs_pipe.ready()) return;
        const auto& api = L0FastApi::get();
        bool all_synced = true;
        if (api.ok && api.cl_sync) {
            constexpr uint64_t kSyncTimeoutNs = 5'000'000'000ULL;
            for (int r = 0; r < TP_MAX_RANKS; ++r) {
                if (bcs_pipe.cl_bcs[r] && api.cl_sync(bcs_pipe.cl_bcs[r], kSyncTimeoutNs) != ZE_RESULT_SUCCESS) all_synced = false;
                if (bcs_pipe.cl_ccs[r] && api.cl_sync(bcs_pipe.cl_ccs[r], kSyncTimeoutNs) != ZE_RESULT_SUCCESS) all_synced = false;
            }
        } else if (interrupted) {
            all_synced = false;
        }
        if (!all_synced) {
            std::fprintf(stderr, "[Qwen4] FATAL: raw BCS pipe sync incomplete; terminating immediately to avoid freeing live DMA buffers\n");
            std::fflush(stderr);
            std::_Exit(1);
        }
        bcs_pipe.release();
#else
        (void)interrupted;
#endif
    }

    // ---- Load-time prefill warmup (B70_PREFILL_WARMUP, default on; the older B70_PREWARM=0 still disables it too).
    // Loads the AOT device modules and allocates the XMX/MoE scratch pools on all TP ranks, so the very first prompt does
    // not pay serialized multi-card zeModuleCreate startup latency. The constructor's pass runs the Lossless kernels, the
    // mode every graph starts in, without a drafter or PLE-in-VRAM. rewarm_prefill_kernels() repeats it once at the end of
    // the load if the prompts will take other kernels.
    bool prefill_warmup_ok = false, prefill_rewarm_done = false;

    void rewarm_prefill_kernels() {
        if (std::exchange(prefill_rewarm_done, true) || !prefill_warmup_ok) return;   // off, skipped or failed before
        if (quality_mode != QualityMode::Lossless || df2 || ple_vram_on) warmup_prefill_kernels();
    }

    void warmup_prefill_kernels() {
        prefill_warmup_ok = false;
        if (!env_flag("B70_PREFILL_WARMUP", true) || !env_flag("B70_PREWARM", true)) return;
        if (wide_slots > 1) {   // slots are filled through prefill_slot_chunk() and wide batches, not through forward_chunk()
            std::fprintf(stderr, "[Qwen4] prefill warmup SKIPPED: --slots %d\n", wide_slots);
            return;
        }
        // Only on a fresh graph: reset() below must not end a sequence, and no sampler may see these rows.
        if (max_ctx < 64 || cur_pos != 0 || wide_state_dirty || active_prof || logits_selection_active()) return;
        // Warm M=512 pipelined (2x256 on TP>1) or M=256 (TP=1) so BCS pipe, Q16 pack kernel, and full-256 XMX/MoE
        // scratch pools are already resident before the first P256/P512/P1024 prompt. 256 rows also reach the last row
        // thresholds of the kernel launchers and of the compact PLE reader (M >= 256).
        const int wm = (tp > 1 && pipelined_prefill_enabled)
            ? std::min({512, max_ctx, prefill_chunk_cap})
            : std::min(MAX_PREFILL_CHUNK, max_ctx);
        // Establish a throwing queue barrier before entering recoverable warmup so pre-existing async load errors
        // propagate instead of being swallowed by the warmup catch block.
        for (auto& vr : ple_vram_ranks) {
            if (vr && vr->q) { vr->q->wait_and_throw(); vr->check_async_err(); }
        }
        for (auto& qc : q_copy) qc.wait_and_throw();
        for (auto& d : devs) d.q.wait_and_throw();
        const std::vector<int32_t> dummy_toks(static_cast<size_t>(wm), (cfg.bos_id >= 0 && cfg.bos_id < cfg.vocab_size) ? cfg.bos_id : 0);
        const double t0 = now_s();
        const bool saved_prof = prof_on;
        const bool saved_diag = allreduce.diag_on;
        std::exception_ptr warmup_err;
        prof_on = false;
        allreduce.diag_on = false;
        try {
            (void)forward_chunk(dummy_toks.data(), wm, true);
            // Prefill uses XMX. The first DFlash verify otherwise loads the Layer 0
            // ESIMD down/inject code synchronously between its norm and down kernels.
            // Exercise only the reachable verify widths on initialized HC scratch.
            if (spec_max > 0 && n_trunk > 0 && (hc_dim % 2048) == 0 && env_flag("B70_ESIMD_DECODE", true)) {
                const int widths = std::min({1 + spec_max, ::b70::verify_chunk_width(), wm, prefill_mb_cap});
                allreduce.run_parallel([&](int r) {
                    auto& rk = ranks[r];
                    const auto& hw = rk.layers[0].hc_attn;
                    const auto& down = hw.fused_down_inject ? hw.down_inject : hw.down;
                    if (down.type != GGML_Q8_0_P) return;
                    ::b70::VerifyScope verify;
                    for (int rows = 1; rows <= widths; ++rows) {
                        launch_hc_down_inject_silu(devs[r].q, down.type, down.ptr, rk.d_hc_xn, rk.d_hc_lo,
                                                   hw.fused_down_inject ? rk.d_hc_inject : nullptr,
                                                   hc_lr, hc, hc_dim, rows, kernel_plan::gemv_runtime_plan());
                    }
                });
            }
            for (auto& qc : q_copy) qc.wait_and_throw();
            for (auto& d : devs) d.q.wait_and_throw();
            prefill_warmup_ok = true;
        } catch (const std::exception& e) {
            warmup_err = std::current_exception();
            std::fprintf(stderr, "[Qwen4] WARN: prefill warmup failed (%s); the first prompt will be slower\n", e.what());
        } catch (...) {
            warmup_err = std::current_exception();
            std::fprintf(stderr, "[Qwen4] WARN: prefill warmup failed; the first prompt will be slower\n");
        }
        prof_on = saved_prof;
        allreduce.diag_on = saved_diag;
        if (!prefill_warmup_ok) {   // drain every queue and take its late errors here, so that reset() sees only its own
            for (auto& vr : ple_vram_ranks) {
                if (vr && vr->q) { try { vr->q->wait_and_throw(); vr->check_async_err(); } catch (...) {} }
            }
            for (auto& qc : q_copy) { try { qc.wait_and_throw(); } catch (...) {} }
            for (auto& d : devs) { try { d.q.wait_and_throw(); } catch (...) {} }
#if defined(B70_HAS_L0_BCS_INTEROP)
            // An interrupted raw BCS pipeline can leave outstanding signals that reset() does not clear; sync and
            // release safely, then fail loudly instead of continuing with unknown BCS state.
            const bool had_bcs = bcs_pipe.ready();
            sync_and_release_bcs_pipe(true);
            if (had_bcs && warmup_err) std::rethrow_exception(warmup_err);
#endif
        }
        // Slot 0 as the constructor left it: position, histories, checkpoints, slab 0 zeroed and active, P2P phase 0, MTP
        // and DFlash-2 windows; it also ends any PLE read still in flight. The row cache of the PLE table stays: it is keyed
        // by row id. Outside the try: if this throws, the state is unknown and the load has to fail.
        reset();
        for (auto& d : devs) d.q.wait_and_throw();
        if (prefill_warmup_ok)
            std::fprintf(stderr, "[Qwen4] prefill warmup (%s kernels): %d rows, %.1f ms (B70_PREFILL_WARMUP=0 disables)\n",
                         quality_mode == QualityMode::Lossless ? "lossless" : "balanced/speed", wm, (now_s() - t0) * 1e3);
    }

public:
    ~Qwen4Graph() override {
        df2_finish_request_stats();
        try { ple_pool.wait_async(); } catch (...) {}
        ple_uring.shutdown();
        for (auto& vr : ple_vram_ranks) {
            if (vr && vr->q) { try { vr->q->wait(); } catch (...) {} }
        }
        for (auto& qc : q_copy) {
            try { qc.wait(); } catch (...) {}
        }
        for (auto& d : devs) {
            try { d.q.wait(); } catch (...) {}
        }
        slice_job_ = {};   // d_slice_* go with devs[0].allocs: release_allocs_safe() frees them, or quarantines them if its drain fails
        sync_and_release_bcs_pipe(false);
        allreduce.release_p2p();  // every queue is drained: no reduce still reads a peer mapping
        allreduce.release_l0();
        if (prof_on) {
            prof_prefill_first.report(stderr);
            prof_prefill.report(stderr);
            prof_decode.report(stderr);
            prof_wide_decode.report(stderr);
            prof_wide_mtp.report(stderr);
        }
    }

    void set_prefill_future_tokens(int n_future_tokens) override {
        prefill_future_tokens = std::max(0, n_future_tokens);
    }

    void reset() override { reset_for_layout(ssm_bytes()); }

private:
    void reset_for_layout(size_t state_width) {
        require_valid_weight_layout();
        slice_job_ = {};   // every slot is emptied below, so its backup must not come back
        ple_pool.wait_async();
        ple_uring.drain_discard();
        cur_pos = 0;
        mtp_pos = 0;
        reset_picture_sequence();
        prefill_future_tokens = 0;
        last_prefill = {};
        last_prompt_snapshot_len_ = 0;
        last_lcp_snapshot_len_ = 0;
        last_finish_keep_ms_ = 0.0;
        for (auto& h : slot_token_history) h.clear();
        reset_slot_checkpoints();
        slot_active_slab.fill(0);
        slot_ssm_slab.fill(0);
        slot_has_mtp_h.fill(false);
        if (prof_on) {
            prof_prefill_first.reset_all();
            prof_prefill_first_done = false;
            prof_prefill.reset_all();
            prof_decode.reset_all();
            // Wide-bench resets between measurement and its serial parity pass.
            prof_wide_decode.report(stderr);
            prof_wide_decode.reset_all();
            prof_wide_mtp.report(stderr);
            prof_wide_mtp.reset_all();
            active_prof = nullptr;
        }
        allreduce.reset_diag();
        // On single-slot (wide_slots == 1), active slabs always reset to 0 and future MTP ring writes
        // overwrite slabs 1..nd before reading them -> zero ONLY slab 0 (~65 MB = ~0.12 ms vs ~380 MB!)
        // asynchronously on in-order devs[r].q (NEVER clear PLERowCache; never block on q.wait()!).
        // The DC-GDN pair works the same way: slab 1 is written (S_M) before it is ever read.
        const size_t slabs_to_zero = (wide_slots > 1) ? static_cast<size_t>(state_slabs) : 1u;
        const size_t ssm_slabs_to_zero = (wide_slots > 1) ? static_cast<size_t>(wide_slots * n_ssm_slabs) : 1u;
        df2_finish_request_stats();
        df2_slots.fill({});
        next_prefill_end.fill(0);
        if (df2 && wide_slots > 1) df2->reset();
        wide_state_dirty = false;
        // Wave-8J: a mid-sequence `O dflash N` takes effect on the automatic speed top-k from here on.
        if (speed_topk_pending) {
            speed_topk = speed_topk_for(quality_mode);
            speed_topk_pending = false;
        }
        lookup.clear();       // Wave-8G: the n-gram index follows slot_token_history[0]
        lk_shadow.reset();
        lk_yield = qdf2::kLookupYieldInit;
        // Wave-8K: every rank back to P2P phase 0 (identical phases on all ranks, also after a peer abort left them
        // apart or an interrupted pipelined copy touched d_partial). Drain compute & copy queues unconditionally when
        // P2P is active (one wait per request, not per step) before resetting phases.
        if (tp_p2p_req) {
            if (tp_p2p_on || std::any_of(ranks.begin(), ranks.end(),
                                         [](const RankState& rs) { return rs.p2p_partial.phase != 0u; })) {
                for (auto& qc : q_copy) qc.wait();
                for (int r = 0; r < tp; ++r) allreduce.enqueue_p2p_timeout(r, devs[r].q);
                for (auto& d : devs) d.q.wait();
                allreduce.reset_p2p_status();  // never re-arm a timed-out mailbox
            }
            for (auto& rs : ranks) {
                if (!rs.p2p_partial.bound()) continue;
                rs.p2p_partial.reset();
                rs.d_partial = rs.p2p_partial.cur();
            }
        }
        for (int r = 0; r < tp; ++r) {
#if defined(B70_HAS_L0_BCS_INTEROP)
            auto& rk = ranks[r];
            if (rk.vmm_kv) {
                rk.vmm_kv->release_all_slots();
                rk.vmm_slot_committed.fill(0);
            }
#endif
            ranks[r].reducer_phase = 0;
            ranks[r].active_conv_slab = 0;
            ranks[r].active_ssm_slab  = 0;
            ranks[r].active_ple_slab  = 0;
            ranks[r].dc_used = false;
            if (n_rec_layers > 0) {
                devs[r].q.memset(ranks[r].d_conv_state_slab, 0, slabs_to_zero * conv_snap_stride * sizeof(float));
                devs[r].q.memset(ranks[r].d_ssm_state_slab,  0, ssm_slabs_to_zero * ssm_snap_stride * state_width);
            }
            if (ranks[r].d_gdn_qk_arrive != nullptr) {
                // Wave-8X: a launch cut short by a fault can leave a partial arrival count, which would elect a Q/K
                // conv-state writer before every reader has read the old taps. Clear all counters (same in-order queue).
                devs[r].q.memset(ranks[r].d_gdn_qk_arrive, 0, ranks[r].gdn_qk_arrive_n * sizeof(uint32_t));
            }
            if (ranks[r].d_hc_dpas_cnt) clear_hc_dpas_counters(r);
            for (auto& lw : ranks[r].layers) {
                if (lw.is_ple && lw.ple_conv_state) {
                    devs[r].q.memset(lw.ple_conv_state, 0, slabs_to_zero * hc_dim * 9 * sizeof(float));
                }
            }
            if (ranks[r].d_last_h) {
                // Position-0 MTP starts with zero pending hidden state (matches llama.cpp speculative.cpp:2036)
                devs[r].q.memset(ranks[r].d_last_h, 0, static_cast<size_t>(hc_dim) * sizeof(float));
            }
        }
    }

    // VMM KV pages of rank r (mapped and recycled). DeviceContext::total_vram_bytes does not count them.
    size_t vmm_physical_bytes([[maybe_unused]] int r) const {
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (size_t(r) < ranks.size() && ranks[size_t(r)].vmm_kv)
            return ranks[size_t(r)].vmm_kv->total_physical_allocated_bytes();
#endif
        return 0;
    }

public:
    int current_pos() const override { return cur_pos; }
    size_t total_vram_bytes() const override {
        size_t bytes = 0;
        for (const auto& d : devs) bytes += d.total_vram_bytes;
#if defined(B70_HAS_L0_BCS_INTEROP)
        // Recycled unmapped pages still occupy VRAM until the pool destroys their handles.
        for (const auto& rk : ranks)
            if (rk.vmm_kv) bytes += rk.vmm_kv->total_physical_allocated_bytes();
#endif
        return bytes;
    }
    size_t min_uncommitted_kv_bytes_per_rank(size_t rank = 0) const override {
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (rank >= ranks.size() || !ranks[rank].vmm_kv) return 0;
        const size_t rows = static_cast<size_t>(std::max(1, std::min(slot_ctx, 256)));
        const size_t page = ranks[rank].vmm_kv->page_size();
        size_t total = 0;
        for (size_t row : vmm_row_bytes) {
            if (row > 0 && rows > std::numeric_limits<size_t>::max() / row)
                return std::numeric_limits<size_t>::max();
            const size_t raw = rows * row;
            const size_t plane = page > 0
                ? (raw > std::numeric_limits<size_t>::max() - (page - 1)
                       ? std::numeric_limits<size_t>::max()
                       : ((raw + page - 1) / page) * page)
                : raw;
            if (plane > std::numeric_limits<size_t>::max() / 2) return std::numeric_limits<size_t>::max();
            const size_t pair = plane * 2;
            if (pair > std::numeric_limits<size_t>::max() - total) return std::numeric_limits<size_t>::max();
            total += pair;
        }
        const size_t reusable = ranks[rank].vmm_kv->free_pool_bytes();
        return total > reusable ? (total - reusable) : size_t{0};
#else
        (void)rank;
        return 0;
#endif
    }
    int max_prefill_chunk() const override { return prefill_chunk_cap; }

    static constexpr int32_t picture_id0 = int32_t(1) << 30;
    static constexpr uint32_t picture_span = (uint32_t(1) << 30) - 1;

    void attach_vision(const std::string& mmproj) {
        if (vision_) throw std::logic_error("Qwen4Graph: an image encoder is already attached");
        if (wide_slots != 1) throw std::invalid_argument("Qwen4Graph: --vision requires one slot");
        if (cfg.rope_dim != 64 || cfg.head_dim < cfg.rope_dim)
            throw std::invalid_argument("Qwen4Graph: vision requires 64 rotary dimensions per head");
        q35_vision::MropeLayout layout;
        if (std::all_of(cfg.rope_sections.begin(), cfg.rope_sections.end(), [](int v) { return v == 0; })) {
            layout = {{11, 11, 10, 0}, true};
        } else {
            for (size_t a = 0; a < cfg.rope_sections.size(); ++a) {
                if (a < q35_vision::MROPE_AXES) layout.s[a] = cfg.rope_sections[a];
                else if (cfg.rope_sections[a]) throw std::invalid_argument("Qwen4Graph: too many M-RoPE axes");
            }
        }
        if (auto why = layout.check(cfg.rope_dim); !why.empty())
            throw std::invalid_argument("Qwen4Graph: invalid M-RoPE layout: " + why);
        const int host_mb = env_int("B70_QWEN4_VISION_HOST_MB", 256);
        const int device_mb = env_int("B70_VISION_DEV_MB", 256);
        if (host_mb < 16 || host_mb > 65536) throw std::invalid_argument("B70_QWEN4_VISION_HOST_MB must be 16..65536");
        if (device_mb < 0 || device_mb > 65536) throw std::invalid_argument("B70_VISION_DEV_MB must be 0..65536");
        const auto available = [this](const DeviceContext& d) {
            constexpr size_t reserve = size_t(512) << 20;
            const size_t total = d.total_mem();
            const size_t limit = std::min(d.vram_limit(), total - std::min(total, reserve));
            size_t avail = limit - std::min(limit, d.total_vram_bytes);
            if (d.dev.has(sycl::aspect::ext_intel_free_memory)) {
                const size_t free = d.effective_free_mem(vmm_physical_bytes(int(&d - devs.data())));
                avail = std::min(avail, free - std::min(free, reserve));
            }
            return avail;
        };
        const size_t chunk = prefill_chunk_cap;
        const size_t trig_count = chunk * size_t(cfg.rope_dim / 2);
        const size_t block_count = (size_t(max_ctx) + kpool - 1) / kpool;
        const size_t scratch = (chunk + block_count) * q35_vision::MROPE_AXES * sizeof(int32_t)
                               + trig_count * sizeof(sycl::float2);
        std::vector<size_t> alloc_before, vram_before;
        for (const auto& d : devs) {
            if (!d.q.is_in_order()) throw std::invalid_argument("Qwen4Graph vision requires in-order queues");
            if (available(d) < scratch) throw std::length_error("Qwen4Graph: insufficient VRAM for M-RoPE buffers");
            alloc_before.push_back(d.allocs.size());
            vram_before.push_back(d.total_vram_bytes);
        }
        auto& d0 = devs[0];
        try {
            for (int r = 0; r < tp; ++r) {
                auto& d = devs[r];
                auto& rk = ranks[r];
                rk.d_mrope_pos = d.alloc_dev<int32_t>(q35_vision::MROPE_AXES * chunk);
                rk.d_mrope_cs_sn = d.alloc_dev<sycl::float2>(trig_count);
                rk.d_mrope_block_pos = d.alloc_dev<int32_t>(q35_vision::MROPE_AXES * block_count);
            }
            // The projector waits on individual uploads and keeps a reference to its queue for encoding.
            // Use an event-producing queue in the very same rank-zero context when compute discards events.
            if (d0.discard_events) {
                vision_device_ = std::make_unique<DeviceContext>(d0.dev, d0.ctx, d0.card_idx);
                vision_device_->vram_cap_bytes = d0.vram_cap_bytes;   // the same card, so the same B70_VRAM_CAP_MIB
            }
            auto& encoder_dev = vision_device_ ? *vision_device_ : d0;
            const size_t original = d0.total_vram_bytes;
            // Charge other users' allocations and the reserve while the encoder allocates its tensors.
            encoder_dev.total_vram_bytes = d0.vram_limit() - available(d0);
            vision_ = std::make_unique<q35_vision::Encoder>(mmproj, encoder_dev, cfg.n_embd, &d0);
            if (vision_device_) {
                d0.adopt_allocs_from(encoder_dev);
            }
            d0.total_vram_bytes = original + vision_->device_bytes();
            const size_t slab_count = std::min(size_t(device_mb) << 20, available(d0)) / sizeof(float);
            if (slab_count) {
                d0.reserve_alloc_slots(1);
                try {
                    picture_slab_ = sycl::malloc_device<float>(slab_count, d0.q);
                } catch (const sycl::exception& e) {
                    if (e.code() != sycl::errc::memory_allocation) throw;
                }
                if (picture_slab_) {
                    d0.allocs.push_back(picture_slab_);
                    picture_slab_count_ = slab_count;
                    d0.total_vram_bytes += slab_count * sizeof(float);
                }
            }
        } catch (...) {
            vision_.reset();
            vision_device_.reset();
            picture_slab_ = nullptr;
            picture_slab_count_ = 0;
            for (size_t r = 0; r < devs.size(); ++r) {
                auto& d = devs[r];
                try { d.q.wait(); } catch (...) {}
                ranks[r].d_mrope_pos = nullptr;
                ranks[r].d_mrope_cs_sn = nullptr;
                ranks[r].d_mrope_block_pos = nullptr;
                while (d.allocs.size() > alloc_before[r]) {
                    sycl::free(d.allocs.back(), d.ctx);
                    d.allocs.pop_back();
                }
                d.total_vram_bytes = vram_before[r];
            }
            throw;
        }
        picture_host_cap_ = size_t(host_mb) << 20;
        mrope_layout_ = layout;
        mrope_on_ = true;
        mrope_.reset();
    }

    bool supports_vision() const override { return bool(vision_); }
    bool supports_video() const override { return static_cast<bool>(vision_); }
    bool is_picture(int32_t id) const noexcept override { return id >= picture_id0 && picture_rows.count(id) != 0; }

    void add_picture(int key, int w, int h, const std::string& path, std::string& reply) override {
        add_video(key, 1, w, h, path, reply);
    }
    void add_video(int key, int n_frames, int w, int h, const std::string& path, std::string& reply) override {
        if (!vision_) throw NoVisionError();
        if (key < 0 || uint64_t(key) >= picture_span)
            throw std::invalid_argument("picture key must be 0.." + std::to_string(picture_span - 1));
        if (n_frames < 1 || n_frames > 128)
            throw std::invalid_argument("video frame count must be 1..128");
        const auto geo = vision_->geometry(w, h);
        Pic pic;
        pic.grid_t = (n_frames + 1) / 2;
        pic.count = pic.grid_t * geo.rows;
        pic.grid_w = geo.gw / vision_->merge_size();
        pic.grid_h = geo.gh / vision_->merge_size();
        if (pic.count != pic.grid_t * pic.grid_h * pic.grid_w)
            throw std::logic_error("Qwen4Graph: picture rows do not match its merged grid");
        const size_t elements = size_t(pic.count) * cfg.n_embd;
        const size_t bytes = elements * sizeof(float);
        if (bytes > picture_host_cap_)
            throw std::invalid_argument("picture rows exceed B70_QWEN4_VISION_HOST_MB");
        // Keep the projector field of read_rgb's geometry footer constant across precision changes.
        const auto rgb = q35_vision::read_rgb(path, size_t(n_frames) * geo.rgb_bytes,
                                              0, n_frames, w, h, pic.raw_content);
        pic.projector_id = vision_->projector_identity();
        const uint32_t ukey = uint32_t(key);
        auto format_reply = [&](const Pic& pic, bool cached) {
            char b[160];
            std::snprintf(b, sizeof(b), "@@IMG %d %d %d %.3f%s", key, pic.count, pic.first_id,
                          cached ? 0.0 : vision_->last_seconds(), cached ? " cached" : "");
            return std::string(b);
        };
        const auto it = pics_.find(ukey);
        Pic* refresh = it == pics_.end() ? nullptr : &it->second;
        if (refresh) {
            if (refresh->raw_content != pic.raw_content)
                throw std::invalid_argument("image-id-collision: key " + std::to_string(key) + " holds another picture");
            if (refresh->projector_id == pic.projector_id) {
                reply = format_reply(*refresh, true);
                refresh->used = ++picture_clock_;
                return;
            }
            if (refresh->count != pic.count)
                throw std::logic_error("Qwen4Graph: picture row count changed on mode switch");
        } else if (int64_t(next_picture_id_) + int64_t(pic.count) > int64_t(std::numeric_limits<int32_t>::max())) {
            throw std::runtime_error("Qwen4Graph: picture ID space exhausted");
        }
        std::vector<Pic*> victims;
        pic.d_rows = refresh ? refresh->d_rows : plan_picture_rows(elements, victims);
        float* encoded = pic.d_rows;
        // Stage occupied slab replacements before touching their owners. A long clip may exceed
        // the encoder's single-plane device scratch, in which case encode_video stages in pic.rows.
        if ((refresh && pic.d_rows) || !victims.empty())
            encoded = pic.count <= vision_->max_picture_rows() ? vision_->device_output_scratch() : nullptr;
        if (vision_->encode_video(rgb.data(), rgb.size(), n_frames, w, h, pic.rows, encoded) != pic.count)
            throw std::logic_error("Qwen4Graph: encoder row count changed");
        pic.first_id = refresh ? refresh->first_id : next_picture_id_;
        auto result = format_reply(pic, false);
        for (auto& dv : devs) dv.q.wait_and_throw();

        if (refresh) {
            // Reuse the registered addresses and byte charge. Discard any stale TP shadow.
            if (refresh->d_rows) {
                devs[0].q.memcpy(refresh->d_rows, encoded ? encoded : pic.rows.data(), bytes);
                devs[0].q.wait_and_throw();
                if (tp > 1) refresh->rows = std::move(pic.rows);
            } else {
                std::memcpy(refresh->rows.data(), pic.rows.data(), bytes);
            }
            refresh->projector_id = pic.projector_id;
            refresh->used = ++picture_clock_;
            reply = std::move(result);
            return;
        }

        // Publish the whole row range or roll back. Eviction and accounting only follow a successful insertion.
        const auto entry = pics_.emplace(ukey, std::move(pic)).first;
        auto& held = entry->second;
        const int32_t end_id = held.first_id + held.count;
        const q35_vision::MropePicture grid{held.first_id, held.grid_t, held.grid_h, held.grid_w};
        const float* base = held.d_rows ? held.d_rows : held.rows.data();
        int32_t id = held.first_id;
        try {
            for (; id < end_id; ++id) {
                const size_t offset = size_t(id - held.first_id) * size_t(cfg.n_embd);
                picture_rows.emplace(id, PictureRow{base + offset, end_id, grid, ukey});
            }
            if (!victims.empty()) {
                // Keep every original slab slice usable while allocations and host copies can still fail.
                // All victims have a shadow before the overwrite. ID publication and trimming follow it.
                for (Pic* old : victims) materialize_picture(*old);
                for (Pic* old : victims) {
                    for (int i = 0; i < old->count; ++i)
                        picture_rows.at(old->first_id + i).data = old->rows.data() + size_t(i) * cfg.n_embd;
                    old->d_rows = nullptr;
                    if (tp == 1) picture_bytes_ += old->rows.size() * sizeof(float);
                }
                devs[0].q.memcpy(held.d_rows, encoded ? encoded : held.rows.data(), bytes);
                devs[0].q.wait_and_throw();
                if (!encoded && tp == 1) std::vector<float>().swap(held.rows);
            }
        } catch (...) {
            // A failed staging copy can have populated shadows without demoting their owners.
            if (tp == 1)
                for (Pic* old : victims)
                    if (old->d_rows) std::vector<float>().swap(old->rows);
            while (id > held.first_id) picture_rows.erase(--id);
            pics_.erase(entry);
            throw;
        }
        held.used = ++picture_clock_;
        next_picture_id_ = end_id;
        // Reserve space for a lazy TP host shadow before the key becomes visible to prefill.
        if (!held.d_rows || tp > 1) picture_bytes_ += bytes;
        trim_picture_host_cache();
        reply = std::move(result);
    }

private:
    // Row addresses track rank zero's source, either a slab slice or a pageable allocation.
    struct Pic {
        std::vector<float> rows;   // pageable fallback or lazy TP shadow
        float* d_rows = nullptr;   // owned by rank zero's slab
        int32_t first_id = 0;
        int count = 0;
        int grid_t = 1, grid_h = 0, grid_w = 0;   // merged rows in (t, h, w) raster order
        std::string raw_content;
        uint64_t projector_id = 0;
        uint64_t used = 0;
    };
    std::unique_ptr<DeviceContext> vision_device_;  // optional event-producing queue in devs[0].ctx
    std::unique_ptr<q35_vision::Encoder> vision_;   // device buffers belong to devs[0]
    std::unordered_map<uint32_t, Pic> pics_;
    struct PictureRow { const float* data; int32_t end_id; q35_vision::MropePicture pic; uint32_t key = 0; };
    struct PictureSpan {
        int row, count;
        const q35_vision::MropePicture* pic;
        const float* rank0_data;
        const float* peer_data;
    };
    std::unordered_map<int32_t, PictureRow> picture_rows;
    int32_t next_picture_id_ = picture_id0;
    bool prompt_had_picture_ = false;
    // Wave-15G M-RoPE (attach_vision): layout from the GGUF, the committed planner state of this sequence and the host
    // staging of one chunk's [4][M] positions (ordinary pageable memory).
    bool mrope_on_ = false;
    q35_vision::MropeLayout mrope_layout_;
    q35_vision::MropePlanner mrope_;
    std::vector<int32_t> mrope_host_;
    float* picture_slab_ = nullptr;
    size_t picture_slab_count_ = 0;
    size_t picture_bytes_ = 0;
    size_t picture_host_cap_ = size_t(256) << 20;
    uint64_t picture_clock_ = 0;

    void materialize_picture(Pic& pic) {
        if (!pic.rows.empty()) return;
        std::vector<float> shadow(size_t(pic.count) * cfg.n_embd);
        devs[0].q.memcpy(shadow.data(), pic.d_rows, shadow.size() * sizeof(float));
        devs[0].q.wait_and_throw();
        pic.rows.swap(shadow);
    }

    void trim_picture_host_cache() {
        while (picture_bytes_ > picture_host_cap_) {
            auto oldest = pics_.end();
            for (auto it = pics_.begin(); it != pics_.end(); ++it) {
                if (it->second.d_rows && tp == 1) continue;
                if (oldest == pics_.end() || it->second.used < oldest->second.used) oldest = it;
            }
            const auto& old = oldest->second;
            for (int i = 0; i < old.count; ++i) picture_rows.erase(old.first_id + i);
            picture_bytes_ -= size_t(old.count) * cfg.n_embd * sizeof(float);
            pics_.erase(oldest);
        }
    }

    float* plan_picture_rows(size_t elements, std::vector<Pic*>& victims) {
        if (elements > picture_slab_count_) return nullptr;
        std::vector<Pic*> residents;
        for (auto& entry : pics_) if (entry.second.d_rows) residents.push_back(&entry.second);
        std::sort(residents.begin(), residents.end(), [](const Pic* a, const Pic* b) { return a->d_rows < b->d_rows; });
        // Simulate LRU demotion until a contiguous slice fits. The caller commits after successful encoding.
        for (;;) {
            size_t offset = 0;
            for (const Pic* pic : residents) {
                const size_t start = size_t(pic->d_rows - picture_slab_);
                if (start - offset >= elements) return picture_slab_ + offset;
                offset = start + size_t(pic->count) * cfg.n_embd;
            }
            if (picture_slab_count_ - offset >= elements) return picture_slab_ + offset;
            const auto oldest = std::min_element(residents.begin(), residents.end(),
                                                 [](const Pic* a, const Pic* b) { return a->used < b->used; });
            victims.push_back(*oldest);
            residents.erase(oldest);
        }
    }

    // Resolve row offsets and create at most one pageable shadow per picture on the caller thread.
    // TP workers receive immutable spans and never race to populate the shadow or advance its LRU.
    void scan_picture_tokens(const int32_t* tokens, int M, std::vector<int32_t>& pic_clean,
                             std::vector<PictureSpan>& spans) {
        if (!tokens) throw std::invalid_argument("Qwen4Graph: missing prompt tokens");
        const int32_t ple_img_id = cfg.ple_image_token_id >= 0 && cfg.ple_image_token_id < cfg.vocab_size
            ? cfg.ple_image_token_id : 0;
        for (int row = 0; row < M;) {
            const int32_t id = tokens[row];
            if (id >= 0 && id < cfg.vocab_size) {
                ++row;
                continue;
            }
            const auto found = picture_rows.find(id);
            if (found == picture_rows.end()) throw std::out_of_range("Qwen4Graph: invalid prompt token " + std::to_string(id));
            const auto& entry = found->second;
            int count = 1;
            while (count < M - row && count < entry.end_id - id && tokens[row + count] == id + count) ++count;
            auto& picture = pics_.at(entry.key);
            picture.used = ++picture_clock_;
            if (tp > 1 && picture.d_rows) materialize_picture(picture);
            const size_t offset = size_t(id - picture.first_id) * cfg.n_embd;
            const float* peer = tp > 1 ? picture.rows.data() + offset : nullptr;
            spans.push_back({row, count, &entry.pic, entry.data, peer});
            if (pic_clean.empty()) pic_clean.assign(tokens, tokens + M);
            std::fill_n(pic_clean.data() + row, count, ple_img_id);
            row += count;
        }
    }

public:
    // DFlash-2 drives the same speculative decode entry point (decode_step_mtp dispatches to decode_step_dflash).
    bool supports_mtp() const override { return mtp_draft > 0 || spec_max > 0; }
    int mtp_draft_count() const override { return (spec_max > 0) ? spec_max : mtp_draft; }
    void set_spec_stats(bool on) override { df2_stats = df2_stats || on; }

private:
    static bool is_dense_dpas_eligible(const DevWeight& w) {
        return dense_kquant_iq4xs_dpas::is_dense_dpas_eligible(w.type, w.ptr, w.N, w.K) &&
               w.n_experts == 1 && w.row_bytes == ggml_row_bytes(w.type, w.K) &&
               w.nbytes == size_t(w.N) * w.row_bytes;
    }

    void require_valid_weight_layout() const {
        if (!dense_dpas_valid || !moe_layout_valid)
            throw std::runtime_error("Interrupted weight conversion; reload Qwen4");
    }

    void set_weight_quality_layout(QualityMode next) {
        require_valid_weight_layout();
        set_moe_quality_layout(next);
        const bool pack = next != QualityMode::Lossless;
        if (!dense_dpas_enabled || cfg.is_xebit4_hf || pack == dense_dpas_active) return;

        // Mode changes are serialized. An interrupted GPU write has unknown contents
        // even if the converter never returned. Only a fully completed pass clears this guard.
        dense_dpas_valid = false;
        try {
            allreduce.run_parallel([&](int r) {
                auto& q = devs[r].q;
                auto& rk = ranks[r];
                auto convert = [&](DenseWeight& w) {
                    if (pack ? !is_dense_dpas_eligible(w) : !w.dense_dpas_repacked) return;
                    const auto fn = pack ? dense_kquant_iq4xs_dpas::repack_dense_to_xmx_gpu_inplace
                                         : dense_kquant_iq4xs_dpas::unrepack_dense_from_xmx_gpu_inplace;
                    if (!fn(q, w.type, w.ptr, w.N, w.K))
                        throw std::runtime_error("Qwen4 dense DPAS weight conversion failed");
                    w.dense_dpas_repacked = pack;
                };
                auto convert_hc = [&](HCWeights& hw) {
                    convert(hw.down_inject); convert(hw.down); convert(hw.inject); convert(hw.up);
                };
                convert(rk.lm_head);
                // DFlash attachment is requested at construction. Its loaded head also
                // survives the runtime dflash toggle; dispatch always reads the live flag.
                if (!dflash_dir.empty() && df2_head_dpas_enabled) convert(rk.mtp_lm_head_short);
                convert_hc(rk.hc_head);
                for (auto& lw : rk.layers) {
                    convert_hc(lw.hc_attn); convert_hc(lw.hc_ffn); convert_hc(lw.mtp_hc_head);
                    for (auto* w : {&lw.wq, &lw.wk, &lw.wv, &lw.wo, &lw.idx_q_proj, &lw.idx_k_proj,
                                    &lw.wqkv_z, &lw.wqkv, &lw.wgate_z, &lw.ssm_out,
                                    &lw.w_ba, &lw.w_beta, &lw.w_alpha, &lw.ple_key, &lw.ple_value,
                                    &lw.wgate, &lw.wup, &lw.wdown, &lw.w_router,
                                    &lw.w_gate_shexp, &lw.w_up_shexp, &lw.w_down_shexp,
                                    &lw.mtp_eh_proj, &lw.mtp_fc_emb, &lw.mtp_fc_hid})
                        convert(*w);
                }
            });
        } catch (...) {
            for (auto& d : devs) { try { d.q.wait(); } catch (...) {} }
            throw;
        }
        dense_dpas_active = pack;
        dense_dpas_valid = true;
    }

    MoeDpasLayout eligible_moe_layout(int r, const LayerShard& lw) const {
        const auto& gate = lw.w_gate_exps;
        const auto& down = lw.w_down_exps;
        const int ff = lw.moe_ff_loc, e = cfg.n_embd;
        const int lo = lw.moe_e_lo, hi = lw.moe_e_hi;
        if (!lw.is_moe || e != KquantMoeStorage::emb || (ff != 256 && ff != KquantMoeStorage::max_ff) ||
            lo < 0 || hi <= lo || hi > cfg.expert_count) return {};

        const auto& q = devs[r].q;
        const auto& rk = ranks[r];
        const int top_k = cfg.expert_used_count;
        MoeDpasLayout layout;
        if (kquant_moe_enabled && kquant_moe_dpas::can_launch_kquant_moe_dpas_m8(
                q, gate.type, down.type, 1, top_k, e, ff, e, lo, hi, gate.ptr, down.ptr, rk.d_cur, rk.d_partial)) {
            layout = {MoeReader::Kquant, MoeReader::Kquant};
        } else {
            if (iq12_moe_enabled && iq12_moe_dpas::can_launch_iq12_moe_down_dpas_m8(
                    q, down.type, 1, top_k, e, ff, lo, hi, down.ptr, rk.d_moe_act, rk.d_partial)) {
                layout.down = MoeReader::Iq12;
            } else if (iq3_moe_enabled && moe_iquant_xmx_type_supported(gate.type) &&
                       iq3_moe_dpas::can_launch_iq3_moe_down_dpas_m8(
                           q, down.type, 1, top_k, e, ff, lo, hi, down.ptr, rk.d_moe_act, rk.d_partial)) {
                layout.down = MoeReader::Iq3;
            } else {
                return {};
            }
            if (iq12_moe_enabled && iq12_moe_dpas::can_launch_iq12_moe_gateup_dpas_m8(
                    q, gate.type, 1, top_k, e, ff, e, lo, hi, gate.ptr, rk.d_cur, rk.d_moe_act)) {
                layout.gu = MoeReader::Iq12;
            } else if (iq3_moe_enabled && iq3_moe_dpas::is_iq3_dpas_type(gate.type) &&
                       iq3_moe_dpas::aligned16(rk.d_cur)) {
                layout.gu = MoeReader::Iq3;
            } else if (!(moe_xmx_type_supported(gate.type, e, ff) || gate.type == GGML_F32 ||
                         gate.type == GGML_Q4_0 || gate.type == GGML_IQ4_NL || gate.type == GGML_IQ4_XS)) {
                // Down-only requires a raw GU reader for both ordinary and wide serving.
                return {};
            }
        }

        auto has_layout = [ne = hi - lo](const DevWeight& w, uint32_t type, int n, int k) {
            const size_t row = ggml_row_bytes(type, k);
            return w.ptr && (reinterpret_cast<uintptr_t>(w.ptr) & 15u) == 0 && w.type == type &&
                   w.K == k && w.N == n && w.n_experts == ne && w.row_bytes == row &&
                   w.expert_bytes == size_t(n) * row && w.nbytes == size_t(ne) * w.expert_bytes;
        };
        if (!has_layout(gate, gate.type, lw.fused_moe_gu ? 2 * ff : ff, e) ||
            (!lw.fused_moe_gu && !has_layout(lw.w_up_exps, gate.type, ff, e)) ||
            !has_layout(down, down.type, e, ff)) return {};
        return layout;
    }

    void release_kquant_moe_storage(int r) {
        auto*& storage = ranks[r].kquant_moe_storage;
        if (!storage) return;
        auto& d = devs[r];
        const auto allocation = std::find(d.allocs.begin(), d.allocs.end(), storage);
        sycl::free(storage, d.ctx);
        d.allocs.erase(allocation);
        d.total_vram_bytes -= sizeof(KquantMoeStorage);
        storage = nullptr;
        ranks[r].has_iq3_moe_grids = false;
        ranks[r].has_iq12_moe_grids = false;
    }

    // Mode changes are serialized between requests. Complete all allocations
    // before changing any bytes so reserve/OOM failures leave the old mode usable.
    void set_moe_quality_layout(QualityMode next) {
        if (!moe_layout_valid) throw std::runtime_error("Interrupted MoE weight conversion; reload Qwen4");
        const bool pack = next != QualityMode::Lossless;
        if ((!kquant_moe_enabled && !iq3_moe_enabled && !iq12_moe_enabled) || cfg.is_xebit4_hf || !has_moe ||
            pack == (quality_mode != QualityMode::Lossless))
            return;
        std::vector<std::vector<std::pair<LayerShard*, MoeDpasLayout>>> changed(tp);
        bool any = false;
        for (int r = 0; r < tp; ++r) {
            for (auto& lw : ranks[r].layers) {
                // Restore exactly the tensors converted at entry, including down-only layers.
                const auto layout = pack ? eligible_moe_layout(r, lw) : lw.moe_layout;
                if (layout.down != MoeReader::Raw) {
                    changed[r].emplace_back(&lw, layout);
                    any = true;
                }
            }
        }
        if (!any) return;
        if (pack) {
            try {
                for (int r = 0; r < tp; ++r) {
                    if (changed[r].empty()) continue;
                    auto& d = devs[r];
                    d.allocs.reserve(d.allocs.size() + 1);
                    auto* storage = ranks[r].kquant_moe_storage = d.alloc_dev<KquantMoeStorage>(1);
                    auto needs_grids = [&](MoeReader reader) {
                        return std::any_of(changed[r].begin(), changed[r].end(),
                                           [&](const auto& entry) { return entry.second.uses(reader); });
                    };
                    ranks[r].has_iq3_moe_grids = needs_grids(MoeReader::Iq3);
                    ranks[r].has_iq12_moe_grids = needs_grids(MoeReader::Iq12);
                    if (ranks[r].has_iq3_moe_grids) {
                        d.q.memcpy(storage->grids.s, iq3_moe_dpas::iq3s_hf.data(), sizeof(storage->grids.s));
                        d.q.memcpy(storage->grids.xxs, iq3_moe_dpas::iq3xxs_hf.data(), sizeof(storage->grids.xxs));
                    }
                    if (ranks[r].has_iq12_moe_grids) {
                        d.q.memcpy(storage->iq12.s, iq12_moe_dpas::iq2s_hf.data(), sizeof(storage->iq12.s));
                        d.q.memcpy(storage->iq12.xs, iq12_moe_dpas::iq2xs_hf.data(), sizeof(storage->iq12.xs));
                        d.q.memcpy(storage->iq12.xxs, iq12_moe_dpas::iq2xxs_hf.data(), sizeof(storage->iq12.xxs));
                        d.q.memcpy(storage->iq12.m, iq12_moe_dpas::iq1m_hf.data(), sizeof(storage->iq12.m));
                    }
                    if (ranks[r].has_iq3_moe_grids || ranks[r].has_iq12_moe_grids) d.q.wait_and_throw();
                }
            } catch (...) {
                for (int r = 0; r < tp; ++r) {
                    try { devs[r].q.wait_and_throw(); } catch (...) {}
                    release_kquant_moe_storage(r);
                }
                throw;
            }
        }
        // A device failure in an in-place write can leave even one tensor in
        // an unknown layout. Never resume inference on those bytes after reset.
        moe_layout_valid = false;
        try {
            allreduce.run_parallel([&](int r) {
                auto convert = [&](DevWeight& w, MoeReader reader) {
                    auto fn = pack ? kquant_moe_dpas::repack_kquant_to_xmx_gpu_inplace
                                   : kquant_moe_dpas::unrepack_kquant_from_xmx_gpu_inplace;
                    if (reader == MoeReader::Iq3) {
                        fn = pack ? iq3_moe_dpas::repack_iq3_to_xmx_gpu_inplace
                                  : iq3_moe_dpas::unrepack_iq3_from_xmx_gpu_inplace;
                    } else if (reader == MoeReader::Iq12) {
                        fn = pack ? iq12_moe_dpas::repack_iq12_to_xmx_gpu_inplace
                                  : iq12_moe_dpas::unrepack_iq12_from_xmx_gpu_inplace;
                    }
                    if (!fn(devs[r].q, w.type, w.ptr, w.n_experts, w.N, w.K))
                        throw std::runtime_error("Qwen4 MoE weight conversion failed");
                };
                for (const auto& [lw, layout] : changed[r]) {
                    if (layout.gu != MoeReader::Raw) {
                        convert(lw->w_gate_exps, layout.gu);
                        if (!lw->fused_moe_gu) convert(lw->w_up_exps, layout.gu);
                    }
                    convert(lw->w_down_exps, layout.down);
                    lw->moe_layout = pack ? layout : MoeDpasLayout{};
                }
            });
            if (!pack) {
                for (int r = 0; r < tp; ++r) release_kquant_moe_storage(r);
            }
        } catch (...) {
            for (auto& d : devs) { try { d.q.wait_and_throw(); } catch (...) {} }
            throw;
        }
        moe_layout_valid = true;
    }

public:
    bool set_runtime_option(const std::string& key, int val) override {
        if (slice_job_.active) return false;   // its slot may still count 0 rows
        constexpr std::string_view hint = "wide_prefill_end_";
        if (key.starts_with(hint)) {
            if (!df2 || wide_slots == 1 || key.size() != hint.size() + 1 || val < 0 || val > slot_ctx)
                return false;
            const int slot = key.back() - '0';
            if (slot < 0 || slot >= wide_slots) return false;
            hint_wide_prefill_end(slot, val);
            return true;
        }
        if (key == "df2_adaptive") {
            df2_adaptive = (val != 0);
            return true;
        }
        if (key == "df2_tree_adapt") {
            df2_tree_adapt = (val != 0);
            return true;
        }
        // Wave-8I DDTree: lossless either way, so it may change between any two steps.
        if (key == "ddtree") {
            if (val != 0 && !ddtree_supported) return false;
            ddtree_on = (val != 0);
            return true;
        }
        // Wave-8G TP decode wire: 0 = f32, 1 = bf16, 2 = auto. A quality control (empty sequence only); an
        // explicit bf16 is refused in lossless (fail closed), like Q8_0 KV.
        if (key == "decode_wire") {
            if (cur_pos > 0 || wide_state_dirty || val < 0 || val > 2) return false;
            const DecodeWire w = static_cast<DecodeWire>(val);
            if (!decode_wire_allowed(w, quality_mode)) return false;
            decode_wire_req = w;
            return true;
        }
        // Wave-8G prompt lookup: lossless, so it may change at any time (the index rebuilds on the next step).
        if (key == "lookup_n") {
            if (val < 0 || val > qdf2::PromptLookup::MAX_N) return false;
            if (!df2) return (val == 0);
            lookup.configure(val);
            lk_shadow.reset();
            return true;
        }
        if (key == "dflash") {
            if (!df2 || spec_max_attached <= 0) return (val == 0);
            lk_shadow.reset();  // Wave-8G: plain decode steps would bypass the shadow scorer
            if (val <= 0) spec_max = 0;
            else if (val == 1) spec_max = spec_max_attached;
            else spec_max = std::min(val, spec_max_attached);
            // Wave-8J: the default speed top-k follows the drafter, but a sequence keeps the MoE routing it
            // started with: re-resolve now only on an empty sequence (reset() re-resolves otherwise).
            if (cur_pos == 0 && !wide_state_dirty) {
                speed_topk = speed_topk_for(quality_mode);
                speed_topk_pending = false;
            } else {
                speed_topk_pending = true;
            }
            return true;
        }
        if (key == "mtp") {
            if (val <= 0) { mtp_draft = 0; return true; }
            // Only startup loads the MTP head and sizes its buffers and state ring.
            // A reset is required if plain decoding has advanced past the MTP cache.
            if (val > mtp_loaded_draft_cap || mtp_pos != cur_pos) return false;
            if (wide_mtp_loaded()) {
                for (int s = 0; s < wide_slots; ++s)
                    if (!slot_token_history[s].empty() && !slot_has_mtp_h[s]) return false;
            }
            mtp_draft = val;
            return true;
        }
        // Wave-8E direct speed tuning (active immediately, and remembered for `O mode 2`). Quality
        // controls change only on an empty sequence (`R` first); an active lossy value labels the
        // graph Speed; 0 clears both the active value and the stored `O mode 2` setting.
        // Wave-8J: any N >= 0 is explicit and always honoured (DFlash-2 or not); N < 0 restores the
        // automatic default (kSpeedTopKDefault without DFlash-2, every expert with it).
        if (key == "speed_topk") {
            if (cur_pos > 0 || wide_state_dirty) return false;
            if (!has_moe) return val <= 0;
            if (val > cfg.expert_used_count) return false;
            if (val > 0 && val < cfg.expert_used_count) apply_quality_mode(QualityMode::Speed);
            if (val < 0) {
                speed_topk_cfg = kSpeedTopKDefault;
                speed_topk_explicit = false;
            } else {
                speed_topk_cfg = val;  // 0 = every expert
                speed_topk_explicit = true;
            }
            speed_topk = speed_topk_for(quality_mode);
            speed_topk_pending = false;
            return true;
        }
        if (key == "speed_delta_milli") {
            if (cur_pos > 0 || wide_state_dirty) return false;
            if (val < 0 || val > kSpeedDeltaMilliMax) return false;
            if (val > 0) apply_quality_mode(QualityMode::Speed);
            speed_delta = static_cast<float>(val) / 1000.0f;
            speed_delta_cfg = speed_delta;
            return true;
        }
        return false;
    }
private:
    // All three callers require an empty sequence. Clear the new layout on
    // each rank's in-order queue before any future prefill or cache restore.
    void apply_quality_mode(QualityMode next) {
        // Keep the old format published until reset and conversion succeed.
        if (const size_t width = gdn_storage.reset_width(quality_mode, next)) reset_for_layout(width);
        set_weight_quality_layout(next);
        quality_mode = next;
    }

public:
    bool set_quality_mode(int mode, int topk_cfg, float delta_cfg) override {
        if (mode < 0 || mode > 2 || slice_job_.active) return false;
        // Lossless needs FP16 KV (and, Wave-8G, no explicit BF16 decode wire); a mode change needs an empty
        // sequence (no KV / GDN state yet, single or wide).
        if (mode == static_cast<int>(QualityMode::Lossless) && q8_kv) return false;
        if (!decode_wire_allowed(decode_wire_req, static_cast<QualityMode>(mode))) return false;
        if (cur_pos > 0 || wide_state_dirty) return false;
        const QualityMode qm = static_cast<QualityMode>(mode);
        apply_quality_mode(qm);
        // topk_cfg < 0 keeps the stored setting AND whether it was explicit (the CLI passes -1 when
        // --speed-topk is absent; `O mode N` always does).
        if (topk_cfg == 0) {
            speed_topk_cfg = has_moe ? cfg.expert_used_count : 0;  // every expert
            speed_topk_explicit = true;
        } else if (topk_cfg > 0) {
            speed_topk_cfg = has_moe ? std::max(1, std::min(topk_cfg, cfg.expert_used_count)) : topk_cfg;
            speed_topk_explicit = true;
        }
        if (delta_cfg >= 0.0f) speed_delta_cfg = delta_cfg;  // NaN fails the test and keeps the old value
        speed_topk = speed_topk_for(qm);
        speed_topk_pending = false;
        speed_delta = (qm == QualityMode::Speed) ? speed_delta_cfg : 0.0f;
        return true;
    }
    // Wave-8J: active MoE top-k for mode m (0 = every expert). Lossless / balanced never prune. Speed prunes to
    // speed_topk_cfg, except that the DEFAULT keeps every expert while a DFlash-2 drafter is active: the drafter
    // was trained against the unpruned target, and pruning 8 -> 6 under it cut code AL 5.20 -> 3.49 (1x XeBit4
    // 324.4 -> 282.0 tok/s, below lossless). Speed + DFlash-2 then relies on Q8_0 KV, the BF16 wire and relaxed
    // acceptance. Serial decode and MTP keep kSpeedTopKDefault; an explicit setting always wins.
    int speed_topk_for(QualityMode m) const noexcept {
        if (!has_moe || m != QualityMode::Speed) return 0;
        if (!speed_topk_explicit && spec_max > 0) return 0;
        return (speed_topk_cfg > 0 && speed_topk_cfg < cfg.expert_used_count) ? speed_topk_cfg : 0;
    }
    int active_moe_top_k() const override { return has_moe ? moe_top_k() : 0; }
    const char* decode_wire_active() const override {
        if (tp > 1 && tp_p2p_on) {
            return use_p2p_bf16(cfg.n_embd, devs[0].q) ? "p2p-bf16" : "p2p-f32";
        }
        return (tp > 1 && decode_wire_is_bf16(decode_wire_req, quality_mode)) ? "bf16" : "f32";
    }
    float active_speed_delta() const override { return speed_delta; }
    // Active MoE experts per token: cfg.expert_used_count unless speed mode prunes it.
    int moe_top_k() const noexcept {
        return (speed_topk > 0 && speed_topk < cfg.expert_used_count) ? speed_topk : cfg.expert_used_count;
    }
    const char* spec_kind() const override { return (spec_max > 0) ? "dflash2" : ((mtp_draft > 0) ? "mtp" : "none"); }
    bool mtp_is_adaptive() const override { return mtp_adaptive.enabled; }
    float mtp_tau_step() const override { return mtp_adaptive.tau_step; }
    float mtp_tau_cum() const override { return mtp_adaptive.tau_cum; }
    bool supports_wide_mtp() const override { return (wide_mtp_loaded() && mtp_draft > 0) || wide_df2_loaded(); }
    bool supports_wide_batch() const override { return true; }
    int max_wide_slots() const override { return wide_slots; }
    int slot_ctx_limit() const override { return slot_ctx; }

    void set_serve_mode(bool serve) override {
        rewarm_prefill_kernels();   // the engine's last call of a load: attachments, mode and decode wire are final
        log_prefill_layer_slice();
        host_cache_serve_mode = serve;
        init_host_cache();
    }

    bool supports_wide_prefix_cache() const noexcept { return wide_host_cache_active(); }

    bool insert_host_snapshot(HostCacheEntry&& entry, size_t protected_prefix_len) {
        return host_ram_integrity_
            ? ram_integrity::insert_with_digests(host_sidecar_, host_cache, std::move(entry), protected_prefix_len)
            : host_cache.insert(std::move(entry), protected_prefix_len);
    }
    // Every hit passes here before its first byte goes to a card. Null: a miss, or a snapshot that changed in memory and is now gone.
    const HostCacheEntry* checked_host_hit(const HostCacheEntry* hit) {
        if (!hit || !host_ram_integrity_) return hit;
        return ram_integrity::hit_is_intact(host_sidecar_, host_cache, *hit, "qwen4", host_ram_strict_) ? hit : nullptr;
    }

    WidePrefixRestoreResult restore_wide_slot_prefix(int slot, const int32_t* tokens, int n, int lcp_hint) {
        if (!wide_host_cache_active()) return {};
        require_valid_weight_layout();
        if (slot < 0 || slot >= wide_slots || !tokens || n < 2 || n > slot_ctx || lcp_hint < 0)
            throw std::invalid_argument("Qwen4: invalid wide prefix request");
        refuse_active_slice(&slot, 1);
        validate_token_ids(tokens, n, cfg.vocab_size);

        // WR and WC are serialized by the worker. All rank copies complete before
        // returning to the pipe, so no cache insertion can invalidate this hit.
        int restored = 0;
        const auto key = current_host_cache_key();
        if (const auto* hit = checked_host_hit(host_cache.find_longest_prefix(key, tokens, static_cast<size_t>(n - 1),
                                                                              /*touch=*/true, /*allow_exact_without_next=*/true))) {
            restore_slot_host_snapshot(slot, *hit);
            restored = static_cast<int>(hit->tokens.size());
        }

        const bool lcp_on = host_cache_lcp_enabled();
        const size_t len = static_cast<size_t>(n);
        const size_t saved = static_cast<size_t>(restored);
        size_t target = prefix_lcp_.plan_checkpoint(tokens, len, saved, host_cache.min_tokens(), lcp_on);
        if (lcp_on && lcp_hint > 0 && lcp_hint < slot_ctx) {
            const size_t hint = static_cast<size_t>(lcp_hint);
            const size_t floor = std::max(host_cache.min_tokens(), saved + PrefixLcpTracker::kMinGainTokens);
            if (hint >= floor && len >= PrefixLcpTracker::kMinTailTokens &&
                hint <= len - PrefixLcpTracker::kMinTailTokens)
                target = (target >= floor) ? std::min(target, hint) : hint;
        }
        if (lcp_on) prefix_lcp_.record(tokens, len);
        slot_lcp_target[slot] = static_cast<int>(target);
        slot_lcp_saved[slot] = saved;
        slot_lcp_armed[slot] = true;
        return {restored, static_cast<int>(target), true};
    }

    bool supports_host_prefill() const override { return true; }
    // All single-sequence target heads use the shared sampler for sampling or JSON.
    // Unconstrained greedy keeps the direct argmax path (sreq == nullptr).
    bool supports_sampling() const override { return true; }
    bool supports_json_schema() const override { return true; }
    PrefillCacheStats last_prefill_stats() const override { return last_prefill; }

    size_t plan_lcp_checkpoint(const int32_t* tokens, size_t n, size_t restored) const {
        return prefix_lcp_.plan_checkpoint(tokens, n, restored, host_cache.min_tokens(), host_cache_lcp_enabled());
    }

    int32_t prefill_tokens(const int32_t* tokens, size_t n, int max_chunk) override {
        require_valid_weight_layout();
        last_prefill = {};
        if (!tokens || n == 0) return -1;
        if (n > static_cast<size_t>(std::max(0, max_ctx - cur_pos))) {
            throw std::runtime_error("Context limit exceeded (" + std::to_string(max_ctx) + ")");
        }
        const bool has_picture = validate_prompt_tokens(tokens, static_cast<int>(n));
        const int eff_chunk = std::max(1, std::min(max_chunk, prefill_chunk_cap));

        const bool cur_pos_was_zero = (cur_pos == 0);
        const bool track_prompt = !has_picture && host_cache_active() && cur_pos_was_zero;
        size_t restored = 0;
        int32_t next_tok = -1;
        // The standalone host-cache harness has no per-request snapshot state.
        auto remember_snapshot = [](auto& graph, size_t len) {
            if constexpr (requires { graph.last_prompt_snapshot_len_; })
                graph.last_prompt_snapshot_len_ = len;
        };
        // Always recompute the final row under the current sampler/schema. Only an
        // unconstrained greedy prediction can be saved or reused as next_tok.
        const bool reuse_prediction = host_cache_active(/*require_greedy=*/true);
        const size_t lookup_n = reuse_prediction ? n : n - 1;
        if (track_prompt && lookup_n > 0) {
            const HostCacheKey key = current_host_cache_key();
            const HostCacheEntry* hit = host_cache.find_longest_prefix(key, tokens, lookup_n, /*touch=*/true, /*allow_exact_without_next=*/!reuse_prediction);
            const double rt0 = now_s();
            // The standalone host-cache harnesses have no checksums.
            hit = [hit](auto& graph) {
                if constexpr (requires { graph.checked_host_hit(hit); }) return graph.checked_host_hit(hit);
                else return hit;
            }(*this);
            if (hit) {
                try {
                    restore_host_snapshot(*hit);
                } catch (...) {
                    try { reset(); } catch (...) {}
                    throw;
                }
                last_prefill.restore_ms = (now_s() - rt0) * 1e3;
                restored = hit->tokens.size();
                remember_snapshot(*this, restored);
                if (restored == n) next_tok = hit->next_tok;
            }
        }

        // Standalone request harnesses omit the tracker and may only support a one-argument save.
        const size_t lcp_target = track_prompt && reuse_prediction ? [&](const auto& graph) -> size_t {
            if constexpr (requires { graph.prefix_lcp_; })
                return graph.plan_lcp_checkpoint(tokens, n, restored);
            return 0;
        }(*this) : 0;
        size_t saved_lcp = 0;
        if (restored < n) {
            struct FutureGuard {
                Qwen4Graph* g;
                ~FutureGuard() { g->set_prefill_future_tokens(0); }
            } future_guard{this};
            size_t off = restored;
            while (off < n) {
                int chunk = static_cast<int>(std::min<size_t>(static_cast<size_t>(eff_chunk), n - off));
                if (lcp_target > off && lcp_target < off + static_cast<size_t>(chunk))
                    chunk = static_cast<int>(lcp_target - off);
                const bool is_last = (off + static_cast<size_t>(chunk) == n);
                // Preserve the drafter window at the checkpoint for a future, possibly shorter suffix.
                const size_t rem = (off < lcp_target ? lcp_target : n) - (off + static_cast<size_t>(chunk));
                set_prefill_future_tokens(
                    rem > static_cast<size_t>(std::numeric_limits<int>::max())
                        ? std::numeric_limits<int>::max()
                        : static_cast<int>(rem));
                next_tok = forward_chunk(tokens + off, chunk, is_last);
                off += static_cast<size_t>(chunk);
                if (off == lcp_target && lcp_target > 0) {
                    const double kt0 = now_s();
                    if (save_host_snapshot(/*next_tok=*/-1)) {
                        saved_lcp = lcp_target;
                        remember_snapshot(*this, saved_lcp);
                        last_prefill.keep_ms += (now_s() - kt0) * 1e3;
                    }
                }
            }
            if (host_cache_active(/*require_greedy=*/true)) {
                const double kt0 = now_s();
                const bool saved = [&](auto& graph) {
                    if constexpr (requires { graph.save_host_snapshot(next_tok, saved_lcp); }) {
                        const size_t prot = graph.host_cache_protect_prompt ? saved_lcp : 0;
                        return graph.save_host_snapshot(next_tok, prot);
                    }
                    else return graph.save_host_snapshot(next_tok);
                }(*this);
                if (saved) {
                    last_prefill.keep_ms += (now_s() - kt0) * 1e3;
                    remember_snapshot(*this, saved_lcp ? saved_lcp : static_cast<size_t>(cur_pos));
                }
            }
        }
        if (track_prompt) {
            [&](auto& graph) {
                if constexpr (requires { graph.prefix_lcp_; }) {
                    graph.last_lcp_snapshot_len_ = saved_lcp;
                    graph.prefix_lcp_.record(tokens, n);
                }
            }(*this);
        }

        last_prefill.restored = restored;
        last_prefill.evaluated = n - restored;
        return next_tok;
    }

    void finish_request() override {
        df2_finish_request_stats();
        const bool keep = host_cache_active(/*require_greedy=*/true) && !host_cache_prompt_only;
        [keep](auto& graph) {
            // The standalone host-cache stub only implements the original one-argument save.
            if constexpr (requires { graph.save_host_snapshot(-1, size_t{}); }) {
                graph.last_finish_keep_ms_ = 0.0;
                const size_t prot_len = keep && graph.host_cache_protect_prompt ? graph.last_prompt_snapshot_len_ : 0;
                if (keep) {
                    const double kt0 = now_s();
                    if (graph.save_host_snapshot(/*next_tok=*/-1, prot_len))
                        graph.last_finish_keep_ms_ = (now_s() - kt0) * 1e3;
                }
                const auto& cache = graph.host_cache;
                if (graph.host_cache_stats_ && cache.enabled()) {
                    const auto& prefill = graph.last_prefill;
                    std::fprintf(stderr, "[Qwen4-HC] prefill_restored=%zu prefill_eval=%zu prefill_restore_ms=%.3f "
                                 "prefill_keep_ms=%.3f finish_keep_ms=%.3f entries=%zu used_bytes=%zu max_bytes=%zu "
                                 "hits=%zu misses=%zu evictions=%zu skips_oversize=%zu skips_protected=%zu "
                                 "prot_len=%zu cur_pos=%d lcp_saved=%zu\n",
                                 prefill.restored, prefill.evaluated, prefill.restore_ms, prefill.keep_ms,
                                 graph.last_finish_keep_ms_, cache.entry_count(), cache.used_bytes(), cache.max_bytes(),
                                 cache.hits(), cache.misses(), cache.evictions(), cache.skips_oversize(),
                                 cache.skips_protected(), prot_len, graph.cur_pos, graph.last_lcp_snapshot_len_);
                }
            } else if (keep) {
                (void)graph.save_host_snapshot(-1);
            }
        }(*this);
    }

private:
    int mrope_history_end_ = 0;  // exclusive physical end of the last staged mixed chunk

    void reset_picture_sequence() noexcept {
        mrope_.reset();
        prompt_had_picture_ = false;
        mrope_history_end_ = 0;
    }

    // Speculative branches can inspect the next text position without closing a picture run in the
    // committed sequence. The run may still continue if another image chunk arrives instead.
    int mrope_text_rope_delta() const noexcept {
        if (!mrope_on_) return 0;
        auto planner = mrope_;
        return planner.plan_text(0);
    }

    bool validate_prompt_tokens(const int32_t* tokens, int count) const {
        if (!vision_) {
            validate_token_ids(tokens, count, cfg.vocab_size);
            return false;
        }
        if (!tokens) throw std::invalid_argument("Null Qwen4 prompt token buffer");
        bool has_picture = false;
        for (int i = 0; i < count; ++i) {
            if (tokens[i] >= 0 && tokens[i] < cfg.vocab_size) continue;
            const auto row = picture_rows.find(tokens[i]);
            if (tokens[i] < picture_id0 || row == picture_rows.end())
                throw std::out_of_range("Unregistered Qwen4 prompt ID " + std::to_string(tokens[i]));
            const auto& pic = pics_.at(row->second.key);
            if (pic.projector_id != vision_->projector_identity())
                throw std::invalid_argument("picture-mode-stale: re-register image after quality mode change");
            has_picture = true;
        }
        return has_picture;
    }

    // The QSA pool rotates each key at its first row. Cache just those rows' four coordinates.
    // Between mixed chunks text positions are affine, including restored prefixes and committed drafts.
    q35_vision::MropePlanner stage_picture_positions(const int32_t* tokens, int M,
                                                      const std::vector<PictureSpan>& spans) {
        auto planner = mrope_;
        size_t next_span = 0;
        auto picture_at = [&](int row) -> const q35_vision::MropePicture* {
            while (next_span < spans.size() && row >= spans[next_span].row + spans[next_span].count) ++next_span;
            return next_span < spans.size() && row >= spans[next_span].row ? spans[next_span].pic : nullptr;
        };
        int unused_scalar_base;
        planner.plan(cur_pos, M, tokens, picture_at, mrope_host_, unused_scalar_base);

        const auto block_count = [&](int end) { return end / kpool + (end % kpool != 0); };
        const int first = qsa_can_trigger ? block_count(mrope_history_end_) : 0;
        const int end = qsa_can_trigger ? block_count(cur_pos + M) : 0;
        constexpr int axes = q35_vision::MROPE_AXES;
        std::vector<int32_t> block_positions(size_t(end - first) * axes);
        const int previous_delta = mrope_text_rope_delta();
        for (int block = first; block < end; ++block) {
            const int pos = block * kpool;
            for (int a = 0; a < axes; ++a) {
                block_positions[size_t(block - first) * axes + a] = pos < cur_pos
                    ? pos + previous_delta : mrope_host_[size_t(a) * M + (pos - cur_pos)];
            }
        }
        for (int r = 0; r < tp; ++r) {
            auto& q = devs[r].q;
            auto& rk = ranks[r];
            try {
                if (!block_positions.empty())
                    q.memcpy(rk.d_mrope_block_pos + size_t(first) * axes, block_positions.data(),
                             block_positions.size() * sizeof(int32_t));
                q.memcpy(rk.d_mrope_pos, mrope_host_.data(), mrope_host_.size() * sizeof(int32_t));
                q35_vision::build_mrope_trig_table(q, rk.d_mrope_pos, rk.d_mrope_cs_sn, M, cfg.rope_dim,
                                                   cfg.rope_theta, mrope_layout_);
                q.wait_and_throw();  // the pageable sources may be reused by the next chunk
            } catch (...) {
                q.wait();
                throw;
            }
        }
        return planner;
    }

    bool host_cache_active(bool require_greedy = false) const noexcept {
        if (wide_slots != 1 || !host_cache.enabled() || prompt_had_picture_) return false;
        if (!require_greedy) return true;
        // The standalone host-cache harness exposes only the sampling switch.
        return [](const auto& graph) {
            if constexpr (requires { graph.logits_selection_active(); }) return !graph.logits_selection_active();
            else return !graph.sampling_active();
        }(*this);
    }

    bool wide_host_cache_active() const noexcept {
        return wide_slots > 1 && wide_host_cache_on && host_cache.enabled() && !prompt_had_picture_ && wide_xmx_prefill_on;
    }

    void init_host_cache() {
        // The standalone single-sequence cache harness has no wide path.
        const int cache_slots = [](const auto& graph) {
            if constexpr (requires { graph.wide_host_cache_on; }) {
                if (graph.wide_slots > 1 && graph.wide_host_cache_on) return 1;
            }
            return graph.wide_slots;
        }(*this);
        const HostCacheEnvConfig ec = parse_host_cache_env(cache_slots, host_cache_serve_mode);
        if (!host_cache_warned) {
            if (ec.invalid_flag) {
                std::fprintf(stderr, "[Qwen4] unknown B70_HOST_CACHE=%s; using auto\n", ec.raw_flag.c_str());
                host_cache_warned = true;
            }
            if (ec.invalid_mb_flag) {
                std::fprintf(stderr, "[Qwen4] invalid B70_HOST_CACHE_MB=%s; using default 1024 MiB\n",
                             ec.raw_mb_flag.c_str());
                host_cache_warned = true;
            }
            if (ec.invalid_min_flag) {
                std::fprintf(stderr, "[Qwen4] invalid B70_HOST_CACHE_MIN=%s; using default 16 tokens\n",
                             ec.raw_min_flag.c_str());
                host_cache_warned = true;
            }
            if (ec.invalid_protect_flag) {
                std::fprintf(stderr, "[Qwen4] invalid B70_QWEN4_HOST_CACHE_PROTECT_PROMPT=%s; using auto\n",
                             ec.raw_protect_flag.c_str());
                host_cache_warned = true;
            }
        }
        host_cache_prompt_only = ec.prompt_only;
        [&](auto& graph) {
            if constexpr (requires { graph.host_cache_protect_prompt; }) {
                graph.host_cache_protect_prompt = ec.protect_prompt;
                graph.host_cache_stats_ = env_int("B70_HOST_CACHE_STATS", 0) != 0;
            }
        }(*this);
        host_cache.configure(ec.enabled, ec.max_bytes, ec.min_tokens);
        [&](auto& graph) {
            if constexpr (requires { graph.host_sidecar_.clear(); }) {
                if (!host_cache.enabled()) graph.host_sidecar_.clear();
                else if (!host_cache_logged)
                    std::fprintf(stderr, "[Qwen4] ram_integrity=%d strict=%d (checksums of the saved state)\n",
                                 int(graph.host_ram_integrity_), int(graph.host_ram_integrity_ && graph.host_ram_strict_));
            }
        }(*this);
        if (host_cache.enabled() && !host_cache_logged) {
            host_cache_logged = true;
            std::fprintf(stderr, "[Qwen4] Host prefix cache enabled (budget=%zu MiB, min_tokens=%zu, pageable%s)\n",
                         host_cache.max_bytes() >> 20, host_cache.min_tokens(),
                         host_cache_prompt_only ? ", prompt-only" : ec.protect_prompt ? ", protect-prompt" : "");
        }
    }

    HostCacheKey current_host_cache_key() const noexcept {
        HostCacheKey k{};
        k.quality_mode = static_cast<int>(quality_mode);
        k.q8_kv = q8_kv;
        k.moe_top_k = has_moe ? moe_top_k() : 0;
        k.has_df2 = (df2 != nullptr);
        k.has_mtp = (mtp_draft > 0);
        k.esimd_hc_up = ::b70::esimd_hc_up_enabled();
        k.xebit4_int8 = ::b70::xebit4_int8_prefill_enabled();
        k.bf16_wire = (tp > 1) && (tp_p2p_on ? use_p2p_bf16(cfg.n_embd, devs[0].q)
                                              : decode_wire_is_bf16(decode_wire_req, quality_mode));
        k.decode_wire_req = gdn_storage.cache_wire(decode_wire_req, gdn_state_f16());
        return k;
    }

    template <class Fn>
    size_t visit_rank_snapshot_slices(int r, int pos, bool has_mtp_state, int df2_lo, int df2_hi,
                                      bool capture_mode, Fn&& fn, int slot = 0, int state_slab = -1,
                                      int ssm_slab = -1) {
        auto& rk = ranks[static_cast<size_t>(r)];
        const int layer_end = (has_mtp_state && rk.layers.size() > static_cast<size_t>(n_trunk))
            ? static_cast<int>(rk.layers.size()) : n_trunk;
        size_t off = 0;
        auto emit = [&](void* dev_ptr, size_t bytes, bool is_vmm_kv) {
            if (bytes == 0 || dev_ptr == nullptr) return;
            fn(dev_ptr, off, bytes, is_vmm_kv);
            off += bytes;
        };

        for (int l = 0; l < layer_end; ++l) {
            const auto& lw = rk.layers[static_cast<size_t>(l)];
            if (lw.is_recurrent) continue;
            const int kv_loc = (lw.kv_heads > 0) ? lw.kv_heads : kv_local;
            const size_t kv_dim = static_cast<size_t>(kv_loc) * static_cast<size_t>(cfg.head_dim);
            const size_t kv_slot_off = static_cast<size_t>(slot) * static_cast<size_t>(slot_ctx) * kv_dim;
            const size_t kv_elems = static_cast<size_t>(pos) * kv_dim;
            if (!q8_kv) {
                emit(lw.k_f16 + kv_slot_off, kv_elems * sizeof(sycl::half), true);
                emit(lw.v_f16 + kv_slot_off, kv_elems * sizeof(sycl::half), true);
            } else {
                emit(lw.k_q8 + kv_slot_off, kv_elems * sizeof(int8_t), true);
                emit(lw.k_sc + kv_slot_off / 32u, (kv_elems / 32u) * sizeof(sycl::half), false);
                emit(lw.v_q8 + kv_slot_off, kv_elems * sizeof(int8_t), true);
                emit(lw.v_sc + kv_slot_off / 32u, (kv_elems / 32u) * sizeof(sycl::half), false);
            }
            if (lw.has_qsa && qsa_can_trigger && slot == 0) {
                const size_t n_pooled = static_cast<size_t>(pos / kpool);
                if (n_pooled > 0) {
                    emit(lw.idx_k_pooled, n_pooled * static_cast<size_t>(idx_dim) * sizeof(sycl::half), false);
                }
                const int n_tail = pos % kpool;
                if (n_tail > 0) {
                    const int tail_start = (pos / kpool) * kpool;
                    const int s0 = tail_start % raw_ring_cap;
                    const int part1 = std::min(n_tail, raw_ring_cap - s0);
                    const int part2 = n_tail - part1;
                    emit(lw.idx_k_raw_ring + static_cast<size_t>(s0) * static_cast<size_t>(idx_dim),
                         static_cast<size_t>(part1) * static_cast<size_t>(idx_dim) * sizeof(float), false);
                    if (part2 > 0) {
                        emit(lw.idx_k_raw_ring,
                             static_cast<size_t>(part2) * static_cast<size_t>(idx_dim) * sizeof(float), false);
                    }
                }
            }
        }

        if (n_rec_layers > 0) {
            const int c_slab = (state_slab >= 0) ? state_slab : (capture_mode ? rk.active_conv_slab : 0);
            const int s_slab = (ssm_slab >= 0) ? ssm_slab : (capture_mode ? rk.active_ssm_slab : 0);
            emit(rk.d_conv_state_slab + static_cast<size_t>(c_slab) * conv_snap_stride,
                 conv_snap_stride * sizeof(float), false);
            emit(ssm_at(rk.d_ssm_state_slab, size_t(s_slab) * ssm_snap_stride),
                 ssm_snap_stride * ssm_bytes(), false);
        }

        {
            const int p_slab = (state_slab >= 0) ? state_slab : (capture_mode ? rk.active_ple_slab : 0);
            const size_t ple_conv_bytes = static_cast<size_t>(hc_dim) * 9u * sizeof(float);
            for (int l = 0; l < n_trunk; ++l) {
                const auto& lw = rk.layers[static_cast<size_t>(l)];
                if (lw.is_ple && lw.ple_conv_state != nullptr) {
                    emit(lw.ple_conv_state + static_cast<size_t>(p_slab) * static_cast<size_t>(hc_dim) * 9u,
                         ple_conv_bytes, false);
                }
            }
        }

        if (has_mtp_state) {
            float* hidden = wide_slots > 1
                ? (rk.d_wide_mtp_h ? rk.d_wide_mtp_h + static_cast<size_t>(slot) * hc_dim : nullptr)
                : rk.d_last_h;
            emit(hidden, static_cast<size_t>(hc_dim) * sizeof(float), false);
        }

        if (df2 != nullptr && df2_hi > df2_lo) {
            // Same stride as Qwen4DFlash2's private SLOT_RING_ELEMS.
            const size_t ring_off = static_cast<size_t>(slot) * qdf2::RING * qdf2::KVD;
            const int ring_n = df2_hi - df2_lo;
            const int s0 = df2_lo & (qdf2::RING - 1);
            const int part1 = std::min(ring_n, qdf2::RING - s0);
            const int part2 = ring_n - part1;
            for (int dl = 0; dl < qdf2::NL; ++dl) {
                const auto& L = df2->rb[static_cast<size_t>(r)].L[static_cast<size_t>(dl)];
                emit(L.ring_k + ring_off + static_cast<size_t>(s0) * qdf2::KVD,
                     static_cast<size_t>(part1) * qdf2::KVD * sizeof(sycl::half), false);
                if (part2 > 0) {
                    emit(L.ring_k + ring_off,
                         static_cast<size_t>(part2) * qdf2::KVD * sizeof(sycl::half), false);
                }
                emit(L.ring_v + ring_off + static_cast<size_t>(s0) * qdf2::KVD,
                     static_cast<size_t>(part1) * qdf2::KVD * sizeof(sycl::half), false);
                if (part2 > 0) {
                    emit(L.ring_v + ring_off,
                         static_cast<size_t>(part2) * qdf2::KVD * sizeof(sycl::half), false);
                }
            }
        }

        return off;
    }

    void copy_slice_rank(int r, bool to_dev, void* dev_ptr, uint8_t* host_ptr, size_t bytes, bool is_vmm_kv) {
#if defined(B70_HAS_L0_BCS_INTEROP)
        auto& rk = ranks[static_cast<size_t>(r)];
        if (is_vmm_kv && rk.vmm_kv != nullptr) {
            vmm_copy_host_dev(devs[r].q, to_dev, dev_ptr, host_ptr, bytes,
                              reinterpret_cast<uint8_t*>(rk.d_qfull),
                              rk.qfull_scratch_floats * sizeof(float));
            return;
        }
#else
        (void)is_vmm_kv;
#endif
        if (to_dev) devs[r].q.memcpy(dev_ptr, host_ptr, bytes);
        else devs[r].q.memcpy(host_ptr, dev_ptr, bytes);
    }

    bool save_slot_host_snapshot(int slot, int32_t next_tok, size_t protected_prefix_len) {
        if (!wide_host_cache_active() || slot < 0 || slot >= wide_slots) return false;
        const int state_slab = wide_spec_layout() ? slot * n_state_slabs + slot_active_slab[slot] : slot;
        return save_host_snapshot(next_tok, protected_prefix_len, slot, state_slab, slot_ssm_slab_idx(slot));
    }

    // Negative slabs (always both) select the single-sequence active slabs. state_slab: conv and PLE. Both paths
    // share the allocation-free sizing pass, budget check and exception-safe copy batch.
    bool save_host_snapshot(int32_t next_tok, size_t protected_prefix_len = 0, int slot = 0, int state_slab = -1,
                            int ssm_slab = -1) {
        if (state_slab < 0 && !host_cache_active()) return false;
        if (static_cast<size_t>(slot) >= slot_token_history.size()) return false;
        const auto& hist = slot_token_history[slot];
        if (hist.size() < host_cache.min_tokens()) return false;
        const int pos = static_cast<int>(hist.size());
        if (state_slab < 0 && pos != cur_pos) return false;

        const HostCacheKey key = current_host_cache_key();
        const int df2_lo = df2 ? std::min(pos, std::max(df2_slots[slot].valid_from, std::max(0, pos - qdf2::WIN))) : 0;
        const int df2_hi = df2 ? pos : 0;
        // Never publish a wide checkpoint with a hole in the drafter's live window.
        if (state_slab >= 0 && df2 && df2_lo > std::max(0, pos - qdf2::WIN)) return false;

        auto visit = [&](auto& graph, int r, auto fn) {
            if constexpr (requires { graph.visit_rank_snapshot_slices(r, pos, key.has_mtp, df2_lo, df2_hi,
                                                                       true, fn, slot, state_slab, ssm_slab); }) {
                return graph.visit_rank_snapshot_slices(r, pos, key.has_mtp, df2_lo, df2_hi, true, fn, slot,
                                                        state_slab, ssm_slab);
            } else {
                return graph.visit_rank_snapshot_slices(r, pos, key.has_mtp, df2_lo, df2_hi, true, fn);
            }
        };

        // Even the sizing pass must be allocation-free on a protected skip.
        std::array<size_t, TP_MAX_RANKS> rank_bytes{};
        size_t total_bytes = 0;
        HostCacheEntry entry;
        try {
            for (int r = 0; r < tp; ++r) {
                const size_t rb = visit(*this, r, [](void*, size_t, size_t, bool) noexcept {});
                if (rb > std::numeric_limits<size_t>::max() - total_bytes) return false;
                rank_bytes[static_cast<size_t>(r)] = rb;
                total_bytes += rb;
            }

            if (!host_cache.prepare_slot(key, hist.data(), hist.size(), total_bytes, next_tok, protected_prefix_len)) {
                return false;
            }

            entry.key = key;
            entry.tokens = hist;
            entry.next_tok = next_tok;
            entry.df2_valid_from = df2_lo;
            entry.df2_ring_lo = df2_lo;
            entry.df2_ring_hi = df2_hi;
            entry.rank_blobs.resize(static_cast<size_t>(tp));
            for (int r = 0; r < tp; ++r) {
                entry.rank_blobs[static_cast<size_t>(r)].resize(rank_bytes[static_cast<size_t>(r)]);
            }
        } catch (const std::bad_alloc&) {
            return false;
        }

        allreduce.run_parallel([&](int r) {
            with_host_cache_copy_batch(devs[r].q, [&] {
                allreduce.enqueue_p2p_timeout(r, devs[r].q);
                uint8_t* dst_base = entry.rank_blobs[static_cast<size_t>(r)].data();
                visit(*this, r, [&](void* dev_ptr, size_t off, size_t bytes, bool is_vmm_kv) {
                    copy_slice_rank(r, /*to_dev=*/false, dev_ptr, dst_base + off, bytes, is_vmm_kv);
                });
            });
            allreduce.check_p2p_timeout(r);
        });

        try {
            // The standalone host-cache harness has no checksums.
            return [&](auto& graph) {
                if constexpr (requires { graph.insert_host_snapshot(std::move(entry), protected_prefix_len); })
                    return graph.insert_host_snapshot(std::move(entry), protected_prefix_len);
                else
                    return graph.host_cache.insert(std::move(entry), protected_prefix_len);
            }(*this);
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    void restore_snapshot_ranks(int slot, int state_slab, int ssm_slab, const HostCacheEntry& entry) {
        const int pos = static_cast<int>(entry.tokens.size());
        if (pos <= 0 || pos > slot_ctx || entry.rank_blobs.size() != static_cast<size_t>(tp)) {
            throw std::runtime_error("Qwen4: invalid cached prefix length or rank count");
        }
        if (df2 != nullptr && (entry.df2_ring_lo < 0 || entry.df2_ring_hi < entry.df2_ring_lo ||
                               entry.df2_ring_hi - entry.df2_ring_lo > qdf2::RING)) {
            throw std::runtime_error("Qwen4: invalid cached df2 ring bounds");
        }
        allreduce.run_parallel([&](int r) {
            ensure_vmm_kv_rank(r, slot, pos);
            if (slot == 0) {
                auto& rk = ranks[static_cast<size_t>(r)];
                rk.reducer_phase = 0;
                rk.active_conv_slab = 0;
                rk.active_ssm_slab = 0;
                rk.active_ple_slab = 0;
                rk.dc_used = false;
            }
            const auto& blob = entry.rank_blobs[static_cast<size_t>(r)];
            const size_t blob_bytes = blob.count;
            uint8_t* src_base = const_cast<uint8_t*>(blob.data());
            const size_t need = visit_rank_snapshot_slices(
                r, pos, entry.key.has_mtp, entry.df2_ring_lo, entry.df2_ring_hi, /*capture_mode=*/false,
                [](void*, size_t, size_t, bool) {}, slot, state_slab, ssm_slab);
            if (!src_base || need > blob_bytes) {
                throw std::runtime_error("Qwen4: cached prefix blob smaller than computed restore size");
            }
            with_host_cache_copy_batch(devs[r].q, [&] {
                visit_rank_snapshot_slices(
                    r, pos, entry.key.has_mtp, entry.df2_ring_lo, entry.df2_ring_hi, /*capture_mode=*/false,
                    [&](void* dev_ptr, size_t off, size_t bytes, bool is_vmm_kv) {
                        if (off > blob_bytes || bytes > blob_bytes - off)
                            throw std::runtime_error("Qwen4: cached prefix slice out of bounds");
                        copy_slice_rank(r, /*to_dev=*/true, dev_ptr, src_base + off, bytes, is_vmm_kv);
                    }, slot, state_slab, ssm_slab);
            });
        });
    }

    void restore_slot_host_snapshot(int slot, const HostCacheEntry& entry) {
        const bool spec = wide_spec_layout();
        restore_snapshot_ranks(slot, spec ? slot * n_state_slabs : slot, spec ? slot * n_ssm_slabs : slot, entry);
        slot_token_history[slot] = entry.tokens;
        // Non-speculative wide graphs can have more than MAX_WIDE_MTP_SLOTS.
        if (spec) {
            slot_active_slab[slot] = 0;
            slot_ssm_slab[slot] = 0;
            slot_has_mtp_h[slot] = entry.key.has_mtp;
        }
        if (df2) {
            df2_slots[slot] = {};
            df2_slots[slot].valid_from = entry.df2_valid_from;
        }
        if (slot == 0) {
            cur_pos = static_cast<int>(entry.tokens.size());
            mtp_pos = entry.key.has_mtp ? cur_pos : 0;
            lookup.clear();
            lk_shadow.reset();
            lk_yield = qdf2::kLookupYieldInit;
        }
        wide_state_dirty = true;
    }

    void restore_host_snapshot(const HostCacheEntry& entry) {
        restore_snapshot_ranks(0, -1, -1, entry);
        const int pos = static_cast<int>(entry.tokens.size());
        reset_picture_sequence();
        cur_pos = pos;
        mtp_pos = entry.key.has_mtp ? pos : 0;
        slot_token_history[0] = entry.tokens;
        slot_active_slab.fill(0);
        slot_ssm_slab.fill(0);
        slot_has_mtp_h.fill(false);
        df2_slots[0] = {};
        df2_slots[0].valid_from = entry.df2_valid_from;
        lk_shadow.reset();
        lk_yield = qdf2::kLookupYieldInit;
        lookup.clear();
        if (lookup.enabled()) {
            lookup.sync(slot_token_history[0].data(), pos);
        }
    }

    // Wave-11A: TP prefill schedule. B70_TP_P2P_PREFILL (default 1 when tp > 1, one slot, B70_TP_P2P on and
    // B70_TP_PIPELINED_PREFILL not explicitly 1) runs each prefill chunk (B70_TP_PREFILL_CHUNK, default 2048,
    // <= max_ctx) as ONE flat M-row trunk pass: every collective then reduces rk.d_partial, so use_p2p_allreduce()
    // holds and the direct GPU P2P (+ fused HC combine/norm) path runs instead of the host-staged BCS micro-batch
    // pipeline (whose sub-slice pointers always fall back to D2H -> CPU -> H2D). Scratch is sized like the TP=1
    // flat path (prefill_mb_cap = prefill_chunk_cap); d_partial / init_p2p already take prefill_chunk_cap * E.
    // If init_p2p fails at load the flat chunk still runs, over the host path (allreduce.init holds mb_cap * E).
    // B70_TP_P2P_PREFILL=0 restores the legacy pipelined BCS prefill.
    void configure_prefill_caps() {
        const bool pipe_explicit = std::getenv("B70_TP_PIPELINED_PREFILL") != nullptr &&
                                   env_flag("B70_TP_PIPELINED_PREFILL", false);
        tp_p2p_prefill = (tp > 1) && (tp <= TP_MAX_RANKS) && (wide_slots == 1) && tp_p2p_env_enabled() &&
                         !pipe_explicit && env_flag("B70_TP_P2P_PREFILL", true);
        pipelined_prefill_enabled = !tp_p2p_prefill && (tp > 1) && (wide_slots == 1) &&
                                    env_flag("B70_TP_PIPELINED_PREFILL", true);
        if (tp_p2p_prefill) {
            const int req_tp = env_int("B70_TP_PREFILL_CHUNK", MAX_PREFILL_CHUNK_TP);
            const int clamped_tp = std::max(MAX_PREFILL_CHUNK, std::min(req_tp, MAX_PREFILL_CHUNK_TP));
            prefill_chunk_cap = std::max(MAX_PREFILL_CHUNK, std::min(clamped_tp, std::max(MAX_PREFILL_CHUNK, max_ctx)));
            prefill_mb_cap = prefill_chunk_cap;
            return;
        }
        if (pipelined_prefill_enabled) {
            const int req_tp = env_int("B70_TP_PREFILL_CHUNK", MAX_PREFILL_CHUNK_TP);
            const int clamped_tp = std::max(MAX_PREFILL_CHUNK, std::min(req_tp, MAX_PREFILL_CHUNK_TP));
            prefill_chunk_cap = std::max(MAX_PREFILL_CHUNK, std::min(clamped_tp, std::max(MAX_PREFILL_CHUNK, max_ctx)));
            const int req_mb_cap = env_int("B70_TP_PIPE_MB_CAP", MAX_PREFILL_CHUNK_MB_TP);
            prefill_mb_cap = std::max(MAX_PREFILL_CHUNK, std::min(req_mb_cap, std::min(MAX_PREFILL_CHUNK_MB_TP_CAP, prefill_chunk_cap)));
        } else if (tp == 1 && wide_slots == 1) {
            const int def_1x = (max_ctx <= 16384) ? MAX_PREFILL_CHUNK_1X : 1024;
            const int req_1x = env_int("B70_PREFILL_CHUNK", def_1x);
            const int clamped = std::max(MAX_PREFILL_CHUNK, std::min(req_1x, MAX_PREFILL_CHUNK_1X));
            prefill_chunk_cap = std::max(MAX_PREFILL_CHUNK, std::min(clamped, std::max(MAX_PREFILL_CHUNK, max_ctx)));
            prefill_mb_cap = prefill_chunk_cap;
        } else if (tp == 1 && wide_slots > 1) {
            const int default_cap = (!devs.empty() && devs[0].total_mem() >= (20ULL << 30)) ? 1024 : 512;
            const int requested = env_int("B70_WIDE_PREFILL_CHUNK_CAP", default_cap);
            const int ceiling = std::max(MAX_PREFILL_CHUNK, std::min(2048, max_ctx));
            prefill_chunk_cap = std::clamp(requested, MAX_PREFILL_CHUNK, ceiling);
            prefill_mb_cap = prefill_chunk_cap;  // WC runs one flat trunk pass.
        } else {
            prefill_chunk_cap = MAX_PREFILL_CHUNK;
            prefill_mb_cap = MAX_PREFILL_CHUNK;
        }
    }

    // Re-evaluate prefill caps once devs[] is populated so >= 20 GiB GPUs get the 1024 wide cap default.
    void reconfigure_prefill_caps_for_devices() {
        const int old_chunk = prefill_chunk_cap;
        const int old_mb = prefill_mb_cap;
        configure_prefill_caps();
        if (prefill_chunk_cap != old_chunk || prefill_mb_cap != old_mb) {
            raw_ring_cap = std::max(RAW_RING, prefill_mb_cap + kpool + MAX_MTP_DRAFT + 64);
            if (has_ple) {
                ple_rows_buf.resize(static_cast<size_t>(prefill_chunk_cap) * cfg.ple_n_heads);
                ple_host_buf.resize(static_cast<size_t>(prefill_chunk_cap) * ple_emb_dim);
            }
            for (auto& v : h_tok_stage) v.resize(prefill_chunk_cap);
        }
    }

    // The mode can change after allocation. Keep the previous Lossless
    // batch shape for both WC and ordinary forwards on a wide graph.
    int flat_prefill_rows() const noexcept {
        return wide_slots > 1 && quality_mode == QualityMode::Lossless ? MAX_PREFILL_CHUNK : prefill_mb_cap;
    }

    bool prefill_pipeline_available() const {
        // Wave-8Y: the pipelined path taps DFlash-2 per micro-batch (df2_capture_rows), so plain and DFlash-2 runs
        // prefill through the same micro-batch schedule. It needs the drafter's tap rows to hold a whole chunk.
        if (spec_max > 0 && !df2) return false;
        if (df2 && df2->fcat_rows < prefill_chunk_cap) return false;
        if (!pipelined_prefill_enabled || q_copy.size() != devs.size()) return false;
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (!active_prof && bcs_pipe.ready()) return true;
#endif
        return std::none_of(devs.begin(), devs.end(), [](const DeviceContext& d) { return d.discard_events; });
    }

    bool can_defer_ple_to_l0() const noexcept {
        return has_ple && first_ple_layer_ > 0;
    }

    inline ProfAccum* prof_for_rank(int r) const {
        return (active_prof && r == 0) ? active_prof : nullptr;
    }

    // Event-safe upload helpers (transparently handle discard_events in-order queues with zero SYCL event alloc!)
    inline void sync_upload_slot(int r, sycl::event& ev, uint8_t& valid) {
        if (!valid) return;
        if (devs[r].discard_events) {
            devs[r].q.wait();
        } else {
            sync_event_bounded(ev, allreduce.poll_us);
        }
        valid = 0;
    }

    inline void enqueue_upload_slot(int r, sycl::event& ev, void* dst, const void* src, size_t bytes, uint8_t* valid = nullptr) {
        if (devs[r].discard_events) {
            sycl::ext::oneapi::experimental::memcpy(devs[r].q, dst, src, bytes);
        } else {
            ev = devs[r].q.memcpy(dst, src, bytes);
        }
        if (valid) *valid = 1;
    }

    // Ordinary decode reads argmax back on every rank before the host buffer can be reused.
    // No-logits forwards return asynchronously and must retain the upload completion instead.
    void upload_deferred_ple_rank(int r, size_t bytes, bool retain_upload) {
        auto& q = devs[r].q;
        auto* dst = ranks[r].d_ple_emb;
        const float* src = ple_host_buf.data();
        if (!retain_upload && !prof_for_rank(r)) {
            if (allreduce.raw_l0_h2d_async(r, dst, src, bytes)) return;
            if (allreduce.eventless_memcpy || devs[r].discard_events) {
                sycl::ext::oneapi::experimental::memcpy(q, dst, src, bytes);
                return;
            }
        }
        enqueue_upload_slot(r, ple_upload_evs[r], dst, src, bytes, retain_upload ? &ple_ev_valid[r] : nullptr);
    }

    /// Completes pending io_uring PLE reads and uploads ple_host_buf on TP=1 before the first PLE layer.
    void finish_tp1_uring_ple_l0(size_t ple_bytes, bool allow_eventless_memcpy, double extra_host_ms = 0.0,
                                  bool compact_prefill = false) {
        auto& q = devs[0].q;
        auto& rk = ranks[0];
        ProfAccum* pr = prof_for_rank(0);
        const double pt0 = pr ? now_s() : 0.0;
        if (compact_prefill) prefill_ple_rows.finish(this);
        else ple_uring.finish_pending(this);
        if (!pr && allow_eventless_memcpy && (allreduce.eventless_memcpy || devs[0].discard_events) && n_trunk > 1) {
            // The argmax read-back below synchronises the queue before ple_host_buf is reused.
            sycl::ext::oneapi::experimental::memcpy(q, rk.d_ple_emb, ple_host_buf.data(), ple_bytes);
        } else {
            enqueue_upload_slot(0, ple_upload_evs[0], rk.d_ple_emb, ple_host_buf.data(), ple_bytes, &ple_ev_valid[0]);
            if (pr) {
                pr->add_host("ple_host_gather", extra_host_ms + (now_s() - pt0) * 1e3);
                pr->add_event("ple_host_gather", ple_upload_evs[0], static_cast<double>(ple_bytes));
            }
        }
    }

    template <class PreWaitFn>
    inline void prof_allreduce_rank_overlap(int r, const char* lbl, float* partial_ptr, size_t x_elems,
                                            PreWaitFn&& while_d2h_inflight) {
        if (tp <= 1) {
            while_d2h_inflight();
            return;
        }
        const int dtag = (lbl && std::strstr(lbl, "moe")) ? TPAllReduce::DIAG_MOE
                       : (lbl && std::strstr(lbl, "attn")) ? TPAllReduce::DIAG_ATTN
                                                           : TPAllReduce::DIAG_OTHER;
        ProfAccum* pr = prof_for_rank(r);
        if (use_p2p_allreduce(r, partial_ptr, x_elems)) {
            allreduce_rank_p2p(r, lbl, x_elems, dtag, pr, std::forward<PreWaitFn>(while_d2h_inflight));
            return;
        }
        if (use_bf16_wire(r, partial_ptr, x_elems)) {
            allreduce_rank_bf16_wire(r, lbl, partial_ptr, x_elems, dtag, pr, std::forward<PreWaitFn>(while_d2h_inflight));
            return;
        }
        if (!pr) {
            allreduce.sum_overwrite_rank_overlap(r, devs[r].q, partial_ptr, x_elems,
                                                 std::forward<PreWaitFn>(while_d2h_inflight),
                                                 nullptr, nullptr, dtag);
            return;
        }
        sycl::event ev_d2h0, ev_h2d0;
        double t0 = now_s();
        allreduce.sum_overwrite_rank_overlap(r, devs[r].q, partial_ptr, x_elems,
                                             std::forward<PreWaitFn>(while_d2h_inflight),
                                             &ev_d2h0, &ev_h2d0, dtag);
        pr->add_host(lbl, (now_s() - t0) * 1e3);
        pr->add_sync_pair(lbl, std::move(ev_d2h0), std::move(ev_h2d0),
                          static_cast<double>(x_elems) * sizeof(float) * 2.0,
                          /*count_in_busy=*/false);
    }

    // Wave-8K: does this collective go over the direct GPU P2P path? Only the rank's own current partial (every call
    // site passes rk.d_partial; anything else, e.g. a pipelined-prefill slice, keeps the host path) within the phase
    // buffer. The answer is the same on every rank (same call site, same x_elems), so all ranks flip together.
    bool use_p2p_allreduce(int r, const float* p, size_t x_elems) const noexcept {
        return tp_p2p_on && x_elems > 0u && x_elems <= allreduce.p2p_cap && p == ranks[r].d_partial;
    }

    // Resolve the live quality and wire settings on every collective. Prefill
    // (including its last short chunk) and explicit FP32 always bypass packing.
    bool use_p2p_bf16(size_t count, const sycl::queue& q) const {
        return !in_prefill_chunk && decode_wire_is_bf16(decode_wire_req, quality_mode) &&
               allreduce.p2p_bf16_would_run(count, q);
    }

    // Wave-8K direct GPU P2P allreduce of rk.d_partial (see TPAllReduce::allreduce_p2p_rank and TpP2pDoubleBuffer):
    // one barrier, then this rank's reduce kernel reads all ranks' current phase and writes its own other phase; the
    // flip makes rk.d_partial point at the sum, which the next kernels on the in-order queue read. B70_PROF=1: the
    // label row spans producer-done -> reduce-end on the GPU timeline (tp_sync, like the host path's D2H..H2D pair) and
    // tp_p2p_reduce shows the kernel alone (not double counted).
    template <class PreWaitFn>
    inline void allreduce_rank_p2p(int r, const char* lbl, size_t x_elems, int dtag, ProfAccum* pr,
                                   PreWaitFn&& while_inflight) {
        auto& rk = ranks[r];
        sycl::event ev_mark, ev_red;
        const double t0 = pr ? now_s() : 0.0;
        const bool bf16 = use_p2p_bf16(x_elems, devs[r].q);
        float* out = allreduce.allreduce_p2p_rank(
            r, devs[r].q, rk.p2p_partial.phase, x_elems, std::forward<PreWaitFn>(while_inflight),
            pr ? &ev_mark : nullptr, pr ? &ev_red : nullptr, dtag, bf16);
        // Flip immediately after kernel submission (before any profiling allocation that could throw).
        rk.p2p_partial.flip();
        rk.d_partial = rk.p2p_partial.cur();
        if (pr) {
            pr->add_host(lbl, (now_s() - t0) * 1e3);
            const double bytes = static_cast<double>(x_elems) * sizeof(float);
            const double src_bytes = bf16 ? bytes * 0.5 : bytes;
            pr->add_event_detail("tp_p2p_reduce", ev_red, src_bytes * tp + bytes);
            pr->add_sync_pair(lbl, std::move(ev_mark), std::move(ev_red), src_bytes * (tp - 1),
                              /*count_in_busy=*/false);
        }
        if (out != rk.d_partial) throw std::logic_error("Qwen4: P2P allreduce output is not the flipped partial buffer");
    }

    // Wave-8N: fused direct GPU P2P reduce + HC post-combine (+ grouped RMSNorm) in ONE kernel launch
    // (0-ULP bit-exact to separate TpP2pReduceF32 + HcPostCombineAndNorm2048; eliminates 80 launches/step
    // and d_partial DRAM write/re-read across all TP=2/4 lanes).
    template <class PreWaitFn, class AcquireXnFn>
    inline bool try_allreduce_p2p_hc_combine_norm_rank(
        int r, const char* lbl, size_t x_elems, int M,
        const float* next_w_norm, AcquireXnFn&& acquire_xn_p, bool& out_xn_p_ready,
        PreWaitFn&& while_inflight, int row0 = 0, int rows = 0
    ) {
        auto& rk = ranks[r];
        if (rows == 0) rows = M;
        float* res = rk.d_res_hc + static_cast<size_t>(row0) * hc_dim;
        const float* inj = rk.d_hc_inject + static_cast<size_t>(row0) * hc;
        const size_t offset = static_cast<size_t>(row0) * cfg.n_embd;
        float* xn = rk.d_hc_xn + static_cast<size_t>(row0) * hc_dim;
        if (tp <= 1 || !use_p2p_allreduce(r, rk.d_partial, x_elems) ||
            x_elems != static_cast<size_t>(M) * static_cast<size_t>(cfg.n_embd) ||
            !can_launch_tp_p2p_hc_combine_and_norm(tp, res, inj, next_w_norm, xn,
                                                   rows, hc, cfg.n_embd)) {
            return false;
        }
        const int dtag = (lbl && std::strstr(lbl, "moe")) ? TPAllReduce::DIAG_MOE
                       : (lbl && std::strstr(lbl, "attn")) ? TPAllReduce::DIAG_ATTN
                                                           : TPAllReduce::DIAG_OTHER;
        ProfAccum* pr = prof_for_rank(r);
        auto& q = devs[r].q;
        sycl::event ev_mark, ev_red;
        const double t0 = pr ? now_s() : 0.0;
        decltype(acquire_xn_p()) xn_p{};
        const bool bf16 = use_p2p_bf16(x_elems, q);
        bool used_fused = false;
        const TpP2pGpuBarrier* mailbox = nullptr;  // set when the fused kernel runs the peer rendezvous itself
        auto do_reduce = [&](const auto* const* srcs, float* dst) -> sycl::event {
            xn_p = acquire_xn_p();
            out_xn_p_ready = xn_p.ready();
            decltype(srcs[0] + offset) slice[TP_MAX_RANKS]{};
            if (offset) {
                for (int k = 0; k < tp; ++k) slice[k] = srcs[k] + offset;
                srcs = slice;
            }
            sycl::event ev;
            if (launch_tp_p2p_hc_combine_and_norm(q, tp, srcs, res, inj,
                                                  next_w_norm, xn, rows, hc, cfg.n_embd, cfg.rms_eps,
                                                  xn_p.fp16, xn_p.bf16, xn_p.bf16_plane,
                                                  pr ? &ev : nullptr, mailbox)) {
                used_fused = true;
                return ev;
            }
            if (mailbox) launch_tp_p2p_mailbox(q, *mailbox);  // not fused after all: rendezvous on its own first
            sycl::event ev_f = launch_tp_p2p_reduce(q, tp, srcs, dst, static_cast<size_t>(rows) * cfg.n_embd);
            const double extra_b = xn_p.bf16 ? (static_cast<double>(rows) * hc_dim * 4.0)
                                 : (xn_p.fp16 ? (static_cast<double>(rows) * hc_dim * 2.0) : 0.0);
            ScopedProfSink _(pr, "hc_combine", static_cast<double>(rows) * (3.0 * hc_dim + cfg.n_embd) * 4.0 + extra_b);
            launch_hc_post_combine_and_norm(q, res, dst, inj,
                                            next_w_norm, xn, rows, hc, cfg.n_embd, cfg.rms_eps,
                                            xn_p.fp16, xn_p.bf16, xn_p.bf16_plane);
            return ev_f;
        };
        float* out = nullptr;
        if (tp_p2p_fused_barrier_would_run(allreduce, x_elems, q, bf16)) {
            out = allreduce_p2p_rank_fused_barrier(
                allreduce, r, q, rk.p2p_partial.phase, x_elems, bf16,
                std::forward<PreWaitFn>(while_inflight), do_reduce, mailbox,
                pr ? &ev_mark : nullptr, pr ? &ev_red : nullptr);
        } else {
            out = allreduce.allreduce_p2p_rank_custom(
                r, q, rk.p2p_partial.phase, x_elems,
                std::forward<PreWaitFn>(while_inflight), do_reduce,
                pr ? &ev_mark : nullptr, pr ? &ev_red : nullptr, dtag, bf16);
        }
        rk.p2p_partial.flip();
        rk.d_partial = rk.p2p_partial.cur();
        if (pr) {
            pr->add_host(lbl, (now_s() - t0) * 1e3);
            const double x_bytes = static_cast<double>(rows) * cfg.n_embd * sizeof(float);
            const double src_bytes = bf16 ? x_bytes * 0.5 : x_bytes;
            if (used_fused) {
                const double src_mult = tp_p2p_hc_per_stream_enabled() ? 4.0 : 1.0;
                const double p2p_b = src_bytes * static_cast<double>(tp) * src_mult;
                const double extra_b = xn_p.bf16 ? (static_cast<double>(rows) * hc_dim * 4.0)
                                     : (xn_p.fp16 ? (static_cast<double>(rows) * hc_dim * 2.0) : 0.0);
                const double hc_b = static_cast<double>(rows) * 3.0 * static_cast<double>(hc_dim) * 4.0 + extra_b;
                pr->add_event_detail("tp_p2p_hc_fused", ev_red, p2p_b + hc_b);
            } else {
                pr->add_event_detail("tp_p2p_reduce", ev_red, src_bytes * tp + x_bytes);
            }
            pr->add_sync_pair(lbl, std::move(ev_mark), std::move(ev_red),
                              src_bytes * (tp - 1),
                              /*count_in_busy=*/false);
        }
        if (out != rk.d_partial) throw std::logic_error("Qwen4: fused P2P+HC output is not the flipped partial buffer");
        return true;
    }

    template <class PreWaitFn>
    inline bool try_allreduce_p2p_hc_combine_rank_overlap(
        int r, const char* lbl, size_t x_elems, int M, PreWaitFn&& while_inflight, int row0 = 0, int rows = 0
    ) {
        auto& rk = ranks[r];
        if (rows == 0) rows = M;
        float* res = rk.d_res_hc + static_cast<size_t>(row0) * hc_dim;
        const float* inj = rk.d_hc_inject + static_cast<size_t>(row0) * hc;
        const size_t offset = static_cast<size_t>(row0) * cfg.n_embd;
        if (tp <= 1 || !use_p2p_allreduce(r, rk.d_partial, x_elems) ||
            x_elems != static_cast<size_t>(M) * static_cast<size_t>(cfg.n_embd) ||
            !can_launch_tp_p2p_hc_combine(tp, res, inj, rows, hc, cfg.n_embd)) {
            return false;
        }
        const int dtag = (lbl && std::strstr(lbl, "moe")) ? TPAllReduce::DIAG_MOE
                       : (lbl && std::strstr(lbl, "attn")) ? TPAllReduce::DIAG_ATTN
                                                           : TPAllReduce::DIAG_OTHER;
        ProfAccum* pr = prof_for_rank(r);
        auto& q = devs[r].q;
        sycl::event ev_mark, ev_red;
        const double t0 = pr ? now_s() : 0.0;
        const bool bf16 = use_p2p_bf16(x_elems, q);
        bool used_fused = false;
        const TpP2pGpuBarrier* mailbox = nullptr;
        auto do_reduce = [&](const auto* const* srcs, float* dst) -> sycl::event {
            decltype(srcs[0] + offset) slice[TP_MAX_RANKS]{};
            if (offset) {
                for (int k = 0; k < tp; ++k) slice[k] = srcs[k] + offset;
                srcs = slice;
            }
            sycl::event ev;
            if (launch_tp_p2p_hc_combine(q, tp, srcs, res, inj,
                                         rows, hc, cfg.n_embd, pr ? &ev : nullptr, mailbox)) {
                used_fused = true;
                return ev;
            }
            if (mailbox) launch_tp_p2p_mailbox(q, *mailbox);  // not fused after all: rendezvous on its own first
            sycl::event ev_f = launch_tp_p2p_reduce(q, tp, srcs, dst, static_cast<size_t>(rows) * cfg.n_embd);
            ScopedProfSink _(pr, "hc_combine", static_cast<double>(rows) * (2.0 * hc_dim + cfg.n_embd) * 4.0);
            launch_hc_post_combine(q, res, dst, inj, rows, hc, cfg.n_embd);
            return ev_f;
        };
        float* out = nullptr;
        if (tp_p2p_fused_barrier_would_run(allreduce, x_elems, q, bf16)) {
            out = allreduce_p2p_rank_fused_barrier(
                allreduce, r, q, rk.p2p_partial.phase, x_elems, bf16,
                std::forward<PreWaitFn>(while_inflight), do_reduce, mailbox,
                pr ? &ev_mark : nullptr, pr ? &ev_red : nullptr);
        } else {
            out = allreduce.allreduce_p2p_rank_custom(
                r, q, rk.p2p_partial.phase, x_elems,
                std::forward<PreWaitFn>(while_inflight), do_reduce,
                pr ? &ev_mark : nullptr, pr ? &ev_red : nullptr, dtag, bf16);
        }
        rk.p2p_partial.flip();
        rk.d_partial = rk.p2p_partial.cur();
        if (pr) {
            pr->add_host(lbl, (now_s() - t0) * 1e3);
            const double x_bytes = static_cast<double>(rows) * cfg.n_embd * sizeof(float);
            const double src_bytes = bf16 ? x_bytes * 0.5 : x_bytes;
            if (used_fused) {
                const double p2p_b = src_bytes * static_cast<double>(tp);
                const double hc_b = static_cast<double>(rows) * 2.0 * static_cast<double>(hc_dim) * 4.0;
                pr->add_event_detail("tp_p2p_hc_fused", ev_red, p2p_b + hc_b);
            } else {
                pr->add_event_detail("tp_p2p_reduce", ev_red, src_bytes * tp + x_bytes);
            }
            pr->add_sync_pair(lbl, std::move(ev_mark), std::move(ev_red),
                              src_bytes * (tp - 1),
                              /*count_in_busy=*/false);
        }
        if (out != rk.d_partial) throw std::logic_error("Qwen4: fused P2P+HC output is not the flipped partial buffer");
        return true;
    }

    // Wave-8G: does this collective go over the BF16 wire? Only when the mode resolves the request to bf16
    // (never in lossless) and the collective is a decode-sized, aligned one: M <= kDecodeWireMaxRows rows,
    // x_elems >= 2048 and a multiple of 16 (the reducer's AVX-512 width), within the host wire buffers.
    bool use_bf16_wire(int r, const float* p, size_t x_elems) const noexcept {
        if (tp <= 1 || in_prefill_chunk || !decode_wire_is_bf16(decode_wire_req, quality_mode)) return false;
        const uint16_t* w = ranks[r].d_wire_bf16;
        return w != nullptr && x_elems >= TP_BF16_WIRE_MIN_ELEMS && (x_elems % 16u) == 0u &&
               x_elems <= static_cast<size_t>(kDecodeWireMaxRows) * static_cast<size_t>(cfg.n_embd) &&
               x_elems <= allreduce.bf16_cap &&
               (reinterpret_cast<uintptr_t>(p) & 15u) == 0u && (reinterpret_cast<uintptr_t>(w) & 7u) == 0u;
    }

    // Pack the FP32 partial to BF16 (RNE) -> BF16 allreduce (half the D2H / H2D bytes) -> exact unpack back into
    // partial_ptr, all on the rank's in-order queue, so every consumer of partial_ptr is unchanged. The pack is
    // queued before the overlap work runs, keeping Layer 0's PLE gather overlap identical to the FP32 wire.
    template <class PreWaitFn>
    inline void allreduce_rank_bf16_wire(int r, const char* lbl, float* partial_ptr, size_t x_elems, int dtag,
                                         ProfAccum* pr, PreWaitFn&& while_d2h_inflight) {
        auto& q = devs[r].q;
        uint16_t* wire = ranks[r].d_wire_bf16;
        {
            ScopedProfSink _(pr, "tp_wire_pack", static_cast<double>(x_elems) * 6.0);
            launch_tp_pack_bf16(q, partial_ptr, wire, x_elems);
        }
        if (!pr) {
            allreduce.allreduce_sum_bf16_rank(r, q, wire, x_elems, std::forward<PreWaitFn>(while_d2h_inflight),
                                              nullptr, nullptr, dtag);
        } else {
            sycl::event ev_d2h0, ev_h2d0;
            const double t0 = now_s();
            allreduce.allreduce_sum_bf16_rank(r, q, wire, x_elems, std::forward<PreWaitFn>(while_d2h_inflight),
                                              &ev_d2h0, &ev_h2d0, dtag);
            pr->add_host(lbl, (now_s() - t0) * 1e3);
            pr->add_sync_pair(lbl, std::move(ev_d2h0), std::move(ev_h2d0),
                              static_cast<double>(x_elems) * sizeof(uint16_t) * 2.0,
                              /*count_in_busy=*/false);
        }
        {
            ScopedProfSink _(pr, "tp_wire_unpack", static_cast<double>(x_elems) * 6.0);
            launch_tp_unpack_bf16(q, wire, partial_ptr, x_elems);
        }
    }

    inline void prof_allreduce_rank(int r, const char* lbl, float* partial_ptr, size_t x_elems) {
        if (tp <= 1) return;
        prof_allreduce_rank_overlap(r, lbl, partial_ptr, x_elems, []() noexcept {});
    }

    // wide_fp16 (Wave-26B) is read only by the wide GGUF kernels; can_reuse_cur() is false for it.
    // wide_rot_f16 (Wave-40): only the FP16 rotation is in the XeBit4 pool, for the qwen4_wvxmx kernels and the grouped
    // verify MoE. Not xebit_rotated, whose decode / verify readers take the FP32 rotation; can_reuse_cur() is false for it.
    enum class CurPack { none, xmx_fp16, xmx_bf16, xebit_rotated, wide_fp16, wide_rot_f16 };

    static bool can_reuse_cur(CurPack pack, uint32_t weight_type) {
        if (weight_type == GGML_XEBIT4) return pack == CurPack::xebit_rotated;
        if (weight_type == GGML_BF16) return pack == CurPack::xmx_bf16;
        return pack == CurPack::xmx_fp16 &&
               (weight_type == GGML_Q8_0_P || weight_type == GGML_Q8_0 || weight_type == GGML_Q5_K);
    }

    // The raw-Q6_K ESIMD launcher tests the actual row count as well as the
    // dispatch family. Keep flattened verification on its serial-decode family.
    static bool tile_q6_verify(uint32_t type, int rows) {
        return type == GGML_Q6_K && rows > ::b70::kVerifyChunkMax && ::b70::verify_mode_on();
    }

    static void launch_packed_dense(sycl::queue& q, const DenseWeight& w, const float* x, float* y,
                                    int n, int k, int rows, const float* bias, bool add) {
        if (n != w.N || k != w.K ||
            !dense_kquant_iq4xs_dpas::launch_dense_dpas_m8(q, w.type, w.ptr, x, y, n, k, rows, bias, add,
                nullptr, 0, kernel_plan::dense_dpas_plan(rows), ::b70::prof_emit))
            throw std::logic_error("Qwen4: invalid surface or shape for packed dense weight");
    }

    static void launch_gemm(sycl::queue& q, const DenseWeight& w, const float* x, float* y,
                            int n, int k, int rows, const float* bias = nullptr, bool add = false,
                            bool reuse = false, bool wide = false, bool allow_fp16 = true) {
        if (w.dense_dpas_repacked) {
            launch_packed_dense(q, w, x, y, n, k, rows, bias, add);
            return;
        }
        const std::optional<bool> fp16_pol = (w.type == GGML_IQ1_S) ? std::nullopt : std::optional<bool>(allow_fp16);
        if (!tile_q6_verify(w.type, rows)) {
            ::b70::launch_gemm(q, w.type, w.ptr, x, y, n, k, rows, bias, add, reuse, wide, fp16_pol,
                               kernel_plan::gemv_runtime_plan(), ::b70::drafter_mode_on());
            return;
        }
        for (int off = 0; off < rows; off += ::b70::kVerifyChunkMax) {
            const int count = std::min(rows - off, ::b70::kVerifyChunkMax);
            ::b70::launch_gemm(q, w.type, w.ptr, x + size_t(off) * k, y + size_t(off) * n,
                               n, k, count, bias, add, false, wide, fp16_pol,
                               kernel_plan::gemv_runtime_plan(), ::b70::drafter_mode_on());
        }
    }

    static void launch_gemm_normed_xmx(sycl::queue& q, const DenseWeight& w,
                                       const float* x, float* y, int n, int k, int rows, bool reuse = false,
                                       const float* bias = nullptr, bool add = false, bool allow_fp16 = true) {
        if (w.dense_dpas_repacked) {
            launch_packed_dense(q, w, x, y, n, k, rows, bias, add);
        } else if (tile_q6_verify(w.type, rows)) {
            launch_gemm(q, w, x, y, n, k, rows, bias, add, false, false, allow_fp16);
        } else {
            const std::optional<bool> fp16_pol = (w.type == GGML_IQ1_S) ? std::nullopt : std::optional<bool>(allow_fp16);
            ::b70::launch_gemm_normed_xmx(q, w.type, w.ptr, x, y, n, k, rows, reuse, bias, add, fp16_pol,
                                          kernel_plan::gemv_runtime_plan(), ::b70::drafter_mode_on());
        }
    }

    bool use_q8p_m8(int M, bool wide) const {
        return q8p_m8_enabled && quality_mode != QualityMode::Lossless && !cfg.is_xebit4_hf &&
               !wide && M >= 5 && M <= 8;
    }

    // Wave-27C: 9..64 rows of a multi-slot verify step (VerifyScope), Balanced / Speed on one card. qwen4_wv has the bits of
    // the 8-row chunks it replaces: those of an M = 1 step.
    bool wide_verify_fast(const sycl::queue& q, int M, bool wide) const {
        return wide && qwen4_wv::enabled() && quality_mode != QualityMode::Lossless && ::b70::verify_mode_on() && tp == 1 &&
               q.is_in_order() && M >= qwen4_wv::kMinRows && M <= qwen4_wv::kMaxRows;
    }
    // Wave-27D: the same rows on the XeBit4 weights (qwen4_wvx).
    bool wide_verify_xb(const sycl::queue& q, int M, bool wide) const {
        return wide && qwen4_wvx::enabled() && quality_mode != QualityMode::Lossless && ::b70::verify_mode_on() && tp == 1 &&
               q.is_in_order() && M >= qwen4_wvx::kMinRows && M <= qwen4_wvx::kMaxRows;
    }
    // Wave-27E: the same rows of the Q6_K head, the Q8_0_P shared expert, the BF16 router and GDN beta / alpha (qwen4_wvp).
    bool wide_verify_p3(const sycl::queue& q, int M, bool wide) const {
        return wide && qwen4_wvp::enabled() && quality_mode != QualityMode::Lossless && ::b70::verify_mode_on() && tp == 1 &&
               q.is_in_order() && M >= qwen4_wvp::kMinRows && M <= qwen4_wvp::kMaxRows;
    }
    bool wide_verify_p3(const sycl::queue& q, int M, bool wide, const DenseWeight& w, uint32_t type, int n, int k) const {
        return wide_verify_p3(q, M, wide) && w.type == type && !w.dense_dpas_repacked && w.N == n && w.K == k;
    }
    // Wave-40: the same rows on FP16 / BF16x2 DPAS (qwen4_wvxmx) in front of the three above. Not the bits of an M = 1 step.
    bool wide_verify_xmx_base(const sycl::queue& q, int M, bool wide) const {
        return wide && quality_mode != QualityMode::Lossless && ::b70::verify_mode_on() && tp == 1 && q.is_in_order() &&
               M >= qwen4_wvxmx::kMinRows && M <= qwen4_wvxmx::kMaxRows && M <= prefill_mb_cap;
    }
    // x [M, k] -> out through the [2048, 4096] output projection of a GDN or QSA block.
    bool wide_verify_xmx_out(const sycl::queue& q, int M, bool wide, const float* x, int k, const float* out) const {
        return wide_verify_xmx_base(q, M, wide) && cfg.n_embd == 2048 && k == 4096 && aligned_hc(x) && aligned_hc(out);
    }
    bool try_wide_verify_dense(sycl::queue& q, const DenseWeight& w, const float* x, float* y, int n, int k, int M, bool wide) const {
        return wide_verify_fast(q, M, wide) && w.type == GGML_Q8_0_P && !w.dense_dpas_repacked && w.N == n && w.K == k &&
               qwen4_wv::launch_dense(q, w.ptr, x, y, n, k, M);
    }

    // Carbon consumes FP32 activations directly. The fallback owns its usual
    // normalized-input scratch and decides whether it can reuse a prior pack.
    void launch_q8p_or_normed(sycl::queue& q, const DenseWeight& w, const float* x, float* y,
                              int n, int k, int M, bool wide, bool reuse,
                              const float* bias = nullptr, bool add = false) const {
        if (!bias && !add && try_wide_verify_dense(q, w, x, y, n, k, M, wide)) return;
        if (w.type == GGML_Q8_0_P && use_q8p_m8(M, wide) && n == w.N && k == w.K &&
            q8p_dpas::launch_q8p_dpas_m8(q, w.type, w.ptr, x, y, n, k, M, bias, add, 0, ::b70::prof_emit)) return;
        launch_gemm_normed_xmx(q, w, x, y, n, k, M, reuse, bias, add, !wide);
    }

    // Keep the measured Wave-15I output path first. Carbon's 10240x4096 input
    // benchmark did not compare these output shapes against launch_q80p.
    void launch_output_projection(sycl::queue& q, const DenseWeight& w, const float* x, float* y,
                                  int n, int k, int M, bool wide, const float* bias, bool add) const {
        if (w.type == GGML_Q8_0_P && quality_mode != QualityMode::Lossless && q8p_dpas_enabled &&
            !cfg.is_xebit4_hf && !wide && M >= 5 && M <= 8 && !bias && !add && w.N == n && w.K == k) {
            if (auto ev = q40p_dpas_m8::launch_q80p(q, w.ptr, x, y, n, k, M)) {
                prof_emit(std::move(*ev));
                return;
            }
        }
        launch_q8p_or_normed(q, w, x, y, n, k, M, wide, false, bias, add);
    }

    struct DpasProjection { const DevWeight& weight; int n; };

    // Select the whole sibling group before changing its operand format. The legacy
    // XMX path can expect FP16 scratch at M=8. Each group shares one K shard and FWHT.
    float* dpas_m8_rotation(sycl::queue& q, int M, int K, bool wide,
                            std::initializer_list<DpasProjection> projections,
                            const float* bias, bool add, float* direct = nullptr) const {
        static const bool enabled = env_flag("B70_XEBIT4_DPAS_NONLOSSLESS", true);
        if (quality_mode == QualityMode::Lossless || !enabled || wide || M < 5 || M > 8 ||
            bias || add || cfg.had_block != 128 || K <= 0 || K % 256 != 0 || !q.is_in_order()) return nullptr;
        for (const auto& [w, n] : projections) {
            if (w.type != GGML_XEBIT4 || !w.ptr || w.K != K || w.N != n || n <= 0 || n % 16 != 0)
                return nullptr;
        }
        // acquire_rot_f32 also serves readers: a producer of [M,K] already reserved this capacity.
        float* rot = direct ? direct : xebit4_scratch_pool().acquire_rot_f32(q, size_t(M) * K);
        return (reinterpret_cast<uintptr_t>(rot) & 63u) == 0 ? rot : nullptr;
    }

    // Input projections read d_cur. A decode HC producer may have filled FP32 rotation
    // scratch already. Otherwise the first sibling fills it for the whole group.
    void launch_cur_projection(sycl::queue& q, const DenseWeight& w, const float* cur, float* out,
                               int n, int k, int M, bool wide, bool reuse,
                               float* rot, bool& rot_ready) const {
        if (!rot) {
            launch_q8p_or_normed(q, w, cur, out, n, k, M, wide, reuse);
            return;
        }
        if (!rot_ready) {
            launch_xebit4_fwht_f32(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), cur, rot, M, k, XeBit4MetaRegistry::instance().get(w.ptr, k));
            rot_ready = true;
        }
        prof_emit(xebit4_dpas_m8::launch(q, w.ptr, rot, out, n, k, M));
    }

    bool fast_wide_hc(const sycl::queue& q, int M, bool wide, bool wide_mtp = false) const {
        if (!wide || !wide_hc_b32) return false;
        const qwen4_wide::MoeBatch batch{wide_slots, M, wide, wide_mtp || wide_spec_layout() || ::b70::verify_mode_on()};
        return batch.fast_hc(wide_hc_b32, quality_mode, q8_kv, tp,
            cfg.is_xebit4_hf, q.is_in_order(), prefill_mb_cap, cfg.n_embd, hc, hc_lr);
    }

    bool use_wide_fast_ops(const sycl::queue& q, int M, bool wide, bool wide_mtp = false) const {
        if (!wide || !wide_fast_ops || quality_mode == QualityMode::Lossless || tp != 1 ||
            !cfg.is_xebit4_hf || cfg.n_embd != 2048 || M < 16 || !q.is_in_order()) return false;
        return qwen4_wide::MoeBatch{wide_slots, M, wide,
            wide_mtp || wide_spec_layout() || ::b70::verify_mode_on()}.plain();
    }

    // Wave-26B: 16..32 plain wide rows of a GGUF model on one card.
    bool use_wide_gguf_ops(const sycl::queue& q, int M, bool wide, bool wide_mtp = false) const {
        if (!wide || !wide_gguf_on || quality_mode == QualityMode::Lossless || tp != 1 || cfg.is_xebit4_hf ||
            cfg.n_embd != 2048 || M < 16 || M > 32 || M > prefill_mb_cap || !q.is_in_order()) return false;
        return qwen4_wide::MoeBatch{wide_slots, M, wide,
            wide_mtp || wide_spec_layout() || ::b70::verify_mode_on()}.plain();
    }

#ifndef B70_XE_LPG
    static bool wide_q8_weight(const DenseWeight& w, int n, int k) {
        return w.type == GGML_Q8_0_P && !w.dense_dpas_repacked && aligned_hc(w.ptr) && w.N == n && w.K == k && n % 16 == 0;
    }

    // Reserve the largest plane once, so that a later acquire cannot move it, and check it can be a 2D surface.
    static bool wide_q8_scratch(sycl::queue& q) {
        sycl::ext::oneapi::bfloat16* p = nullptr;
        float* sx = nullptr;
        xmx_scratch_pool().acquire(q, size_t(32) * 8192, 0, p, sx);
        return aligned_hc(p);
    }

    // That plane, for a kernel that fills it itself.
    static sycl::half* wide_q8_plane(sycl::queue& q) {
        sycl::ext::oneapi::bfloat16* p = nullptr;
        float* sx = nullptr;
        xmx_scratch_pool().acquire(q, size_t(32) * 8192, 0, p, sx);
        return reinterpret_cast<sycl::half*>(p);
    }

    // The same for the 64 rows of a verify step.
    static sycl::half* wide_q8_plane_64(sycl::queue& q) {
        sycl::ext::oneapi::bfloat16* p = nullptr;
        float* sx = nullptr;
        xmx_scratch_pool().acquire(q, size_t(64) * 8192, 0, p, sx);
        return reinterpret_cast<sycl::half*>(p);
    }
    // FP16(x) [M, k] there. ready: HC up left it (CurPack::wide_fp16).
    static const sycl::half* wide_verify_plane(sycl::queue& q, const float* x, int M, int k, bool ready) {
        sycl::half* p = wide_q8_plane_64(q);
        if (!ready) qwen4_wvxmx::launch_pack(q, x, p, M, k);
        return p;
    }
    // FP16 rotation of x [M, w.K] for the XeBit4 weight w, in the XeBit4 pool. ready: HC up left it (CurPack::wide_rot_f16).
    static const sycl::half* wide_verify_rotation(sycl::queue& q, const DevWeight& w, const float* x, int M, bool ready) {
        const int mpad = xebit4_xmx_mpad(M);
        const size_t cap = static_cast<size_t>(mpad) * w.K;
        if (!ready) {
            sycl::half* rot = xebit4_scratch_pool().acquire_rot_f16(q, cap);
            if (!aligned_hc(rot)) throw std::runtime_error("Qwen4: unaligned XeBit4 rotation scratch");
            const int8_t* signs = xb_signs(q, w.ptr, w.K);
            if ((reinterpret_cast<uintptr_t>(signs) & 3u) != 0u) throw std::runtime_error("Qwen4: unaligned XeBit4 signs");
            qwen4_wvxmx::launch_fwht_pack(q, x, signs, rot, M, mpad, w.K);
            return rot;
        }
        return xebit4_scratch_pool().borrow_rot_f16(q, cap);
    }

    // FP16 plane [32, k] in the shared XMX scratch. HC up leaves d_cur there (CurPack::wide_fp16);
    // otherwise pack x, times sigmoid(gate) when one is given.
    static const sycl::half* wide_q8_input(sycl::queue& q, const float* x, const float* gate, int M, int k, bool ready) {
        sycl::ext::oneapi::bfloat16* p = nullptr;
        float* sx = nullptr;
        xmx_scratch_pool().acquire(q, size_t(32) * k, 0, p, sx);
        auto* h = reinterpret_cast<sycl::half*>(p);
        if (!ready) qwen4_wide::xmx_wide::launch_gate_pack(q, x, gate, h, M, k);
        return h;
    }

    static bool xb_shape(const DevWeight& w, int n, int k) { return w.type == GGML_XEBIT4 && w.N == n && w.K == k; }

    // Wave-25U: a dense XeBit4 weight the one-launch wide projection can read.
    static bool wide_xb_weight(const DevWeight& w, int n, int k) {
        return w.type == GGML_XEBIT4 && aligned_hc(w.ptr) && w.N == n && w.K == k && n % 16 == 0;
    }

    // Same FP16 rotation scratch as launch_xebit4_gemm: borrow it when the producer already rotated x.
    static const sycl::half* wide_xb_rotation(sycl::queue& q, const DevWeight& w, const float* x, int M, bool reuse) {
        const int rows = xebit4_xmx_mpad(M);
        const size_t cap = static_cast<size_t>(rows) * w.K;
        if (reuse) return xebit4_scratch_pool().borrow_rot_f16(q, cap);
        sycl::half* rot = xebit4_scratch_pool().acquire_rot_f16(q, cap);
        launch_xebit4_fwht_f16(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), x, rot, M, rows, w.K, XeBit4MetaRegistry::instance().get(w.ptr, w.K));
        return rot;
    }
#endif

    static bool aligned_hc(const void* p) {
        return p && (reinterpret_cast<uintptr_t>(p) & 63u) == 0;
    }

    static bool wide_hc_weights(const HCWeights& hw, bool inject) {
        const auto& down = inject ? hw.down_inject : hw.down;
        return hw.fused_down_inject == inject && down.type == GGML_Q8_0_P && hw.up.type == GGML_Q8_0_P &&
               down.K == 8192 && down.N == (inject ? 260 : 256) && hw.up.K == 256 && hw.up.N == 8192 &&
               !down.dense_dpas_repacked && !hw.up.dense_dpas_repacked && aligned_hc(down.ptr) && aligned_hc(hw.up.ptr);
    }

    bool wide_rot_consumer(const DevWeight& w) const {
        if (!aligned_hc(w.ptr) || w.type != GGML_XEBIT4 || cfg.had_block != 128) return false;
        const auto meta = XeBit4MetaRegistry::instance().get(w.ptr, w.K);
        return qwen4_wide::MoeBatch::rotation_matches(cfg.had_seed, meta.had_seed, meta.had_block,
                                                      meta.had_k_global, meta.had_k_off, w.K, w.N);
    }

    // What a hyper-connection Xn buffer holds. The producer picks it once and passes it to run_hc_mix_rank().
    enum class HcXn : uint8_t {
        fp32,
        fp16,   // Wave-26G, qwen4_hc
        int8,   // Wave-26O, qwen4_hc::int8: bytes, then their scales
    };
    // K1 phase 2: what the trunk leaves in d_res_hc and d_hc_xn between two slices of layers.
    struct SliceCarry {
        bool norm_done = false;    // d_hc_xn holds the normed input of the next layer's attention mix
        bool res_packed = false;   // d_res_hc is FP16 (qwen4_hc::res16)
        HcXn xn_format = HcXn::fp32;
    };

    // Wave-26G: may the flat one-card prefill keep Xn as FP16 or INT8 only for the mix `hw`? True also means that
    // run_hc_mix_rank() can run it, so a producer that asked never needs an FP32 Xn.
    bool hc_prefill_fast(const sycl::queue& q, int r, const HCWeights& hw, int M, bool want_inject,
                         bool wide = false, bool wide_mtp = false, bool sp_hc_active = false) const {
#ifndef B70_XE_LPG
        static const bool on = env_flag("B70_QWEN4_HC_PREFILL_FAST", true) && env_flag("B70_XMX_PREFILL", true) &&
                               env_flag("B70_ESIMD_XMX", true);
        const auto& rk = ranks[r];
        return on && ::b70::esimd_hc_up_enabled() && (!cfg.is_xebit4_hf || ::b70::xebit4_hc_up_fwht_prefill_enabled(kernel_plan::xebit4_plan())) &&
               quality_mode != QualityMode::Lossless && tp == 1 && !wide &&
               !wide_mtp && !sp_hc_active && !rk.tree_active && M >= qwen4_hc::kMinRows && M <= prefill_mb_cap &&
               q.is_in_order() && hc == qwen4_hc::kHc && cfg.n_embd == qwen4_hc::kE && hc_lr == qwen4_hc::kLr &&
               wide_hc_weights(hw, want_inject) && aligned_hc(hw.norm) && aligned_hc(rk.d_res_hc) &&
               aligned_hc(rk.d_partial) && aligned_hc(rk.d_hc_xn) && aligned_hc(rk.d_hc_lo) &&
               aligned_hc(rk.d_hc_inject) && aligned_hc(rk.d_cur);
#else
        (void)q; (void)r; (void)hw; (void)M; (void)want_inject; (void)wide; (void)wide_mtp; (void)sp_hc_active;
        return false;
#endif
    }

    // The format of a producer that passed hc_prefill_fast(). INT8 is not bit-identical to the FP16 chain.
    static HcXn hc_prefill_format() {
        static const bool int8 = env_flag("B70_QWEN4_HC_INT8_PREFILL", true);
        return int8 && !::b70::verify_mode_on() ? HcXn::int8 : HcXn::fp16;
    }

    // Wave-26H: may qwen4_q8p run y [M, n] = x [M, k] . w^T? Prefill only. Its FP16 kernel keeps the bits of the former
    // path; q8p_int8_ok() decides about the INT8 one.
    bool q8p_prefill_ok(const sycl::queue& q, bool tree, const DenseWeight& w, const float* x, const float* y,
                        int n, int k, int M, bool wide) const {
#ifndef B70_XE_LPG
        static const bool on = env_flag("B70_QWEN4_Q8P_PREFILL_FAST", true) && env_flag("B70_XMX_PREFILL", true) &&
                               env_flag("B70_ESIMD_XMX", true);
        return on && quality_mode != QualityMode::Lossless && tp == 1 && !wide && !tree && q.is_in_order() &&
               w.type == GGML_Q8_0_P && !w.dense_dpas_repacked && w.N == n && w.K == k && qwen4_q8p::shape_ok(n, k, M) &&
               aligned_hc(w.ptr) && aligned_hc(w.ptr + static_cast<size_t>(n) * k) && aligned_hc(x) && aligned_hc(y);
#else
        (void)q; (void)tree; (void)w; (void)x; (void)y; (void)n; (void)k; (void)M; (void)wide;
        return false;
#endif
    }

#ifndef B70_XE_LPG
    // FP16(x) [M, k] in the shared XMX scratch, or null. ready: a producer left it there (CurPack::xmx_fp16).
    // Nothing between the projections of one group may write the scratch, so check the whole group with
    // q8p_prefill_ok() first. Reserve what the former path reserved: a sibling must not grow the buffer.
    static const sycl::half* q8p_prefill_plane(sycl::queue& q, const float* x, int M, int k, bool ready) {
        sycl::ext::oneapi::bfloat16* p = nullptr;
        float* sx = nullptr;
        const size_t plane = qwen4_q8p::int8_rows(M) * k;
        // Without a producer nobody has reserved room for the INT8 rows of q8p_int8_plane() yet.
        xmx_scratch_pool().acquire(q, ready ? plane : plane + qwen4_q8p::int8_elems(k, M), 0, p, sx);
        if (!aligned_hc(p)) return nullptr;
        auto* h = reinterpret_cast<sycl::half*>(p);
        if (!ready) prof_emit(qwen4_q8p::launch_pack(q, x, h, M, k));
        return h;
    }

    // Wave-26M: may a projection that passed q8p_prefill_ok() run on INT8 rows? Not bit-identical to the FP16 kernel.
    static bool q8p_int8_ok(int n, int k, int M) {
        static const bool on = env_flag("B70_QWEN4_Q8P_INT8_PREFILL", true);
        return on && !::b70::verify_mode_on() && qwen4_q8p::int8_shape_ok(n, k, M);
    }
    // INT8 rows [M, k] of a dense Q8_0_P input and their scales, in the XMX scratch: launch every consumer before the next
    // user of the scratch. x == null: not usable, take the FP16 kernel.
    struct Q8pRows { int8_t* x = nullptr; float* scale = nullptr; };
    static Q8pRows q8p_rows_at(sycl::half* h, int k, int M) {
        return {reinterpret_cast<int8_t*>(h), reinterpret_cast<float*>(h + qwen4_q8p::int8_rows(M) * k / 2)};
    }
    // Quantize the FP16 plane [M, k] at the start of the scratch into the room behind it. The plane stays: beta/alpha and
    // the shared expert read it too. Growing the scratch would drop it, so a scratch that is too small gives null rows
    // (the prefill hyper-connection reserves four planes).
    static Q8pRows q8p_int8_plane(sycl::queue& q, const sycl::half* plane, int M, int k) {
        const size_t off = qwen4_q8p::int8_rows(M) * k, need = off + qwen4_q8p::int8_elems(k, M);
        auto& pool = xmx_scratch_pool();
        {
            std::lock_guard<std::mutex> lk(pool.mu);
            const auto e = std::find_if(pool.entries.begin(), pool.entries.end(), [&](const auto& v) { return v->q == q; });
            if (e == pool.entries.end() || reinterpret_cast<const sycl::half*>((*e)->p_buf) != plane || (*e)->p_cap < need) return {};
        }
        const Q8pRows a = q8p_rows_at(const_cast<sycl::half*>(plane) + off, k, M);
        prof_emit(qwen4_q8p::launch_quant(q, plane, a.x, a.scale, k, M));
        return a;
    }
    // Room for such rows at the start of the scratch.
    static Q8pRows q8p_int8_room(sycl::queue& q, int M, int k) {
        sycl::ext::oneapi::bfloat16* p = nullptr;
        float* sx = nullptr;
        xmx_scratch_pool().acquire(q, qwen4_q8p::int8_elems(k, M), 0, p, sx);
        return aligned_hc(p) ? q8p_rows_at(reinterpret_cast<sycl::half*>(p), k, M) : Q8pRows{};
    }
    // The same from FP32 rows.
    static Q8pRows q8p_int8_f32(sycl::queue& q, const float* x, int M, int k) {
        const Q8pRows a = q8p_int8_room(q, M, k);
        if (a.x) prof_emit(qwen4_q8p::launch_quant(q, x, a.x, a.scale, k, M));
        return a;
    }
    // Wave-26V: may the producer of the FP32 rows x (GDN norm, QSA gate) quantize them itself for y = rows . w^T? Only where
    // try_q8p_prefill() would take its INT8 path; the INT8 rows are bit-identical to it.
    bool q8p_fused_out_ok(const sycl::queue& q, bool tree, const DenseWeight& w, const float* x, const float* gate, int gate_stride,
                          const float* y, int n, int k, int M, bool wide) const {
        static const bool on = env_flag("B70_QWEN4_Q8P_FUSED_OUT", true);
        return on && q8p_prefill_ok(q, tree, w, x, y, n, k, M, wide) && q8p_int8_ok(n, k, M) && aligned_hc(gate) && gate_stride % 16 == 0;
    }
    // Wave-26W: may a fused GDN projection leave [M, n] in d_qkvz as FP16 (rows of n halves, in the first half of the buffer)?
    // Its readers are the fused conv1d, whose conditions these are, and the gated norm. The FP16 values are the FP32 ones
    // rounded once and clamped to +-65504; NaN stays NaN. Both projections that write FP16 are INT8 ones already.
    bool gdn_qkv_f16_ok(const sycl::queue& q, const RankState& rk, const LayerShard& lw, int n, int M, bool wide, bool conv_ring,
                        const float* q_buf, const float* k_buf, const float* v_buf) const {
        static const bool on = env_flag("B70_QWEN4_GDN_QKV_FP16", true);
        return on && prefill_fuse().conv1d && prefill_fuse_ok(q, rk.tree_active, M, wide) && S == 128 && !conv_ring && M >= 256 &&
               conv_dim_loc == (2 * hk_local + hv_local) * S && v_dim_loc == hv_local * S && n == conv_dim_loc + v_dim_loc && n >= 4096 &&
               aligned_hc(rk.d_qkvz) && aligned_hc(lw.ssm_conv1d) && aligned_hc(q_buf) && aligned_hc(k_buf) && aligned_hc(v_buf);
    }
    // Wave-26Z: may q, k, v and the recurrence output of that prefill be FP16 as well (in the first half of their buffers)?
    // Asked before the conv1d, so it covers gdn_step and the gated norm too. z: the FP16 gate columns in d_qkvz.
    bool gdn_step_f16_ok(const sycl::queue& q, const RankState& rk, const LayerShard& lw, const sycl::half* z, int z_stride,
                         const float* p_out, const qwen4_gdn_v2::Step& a, bool wide) const {
        static const bool on = env_flag("B70_QWEN4_GDN_STEP_V2", true) && std::getenv("B70_GDN_XMX_PREC") == nullptr && [] {
            const char* s = std::getenv("B70_GDN_XMX_PREFILL");   // as in run_gdn_prefill_rank_128
            return !s || std::strcmp(s, "1") == 0 || std::strcmp(s, "2") == 0;
        }();
        return on && qwen4_gdn_fast::enabled() && quality_mode != QualityMode::Lossless && !::b70::verify_mode_on() && !wide &&
               !rk.tree_active && a.M <= prefill_mb_cap && qwen4_gdn_fast::applicable(q, a) && aligned_hc(z) && z_stride % 16 == 0 &&
               (xb_prefill_ok(q, rk.tree_active, lw.ssm_out, p_out, cfg.n_embd, v_dim_loc, a.M, wide) ||
                q8p_fused_out_ok(q, rk.tree_active, lw.ssm_out, rk.d_gdn_out, reinterpret_cast<const float*>(z), z_stride, p_out,
                                 cfg.n_embd, v_dim_loc, a.M, wide));
    }
    // y [M, w.N] = cur . w^T from the INT8 rows if there are any, else from the FP16 plane.
    static void q8p_project(sycl::queue& q, const DenseWeight& w, const sycl::half* plane, const Q8pRows& a, float* y, int M) {
        prof_emit(a.x ? qwen4_q8p::launch_int8(q, w.ptr, a.x, a.scale, y, w.N, w.K, M)
                      : qwen4_q8p::launch_f16(q, w.ptr, plane, y, w.N, w.K, M));
    }
#endif

    // One projection of an FP32 x that no sibling reads. False: nothing was launched.
    bool try_q8p_prefill(sycl::queue& q, bool tree, const DenseWeight& w, const float* x, float* y,
                         int n, int k, int M, bool wide) const {
        if (!q8p_prefill_ok(q, tree, w, x, y, n, k, M, wide)) return false;
#ifndef B70_XE_LPG
        if (const Q8pRows a = q8p_int8_ok(n, k, M) ? q8p_int8_f32(q, x, M, k) : Q8pRows{}; a.x) {
            q8p_project(q, w, nullptr, a, y, M);
            return true;
        }
        sycl::ext::oneapi::bfloat16* p = nullptr;
        float* sx = nullptr;
        xmx_scratch_pool().acquire(q, qwen4_q8p::pack_elems(k, M), 0, p, sx);
        if (!aligned_hc(p)) return false;
        const auto emit = [](sycl::event e) { prof_emit(std::move(e)); };
        emit(qwen4_q8p::launch_f32(q, w.ptr, x, reinterpret_cast<sycl::half*>(p), y, n, k, M, emit));
        return true;
#else
        return false;
#endif
    }

    // Wave-26T: may qwen4_q5k run y [M, n] = x [M, k] . w^T? Prefill only, for a dense Q5_K matrix in the DPAS tile layout
    // (blk.40 of UD-Q4_K_XL), which launch_packed_dense() would read 8 rows at a time. Not bit-identical to it.
    bool q5k_prefill_ok(const sycl::queue& q, bool tree, const DenseWeight& w, const float* x, const float* y,
                        int n, int k, int M, bool wide) const {
#ifndef B70_XE_LPG
        static const bool on = env_flag("B70_XMX_PREFILL", true) && env_flag("B70_ESIMD_XMX", true);
        return on && quality_mode != QualityMode::Lossless && tp == 1 && !wide && !tree && w.type == GGML_Q5_K &&
               w.dense_dpas_repacked && w.N == n && w.K == k && qwen4_q5k::applicable(q, w.ptr, x, y, n, k, M);
#else
        (void)q; (void)tree; (void)w; (void)x; (void)y; (void)n; (void)k; (void)M; (void)wide;
        return false;
#endif
    }
    // One such projection. It overwrites the XMX scratch: x must not be there for a later reader. False: nothing was launched.
    bool try_q5k_prefill(sycl::queue& q, bool tree, const DenseWeight& w, const float* x, float* y,
                         int n, int k, int M, bool wide) const {
        if (!q5k_prefill_ok(q, tree, w, x, y, n, k, M, wide)) return false;
#ifndef B70_XE_LPG
        sycl::ext::oneapi::bfloat16* p = nullptr;
        float* sx = nullptr;
        xmx_scratch_pool().acquire(q, qwen4_q5k::scratch_elems(k, M), 0, p, sx);
        if (!aligned_hc(p)) return false;
        const auto emit = [](sycl::event e) { prof_emit(std::move(e)); };
        emit(qwen4_q5k::launch_f32(q, w.ptr, x, reinterpret_cast<sycl::half*>(p), y, n, k, M, emit));
        return true;
#else
        return false;
#endif
    }

#ifndef B70_XE_LPG
    // Wave-26K: may qwen4_xb run y [M, n] = x [M, k] . w^T? Flat prefill INT8 XMX fast path (non-Lossless; minor
    // numerical differences vs legacy on FromNorm/mpad/small-grid boundaries, same INT8 precision regime).
    bool xb_prefill_ok(const sycl::queue& q, bool tree, const DevWeight& w, const float* y, int n, int k, int M, bool wide) const {
        static const bool on = env_flag("B70_QWEN4_XB_PREFILL_FAST", true) && env_flag("B70_XMX_PREFILL", true) &&
                               env_flag("B70_XEBIT4_ESIMD_XMX", true);
        return on && ::b70::xebit4_int8_prefill_enabled() && quality_mode != QualityMode::Lossless && tp == 1 && !wide && !tree &&
               !::b70::verify_mode_on() && q.is_in_order() && M <= prefill_mb_cap && w.type == GGML_XEBIT4 && w.N == n && w.K == k &&
               qwen4_xb::shape_ok(n, k, M) && aligned_hc(w.ptr) && aligned_hc(y) && xb_rotation_ok(w.ptr, k);
    }
    // The K columns of a weight cover whole FWHT-128 blocks inside the sign vector.
    static bool xb_rotation_ok(const uint8_t* w, int k) {
        const auto m = XeBit4MetaRegistry::instance().get(w, k);
        const int64_t kg = m.had_k_global > 0 ? m.had_k_global : k;
        return m.had_block == 128 && m.had_k_off >= 0 && m.had_k_off % 128 == 0 && kg % 64 == 0 && int64_t(m.had_k_off) + k <= kg;
    }
    static bool xb_rotation_same(const uint8_t* a, const uint8_t* b, int k) {
        const auto ma = XeBit4MetaRegistry::instance().get(a, k);
        const auto mb = XeBit4MetaRegistry::instance().get(b, k);
        const int64_t ka = ma.had_k_global > 0 ? ma.had_k_global : k;
        const int64_t kb = mb.had_k_global > 0 ? mb.had_k_global : k;
        return ma.had_seed == mb.had_seed && ma.had_block == mb.had_block && ka == kb && ma.had_k_off == mb.had_k_off;
    }
    static const int8_t* xb_signs(sycl::queue& q, const uint8_t* w, int k) {
        const auto m = XeBit4MetaRegistry::instance().get(w, k);
        return xebit4_scratch_pool().get_signs(q, m.had_seed, m.had_k_global > 0 ? m.had_k_global : k) + m.had_k_off;
    }

    // The pool's quantized rows [M, k] and their scales. One set per card: the next xb_rows() call, or an INT8 projection
    // of launch_xebit4_gemm, overwrites it, so launch every consumer first. x == null: not usable.
    struct XbRows { int8_t* x = nullptr; float* scale = nullptr; };
    static XbRows xb_rows(sycl::queue& q, int k, int M) {
        auto& pool = xebit4_scratch_pool();
        const size_t rows = static_cast<size_t>(xebit4_xmx_mpad(M));
        // launch_xebit4_gemm would otherwise take these rows for its own quantization of the FP16 plane.
        pool.fast_entry(q)->q8_rot_gen.store(0, std::memory_order_release);
        const XbRows a{pool.acquire_rot_q8(q, rows * k), pool.acquire_rot_q8_scale(q, rows)};
        return (aligned_hc(a.x) && aligned_hc(a.scale)) ? a : XbRows{};
    }
    // Quantize d_cur for `w` and its siblings. ready: the hyper-connection left its rotation in the pool.
    void xb_quantize_cur(sycl::queue& q, const DevWeight& w, const float* cur, const XbRows& a, int M, bool ready) const {
        const bool borrow = ready && wide_rot_consumer(w);
        prof_emit(qwen4_xb::launch_quant(q, wide_xb_rotation(q, w, cur, M, borrow), a.x, a.scale, w.K, M));
    }
    static void xb_project(sycl::queue& q, const DevWeight& w, const XbRows& a, float* y, int M) {
        prof_emit(qwen4_xb::launch_gemm(q, w.ptr, a.x, a.scale, y, w.N, w.K, M));
    }
#endif

    // Wave-26I: fused launches of the flat prefill (qwen4_prefill_fusion_fast.hpp). Shapes and pointers are checked at the call.
    struct PrefillFuse { bool conv1d, router, ba, shexp; };
    static const PrefillFuse& prefill_fuse() {
        static const PrefillFuse f = [] {
            const bool on = env_flag("B70_QWEN4_PREFILL_FUSE_FAST", true);
            const bool dpas = env_flag("B70_XMX_PREFILL", true) && env_flag("B70_ESIMD_XMX", true);
            return PrefillFuse{env_flag("B70_QWEN4_PF_CONV1D", on), env_flag("B70_QWEN4_PF_ROUTER", on) && dpas,
                               env_flag("B70_QWEN4_PF_BA", on) && dpas, env_flag("B70_QWEN4_PF_SHEXP", on) && dpas};
        }();
        return f;
    }
    bool prefill_fuse_ok(const sycl::queue& q, bool tree, int M, bool wide) const {
#ifndef B70_XE_LPG
        return quality_mode != QualityMode::Lossless && tp == 1 && !wide && !tree && q.is_in_order() &&
               !::b70::verify_mode_on() && M >= qwen4_pf::kMinRows && M <= prefill_mb_cap;
#else
        (void)q; (void)tree; (void)M; (void)wide;
        return false;
#endif
    }

    // xn_format: other than fp32, hc_xn was written by the qwen4_hc producer of that format, and hc_prefill_fast() was true.
    CurPack run_hc_mix_rank(int r, const float* x_hc, const HCWeights& hw, int M, bool want_inject,
                         const char* prof_override = nullptr, bool skip_norm = false,
                         bool reuse_xn_p = false, bool emit_cur_fp16 = false,
                         float* xn_override = nullptr, float* inj_override = nullptr,
                         bool wide = false, bool wide_mtp = false, float* cur_override = nullptr,
                         int full_rows = 0, bool skip_split_inject = false, HcXn xn_format = HcXn::fp32) {
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        float* cur_out = cur_override ? cur_override : rk.d_cur;
        float* hc_xn  = xn_override  ? xn_override  : rk.d_hc_xn;
        float* hc_inj = inj_override ? inj_override : rk.d_hc_inject;
        ProfAccum* pr = prof_for_rank(r);
        const char* l_norm = prof_override ? prof_override : "hc_norm";
        const char* l_di   = prof_override ? prof_override : "hc_down_inject";
        const char* l_silu = prof_override ? prof_override : "hc_silu_scale";
        const char* l_up   = prof_override ? prof_override : "hc_up";
        const char* l_mean = prof_override ? prof_override : "hc_pre_mean";

        if (xn_format != HcXn::fp32) {
            const bool int8 = xn_format == HcXn::int8;
            // Every other path below reads an FP32 Xn: never fall through.
            if (!skip_norm || full_rows || !hc_prefill_fast(q, r, hw, M, want_inject, wide, wide_mtp) ||
                (int8 && !want_inject) || !aligned_hc(hc_xn) || !aligned_hc(cur_out) || (want_inject && !aligned_hc(hc_inj)))
                throw std::logic_error("Qwen4: FP16 / INT8 HC input without its prefill path");
#ifndef B70_XE_LPG
            const auto* xh = reinterpret_cast<const sycl::half*>(hc_xn);
            auto* lo = reinterpret_cast<sycl::half*>(rk.d_hc_lo);
            const DevWeight& dn = want_inject ? hw.down_inject : hw.down;
            const bool rotate = emit_cur_fp16 && cfg.is_xebit4_hf && cfg.had_block == 128;
            const double xn_bytes = static_cast<double>(M) * hc_dim * (int8 ? 1.0 : 2.0);
            const bool swap = int8 && qwen4_hc::swap::enabled();   // Wave-26X; INT8 is never Lossless or VerifyScope
            {
                ScopedProfSink _(pr, l_di, static_cast<double>(dn.nbytes) + xn_bytes);
                prof_emit(swap ? qwen4_hc::swap::launch_down(q, dn.ptr, hc_xn, rk.d_hc_lo, hc_inj, M)
                        : int8 ? qwen4_hc::int8::launch_down(q, dn.ptr, hc_xn, rk.d_hc_lo, hc_inj, M)
                        : qwen4_hc::launch_down(q, dn.ptr, xh, lo, want_inject ? hc_inj : nullptr, M));
            }
            ScopedProfSink _(pr, l_up, static_cast<double>(hw.up.nbytes) + xn_bytes +
                                       static_cast<double>(M) * cfg.n_embd * (emit_cur_fp16 ? 6.0 : 4.0));
            if (rotate) {
                const int mpad = xebit4_xmx_mpad(M);
                const int8_t* signs = xebit4_scratch_pool().get_signs(q, cfg.had_seed, cfg.n_embd);
                sycl::half* rot = xebit4_scratch_pool().acquire_rot_f16(q, static_cast<size_t>(mpad) * cfg.n_embd);
                if (!aligned_hc(rot)) throw std::runtime_error("Qwen4: unaligned XeBit4 rotation scratch");
                prof_emit(swap ? qwen4_hc::swap::launch_up<true>(q, hw.up.ptr, rk.d_hc_lo, hc_xn, signs, cur_out, rot, M, mpad)
                        : int8 ? qwen4_hc::int8::launch_up<true>(q, hw.up.ptr, rk.d_hc_lo, hc_xn, signs, cur_out, rot, M, mpad)
                        : qwen4_hc::launch_up<true>(q, hw.up.ptr, lo, xh, signs, cur_out, rot, M, mpad));
                return CurPack::xebit_rotated;
            }
            const int mpad = ((M + 31) / 32) * 32;
            sycl::ext::oneapi::bfloat16* p = nullptr;
            float* sx = nullptr;
            // Reserve what the FP32 path reserved, so that a consumer that reuses the FP16 cur cannot grow (and
            // so replace) the buffer.
            if (emit_cur_fp16 && !cfg.is_xebit4_hf) xmx_scratch_pool().acquire(q, static_cast<size_t>(mpad) * hc_dim, 0, p, sx);
            if (!aligned_hc(p)) p = nullptr;
            auto* cur16 = reinterpret_cast<sycl::half*>(p);
            prof_emit(swap ? qwen4_hc::swap::launch_up<false>(q, hw.up.ptr, rk.d_hc_lo, hc_xn, nullptr, cur_out, cur16, M, mpad)
                    : int8 ? qwen4_hc::int8::launch_up<false>(q, hw.up.ptr, rk.d_hc_lo, hc_xn, nullptr, cur_out, cur16, M, mpad)
                    : qwen4_hc::launch_up<false>(q, hw.up.ptr, lo, xh, nullptr, cur_out, cur16, M, mpad));
            return p ? CurPack::xmx_fp16 : CurPack::none;
#endif
        }

        static const bool xmx_prefill_on = env_flag("B70_XMX_PREFILL", true);
        static const bool esimd_decode_on = env_flag("B70_ESIMD_DECODE", true);
        const int Md = ::b70::dispatch_m(M);  // Wave-8B VerifyScope: kernel-family selection only
        const bool up_q8_ok = (hw.up.type == GGML_Q8_0_P && (hc_lr % 64 == 0)) ||
                              (hw.up.type == GGML_Q8_0   && (hc_lr % 32 == 0));
        const bool up_bf16_ok = (hw.up.type == GGML_BF16 && (hc_lr % 32 == 0));
        // Wave-8J: Q8 joins BF16 at M >= 33 (was 64). hc_down_inject_silu_xmx emits P1 from M >= 33 (MT=2 FP16
        // path), launch_gemm_normed_xmx takes its FP16 reuse path from M >= 33, and both ESIMD pre-mean kernels
        // tile M in 32-row tiles with per-row m < M guards. M = 33..63 prompts / chunk tails now run the same
        // hc_up family as M >= 64 (one launch on reused P1 instead of split_x + exact-split GEMM).
        const uint32_t lo_src_type = (want_inject && hw.fused_down_inject) ? hw.down_inject.type : hw.down.type;
        const bool up_p1_type_match = (lo_src_type == GGML_BF16) == (hw.up.type == GGML_BF16);
        const bool gguf_ops = want_inject && hc == 4 && hc_lr == 256 && use_wide_gguf_ops(q, M, wide, wide_mtp);
        const bool wide_p1 = !full_rows && (gguf_ops || fast_wide_hc(q, M, wide, wide_mtp)) && wide_hc_weights(hw, want_inject) &&
            aligned_hc(hc_xn) && aligned_hc(rk.d_hc_lo) && aligned_hc(rk.d_hc_gate) && aligned_hc(cur_out) &&
            (!want_inject || aligned_hc(hc_inj));
        const bool want_up_p1 = wide_p1 ||
            (!wide && xmx_prefill_on && Md >= 33 && (up_q8_ok || up_bf16_ok) && up_p1_type_match);
        bool up_p1_ready = false;

        if (!skip_norm) {
            ScopedProfSink _(pr, l_norm, static_cast<double>(M) * hc_dim * 8.0 + static_cast<double>(hc_dim) * 4.0);
            launch_hc_grouped_rmsnorm(q, x_hc, hw.norm, hc_xn, M, hc, cfg.n_embd, cfg.rms_eps);
            reuse_xn_p = false;
        }
        const bool want_xe_rot = emit_cur_fp16 && cfg.is_xebit4_hf && (cfg.had_block == 128) && ((cfg.n_embd % 128) == 0);
#ifndef B70_XE_LPG
        // The FP32 rotation of launch_hcup_fwht_split_w8f, for all rows at once.
        const auto rotate_cur_f32 = [&] {
            const int8_t* signs = xebit4_scratch_pool().get_signs(q, cfg.had_seed, cfg.n_embd);
            float* rot = xebit4_scratch_pool().acquire_rot_f32(q, static_cast<size_t>(M) * cfg.n_embd);
            prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * (hcup_w8f::E / 128), hcup_w8f::WG),
                                     HcUpFwhtOnlyQ8PEsimdKernel<8>{cur_out, signs, rot}));
            return CurPack::xebit_rotated;
        };
        // Wave-40. d_hc_lo_inj [prefill_mb_cap, 260] FP32 holds the FP16 low-rank rows between the two launches.
        if (!full_rows && hc == 4 && hc_lr == 256 && cfg.n_embd == 2048 && wide_verify_xmx_base(q, M, wide) && qwen4_wvxmx::hc_enabled() &&
            wide_hc_weights(hw, want_inject) && aligned_hc(hc_xn) && aligned_hc(rk.d_hc_lo) && aligned_hc(rk.d_hc_lo_inj) &&
            aligned_hc(cur_out) && (!want_inject || aligned_hc(hc_inj)) && aligned_hc(wide_q8_plane_64(q))) {
            const DevWeight& dn = want_inject ? hw.down_inject : hw.down;
            auto* lo16 = reinterpret_cast<sycl::half*>(rk.d_hc_lo_inj);
            sycl::half* const plane = wide_q8_plane_64(q);
            {
                ScopedProfSink _(pr, l_di, static_cast<double>(dn.nbytes));
                qwen4_wvxmx::launch_pack(q, hc_xn, plane, M, 8192);
                qwen4_wvxmx::launch_hc_down(q, dn.ptr, plane, rk.d_hc_lo, want_inject ? hc_inj : nullptr, lo16, M);
            }
            ScopedProfSink _(pr, l_up, static_cast<double>(hw.up.nbytes));
            // The head (no inject) and the FP32 XeBit4 projections read the FP32 rotation.
            if (want_xe_rot && want_inject && qwen4_wvxmx::xb_enabled()) {
                const int mpad = xebit4_xmx_mpad(M);
                const int8_t* signs = xebit4_scratch_pool().get_signs(q, cfg.had_seed, cfg.n_embd);
                if ((reinterpret_cast<uintptr_t>(signs) & 3u) != 0u) throw std::runtime_error("Qwen4: unaligned XeBit4 signs");
                sycl::half* rot = xebit4_scratch_pool().acquire_rot_f16(q, static_cast<size_t>(mpad) * cfg.n_embd);
                if (!aligned_hc(rot)) throw std::runtime_error("Qwen4: unaligned XeBit4 rotation scratch");
                qwen4_wvxmx::launch_hc_up<true>(q, hw.up.ptr, lo16, hc_xn, signs, cur_out, rot, M, mpad);
                return CurPack::wide_rot_f16;
            }
            const bool emit_plane = emit_cur_fp16 && !cfg.is_xebit4_hf;   // over Xn, which the down launch has read
            qwen4_wvxmx::launch_hc_up<false>(q, hw.up.ptr, lo16, hc_xn, nullptr, cur_out, emit_plane ? plane : nullptr, M, M);
            if (want_xe_rot) return rotate_cur_f32();
            return emit_plane ? CurPack::wide_fp16 : CurPack::none;
        }
        if (!full_rows && hc == 4 && cfg.n_embd == qwen4_wv::HcUp::E && wide_verify_fast(q, M, wide) && wide_hc_weights(hw, want_inject) &&
            aligned_hc(hc_xn) && aligned_hc(rk.d_hc_lo) && aligned_hc(cur_out) && (!want_inject || aligned_hc(hc_inj))) {
            const DevWeight& dn = want_inject ? hw.down_inject : hw.down;
            bool ok;
            {
                ScopedProfSink _(pr, l_di, static_cast<double>(dn.nbytes));
                ok = qwen4_wv::launch_hc_down(q, dn.ptr, dn.N, hc_xn, rk.d_hc_lo, want_inject ? hc_inj : nullptr, M);
            }
            ScopedProfSink _(pr, l_up, static_cast<double>(hw.up.nbytes));
            if (!ok || !qwen4_wv::launch_hc_up(q, hw.up.ptr, rk.d_hc_lo, hc_xn, cur_out, M))
                throw std::logic_error("Qwen4: wide verify HC kernels declined a checked shape");
            return want_xe_rot ? rotate_cur_f32() : CurPack::none;
        }
#endif
        // Test the live quality mode and the actual row count, including inside VerifyScope.
        const DevWeight& down = hw.fused_down_inject ? hw.down_inject : hw.down;
        const auto surface_aligned = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 63u) == 0; };
        if (quality_mode != QualityMode::Lossless && !wide && !wide_mtp && M >= 5 && M <= 8 &&
            rk.hc_dpas_ready && (!want_inject || hw.fused_down_inject) &&
            down.type == GGML_Q8_0_P && down.K == hc_dim && down.N == hc_lr + (hw.fused_down_inject ? hc : 0) &&
            hw.up.type == GGML_Q8_0_P && hw.up.N == hc_dim && hw.up.K == hc_lr &&
            surface_aligned(down.ptr) && surface_aligned(hc_xn) && surface_aligned(hw.up.ptr) && surface_aligned(rk.d_hc_lo)) {
            {
                ScopedProfSink _(pr, l_di, static_cast<double>(down.nbytes));
                float* inject = want_inject ? hc_inj : nullptr;
                if (hc_down_noatomic) {
                    ::b70::prof_emit(hc_dpas_m8::launch_down_noatomic(q, down.ptr, hc_xn, rk.d_hc_lo, inject, down.N, M));
                } else {
                    ::b70::prof_emit(hc_dpas_m8::launch_down(q, down.ptr, hc_xn, rk.d_hc_lo, inject,
                        rk.d_hc_dpas_part, rk.d_hc_dpas_cnt, down.N, M, hc_dpas_bf16));
                }
            }
            ScopedProfSink _(pr, l_up, static_cast<double>(hw.up.nbytes));
            // Match the existing decode FWHT policy. At Md=8 an XMX consumer can need FP16
            // rotation, so leave packing to it. A rotated return here always denotes ready FP32.
            float* rot = nullptr;
            if (want_xe_rot && Md <= 6) {
                static const int fuse_hc = env_int("B70_XEBIT4_FUSE_HC_FWHT", -1);
                const int fuse = fuse_hc >= 0 ? fuse_hc : (xebit4_is_multi_gpu() ? 0 : 2);
                if (fuse >= (Md == 1 ? 2 : 1))
                    rot = xebit4_scratch_pool().acquire_rot_f32(q, static_cast<size_t>(M) * cfg.n_embd);
            }
            if (rot && hc_up_fwht_dpas) {
                const int8_t* signs = xebit4_scratch_pool().get_signs(q, cfg.had_seed, cfg.n_embd);
                ::b70::prof_emit(hc_dpas_m8::launch_up_fwht(q, hw.up.ptr, rk.d_hc_lo, hc_xn, signs, cur_out, rot, M));
            } else {
                ::b70::prof_emit(hc_dpas_m8::launch_up(q, hw.up.ptr, rk.d_hc_lo, hc_xn, cur_out, M, hc_dpas_bf16));
                if (rot)
                    launch_xebit4_fwht_f32(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), cur_out, rot, M, cfg.n_embd,
                                           XeBit4PtrMeta{cfg.had_seed, cfg.n_embd, 0, cfg.had_block});
            }
            return rot ? CurPack::xebit_rotated : CurPack::none;
        }
        sycl::half* wide_lo = nullptr;
        // Wave-25S: single-read XMX kernels for 16..32 plain wide rows.
        [[maybe_unused]] const bool fast_ops = gguf_ops || (use_wide_fast_ops(q, M, wide, wide_mtp) && M <= 32);
        auto down_xmx = [&](const DevWeight& weight, float* inject, bool emit_lo) {
            if (wide_p1) {
#ifndef B70_XE_LPG
                if ((wide_fast_ops || gguf_ops) && quality_mode != QualityMode::Lossless && inject && emit_lo &&
                    aligned_hc(rk.d_hc_lo_inj)) {
                    // P may still be read by other down tiles. Put the up input
                    // in the otherwise unused split-GEMM buffer (M x 260 floats).
                    sycl::ext::oneapi::bfloat16* p = nullptr;
                    float* sx = nullptr;
                    xmx_scratch_pool().acquire(q, 32u * hc_dim, 0, p, sx);
                    if (!reuse_xn_p) launch_xmx_split_x<1>(q, hc_xn, p, nullptr, M, 32, hc_dim);
                    wide_lo = reinterpret_cast<sycl::half*>(rk.d_hc_lo_inj);
                    if (fast_ops) {
                        qwen4_wide::xmx_wide::launch_hc_down(q, weight.ptr, reinterpret_cast<const sycl::half*>(p),
                                                             rk.d_hc_lo, inject, wide_lo, M);
                        return;
                    }
                    qwen4_wide::launch_wide_hc(q, weight.ptr, reinterpret_cast<const sycl::half*>(p),
                                              rk.d_hc_lo, inject, wide_lo, M);
                    return;
                }
#endif
                // The generic wrapper drops both pack flags below 33. Its typed
                // Q8P kernel supports 16-row tiles with guarded tails, K % (8*256)
                // == 0 and reserves at least 32*256 halves for SiLU at offset 0.
                launch_hc_down_inject_silu_xmx_typed<GGML_Q8_0_P, 2, 4, true>(
                    q, weight.ptr, hc_xn, rk.d_hc_lo, inject, hc_lr, hc, hc_dim, M, 8, reuse_xn_p, emit_lo,
                    kernel_plan::gemv_runtime_plan());
                return;
            }
            if (!full_rows) {
                launch_hc_down_inject_silu_xmx(q, weight.type, weight.ptr, hc_xn, rk.d_hc_lo, inject,
                                               hc_lr, hc, hc_dim, M, reuse_xn_p, emit_lo, !wide,
                                               kernel_plan::gemv_runtime_plan());
                return;
            }
            // Match launch_hc_down_inject_silu_xmx for the unsliced prefill (full_rows >= 128,
            // K = 8192). Using M here changes the split-K sum at 256 and 1024 rows.
            const int splits = weight.type == GGML_BF16 ? 8 : (full_rows >= 1024 ? 2 : (full_rows >= 256 ? 4 : 8));
            auto launch = [&]<uint32_t T>() {
                launch_hc_down_inject_silu_xmx_typed<T, 4, 4, true>(
                    q, weight.ptr, hc_xn, rk.d_hc_lo, inject, hc_lr, hc, hc_dim, M, splits, reuse_xn_p, emit_lo,
                    kernel_plan::gemv_runtime_plan());
            };
            switch (weight.type) {
                case GGML_Q8_0_P: launch.template operator()<GGML_Q8_0_P>(); break;
                case GGML_Q8_0:   launch.template operator()<GGML_Q8_0>(); break;
                case GGML_BF16:   launch.template operator()<GGML_BF16>(); break;
                case GGML_Q5_K:   launch.template operator()<GGML_Q5_K>(); break;
                default: throw std::logic_error("Qwen4: unsupported sharded HC down weight");
            }
        };
        if (want_inject && hw.fused_down_inject) {
            const bool di_bf16_ok = (hw.down_inject.type == GGML_BF16 && (hc_dim % 512 == 0));
            const bool di_type_ok =
                (hw.down_inject.type == GGML_Q8_0_P && (hc_dim % 64 == 0)) ||
                (hw.down_inject.type == GGML_Q8_0   && (hc_dim % 32 == 0)) ||
                (hw.down_inject.raw_q5_k() && (hc_dim % 256 == 0)) ||
                di_bf16_ok;
            const bool can_fuse_di = (Md <= 7) && di_type_ok && (!di_bf16_ok || esimd_decode_on);
            const bool can_fuse_di_xmx = (Md >= 8) && di_type_ok && (hc_dim >= 4096) && ((hc_dim % 2048) == 0);
            if (can_fuse_di) {
                ScopedProfSink _(pr, l_di, static_cast<double>(hw.down_inject.nbytes));
                launch_hc_down_inject_silu(q, hw.down_inject.type, hw.down_inject.ptr, hc_xn,
                                           rk.d_hc_lo, hc_inj, hc_lr, hc, hc_dim, M, kernel_plan::gemv_runtime_plan());
            } else if (can_fuse_di_xmx) {
                ScopedProfSink _(pr, l_di, static_cast<double>(hw.down_inject.nbytes));
                down_xmx(hw.down_inject, hc_inj, want_up_p1);
                up_p1_ready = want_up_p1;
            } else {
                {
                    ScopedProfSink _(pr, l_di, static_cast<double>(hw.down_inject.nbytes));
                    launch_gemm_normed_xmx(q, hw.down_inject, hc_xn, rk.d_hc_lo_inj, hc_lr + hc, hc_dim, M, false, nullptr, false, !wide);
                }
                {
                    ScopedProfSink _(pr, l_silu, static_cast<double>(M) * (hc_lr + hc) * 8.0);
                    launch_hc_silu_scale_split(q, rk.d_hc_lo_inj, rk.d_hc_lo, hc_inj, M, hc_lr, hc);
                }
            }
        } else {
            const bool d_bf16_ok = (hw.down.type == GGML_BF16 && (hc_dim % 512 == 0));
            const bool d_type_ok =
                (hw.down.type == GGML_Q8_0_P && (hc_dim % 64 == 0)) ||
                (hw.down.type == GGML_Q8_0   && (hc_dim % 32 == 0)) ||
                (hw.down.raw_q5_k() && (hc_dim % 256 == 0)) ||
                d_bf16_ok;
            const bool can_fuse_d = (Md <= 7) && d_type_ok && (!d_bf16_ok || esimd_decode_on);
            const bool can_fuse_d_xmx = (Md >= 8) && d_type_ok && (hc_dim >= 4096) && ((hc_dim % 2048) == 0);
            if (can_fuse_d) {
                ScopedProfSink _(pr, l_di, static_cast<double>(hw.down.nbytes));
                launch_hc_down_inject_silu(q, hw.down.type, hw.down.ptr, hc_xn,
                                           rk.d_hc_lo, nullptr, hc_lr, hc, hc_dim, M, kernel_plan::gemv_runtime_plan());
            } else if (can_fuse_d_xmx) {
                const bool emit_p1 = want_up_p1 && !want_inject;
                ScopedProfSink _(pr, l_di, static_cast<double>(hw.down.nbytes));
                down_xmx(hw.down, nullptr, emit_p1);
                up_p1_ready = emit_p1;
            } else {
                {
                    ScopedProfSink _(pr, l_di, static_cast<double>(hw.down.nbytes));
                    launch_gemm(q, hw.down, hc_xn, rk.d_hc_lo, hc_lr, hc_dim, M);
                }
                {
                    ScopedProfSink _(pr, l_silu, static_cast<double>(M) * hc_lr * 8.0);
                    launch_hc_silu_scale_split(q, rk.d_hc_lo, rk.d_hc_lo, nullptr, M, hc_lr, hc);
                }
            }
            // skip_split_inject: caller never reads d_hc_inject. want_inject still drives kernel selection
            // above (emit_p1, DPAS gate), so d_hc_lo / d_cur stay bit-identical; only the dead split GEMM goes.
            if (want_inject && !skip_split_inject) {
                {
                    ScopedProfSink _(pr, l_di, static_cast<double>(hw.inject.nbytes));
                    launch_gemm(q, hw.inject, hc_xn, hc_inj, hc, hc_dim, M);
                }
                const float inv_hc = 1.0f / static_cast<float>(hc);
                const size_t cnt = static_cast<size_t>(M) * hc;
                const int wg = 128;
                const size_t glob = ((cnt + wg - 1) / wg) * wg;
                float* inj = hc_inj;
                ScopedProfSink _(pr, l_silu, static_cast<double>(cnt) * 8.0);
                prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
                    size_t i = it.get_global_id(0);
                    if (i < cnt) inj[i] *= inv_hc;
                }));
            }
        }
        const bool can_fuse_up = (Md <= 8) && (hc == 4) &&
            (up_q8_ok || (hw.up.raw_q5_k() && (hc_lr % 256 == 0)) ||
             (hw.up.type == GGML_BF16 && hc_lr == 256 && esimd_decode_on));
        if (can_fuse_up) {
            ScopedProfSink _(pr, l_up, static_cast<double>(hw.up.nbytes));
            if (want_xe_rot && hw.up.type == GGML_Q8_0_P && hc_lr == 256 && Md <= 6) {
#ifndef B70_XE_LPG
                // Wave-25Y: M = 5 on all Xe cores, same bits.
                if (qwen4_m8::try_hc_up_fwht(q, hw.up.ptr, rk.d_hc_lo, hc_xn, cur_out, cfg.n_embd, M, cfg.had_seed)) {
                    return CurPack::xebit_rotated;
                }
#endif
                if (launch_xebit4_hc_up_pre_mean_fwht_q8p(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), hw.up.ptr, rk.d_hc_lo, hc_xn, cur_out, cfg.n_embd, M, cfg.had_seed)) {
                    return CurPack::xebit_rotated;
                }
            }
            launch_hc_up_pre_mean(q, hw.up.type, hw.up.ptr, rk.d_hc_lo, hc_xn, cur_out, cfg.n_embd, hc_lr, M,
                                  kernel_plan::gemv_runtime_plan());
            return CurPack::none;
        } else {
            if (!wide && up_p1_ready && hc == 4 && xmx_prefill_on && cfg.n_embd >= hc_lr) {
                if (hw.up.type == GGML_BF16 && Md >= 33) {
                    bool cur_p_ok = false;
                    ScopedProfSink _(pr, l_up, static_cast<double>(hw.up.nbytes) +
                                               static_cast<double>(M) * (static_cast<double>(hc_dim) + cfg.n_embd) * 4.0);
                    if (try_launch_esimd_xmx_hc_up_pre_mean_bf16(q, hw.up.type, hw.up.ptr, hc_xn, cur_out,
                                                                 cfg.n_embd, hc_lr, M, emit_cur_fp16, &cur_p_ok,
                                                                 kernel_plan::gemv_runtime_plan())) {
                        return cur_p_ok ? CurPack::xmx_bf16 : CurPack::none;
                    }
                } else if (Md >= 33 && want_xe_rot) {
                    // Wave-8F: XeBit4 consumers need the rotated P_rot, so the non-rotating ESIMD hc_up kernel
                    // below is never used here (it cost a separate FWHT pass). If the fused kernel is off or
                    // does not fit, fall through to hc_up GEMM + launch_xebit4_hc_pre_gated_mean_fwht_f16.
                    // P_lo is FP16 only when the down weight that emitted it is not BF16 (BF16 emits 2-part BF16).
                    if (hw.up.type == GGML_Q8_0_P && lo_src_type != GGML_BF16) {
                        ScopedProfSink _(pr, l_up, static_cast<double>(hw.up.nbytes) +
                                                   static_cast<double>(M) * (static_cast<double>(hc_dim) + cfg.n_embd) * 4.0 +
                                                   static_cast<double>(M) * cfg.n_embd * 2.0);
                        if (try_launch_esimd_xmx_hc_up_pre_mean_fwht(q, hw.up.type, hw.up.ptr, hc_xn, cur_out,
                                                                     cfg.n_embd, hc_lr, M, cfg.had_seed,
                                                                     kernel_plan::gemv_runtime_plan())) {
                            return CurPack::xebit_rotated;
                        }
                    }
                } else if (Md >= 33) {
                    bool cur_p16_ok = false;
                    ScopedProfSink _(pr, l_up, static_cast<double>(hw.up.nbytes) +
                                               static_cast<double>(M) * (static_cast<double>(hc_dim) + cfg.n_embd) * 4.0);
                    if (try_launch_esimd_xmx_hc_up_pre_mean(q, hw.up.type, hw.up.ptr, hc_xn, cur_out,
                                                            cfg.n_embd, hc_lr, M, emit_cur_fp16, &cur_p16_ok,
                                                            kernel_plan::gemv_runtime_plan(), ::b70::esimd_hc_up_enabled())) {
                        return cur_p16_ok ? CurPack::xmx_fp16 : CurPack::none;
                    }
                }
            }
#ifndef B70_XE_LPG
            if (wide_lo && fast_ops && hc == 4 && (!want_xe_rot || xmx_prefill_on)) {
                ScopedProfSink _(pr, l_up, static_cast<double>(hw.up.nbytes) +
                                           static_cast<double>(M) * (static_cast<double>(hc_dim) + cfg.n_embd) * 4.0);
                if (gguf_ops) {
                    sycl::ext::oneapi::bfloat16* p = nullptr;
                    float* sx = nullptr;
                    if (emit_cur_fp16) xmx_scratch_pool().acquire(q, 32u * cfg.n_embd, 0, p, sx);
                    if (!aligned_hc(p)) p = nullptr;
                    qwen4_wide::xmx_wide::launch_hc_up_mean<false>(q, hw.up.ptr, wide_lo, hc_xn, nullptr, cur_out,
                                                                   reinterpret_cast<sycl::half*>(p), M);
                    return p ? CurPack::wide_fp16 : CurPack::none;
                }
                const int8_t* signs = nullptr;
                sycl::half* rot = nullptr;
                if (want_xe_rot) {
                    signs = xebit4_scratch_pool().get_signs(q, cfg.had_seed, cfg.n_embd);
                    rot = xebit4_scratch_pool().acquire_rot_f16(q, static_cast<size_t>(xebit4_xmx_mpad(M)) * cfg.n_embd);
                }
                qwen4_wide::xmx_wide::launch_hc_up_mean(q, hw.up.ptr, wide_lo, hc_xn, signs, cur_out, rot, M);
                return want_xe_rot ? CurPack::xebit_rotated : CurPack::none;
            }
#endif
            {
                ScopedProfSink _(pr, l_up, static_cast<double>(hw.up.nbytes));
                if (wide_lo) {
                    if (!try_launch_esimd_xmx_q8p_fp16<GGML_Q8_0_P, 2, 4, false, true>(
                            q, hw.up.ptr, reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(wide_lo),
                            rk.d_hc_gate, nullptr, hc_dim, hc_lr, M, ((M + 15) / 16) * 16, false, 1,
                            kernel_plan::gemv_runtime_plan())) {
                        // The generic up path owns P. Repack from the identical FP32 SiLU output.
                        launch_gemm_xmx_dpas<GGML_Q8_0_P, 2, 4, true>(
                            q, hw.up.ptr, rk.d_hc_lo, rk.d_hc_gate, hc_dim, hc_lr, M, nullptr, false, false,
                            kernel_plan::gemv_runtime_plan());
                    }
                } else if (wide_p1 && up_p1_ready) {
                    // Same in-order queue, no intervening scratch user. K=256,
                    // Mpad<=32, one plane. Acquiring this smaller P cannot grow it.
                    launch_gemm_xmx_dpas<GGML_Q8_0_P, 2, 4, true>(
                        q, hw.up.ptr, rk.d_hc_lo, rk.d_hc_gate, hc_dim, hc_lr, M, nullptr, false, true,
                        kernel_plan::gemv_runtime_plan());
                } else if (try_q5k_prefill(q, rk.tree_active, hw.up, rk.d_hc_lo, rk.d_hc_gate, hc_dim, hc_lr, M, wide || wide_mtp)) {
                } else if (!wide && Md >= 33) {
                    const bool reuse_lo_p = up_p1_ready && (hw.up.type != GGML_BF16);
                    launch_gemm_normed_xmx(q, hw.up, rk.d_hc_lo, rk.d_hc_gate, hc_dim, hc_lr, M, reuse_lo_p, nullptr, false, true);
                } else {
                    launch_gemm(q, hw.up, rk.d_hc_lo, rk.d_hc_gate, hc_dim, hc_lr, M, nullptr, false, false, wide);
                }
            }
            if (want_xe_rot && (hc == 4) && xmx_prefill_on && Md >= 8) {
                const int mpad_xe = xebit4_xmx_mpad(M);
                ScopedProfSink _(pr, l_mean, static_cast<double>(M) * (2.0 * hc_dim + cfg.n_embd) * 4.0 + static_cast<double>(M) * cfg.n_embd * 2.0);
                launch_xebit4_hc_pre_gated_mean_fwht_f16(q, xebit4_scratch_pool(), hc_xn, rk.d_hc_gate, cur_out, M, mpad_xe, cfg.n_embd, cfg.had_seed);
                return CurPack::xebit_rotated;
            }
            sycl::half* cur_p16 = nullptr;
            if (emit_cur_fp16 && !wide && !cfg.is_xebit4_hf && Md >= 33 && xmx_prefill_on && hw.up.type != GGML_BF16) {
                const size_t mpad32 = static_cast<size_t>(((M + 31) / 32) * 32);
                sycl::ext::oneapi::bfloat16* dP = nullptr;
                float* dSX = nullptr;
                xmx_scratch_pool().acquire(q, mpad32 * static_cast<size_t>(cfg.n_embd), 0, dP, dSX);
                cur_p16 = reinterpret_cast<sycl::half*>(dP);
            }
            {
                ScopedProfSink _(pr, l_mean, static_cast<double>(M) * (2.0 * hc_dim + cfg.n_embd) * 4.0 + (cur_p16 ? static_cast<double>(M) * cfg.n_embd * 2.0 : 0.0));
                launch_hc_pre_gated_mean(q, hc_xn, rk.d_hc_gate, cur_out, M, hc, cfg.n_embd, cur_p16);
            }
            return cur_p16 ? CurPack::xmx_fp16 : CurPack::none;
        }
    }

    // Keep the chain indexer's pooling and normalization order. The first physical row of a block
    // selects its rotary coordinates, even when a later chunk supplies the last raw key of the block.
    struct QsaPoolBlocks128MropeKernel : q35_vision::detail::Props {
        const float* raw_ring;
        const float* norm;
        sycl::half* pooled;
        const int32_t* block_pos;  // [block][t, h, w, e] for staged block starts
        int ring_size, first_block, blocks, pool_size, history_end, rope_delta;
        float inv_pool_size, eps, theta;
        q35_vision::MropeLayout layout;

        void operator()(sycl::nd_item<1> it) const {
            constexpr int dim = 128, lanes = 16;
            const auto sg = it.get_sub_group();
            const int i = int(it.get_group_linear_id() * (it.get_local_range(0) / lanes) + sg.get_group_linear_id());
            if (i >= blocks) return;
            const int lane = int(sg.get_local_linear_id());
            const int b = first_block + i;
            const int first = b * pool_size;
            float val[dim / lanes] = {};
            for (int j = 0; j < pool_size; ++j) {
                const float* row = raw_ring + size_t((first + j) % ring_size) * dim;
                #pragma unroll
                for (int p = 0; p < dim / lanes; ++p) val[p] += row[lane + p * lanes];
            }
            float ss = 0.0f;
            #pragma unroll
            for (int p = 0; p < dim / lanes; ++p) {
                val[p] *= inv_pool_size;
                ss += val[p] * val[p];
            }
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            const float inv_rms = sycl::rsqrt(ss / float(dim) + eps);
            #pragma unroll
            for (int p = 0; p < dim / lanes; ++p) val[p] = val[p] * inv_rms * norm[lane + p * lanes];

            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int pair = lane + p * lanes;
                int pos = first + rope_delta;
                if (first < history_end) {
                    const int axis = q35_vision::mrope_axis(pair, layout.s[0], layout.s[1], layout.s[2],
                                                            layout.s[3], layout.interleaved);
                    pos = block_pos[size_t(b) * 4 + axis];
                }
                const float angle = float(pos) * sycl::pow(theta, -2.0f * float(pair) / 64.0f);
                const float c = sycl::cos(angle), s = sycl::sin(angle);
                const float x = val[p], y = val[p + 2];
                val[p] = x * c - y * s;
                val[p + 2] = x * s + y * c;
            }
            #pragma unroll
            for (int p = 0; p < dim / lanes; ++p) pooled[size_t(b) * dim + lane + p * lanes] = sycl::half(val[p]);
        }
    };

    // The 512 x 2048 index query changes K-split at 8 and 33 rows. Select the same
    // projection as the unsharded launch, even when a rank owns only four rows.
    static bool launch_qsa_idx_q_shard(sycl::queue& q, const DenseWeight& w, const float* x,
                                       float* y, int n, int k, int rows, int M) {
        if (n != 512 || k != 2048) return false;
        if (w.dense_dpas_repacked) {
            launch_packed_dense(q, w, x, y, n, k, rows, nullptr, false);
            return true;
        }
        static const bool xmx = env_flag("B70_XMX_PREFILL", true);
        if (!xmx || ::b70::dispatch_m(M) < 8 || ::b70::drafter_mode_on()) return false;
        if (w.type == GGML_F32 && (reinterpret_cast<uintptr_t>(w.ptr) & 15u)) return false;
        const GemvPlan gemv_opts = kernel_plan::gemv_runtime_plan();
        auto project = [&]<uint32_t T>() {
            if (M > 32) {
                if constexpr (T == GGML_BF16 || T == GGML_F32)
                    launch_gemm_xmx_dpas_ksplit<T, 2, 4>(q, w.ptr, x, y, n, k, rows, 4, nullptr, false, false, gemv_opts);
                else launch_gemm_xmx_dpas<T, 2, 4>(q, w.ptr, x, y, n, k, rows, nullptr, false, false, gemv_opts);
            } else {
                auto tile = [&]<int MT>() {
                    if constexpr (T == GGML_F16)
                        launch_gemm_xmx_dpas<T, MT, 2>(q, w.ptr, x, y, n, k, rows, nullptr, false, false, gemv_opts);
                    else launch_gemm_xmx_dpas_ksplit<T, MT, 2>(q, w.ptr, x, y, n, k, rows, 8, nullptr, false, false, gemv_opts);
                };
                if (M == 32) tile.template operator()<4>();
                else if (M >= 16) tile.template operator()<2>();
                else tile.template operator()<1>();
            }
        };
        switch (w.type) {
            case GGML_BF16: project.template operator()<GGML_BF16>(); break;
            case GGML_F16: project.template operator()<GGML_F16>(); break;
            case GGML_F32: project.template operator()<GGML_F32>(); break;
            case GGML_Q8_0_P: project.template operator()<GGML_Q8_0_P>(); break;
            case GGML_Q8_0: project.template operator()<GGML_Q8_0>(); break;
            case GGML_Q5_K: project.template operator()<GGML_Q5_K>(); break;
            default: return false;
        }
        return true;
    }

    // Flat prefill can target one wide slot: its conv / PLE slab and its SSM slab. Negative slabs
    // keep the rank's independent active indices (including single-sequence deferred commit).
    struct SingleSlotTarget {
        int slot = 0;
        int state_slab = -1;
        int ssm_slab = -1;
        int slab_or(int active) const { return state_slab < 0 ? active : state_slab; }
        int ssm_slab_or(int active) const { return ssm_slab < 0 ? active : ssm_slab; }
    };

    void run_qsa_block_rank(int r, const LayerShard& lw, int M, int pos0,
                            const char* prof_override = nullptr, bool wide = false,
                            bool kv_only = false, CurPack cur_pack = CurPack::none,
                            float* partial_override = nullptr, int mtp_draft_j = -1,
                            int rope_delta = 0, const sycl::float2* mrope_cs_sn = nullptr,
                            SingleSlotTarget target = {0, -1, -1}) {
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        ProfAccum* pr = prof_for_rank(r);
        const int h_loc = (lw.h_heads > 0) ? lw.h_heads : h_local;
        const int kv_loc = (lw.kv_heads > 0) ? lw.kv_heads : kv_local;
        const int q_dim_loc = h_loc * cfg.head_dim;
        const int kv_dim_loc = kv_loc * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const char* l_idx  = prof_override ? prof_override : "qsa_indexer";
        const char* l_qkv  = prof_override ? prof_override : "qsa_qkv";
        const char* l_rope = prof_override ? prof_override : "qsa_rope_kv";
        const char* l_attn = prof_override ? prof_override : "qsa_attn";
        const char* l_out  = prof_override ? prof_override : "qsa_gate_out";

        const bool run_indexer = !wide && lw.has_qsa && qsa_can_trigger;
        // Wave-8I DDTree verify: RoPE at pos0 + depth(row), K/V at slot pos0 + row, per-row ancestor attention; the
        // committed indexer pool is left alone (commit_qsa_tree_rank pools the accepted path).
        const bool tree = rk.tree_active && !wide;
        if (tree && kv_only) throw std::logic_error("Qwen4: DDTree verify never runs kv_only QSA layers");
        const uint32_t rope_map = tree ? rk.tree.depth4 : 0u;
        const bool rope3d = mrope_cs_sn != nullptr;
        auto rotate = [&](float* rows, int heads, int head_dim) {
            if (rope3d) q35_vision::apply_mrope_table(q, rows, mrope_cs_sn, M, heads, head_dim, cfg.rope_dim);
            else launch_rope(q, rows, M, heads, head_dim, cfg.rope_dim, pos0 + rope_delta,
                             cfg.rope_theta, true, nullptr, rope_map);
        };
        bool do_sparse = false;
        // Wave-16L: MTP draft steps j >= 1 reuse step 0's blk.40 top-k block selection while the visible
        // complete-block count is unchanged (the tail block is always attended densely; a newly completed block
        // forces a fresh selection). Drafts only: trunk layers never pass mtp_draft_j and stay exact top-k, the
        // target verifies every draft. Any other call clears the record, so a stale d_top_blocks is never reused.
        static const bool mtp_share_qsa_idx = env_flag("B70_MTP_SHARE_QSA_INDEX", true);
        const int sel_nv_prev = rk.qsa_sel_reuse_nv;
        rk.qsa_sel_reuse_nv = -1;
        if (run_indexer) {
            {
                ScopedProfSink _(pr, l_idx, static_cast<double>(lw.idx_k_proj.nbytes));
                launch_gemm(q, lw.idx_k_proj, rk.d_cur, rk.d_idx_k_raw, idx_dim, cfg.n_embd, M);
            }
            {
                ScopedProfSink _(pr, l_idx, static_cast<double>(M) * idx_dim * 8.0);
                launch_qsa_store_k_raw(q, rk.d_idx_k_raw, lw.idx_k_raw_ring, M, pos0, raw_ring_cap, idx_dim);
            }
            QsaKpoolPlan pl = qsa_kpool_plan_chunk(pos0, M, kpool, top_k);
            int n_new = pl.b_last_excl - pl.b_first;
            if (n_new > 0 && !tree) {
                ScopedProfSink _(pr, l_idx, static_cast<double>(n_new) * (kpool * idx_dim * 4.0 + idx_dim * 2.0));
                if (mrope_on_ && (rope3d || rope_delta != 0 || pl.b_first * kpool < mrope_history_end_)) {
                    if (!q.is_in_order()) throw std::logic_error("Qwen4 M-RoPE indexer requires an in-order queue");
                    constexpr size_t wg = 256;
                    const size_t global = (size_t(n_new) * 16 + wg - 1) / wg * wg;
                    const int history_end = rope3d ? pos0 + M : mrope_history_end_;
                    prof_emit(q.parallel_for(sycl::nd_range<1>(global, wg),
                        QsaPoolBlocks128MropeKernel{{}, lw.idx_k_raw_ring, lw.idx_k_norm, lw.idx_k_pooled,
                            rk.d_mrope_block_pos, raw_ring_cap, pl.b_first, n_new, kpool, history_end, rope_delta,
                            1.0f / float(kpool), cfg.rms_eps, cfg.rope_theta, mrope_layout_}));
                } else {
                    launch_qsa_pool_blocks_128(q, lw.idx_k_raw_ring, raw_ring_cap, lw.idx_k_norm, lw.idx_k_pooled,
                                               pl.b_first, n_new, kpool, cfg.rms_eps, cfg.rope_theta);
                }
            }
            const bool sel_track = mtp_share_qsa_idx && mtp_draft_j >= 0 && M == 1 && !tree;
            if (!kv_only && pl.needs_sparse && rk.d_idx_scores && rk.d_top_blocks && sel_track &&
                mtp_draft_j > 0 && sel_nv_prev == pl.nv_blocks) {
                do_sparse = true;
                rk.qsa_sel_reuse_nv = pl.nv_blocks;
            } else if (!kv_only && pl.needs_sparse && rk.d_idx_scores && rk.d_top_blocks) {
                do_sparse = true;
                if (sel_track) rk.qsa_sel_reuse_nv = pl.nv_blocks;
                if (tree) {
                    if (!rk.d_idx_tree_pooled) throw std::logic_error("Qwen4: DDTree verify needs the pooled-row scratch");
                    ScopedProfSink _(pr, l_idx, static_cast<double>(M) * (kpool * idx_dim * 4.0 + idx_dim * 2.0));
                    launch_qsa_pool_blocks_128_tree(q, lw.idx_k_raw_ring, raw_ring_cap, lw.idx_k_norm, rk.d_idx_tree_pooled,
                                                    pos0, kpool, cfg.rms_eps, cfg.rope_theta, rk.tree);
                }
                const int n_pool_stride = pl.nv_blocks;
                static const bool p2p_qsa_gather = env_flag("B70_TP_QSA_P2P", true);
                // Pipelined micro-batches keep live output slices in d_partial across invocations.
                // Only the flat path owns both IPC phases for the duration of this gather.
                const bool p2p_qsa_ready = tp > 1 && !tree && !partial_override && p2p_qsa_gather && tp_p2p_on &&
                    n_top_pool % 4 == 0 && size_t(n_top_pool) <= allreduce.p2p_gpu_max_elems &&
                    allreduce.p2p_cap >= size_t(prefill_mb_cap) * n_top_pool &&
                    use_p2p_allreduce(r, rk.d_partial, std::min(allreduce.p2p_gpu_max_elems, size_t(M) * n_top_pool));
                static const bool shard_min_set = std::getenv("B70_TP_QSA_SHARD_MIN_BLOCKS") != nullptr;
                static const int host_min_blocks = std::max(1, env_int("B70_TP_QSA_SHARD_MIN_BLOCKS", 6144));
                const int qsa_shard_min_blocks = p2p_qsa_ready && !shard_min_set ? 2048 : host_min_blocks;
                // Staging is allocated only when sharding is enabled and all rank queues are in order.
                const bool shard = h_qsa_top_blocks.data() && !tree && M >= tp * 4 &&
                                   n_pool_stride > n_top_pool && n_pool_stride >= qsa_shard_min_blocks;
                const int m_start = shard ? r * (M / tp) + std::min(r, M % tp) : 0;
                const int rows = shard ? M / tp + (r < M % tp) : M;
                const int row_pos = pos0 + m_start;
                const int q_width = idx_n_head * idx_dim;
                float* idx_q = rk.d_idx_q + size_t(m_start) * q_width;
                const bool shard_q = shard && !rope3d;
                const int q_rows = shard_q ? rows : M;
                float* q_out = shard_q ? idx_q : rk.d_idx_q;
                if (q_rows > 0) {
                    {
                        ScopedProfSink _(pr, l_idx, static_cast<double>(lw.idx_q_proj.nbytes));
                        if (!shard_q || !launch_qsa_idx_q_shard(q, lw.idx_q_proj, rk.d_cur + size_t(m_start) * cfg.n_embd,
                                                                idx_q, q_width, cfg.n_embd, rows, M))
                            launch_gemm(q, lw.idx_q_proj, rk.d_cur, rk.d_idx_q, q_width, cfg.n_embd, M);
                    }
                    {
                        ScopedProfSink _(pr, l_idx, static_cast<double>(q_rows) * q_width * 8.0);
                        launch_head_rmsnorm(q, q_out, lw.idx_q_norm, q_rows, idx_n_head, idx_dim, cfg.rms_eps);
                    }
                    {
                        ScopedProfSink _(pr, l_idx, static_cast<double>(q_rows) * q_width * 8.0);
                        if (shard_q)
                            launch_rope(q, idx_q, rows, idx_n_head, idx_dim, cfg.rope_dim, row_pos + rope_delta,
                                        cfg.rope_theta, true);
                        else rotate(rk.d_idx_q, idx_n_head, idx_dim);
                    }
                }
                int32_t* top_rows = rk.d_top_blocks + static_cast<size_t>(m_start) * n_top_pool;
                {
                    ScopedProfSink _(pr, l_idx, static_cast<double>(rows) * n_pool_stride * idx_dim * 2.0);
                    if (tree) {
                        launch_qsa_score_128_tree(q, rk.d_idx_q, lw.idx_k_pooled, rk.d_idx_tree_pooled, rk.d_idx_scores,
                                                  pos0, kpool, n_top_pool, n_pool_stride, idx_n_head, rk.tree);
                    } else {
                        launch_qsa_score_128(q, idx_q, lw.idx_k_pooled, rk.d_idx_scores,
                                             rows, row_pos, kpool, n_top_pool, n_pool_stride, idx_n_head,
                                             kernel_plan::qsa_plan());
                    }
                }
                {
                    ScopedProfSink _(pr, l_idx, static_cast<double>(rows) * n_pool_stride * 4.0);
                    // Wave-8Y: register-resident radix select (same selected set and order; B70_QSA_FAST=0 or
                    // B70_QSA_TOPK_FAST=0 keeps the legacy kernel).
                    if (::b70::qsa_decode::launch_qsa_topk_fast(q, rk.d_idx_scores, top_rows, tree ? rk.tree.n : rows,
                                                                row_pos, kpool, n_top_pool, n_pool_stride,
                                                                tree ? &rk.tree : nullptr)) {
                    } else if (!tree && m7::qsa::try_launch(q, rk.d_idx_scores, top_rows, rows, row_pos,
                                                               kpool, n_top_pool, n_pool_stride)) {
                        // Flat long rows only. The existing gather remains outside the selector.
                    } else if (tree) {
                        launch_qsa_topk_blocks_tree(q, rk.d_idx_scores, rk.d_top_blocks,
                                                    pos0, kpool, n_top_pool, n_pool_stride, rk.tree);
                    } else {
                        launch_qsa_topk_blocks(q, rk.d_idx_scores, top_rows,
                                               rows, row_pos, kpool, n_top_pool, n_pool_stride);
                    }
                }
                if (shard) {
                    // Top-k leaves dense rows untouched when the chunk crosses the sparse threshold.
                    const int first_sparse = std::max(0, (n_top_pool + 1) * kpool - 1 - pos0);
                    if (p2p_qsa_ready) {
                        const int max_rows = std::max(1, std::min(int(allreduce.p2p_gpu_max_elems / n_top_pool),
                                                                 int(allreduce.p2p_cap / n_top_pool)));
                        for (int first = first_sparse; first < M; first += max_rows) {
                            const int strip_rows = std::min(M - first, max_rows);
                            const int begin = std::max(first, m_start);
                            const int end = std::min(first + strip_rows, m_start + rows);
                            if (begin < end) {
                                auto* local = reinterpret_cast<int32_t*>(rk.d_partial) + size_t(begin - first) * n_top_pool;
                                q.memcpy(local, rk.d_top_blocks + size_t(begin) * n_top_pool,
                                         size_t(end - begin) * n_top_pool * sizeof(int32_t));
                            }
                            auto gather = [&](const float* const* srcs, float*) {
                                return launch_tp_p2p_qsa_allgather(q, tp, srcs, rk.d_top_blocks + size_t(first) * n_top_pool,
                                                                 first, strip_rows, n_top_pool, M);
                            };
                            allreduce.allreduce_p2p_rank_custom(r, q, rk.p2p_partial.phase, size_t(strip_rows) * n_top_pool,
                                                               [] {}, gather);
                            rk.p2p_partial.flip();
                            rk.d_partial = rk.p2p_partial.cur();
                        }
                    } else {
                        const int first_owned = std::max(m_start, first_sparse);
                        const int end_owned = m_start + rows;
                        if (first_owned < end_owned) {
                            const size_t off = static_cast<size_t>(first_owned) * n_top_pool;
                            const size_t n = static_cast<size_t>(end_owned - first_owned) * n_top_pool;
                            q.memcpy(h_qsa_top_blocks.data() + off, rk.d_top_blocks + off, n * sizeof(int32_t));
                            q.wait_and_throw();
                        }
                        allreduce.barrier.arrive("Qwen4: peer aborted gathering QSA top blocks");
                        const size_t off = static_cast<size_t>(first_sparse) * n_top_pool;
                        const size_t n = static_cast<size_t>(M - first_sparse) * n_top_pool;
                        q.memcpy(rk.d_top_blocks + off, h_qsa_top_blocks.data() + off, n * sizeof(int32_t));
                        q.wait_and_throw();
                        allreduce.barrier.arrive("Qwen4: peer aborted before QSA staging reuse");
                    }
                }
            }
        }

        // The indexer uses generic XMX scratch; the XeBit rotation is in a separate pool.
        const bool xe_reuse = cur_pack == CurPack::xebit_rotated;
        const bool q_reuse = !run_indexer && can_reuse_cur(cur_pack, lw.wq.type);
        static const bool esimd_qkv_on = env_flag("B70_ESIMD_DECODE", true);
        const int Md = ::b70::dispatch_m(M);  // Wave-8B VerifyScope: kernel-family selection only
        const bool can_fuse_qkv_bf16_esimd = (!kv_only) && esimd_qkv_on && (M >= 1) && (Md <= 4) &&
            (lw.wq.type == GGML_BF16) && (lw.wk.type == GGML_BF16) && (lw.wv.type == GGML_BF16) &&
            ((cfg.n_embd % 64) == 0);
        const bool can_fuse_qkv_xmx = (!kv_only) && (Md >= 8) &&
            (lw.wq.type == lw.wk.type) && (lw.wq.type == lw.wv.type) &&
            ((lw.wq.type == GGML_Q8_0_P && (cfg.n_embd % 64 == 0)) ||
             (lw.wq.type == GGML_Q8_0   && (cfg.n_embd % 32 == 0)) ||
             (lw.wq.type == GGML_BF16   && (cfg.n_embd % 32 == 0)) ||
             (lw.wq.raw_q5_k() && lw.wk.raw_q5_k() && lw.wv.raw_q5_k() && cfg.n_embd % 256 == 0));
        // At M=8 the original path can fuse Q/K/V. Only split that launch
        // when all three physical shards and destinations pass Carbon's checks.
        auto q8p_surface = [&](const DenseWeight& w, float* out, int n) {
            return w.N == n && w.K == cfg.n_embd && q8p_dpas::can_launch_q8p_dpas_m8(
                q, w.type, w.ptr, rk.d_cur, out, n, cfg.n_embd, M);
        };
        const bool split_q8p = can_fuse_qkv_xmx && lw.wq.type == GGML_Q8_0_P && use_q8p_m8(M, wide) &&
            q8p_surface(lw.wq, rk.d_qfull, 2 * q_dim_loc) && q8p_surface(lw.wk, rk.d_k, kv_dim_loc) &&
            q8p_surface(lw.wv, rk.d_v, kv_dim_loc);
#ifndef B70_XE_LPG
        const bool wide_q8_qkv = !kv_only && !run_indexer && use_wide_gguf_ops(q, M, wide) && wide_q8_scratch(q) &&
            wide_q8_weight(lw.wq, 2 * q_dim_loc, 2048) && wide_q8_weight(lw.wk, kv_dim_loc, 2048) &&
            wide_q8_weight(lw.wv, kv_dim_loc, 2048);
        // Wave-40: Q, K and V of a multi-slot verify step in one launch.
        const bool wv_qkv = !kv_only && !run_indexer && wide_verify_xmx_base(q, M, wide) && 2 * q_dim_loc == 8192 && kv_dim_loc == 512 &&
            cfg.n_embd == 2048 && aligned_hc(rk.d_cur) && aligned_hc(rk.d_qfull) && aligned_hc(rk.d_k) && aligned_hc(rk.d_v);
        const bool wv_xb_qkv = wv_qkv && qwen4_wvxmx::xb_enabled() && wide_xb_weight(lw.wq, 8192, 2048) &&
            wide_xb_weight(lw.wk, 512, 2048) && wide_xb_weight(lw.wv, 512, 2048) && xb_rotation_ok(lw.wq.ptr, 2048) &&
            xb_rotation_same(lw.wq.ptr, lw.wk.ptr, 2048) && xb_rotation_same(lw.wq.ptr, lw.wv.ptr, 2048);
        const bool wv_q8_qkv = wv_qkv && !wv_xb_qkv && qwen4_wvxmx::q8_enabled() && wide_q8_weight(lw.wq, 8192, 2048) &&
            wide_q8_weight(lw.wk, 512, 2048) && wide_q8_weight(lw.wv, 512, 2048) && aligned_hc(wide_q8_plane_64(q));
        if (wv_xb_qkv) {
            namespace xw = qwen4_wide::xmx_wide;
            ScopedProfSink _(pr, l_qkv, static_cast<double>(lw.wq.nbytes + lw.wk.nbytes + lw.wv.nbytes));
            const auto* p = wide_verify_rotation(q, lw.wq, rk.d_cur, M, cur_pack == CurPack::wide_rot_f16 && wide_rot_consumer(lw.wq));
            qwen4_wvxmx::launch_xb_dense_verify<2048>(q, {xw::XbW::of(lw.wq.ptr, 8192, 2048), xw::XbW::of(lw.wk.ptr, 512, 2048),
                                                          xw::XbW::of(lw.wv.ptr, 512, 2048)}, {rk.d_qfull, rk.d_k, rk.d_v}, p, M);
        } else if (wv_q8_qkv) {
            namespace xw = qwen4_wide::xmx_wide;
            ScopedProfSink _(pr, l_qkv, static_cast<double>(lw.wq.nbytes + lw.wk.nbytes + lw.wv.nbytes));
            const auto* p = wide_verify_plane(q, rk.d_cur, M, 2048, cur_pack == CurPack::wide_fp16);
            qwen4_wvxmx::launch_q8_dense_verify<2048>(q, {xw::Q8W{lw.wq.ptr, 8192}, xw::Q8W{lw.wk.ptr, 512}, xw::Q8W{lw.wv.ptr, 512}},
                                                      {rk.d_qfull, rk.d_k, rk.d_v}, p, M);
        } else if (wide_q8_qkv) {
            namespace xw = qwen4_wide::xmx_wide;
            ScopedProfSink _(pr, l_qkv, static_cast<double>(lw.wq.nbytes + lw.wk.nbytes + lw.wv.nbytes));
            const auto* p = wide_q8_input(q, rk.d_cur, nullptr, M, 2048, cur_pack == CurPack::wide_fp16);
            xw::launch_q8_dense<2, 2048>(q, {xw::Q8W{lw.wq.ptr, lw.wq.N}, xw::Q8W{lw.wk.ptr, lw.wk.N}, xw::Q8W{lw.wv.ptr, lw.wv.N}},
                                         {rk.d_qfull, rk.d_k, rk.d_v}, p, M);
        } else if (const sycl::half* p = !kv_only &&
                       q8p_prefill_ok(q, rk.tree_active, lw.wq, rk.d_cur, rk.d_qfull, 2 * q_dim_loc, cfg.n_embd, M, wide) &&
                       q8p_prefill_ok(q, rk.tree_active, lw.wk, rk.d_cur, rk.d_k, kv_dim_loc, cfg.n_embd, M, wide) &&
                       q8p_prefill_ok(q, rk.tree_active, lw.wv, rk.d_cur, rk.d_v, kv_dim_loc, cfg.n_embd, M, wide)
                       ? q8p_prefill_plane(q, rk.d_cur, M, cfg.n_embd, q_reuse) : nullptr) {
            ScopedProfSink _(pr, l_qkv, static_cast<double>(lw.wq.nbytes + lw.wk.nbytes + lw.wv.nbytes));
            const Q8pRows a = q8p_int8_ok(2 * q_dim_loc, cfg.n_embd, M) && q8p_int8_ok(kv_dim_loc, cfg.n_embd, M)
                              ? q8p_int8_plane(q, p, M, cfg.n_embd) : Q8pRows{};
            q8p_project(q, lw.wq, p, a, rk.d_qfull, M);
            q8p_project(q, lw.wk, p, a, rk.d_k, M);
            q8p_project(q, lw.wv, p, a, rk.d_v, M);
        } else if (cur_pack == CurPack::none &&
                   (kv_only || q5k_prefill_ok(q, rk.tree_active, lw.wq, rk.d_cur, rk.d_qfull, 2 * q_dim_loc, cfg.n_embd, M, wide)) &&
                   q5k_prefill_ok(q, rk.tree_active, lw.wk, rk.d_cur, rk.d_k, kv_dim_loc, cfg.n_embd, M, wide) &&
                   q5k_prefill_ok(q, rk.tree_active, lw.wv, rk.d_cur, rk.d_v, kv_dim_loc, cfg.n_embd, M, wide)) {
            const auto project = [&](const DenseWeight& w, float* out, int n) {
                ScopedProfSink _(pr, l_qkv, static_cast<double>(w.nbytes));
                if (!try_q5k_prefill(q, rk.tree_active, w, rk.d_cur, out, n, cfg.n_embd, M, wide))
                    launch_gemm(q, w, rk.d_cur, out, n, cfg.n_embd, M);
            };
            if (!kv_only) project(lw.wq, rk.d_qfull, 2 * q_dim_loc);
            project(lw.wk, rk.d_k, kv_dim_loc);
            project(lw.wv, rk.d_v, kv_dim_loc);
        } else
#endif
        if (can_fuse_qkv_bf16_esimd) {
            ScopedProfSink _(pr, l_qkv, static_cast<double>(lw.wq.nbytes + lw.wk.nbytes + lw.wv.nbytes));
            launch_qkv_bf16_esimd(q, lw.wq.ptr, lw.wk.ptr, lw.wv.ptr,
                                  rk.d_cur, rk.d_qfull, rk.d_k, rk.d_v,
                                  2 * q_dim_loc, kv_dim_loc, cfg.n_embd, M, kernel_plan::gemv_runtime_plan());
        } else if (can_fuse_qkv_xmx && !split_q8p) {
            ScopedProfSink _(pr, l_qkv, static_cast<double>(lw.wq.nbytes + lw.wk.nbytes + lw.wv.nbytes));
            launch_qkv_xmx_shared(q, lw.wq.type, lw.wq.ptr, lw.wk.ptr, lw.wv.ptr,
                                  rk.d_cur, rk.d_qfull, rk.d_k, rk.d_v,
                                  2 * q_dim_loc, kv_dim_loc, cfg.n_embd, M, q_reuse, !wide,
                                  kernel_plan::gemv_runtime_plan());
        } else if (lw.wq.type == GGML_XEBIT4 && lw.wk.type == GGML_XEBIT4 && lw.wv.type == GGML_XEBIT4) {
            const bool can_fuse_xebit4_qkv = !kv_only && Md <= 6 && (2 * q_dim_loc) % 32 == 0 &&
                kv_dim_loc % 32 == 0 && cfg.n_embd % 64 == 0;
            float* rot = (tp > 1 && can_fuse_xebit4_qkv) ? nullptr : dpas_m8_rotation(q, M, cfg.n_embd, wide,
                {{lw.wq, 2 * q_dim_loc}, {lw.wk, kv_dim_loc}, {lw.wv, kv_dim_loc}}, nullptr, false);
            bool rot_ready = xe_reuse && Md < 8;
            if (!rot && can_fuse_xebit4_qkv) {
                ScopedProfSink _(pr, l_qkv, static_cast<double>(lw.wq.nbytes + lw.wk.nbytes + lw.wv.nbytes));
#ifndef B70_XE_LPG
                if (!wide && xb_shape(lw.wq, 2 * q_dim_loc, cfg.n_embd) && xb_shape(lw.wk, kv_dim_loc, cfg.n_embd) &&
                    xb_shape(lw.wv, kv_dim_loc, cfg.n_embd) &&
                    qwen4_m8::try_qsa_qkv(q, lw.wq.ptr, rk.d_qfull, 2 * q_dim_loc, lw.wk.ptr, rk.d_k, kv_dim_loc,
                                          lw.wv.ptr, rk.d_v, kv_dim_loc, rk.d_cur, cfg.n_embd, M, xe_reuse)) {
                } else if (wide_verify_xb(q, M, wide) && 2 * q_dim_loc == 8192 && kv_dim_loc == 512 && cfg.n_embd == 2048 &&
                           xb_shape(lw.wq, 8192, 2048) && xb_shape(lw.wk, 512, 2048) && xb_shape(lw.wv, 512, 2048) &&
                           qwen4_wvx::launch_qsa_qkv(q, lw.wq.ptr, rk.d_qfull, lw.wk.ptr, rk.d_k, lw.wv.ptr, rk.d_v,
                                                     qwen4_m8::rotated_cur(q, lw.wq.ptr, rk.d_cur, 2048, M, xe_reuse), M)) {
                } else
#endif
                launch_xebit4_qkv_gemv_esimd(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(),
                    lw.wq.ptr, rk.d_qfull, 2 * q_dim_loc,
                    lw.wk.ptr, rk.d_k, kv_dim_loc,
                    lw.wv.ptr, rk.d_v, kv_dim_loc,
                    rk.d_cur, cfg.n_embd, M, /*reuse_rot=*/xe_reuse);
#ifndef B70_XE_LPG
            } else if (!kv_only && M <= 32 && use_wide_fast_ops(q, M, wide) && xe_reuse &&
                       wide_xb_weight(lw.wq, 2 * q_dim_loc, 2048) && wide_xb_weight(lw.wk, kv_dim_loc, 2048) &&
                       wide_xb_weight(lw.wv, kv_dim_loc, 2048)) {
                namespace xw = qwen4_wide::xmx_wide;
                ScopedProfSink _(pr, l_qkv, static_cast<double>(lw.wq.nbytes + lw.wk.nbytes + lw.wv.nbytes));
                const auto* p = wide_xb_rotation(q, lw.wq, rk.d_cur, M, true);
                xw::launch_xb_dense<2, 2048>(q, {xw::XbW::of(lw.wq.ptr, 2 * q_dim_loc, 2048),
                                                 xw::XbW::of(lw.wk.ptr, kv_dim_loc, 2048),
                                                 xw::XbW::of(lw.wv.ptr, kv_dim_loc, 2048)},
                                             {rk.d_qfull, rk.d_k, rk.d_v}, p, M);
            } else if (const XbRows a = !kv_only &&
                           xb_prefill_ok(q, rk.tree_active, lw.wq, rk.d_qfull, 2 * q_dim_loc, cfg.n_embd, M, wide) &&
                           xb_prefill_ok(q, rk.tree_active, lw.wk, rk.d_k, kv_dim_loc, cfg.n_embd, M, wide) &&
                           xb_prefill_ok(q, rk.tree_active, lw.wv, rk.d_v, kv_dim_loc, cfg.n_embd, M, wide) &&
                           xb_rotation_same(lw.wq.ptr, lw.wk.ptr, cfg.n_embd) &&
                           xb_rotation_same(lw.wq.ptr, lw.wv.ptr, cfg.n_embd)
                           ? xb_rows(q, cfg.n_embd, M) : XbRows{}; a.x) {
                ScopedProfSink _(pr, l_qkv, static_cast<double>(lw.wq.nbytes + lw.wk.nbytes + lw.wv.nbytes));
                xb_quantize_cur(q, lw.wq, rk.d_cur, a, M, xe_reuse);
                xb_project(q, lw.wq, a, rk.d_qfull, M);
                xb_project(q, lw.wk, a, rk.d_k, M);
                xb_project(q, lw.wv, a, rk.d_v, M);
#endif
            } else {
                if (!kv_only) {
                    ScopedProfSink _(pr, l_qkv, static_cast<double>(lw.wq.nbytes));
                    launch_cur_projection(q, lw.wq, rk.d_cur, rk.d_qfull, 2 * q_dim_loc, cfg.n_embd, M, wide, xe_reuse, rot, rot_ready);
                }
                {
                    ScopedProfSink _(pr, l_qkv, static_cast<double>(lw.wk.nbytes));
                    launch_cur_projection(q, lw.wk, rk.d_cur, rk.d_k, kv_dim_loc, cfg.n_embd, M, wide, (!kv_only || xe_reuse), rot, rot_ready);
                }
                {
                    ScopedProfSink _(pr, l_qkv, static_cast<double>(lw.wv.nbytes));
                    launch_cur_projection(q, lw.wv, rk.d_cur, rk.d_v, kv_dim_loc, cfg.n_embd, M, wide, true, rot, rot_ready);
                }
            }
        } else if (!kv_only && q8p_qkv_grouped_enabled && use_q8p_m8(M, wide) &&
                   lw.wq.type == GGML_Q8_0_P && lw.wk.type == GGML_Q8_0_P && lw.wv.type == GGML_Q8_0_P &&
                   lw.wq.N == 2 * q_dim_loc && lw.wk.N == kv_dim_loc && lw.wv.N == kv_dim_loc &&
                   lw.wq.K == cfg.n_embd && lw.wk.K == cfg.n_embd && lw.wv.K == cfg.n_embd &&
                   q8p_qkv_grouped::can_launch_q8p_qkv_grouped_m8(
                       q, lw.wq.type, lw.wq.ptr, rk.d_qfull, 2 * q_dim_loc,
                       lw.wk.type, lw.wk.ptr, rk.d_k, kv_dim_loc,
                       lw.wv.type, lw.wv.ptr, rk.d_v, kv_dim_loc,
                       rk.d_cur, cfg.n_embd, M)) {
            ScopedProfSink _(pr, l_qkv, static_cast<double>(lw.wq.nbytes + lw.wk.nbytes + lw.wv.nbytes));
            q8p_qkv_grouped::launch_q8p_qkv_grouped_m8(
                q, lw.wq.type, lw.wq.ptr, rk.d_qfull, 2 * q_dim_loc,
                lw.wk.type, lw.wk.ptr, rk.d_k, kv_dim_loc,
                lw.wv.type, lw.wv.ptr, rk.d_v, kv_dim_loc,
                rk.d_cur, cfg.n_embd, M, ::b70::prof_emit);
        } else {
            if (!kv_only) {
                ScopedProfSink _(pr, l_qkv, static_cast<double>(lw.wq.nbytes));
                launch_q8p_or_normed(q, lw.wq, rk.d_cur, rk.d_qfull, 2 * q_dim_loc, cfg.n_embd, M, wide, q_reuse);
            }
            {
                ScopedProfSink _(pr, l_qkv, static_cast<double>(lw.wk.nbytes));
                const bool reuse = kv_only ? (q_reuse && lw.wq.type == lw.wk.type)
                                           : lw.wq.leaves_reusable_input_for(lw.wk);
                launch_q8p_or_normed(q, lw.wk, rk.d_cur, rk.d_k, kv_dim_loc, cfg.n_embd, M, wide, reuse);
            }
            {
                ScopedProfSink _(pr, l_qkv, static_cast<double>(lw.wv.nbytes));
                launch_q8p_or_normed(q, lw.wv, rk.d_cur, rk.d_v, kv_dim_loc, cfg.n_embd, M, wide,
                                        lw.wk.leaves_reusable_input_for(lw.wv));
            }
        }

        const bool fuse_qsa_pre = !wide && !rope3d && rope_delta == 0 && cfg.head_dim == 256 && cfg.rope_dim == 64;
        // Wave-8E: Q8_0 KV gets the same single-launch fused prep as FP16 (B70_QSA_Q8_FUSE=0 -> 4-launch path).
        static const bool qsa_q8_fuse_on = env_flag("B70_QSA_Q8_FUSE", true);
        const bool fuse_qsa_pre_q8 = fuse_qsa_pre && q8_kv && qsa_q8_fuse_on;
        const bool fuse_qsa_pre_qkv = fuse_qsa_pre && !q8_kv;
        // Use this layer's KV width, including the replicated TP-local blk.40.
        const size_t kv_base = static_cast<size_t>(target.slot) * slot_ctx * kv_dim_loc;
        auto* k_f16 = q8_kv ? nullptr : lw.k_f16 + kv_base;
        auto* v_f16 = q8_kv ? nullptr : lw.v_f16 + kv_base;
        auto* k_q8 = q8_kv ? lw.k_q8 + kv_base : nullptr;
        auto* v_q8 = q8_kv ? lw.v_q8 + kv_base : nullptr;
        auto* k_sc = q8_kv ? lw.k_sc + kv_base / 32 : nullptr;
        auto* v_sc = q8_kv ? lw.v_sc + kv_base / 32 : nullptr;
        const bool slot_qsa = wide && wide_spec_layout();
        // A slot's rows have consecutive logical positions. Reuse serial decode's
        // RoPE, KV layout and split-softmax arithmetic on that contiguous span.
        const auto for_slot_spans = [&](auto&& fn) {
            const auto* slots = h_slot_stage[r].data();
            const auto* positions = h_pos_stage[r].data();
            for_each_wide_ring(slots, positions, M, [&](const auto& span) {
                const size_t base = static_cast<size_t>(slots[span.first]) * slot_ctx * kv_dim_loc;
                fn(span.first, span.rows, positions[span.first], base);
            });
        };
        if (slot_qsa) {
            ScopedProfSink _(pr, l_rope, static_cast<double>(M) * (4.0 * q_dim_loc * 4.0 + kv_dim_loc * 12.0));
            for_slot_spans([&](int first, int rows, int pos, size_t base) {
                const size_t qo = static_cast<size_t>(first) * q_dim_loc;
                float* k = rk.d_k + static_cast<size_t>(first) * kv_dim_loc;
                const float* v = rk.d_v + static_cast<size_t>(first) * kv_dim_loc;
                if (!q8_kv) {
                    if (kv_only)
                        launch_qsa_norm_rope_kv_write_f16(q, k, v, lw.k_norm, lw.k_f16 + base, lw.v_f16 + base,
                                                          rows, kv_loc, pos, cfg.rms_eps, cfg.rope_theta);
                    else
                        launch_qsa_prep_qkv_f16(q, rk.d_qfull + 2 * qo, lw.q_norm, rk.d_q + qo, rk.d_qgate + qo,
                                                k, v, lw.k_norm, lw.k_f16 + base, lw.v_f16 + base, rows,
                                                h_loc, kv_loc, pos, cfg.rms_eps, cfg.rope_theta);
                } else if (qsa_q8_fuse_on) {
                    if (kv_only)
                        launch_qsa_norm_rope_kv_write_q8(q, k, v, lw.k_norm, lw.k_q8 + base, lw.k_sc + base / 32,
                                                         lw.v_q8 + base, lw.v_sc + base / 32, rows, kv_loc, pos,
                                                         cfg.rms_eps, cfg.rope_theta);
                    else
                        launch_qsa_prep_qkv_q8(q, rk.d_qfull + 2 * qo, lw.q_norm, rk.d_q + qo, rk.d_qgate + qo,
                                               k, v, lw.k_norm, lw.k_q8 + base, lw.k_sc + base / 32,
                                               lw.v_q8 + base, lw.v_sc + base / 32, rows, h_loc, kv_loc, pos,
                                               cfg.rms_eps, cfg.rope_theta);
                } else {
                    if (!kv_only)
                        launch_qsa_split_norm_rope_q(q, rk.d_qfull + 2 * qo, lw.q_norm, rk.d_q + qo, rk.d_qgate + qo,
                                                     rows, h_loc, pos, cfg.rms_eps, cfg.rope_theta);
                    if (lw.k_norm) launch_head_rmsnorm(q, k, lw.k_norm, rows, kv_loc, cfg.head_dim, cfg.rms_eps);
                    launch_rope(q, k, rows, kv_loc, cfg.head_dim, cfg.rope_dim, pos, cfg.rope_theta, true);
                    launch_kv_write_q8(q, k, v, lw.k_q8 + base, lw.k_sc + base / 32, lw.v_q8 + base,
                                       lw.v_sc + base / 32, rows, pos, kv_loc, cfg.head_dim);
                }
            });
            if (kv_only) return;
        } else if (kv_only) {
            if (!q8_kv) {
                if (fuse_qsa_pre) {
                    ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 12.0);
                    launch_qsa_norm_rope_kv_write_f16(q, rk.d_k, rk.d_v, lw.k_norm, k_f16, v_f16,
                                                      M, kv_loc, pos0, cfg.rms_eps, cfg.rope_theta);
                } else {
                    if (lw.k_norm) {
                        ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 8.0);
                        launch_head_rmsnorm(q, rk.d_k, lw.k_norm, M, kv_loc, cfg.head_dim, cfg.rms_eps);
                    }
                    {
                        ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 8.0);
                        rotate(rk.d_k, kv_loc, cfg.head_dim);
                    }
                    {
                        ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 12.0);
                        launch_kv_write_f16(q, rk.d_k, rk.d_v, k_f16, v_f16, M, pos0, kv_loc, cfg.head_dim);
                    }
                }
            } else if (fuse_qsa_pre_q8) {
                ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 10.0);
                launch_qsa_norm_rope_kv_write_q8(q, rk.d_k, rk.d_v, lw.k_norm, k_q8, k_sc, v_q8, v_sc,
                                                 M, kv_loc, pos0, cfg.rms_eps, cfg.rope_theta);
            } else {
                if (lw.k_norm) {
                    ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 8.0);
                    launch_head_rmsnorm(q, rk.d_k, lw.k_norm, M, kv_loc, cfg.head_dim, cfg.rms_eps);
                }
                {
                    ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 8.0);
                    rotate(rk.d_k, kv_loc, cfg.head_dim);
                }
                {
                    ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 10.0);
                    launch_kv_write_q8(q, rk.d_k, rk.d_v, k_q8, k_sc, v_q8, v_sc, M, pos0, kv_loc, cfg.head_dim);
                }
            }
            return;
        } else if (fuse_qsa_pre_qkv) {
            ScopedProfSink _(pr, l_rope, static_cast<double>(M) * (4.0 * q_dim_loc * 4.0 + kv_dim_loc * 12.0));
            launch_qsa_prep_qkv_f16(q, rk.d_qfull, lw.q_norm, rk.d_q, rk.d_qgate,
                                    rk.d_k, rk.d_v, lw.k_norm, k_f16, v_f16,
                                    M, h_loc, kv_loc, pos0, cfg.rms_eps, cfg.rope_theta, rope_map);
        } else if (fuse_qsa_pre_q8) {
            ScopedProfSink _(pr, l_rope, static_cast<double>(M) * (4.0 * q_dim_loc * 4.0 + kv_dim_loc * 10.0));
            launch_qsa_prep_qkv_q8(q, rk.d_qfull, lw.q_norm, rk.d_q, rk.d_qgate,
                                   rk.d_k, rk.d_v, lw.k_norm, k_q8, k_sc, v_q8, v_sc,
                                   M, h_loc, kv_loc, pos0, cfg.rms_eps, cfg.rope_theta, rope_map);
        } else if (fuse_qsa_pre) {
            ScopedProfSink _(pr, l_rope, static_cast<double>(M) * 4.0 * q_dim_loc * 4.0);
            launch_qsa_split_norm_rope_q(q, rk.d_qfull, lw.q_norm, rk.d_q, rk.d_qgate,
                                         M, h_loc, pos0, cfg.rms_eps, cfg.rope_theta, rope_map);
        } else {
            {
                ScopedProfSink _(pr, l_qkv, static_cast<double>(M) * 4.0 * q_dim_loc * 4.0);
                launch_split_q_gate(q, rk.d_qfull, rk.d_q, rk.d_qgate, M, h_loc, cfg.head_dim);
            }
            if (lw.q_norm) {
                ScopedProfSink _(pr, l_rope, static_cast<double>(M) * q_dim_loc * 8.0);
                launch_head_rmsnorm(q, rk.d_q, lw.q_norm, M, h_loc, cfg.head_dim, cfg.rms_eps);
            }
            if (wide) {
                if (lw.k_norm) {
                    ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 8.0);
                    launch_head_rmsnorm(q, rk.d_k, lw.k_norm, M, kv_loc, cfg.head_dim, cfg.rms_eps);
                }
                {
                    ScopedProfSink _(pr, l_rope, static_cast<double>(M) * q_dim_loc * 8.0);
                    launch_rope_wide(q, rk.d_q, M, h_loc, cfg.head_dim, cfg.rope_dim, rk.d_pos, cfg.rope_theta, true, nullptr);
                }
                {
                    ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 8.0);
                    launch_rope_wide(q, rk.d_k, M, kv_loc, cfg.head_dim, cfg.rope_dim, rk.d_pos, cfg.rope_theta, true, nullptr);
                }
            } else {
                {
                    ScopedProfSink _(pr, l_rope, static_cast<double>(M) * q_dim_loc * 8.0);
                    rotate(rk.d_q, h_loc, cfg.head_dim);
                }
            }
        }

        const double avg_ctx = do_sparse
            ? static_cast<double>(top_k + kpool)
            : (wide ? (static_cast<double>(pos0) + 1.0)
                    : (static_cast<double>(pos0) + 0.5 * static_cast<double>(M + 1)));
        const double kv_elem_bytes = q8_kv ? 1.0625 : 2.0;
        const double attn_kv_bytes = static_cast<double>(M) * 2.0 * avg_ctx * static_cast<double>(kv_dim_loc) * kv_elem_bytes;

        if (slot_qsa) {
            // d_qfull is now free as split/merge scratch for every span. All
            // prep launches above precede this reuse on the same in-order queue.
            ScopedProfSink _(pr, l_attn, attn_kv_bytes);
            auto attend = [&]<bool Q8>(int first, int rows, int pos, size_t base) {
                auto* k16 = Q8 ? nullptr : lw.k_f16 + base;
                auto* v16 = Q8 ? nullptr : lw.v_f16 + base;
                auto* k8 = Q8 ? lw.k_q8 + base : nullptr;
                auto* v8 = Q8 ? lw.v_q8 + base : nullptr;
                auto* ksc = Q8 ? lw.k_sc + base / 32 : nullptr;
                auto* vsc = Q8 ? lw.v_sc + base / 32 : nullptr;
                const float* query = rk.d_q + static_cast<size_t>(first) * q_dim_loc;
                float* out = rk.d_attn + static_cast<size_t>(first) * q_dim_loc;
                if (::b70::qsa_decode::launch_qsa_decode_attn<Q8>(q, query, k16, v16, k8, ksc, v8, vsc,
                        nullptr, out, rk.d_qfull, rk.qfull_scratch_floats, rows, pos, kpool, n_top_pool,
                        h_loc, kv_loc, attn_scale)) return;
                for (int j = 0; j < rows; ++j) {
                    const size_t off = static_cast<size_t>(j) * q_dim_loc;
                    launch_gqa_attn_impl<Q8>(q, query + off, k16, v16, k8, ksc, v8, vsc, out + off, 1,
                                             pos + j, h_loc, kv_loc, cfg.head_dim, attn_scale, 0,
                                             rk.d_qfull, rk.qfull_scratch_floats, nullptr, kernel_plan::ops_dispatch_plan<Q8>());
                }
            };
            // Wave-42: every slot's rows in one split and one merge launch.
            auto attend_all = [&]<bool Q8>() {
                if (!wide_qsa_splitk || quality_mode == QualityMode::Lossless || !q.is_in_order() ||
                    cfg.head_dim != qwen4_wide::kHeadDim || M < 1 || M > MAX_WIDE_SLOTS || M > prefill_mb_cap || kv_loc <= 0) return false;
                int max_span_rows = 0;
                for_slot_spans([&](int, int rows, int, size_t) {
                    max_span_rows = std::max(max_span_rows, rows);
                });
                if (max_span_rows < 2) return false;
                const int32_t* positions = h_pos_stage[r].data();
                const int max_pos = *std::max_element(positions, positions + M);
                if (max_pos < 0 || max_pos >= slot_ctx) return false;
                const int max_len = max_pos + 1;
                qwen4_wide::fast::Args a{};
                a.query = rk.d_q;
                a.k = Q8 ? static_cast<const void*>(lw.k_q8) : lw.k_f16;
                a.v = Q8 ? static_cast<const void*>(lw.v_q8) : lw.v_f16;
                a.k_sc = Q8 ? lw.k_sc : nullptr;
                a.v_sc = Q8 ? lw.v_sc : nullptr;
                a.slot_ctx = slot_ctx;
                a.kv_heads = kv_loc;
                a.splits = qwen4_wide::fast::verify_splits(M, kv_loc, max_len);
                a.scale = attn_scale;
                a.out = rk.d_attn;
                return qwen4_wide::fast::try_launch_verify<Q8>(q, M, h_loc, a, h_slot_stage[r].data(), positions,
                                                              rk.d_qfull, rk.qfull_scratch_floats, wide_slots);
            };
            if (!(q8_kv ? attend_all.template operator()<true>() : attend_all.template operator()<false>()))
                for_slot_spans([&](int first, int rows, int pos, size_t base) {
                    if (q8_kv) attend.template operator()<true>(first, rows, pos, base);
                    else attend.template operator()<false>(first, rows, pos, base);
                });
        } else if (wide) {
            {
                ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * (q8_kv ? 10.0 : 12.0));
                if (q8_kv)
                    launch_qsa_kv_write_wide<true>(q, rk.d_k, rk.d_v, nullptr, nullptr,
                                                   lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                                                   M, rk.d_slots, rk.d_pos, slot_ctx, kv_loc, cfg.head_dim);
                else
                    launch_qsa_kv_write_wide<false>(q, rk.d_k, rk.d_v, lw.k_f16, lw.v_f16,
                                                    nullptr, nullptr, nullptr, nullptr,
                                                    M, rk.d_slots, rk.d_pos, slot_ctx, kv_loc, cfg.head_dim);
            }
            ScopedProfSink _(pr, l_attn, attn_kv_bytes);
            // Match the rank's d_q/d_attn head capacity, including replicated MTP.
            // Speculative slot spans are handled above. Check live O mode every call.
            const int head_cap = tp_local_mtp ? cfg.n_heads : h_local;
            int splits = 1;
            if (wide_qsa_splitk && quality_mode != QualityMode::Lossless && q.is_in_order() &&
                cfg.head_dim == qwen4_wide::kHeadDim && M > 0 && M <= wide_slots && M <= prefill_mb_cap &&
                h_loc <= head_cap && kv_loc > 0 && (h_loc == 8 * kv_loc || h_loc == 4 * kv_loc))
                splits = qwen4_wide::split_count(M, h_loc, kv_loc, rk.wide_max_len);
            if (splits > 1) {
                if (!rk.d_wide_qsa_part)
                    rk.d_wide_qsa_part = devs[r].alloc_dev<float>(qwen4_wide::partial_floats(wide_slots, head_cap));
                const qwen4_wide::WideQsaArgs args{
                    rk.d_q, lw.k_f16, lw.v_f16, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                    rk.d_slots, rk.d_pos, slot_ctx, kv_loc, splits, attn_scale, rk.d_wide_qsa_part};
                if (q8_kv) qwen4_wide::launch_split_qsa<true>(q, M, h_loc, args, rk.d_attn);
                else       qwen4_wide::launch_split_qsa<false>(q, M, h_loc, args, rk.d_attn);
            } else if (q8_kv) {
                launch_qsa_attn_wide<true>(q, rk.d_q, nullptr, nullptr,
                                           lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                                           rk.d_attn, M, rk.d_slots, rk.d_pos, slot_ctx,
                                           h_loc, kv_loc, attn_scale, kernel_plan::ops_dispatch_plan<true>());
            } else {
                launch_qsa_attn_wide<false>(q, rk.d_q, lw.k_f16, lw.v_f16,
                                            nullptr, nullptr, nullptr, nullptr,
                                            rk.d_attn, M, rk.d_slots, rk.d_pos, slot_ctx,
                                            h_loc, kv_loc, attn_scale, kernel_plan::ops_dispatch_plan<false>());
            }
        } else if (!q8_kv) {
            if (!fuse_qsa_pre_qkv) {
                if (lw.k_norm) {
                    ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 8.0);
                    launch_head_rmsnorm(q, rk.d_k, lw.k_norm, M, kv_loc, cfg.head_dim, cfg.rms_eps);
                }
                {
                    ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 8.0);
                    rotate(rk.d_k, kv_loc, cfg.head_dim);
                }
                {
                    ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 12.0);
                    launch_kv_write_f16(q, rk.d_k, rk.d_v, k_f16, v_f16, M, pos0, kv_loc, cfg.head_dim);
                }
            }
            {
                ScopedProfSink _(pr, l_attn, attn_kv_bytes);
                // Wave-8Y: tiled QSA decode / verify attention (B70_QSA_FAST, default on). Each row takes the path its
                // own position selects with the legacy M = 1 arithmetic; it returns false (legacy below) when it
                // does not apply.
                // The fast kernels hard-code kHD-wide heads; any other head_dim takes the legacy path.
                const bool qsa_fast = (cfg.head_dim == ::b70::qsa_decode::kHD) && ::b70::qsa_decode::launch_qsa_decode_attn<false>(
                    q, rk.d_q, k_f16, v_f16, nullptr, nullptr, nullptr, nullptr,
                    do_sparse ? rk.d_top_blocks : nullptr, rk.d_attn, rk.d_qfull, rk.qfull_scratch_floats,
                    M, pos0, kpool, n_top_pool, h_loc, kv_loc, attn_scale, tree ? &rk.tree : nullptr);
                if (qsa_fast) {
                } else if (tree && do_sparse) {
                    launch_qsa_sparse_attn_256<false, true>(q, rk.d_q, k_f16, v_f16, nullptr, nullptr, nullptr, nullptr,
                                                            rk.d_top_blocks, rk.d_attn, M, pos0, kpool, n_top_pool,
                                                            h_loc, kv_loc, attn_scale, rk.tree, kernel_plan::ops_dispatch_plan<false>());
                } else if (tree) {
                    launch_gqa_flash_decode_256_tree<false>(q, rk.d_q, k_f16, v_f16, nullptr, nullptr, nullptr, nullptr,
                                                            rk.d_attn, rk.d_qfull, rk.qfull_scratch_floats,
                                                            pos0, h_loc, kv_loc, attn_scale, rk.tree, kernel_plan::ops_dispatch_plan<false>());
                } else if (do_sparse && quality_mode != QualityMode::Lossless &&
                           qwen4_qsa_q8::try_launch<false>(q, {rk.d_q, k_f16, nullptr, v_f16, nullptr, rk.d_top_blocks,
                                                               rk.d_attn, M, pos0, n_top_pool, h_loc, kv_loc, attn_scale},
                                                           cfg.head_dim, kpool)) {
                    // Wave-26F: B70_QSA_SPARSE_F16_FAST also honors the legacy sparse XMX switch and its prefill fallback.
                } else if (do_sparse) {
                    launch_qsa_sparse_attn_256<false>(q, rk.d_q, k_f16, v_f16, nullptr, nullptr, nullptr, nullptr,
                                                      rk.d_top_blocks, rk.d_attn, M, pos0, kpool, n_top_pool,
                                                      h_loc, kv_loc, attn_scale, DdTreePlan{}, kernel_plan::ops_dispatch_plan<false>());
                } else {
                    launch_gqa_attn_impl<false>(q, rk.d_q, k_f16, v_f16, nullptr, nullptr, nullptr, nullptr,
                                                rk.d_attn, M, pos0, h_loc, kv_loc, cfg.head_dim, attn_scale, 0,
                                                rk.d_qfull, rk.qfull_scratch_floats, nullptr, kernel_plan::ops_dispatch_plan<false>());
                }
            }
        } else {
            if (!fuse_qsa_pre_q8) {
                if (lw.k_norm) {
                    ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 8.0);
                    launch_head_rmsnorm(q, rk.d_k, lw.k_norm, M, kv_loc, cfg.head_dim, cfg.rms_eps);
                }
                {
                    ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 8.0);
                    rotate(rk.d_k, kv_loc, cfg.head_dim);
                }
                {
                    ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 10.0);
                    launch_kv_write_q8(q, rk.d_k, rk.d_v, k_q8, k_sc, v_q8, v_sc, M, pos0, kv_loc, cfg.head_dim);
                }
            }
            {
                ScopedProfSink _(pr, l_attn, attn_kv_bytes);
                // The fast kernels hard-code kHD-wide heads; any other head_dim takes the legacy path.
                const bool qsa_fast = (cfg.head_dim == ::b70::qsa_decode::kHD) && ::b70::qsa_decode::launch_qsa_decode_attn<true>(
                    q, rk.d_q, nullptr, nullptr, k_q8, k_sc, v_q8, v_sc,
                    do_sparse ? rk.d_top_blocks : nullptr, rk.d_attn, rk.d_qfull, rk.qfull_scratch_floats,
                    M, pos0, kpool, n_top_pool, h_loc, kv_loc, attn_scale, tree ? &rk.tree : nullptr);
                if (qsa_fast) {
                } else if (tree && do_sparse) {
                    launch_qsa_sparse_attn_256<true, true>(q, rk.d_q, nullptr, nullptr, k_q8, k_sc, v_q8, v_sc,
                                                           rk.d_top_blocks, rk.d_attn, M, pos0, kpool, n_top_pool,
                                                           h_loc, kv_loc, attn_scale, rk.tree, kernel_plan::ops_dispatch_plan<true>());
                } else if (tree) {
                    launch_gqa_flash_decode_256_tree<true>(q, rk.d_q, nullptr, nullptr, k_q8, k_sc, v_q8, v_sc,
                                                           rk.d_attn, rk.d_qfull, rk.qfull_scratch_floats,
                                                           pos0, h_loc, kv_loc, attn_scale, rk.tree, kernel_plan::ops_dispatch_plan<true>());
                } else if (do_sparse && quality_mode != QualityMode::Lossless &&
                           qwen4_qsa_int8::try_launch(q, {rk.d_q, k_q8, k_sc, v_q8, v_sc, rk.d_top_blocks, rk.d_attn,
                                                          M, pos0, n_top_pool, h_loc, kv_loc, attn_scale},
                                                      cfg.head_dim, kpool)) {
                    // Wave-26P: B70_QSA_SPARSE_Q8_FAST gates both variants. B70_QSA_SPARSE_Q8_INT8=0 alone selects Wave-26E.
                } else if (do_sparse && quality_mode != QualityMode::Lossless &&
                           qwen4_qsa_q8::try_launch<true>(q, {rk.d_q, k_q8, k_sc, v_q8, v_sc, rk.d_top_blocks, rk.d_attn,
                                                              M, pos0, n_top_pool, h_loc, kv_loc, attn_scale},
                                                          cfg.head_dim, kpool)) {
                    // Wave-26E: XMX prefill, one K/V read per KV head (B70_QSA_SPARSE_Q8_FAST).
                } else if (do_sparse) {
                    launch_qsa_sparse_attn_256<true>(q, rk.d_q, nullptr, nullptr, k_q8, k_sc, v_q8, v_sc,
                                                     rk.d_top_blocks, rk.d_attn, M, pos0, kpool, n_top_pool,
                                                     h_loc, kv_loc, attn_scale, DdTreePlan{}, kernel_plan::ops_dispatch_plan<true>());
                } else if (quality_mode != QualityMode::Lossless &&
                           qwen4_qsa_dense_int8::try_launch(q, {rk.d_q, k_q8, k_sc, v_q8, v_sc, rk.d_attn,
                                                                M, pos0, h_loc, kv_loc, attn_scale},
                                                            cfg.head_dim)) {
                    // Wave-26Q: 0-spill ESIMD XMX dense Q8_0 prefill (B70_QSA_DENSE_Q8_INT8=0 restores the FA2 path below).
                } else {
                    launch_gqa_attn_impl<true>(q, rk.d_q, nullptr, nullptr, k_q8, k_sc, v_q8, v_sc,
                                               rk.d_attn, M, pos0, h_loc, kv_loc, cfg.head_dim, attn_scale, 0,
                                               rk.d_qfull, rk.qfull_scratch_floats, nullptr, kernel_plan::ops_dispatch_plan<true>());
                }
            }
        }

        const bool fuse_qsa_gate_fwht = (lw.wo.type == GGML_XEBIT4) && (cfg.had_block == 128) && ((q_dim_loc % 128) == 0);
#ifndef B70_XE_LPG
        // Wave-40: gate, rotation and FP16 pack in one launch, then the output projection of a multi-slot verify step.
        float* const wv_out = partial_override ? partial_override : rk.d_partial;
        const bool wv_gate_out = wide_verify_xmx_out(q, M, wide, rk.d_attn, q_dim_loc, wv_out) && aligned_hc(rk.d_qgate);
        if (wv_gate_out && fuse_qsa_gate_fwht && qwen4_wvxmx::xb_enabled() && wide_xb_weight(lw.wo, 2048, 4096) &&
            xb_rotation_ok(lw.wo.ptr, 4096)) {
            ScopedProfSink _(pr, l_out, static_cast<double>(lw.wo.nbytes));
            const int mpad = xebit4_xmx_mpad(M);
            sycl::half* p = xebit4_scratch_pool().acquire_rot_f16(q, static_cast<size_t>(mpad) * 4096);
            if (!aligned_hc(p)) throw std::runtime_error("Qwen4: unaligned XeBit4 rotation scratch");
            const int8_t* signs = xb_signs(q, lw.wo.ptr, 4096);
            if ((reinterpret_cast<uintptr_t>(signs) & 3u) != 0u) throw std::runtime_error("Qwen4: unaligned XeBit4 signs");
            qwen4_wvxmx::launch_gate_fwht_pack(q, rk.d_attn, rk.d_qgate, signs, p, M, mpad, 4096);
            qwen4_wvxmx::launch_xb_dense_verify<4096>(q, {qwen4_wide::xmx_wide::XbW::of(lw.wo.ptr, 2048, 4096), {}, {}},
                                                      {wv_out, nullptr, nullptr}, p, M);
        } else if (wv_gate_out && qwen4_wvxmx::q8_enabled() && wide_q8_weight(lw.wo, 2048, 4096) && aligned_hc(wide_q8_plane_64(q))) {
            ScopedProfSink _(pr, l_out, static_cast<double>(lw.wo.nbytes));
            sycl::half* p = wide_q8_plane_64(q);
            qwen4_wvxmx::launch_gate_pack(q, rk.d_attn, rk.d_qgate, p, M, 4096);
            qwen4_wvxmx::launch_q8_dense_verify<4096>(q, {qwen4_wide::xmx_wide::Q8W{lw.wo.ptr, 2048}, {}, {}},
                                                      {wv_out, nullptr, nullptr}, p, M);
        } else if (const XbRows a = fuse_qsa_gate_fwht && aligned_hc(rk.d_attn) && aligned_hc(rk.d_qgate) &&
                             xb_prefill_ok(q, rk.tree_active, lw.wo, partial_override ? partial_override : rk.d_partial,
                                           cfg.n_embd, q_dim_loc, M, wide)
                             ? xb_rows(q, q_dim_loc, M) : XbRows{}; a.x) {
            {
                ScopedProfSink _(pr, l_out, static_cast<double>(M) * q_dim_loc * 9.0);
                prof_emit(qwen4_xb::launch_gate_quant(q, rk.d_attn, rk.d_qgate, xb_signs(q, lw.wo.ptr, q_dim_loc), a.x, a.scale, q_dim_loc, M));
            }
            ScopedProfSink _(pr, l_out, static_cast<double>(lw.wo.nbytes));
            xb_project(q, lw.wo, a, partial_override ? partial_override : rk.d_partial, M);
        } else if (const Q8pRows rows = q8p_fused_out_ok(q, rk.tree_active, lw.wo, rk.d_attn, rk.d_qgate, q_dim_loc,
                                                      partial_override ? partial_override : rk.d_partial, cfg.n_embd, q_dim_loc, M, wide)
                                     ? q8p_int8_room(q, M, q_dim_loc) : Q8pRows{}; rows.x) {
            {
                ScopedProfSink _(pr, l_out, static_cast<double>(M) * q_dim_loc * 9.0);
                prof_emit(qwen4_xb::launch_gate_quant_q8p(q, rk.d_attn, rk.d_qgate, rows.x, rows.scale, q_dim_loc, M));
            }
            ScopedProfSink _(pr, l_out, static_cast<double>(lw.wo.nbytes));
            q8p_project(q, lw.wo, nullptr, rows, partial_override ? partial_override : rk.d_partial, M);
        } else
#endif
        if (fuse_qsa_gate_fwht) {
            float* rot = dpas_m8_rotation(q, M, q_dim_loc, wide, {{lw.wo, cfg.n_embd}}, nullptr, false);
            {
                ScopedProfSink _(pr, l_out, static_cast<double>(M) * q_dim_loc * 12.0);
                if (rot && Md >= 8) {
                    // Ordinary eight-row prefill can select FP16 in the shared launcher.
                    // Select its FP32 gate/FWHT kernel explicitly for this DPAS consumer.
                    const auto meta = XeBit4MetaRegistry::instance().get(lw.wo.ptr, q_dim_loc);
                    const auto* signs = xebit4_scratch_pool().get_signs(q, meta.had_seed,
                        meta.had_k_global > 0 ? meta.had_k_global : q_dim_loc);
                    const int blocks = q_dim_loc / 128;
                    const int wg = xebit4_is_multi_gpu() ? 8 : 64;
                    const int threads = ((M * blocks + wg - 1) / wg) * wg;
                    prof_emit(q.parallel_for(sycl::nd_range<1>(threads, wg),
                        MulSigmoidGateFwhtEsimdKernel<false>{rk.d_attn, rk.d_qgate, signs, rot, nullptr,
                                                            M, M, q_dim_loc, blocks, meta.had_k_off}));
                } else {
                    // In decode/verify the fused gate already writes the pool's FP32 rows.
                    launch_xebit4_mul_sigmoid_gate_fwht(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), lw.wo.ptr, rk.d_attn, rk.d_qgate, M, q_dim_loc);
                }
            }
            {
                ScopedProfSink _(pr, l_out, static_cast<double>(lw.wo.nbytes));
                float* p_out = partial_override ? partial_override : rk.d_partial;
#ifndef B70_XE_LPG
                if (!rot && !wide && Md < 8 && xb_shape(lw.wo, cfg.n_embd, q_dim_loc) &&
                    qwen4_m8::try_out(q, lw.wo.ptr, xebit4_scratch_pool().acquire_rot_f32(q, size_t(M) * q_dim_loc),
                                      p_out, cfg.n_embd, q_dim_loc, M, /*after_gate=*/true)) {
                } else if (!rot && wide_verify_xb(q, M, wide) && cfg.n_embd == 2048 && q_dim_loc == 4096 && xb_shape(lw.wo, 2048, 4096) &&
                           qwen4_wvx::launch_out(q, lw.wo.ptr, xebit4_scratch_pool().acquire_rot_f32(q, size_t(M) * 4096), p_out, M)) {
                } else
#endif
                if (rot) prof_emit(xebit4_dpas_m8::launch(q, lw.wo.ptr, rot, p_out, cfg.n_embd, q_dim_loc, M));
                else launch_xebit4_gemm(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), lw.wo.ptr, rk.d_attn, p_out, cfg.n_embd, q_dim_loc, M, nullptr, false, /*reuse_rot=*/true);
            }
#ifndef B70_XE_LPG
        } else if (use_wide_gguf_ops(q, M, wide) && q_dim_loc == 4096 && wide_q8_weight(lw.wo, cfg.n_embd, 4096) &&
                   wide_q8_scratch(q)) {
            namespace xw = qwen4_wide::xmx_wide;
            ScopedProfSink _(pr, l_out, static_cast<double>(lw.wo.nbytes));
            const auto* p = wide_q8_input(q, rk.d_attn, rk.d_qgate, M, 4096, false);
            xw::launch_q8_dense<4, 4096>(q, {xw::Q8W{lw.wo.ptr, lw.wo.N}, {}, {}},
                                         {partial_override ? partial_override : rk.d_partial, nullptr, nullptr}, p, M);
#endif
        } else {
            {
                ScopedProfSink _(pr, l_out, static_cast<double>(M) * q_dim_loc * 12.0);
                launch_mul_sigmoid_gate(q, rk.d_attn, rk.d_qgate, static_cast<size_t>(M) * q_dim_loc);
            }
            {
                ScopedProfSink _(pr, l_out, static_cast<double>(lw.wo.nbytes));
                float* p_out = partial_override ? partial_override : rk.d_partial;
                if (!try_q8p_prefill(q, rk.tree_active, lw.wo, rk.d_attn, p_out, cfg.n_embd, q_dim_loc, M, wide) &&
                    !try_q5k_prefill(q, rk.tree_active, lw.wo, rk.d_attn, p_out, cfg.n_embd, q_dim_loc, M, wide))
                    launch_output_projection(q, lw.wo, rk.d_attn, p_out, cfg.n_embd, q_dim_loc, M, wide, nullptr, false);
            }
        }
    }

    ::b70::gdn_fused::StateWork load_gdn_work(int r, float* state, float* final = nullptr, int active = 0,
                                               int ring = 1, const int32_t* slots = nullptr, int rows = 1) {
        // Compact scratch is shared by successive layers on the in-order rank queue.
        float* scratch = gdn_state_f16()
            ? ranks[r].d_ssm_state_slab + size_t(wide_slots) * n_ssm_slabs * ssm_snap_stride / 2
            : nullptr;
        return ::b70::gdn_fused::StateWork::load(devs[r].q, state, final, ssm_snap_stride, ssm_layer_size(),
                                                  scratch, active, ring, slots, rows);
    }

    // Non-wide S=128 recurrence. The WY solve changes FP32 rounding, so only an explicit
    // override may select it in lossless mode. Read quality_mode on each call (live mode changes).
    void run_gdn_prefill_rank_128(int r, int M, const float* Q, const float* K, const float* V,
                                  const float* g, const float* beta, float* state, float* final_dst,
                                  int hv_off, int hf_v_per_k, bool ssm_ring, size_t stride) {
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        static const int policy = [] {
            const char* s = std::getenv("B70_GDN_XMX_PREFILL");
            if (!s || std::strcmp(s, "1") == 0) return 1;
            return std::strcmp(s, "2") == 0 ? 2 : 0;
        }();
        const bool enabled = policy == 2 || (policy == 1 && quality_mode != QualityMode::Lossless);
        float* dst = final_dst ? final_dst : state;
#ifndef B70_XE_LPG
        if (enabled && M <= prefill_mb_cap && !ssm_ring && quality_mode != QualityMode::Lossless && !::b70::verify_mode_on() &&
            std::getenv("B70_GDN_XMX_PREC") == nullptr &&
            qwen4_gdn_fast::try_launch(q, {Q, K, V, g, beta, state, dst, rk.d_gdn_out,
                                           M, hk_local, hv_local, hv_off, hf_v_per_k})) {
            return;
        }
#endif
        auto aligned = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 63u) == 0; };
        static_assert(MAX_PREFILL_CHUNK_1X <= 4096 && MAX_PREFILL_CHUNK_TP <= 4096);
        if (enabled && M >= 32 && M <= prefill_mb_cap && !ssm_ring && q.is_in_order() &&
            hk_local > 0 && hk_local <= 32768 && hv_local > 0 && hv_local <= 32768 &&
            aligned(Q) && aligned(K) && aligned(V) && aligned(state) && aligned(dst) &&
            aligned(rk.d_gdn_out) && aligned(rk.d_gdn_norm)) {
            // d_gdn_norm is written after recurrence, on this same queue. Borrow it for
            // the prep records so TP workers and independent graphs never share scratch.
            // ceil(M/16) <= M/8 for M >= 32. Cancel the common hv_local factor in the bound.
            static_assert(gdnx_detail::ITEM_BYTES <= 8 * 128 * sizeof(float));
            auto* scratch = reinterpret_cast<uint8_t*>(rk.d_gdn_norm);
            const int items = ((M + 15) / 16) * hv_local;  // <= 256 * 32768
            const size_t groups = (static_cast<size_t>(items) + 15) / 16;
            const float scale = 1.0f / std::sqrt(128.0f);
            auto launch = [&]<int prec>() {
                prof_emit(q.parallel_for(sycl::nd_range<1>(groups * 16, 16),
                    GdnXmxChunkPrepKernel<prec>{Q, K, g, beta, scratch, M, hk_local, hv_local,
                                                hv_off, hf_v_per_k, items, scale}));
                auto sequence = [&]<int pairs>() {
                    using Seq = GdnXmxSeqKernel<pairs, prec>;
                    const size_t threads = static_cast<size_t>(hv_local) * Seq::WPH * Seq::NT;
                    prof_emit(q.parallel_for(sycl::nd_range<1>(threads, Seq::NT),
                        Seq{Q, K, V, scratch, state, dst, rk.d_gdn_out, M, hk_local, hv_local,
                            hv_off, hf_v_per_k, scale}));
                };
                switch (gdn_xmx_default_npair(hv_local)) {
                    case 16: sequence.template operator()<16>(); break;
                    case 8:  sequence.template operator()<8>(); break;
                    default: sequence.template operator()<4>(); break;
                }
            };
            static const GdnXmxPrec precision = [] {
                const char* s = std::getenv("B70_GDN_XMX_PREC");
                if (s && std::strcmp(s, "f16") == 0) return GDN_XMX_F16;
                if (s && std::strcmp(s, "bf16x3") == 0) return GDN_XMX_BF16X3;
                return GDN_XMX_F16X3;
            }();
            switch (precision) {
                case GDN_XMX_F16:    launch.template operator()<GDN_XMX_F16>(); break;
                case GDN_XMX_BF16X3: launch.template operator()<GDN_XMX_BF16X3>(); break;
                default:             launch.template operator()<GDN_XMX_F16X3>(); break;
            }
            return;
        }
        // The generic step tries XMX again for plain chunks. Go straight to the original
        // sequential FP32 prefill in that case and preserve the ring/final-only step otherwise.
        static const bool chunk = env_flag("B70_GDN_CHUNK", true);
        if (chunk && M >= 16 && !ssm_ring && !final_dst) {
            launch_gdn_chunkwise_prefill_128(q, Q, K, V, g, beta, state, rk.d_gdn_out,
                                             M, hk_local, hv_local, hv_off, hf_v_per_k, kernel_plan::ops_dispatch_plan());
            return;
        }
        launch_gdn_step_qwen4_impl<128>(q, Q, K, V, g, beta, state, rk.d_gdn_out,
                                        M, hk_local, hv_local, hv_off, nullptr, stride,
                                        ssm_ring ? n_ssm_slabs : 0, rk.active_ssm_slab, final_dst, hf_v_per_k, 0u,
                                        &rk.gdn_xmx_ws, kernel_plan::ops_dispatch_plan());
    }

    // Flattened verify rows are contiguous within each slot. Row zero is always
    // committed, so the existing ring kernels can replace the active slab with
    // that row, and write row j to (active + j) % ring without a state copy.
    // base / size / active describe the conv and PLE ring. The SSM state has its own pair of indices:
    // with wide_dcgdn_on only the last row's state is written (see gdn_spans.hpp).
    struct WideRing {
        int first, rows, base, size, active, ssm_base, ssm_active;
        bool fresh;
    };

    template<class Fn>
    void for_each_wide_ring(const int32_t* slots, const int32_t* pos_arr, int M, Fn&& fn) const {
        const int size = n_state_slabs;
        for (int i = 0; i < M;) {
            const int slot = slots[i];
            int end = i + 1;
            while (end < M && slots[end] == slot) ++end;
            if (end - i > size) throw std::logic_error("Qwen4 wide verify exceeds slot state ring");
            fn(WideRing{i, end - i, slot * size, size, slot_active_slab[slot],
                        slot * n_ssm_slabs, slot_ssm_active(slot), pos_arr[i] == 0});
            i = end;
        }
    }

    template<int HeadSize>
    ::b70::gdn_fused::StepArgs wide_gdn_args(int r, const LayerShard& lw, const WideRing& ring,
                           const float* g, const float* beta, const float* z, int z_stride, int z_off,
                           int in_stride) {
        auto& rk = ranks[r];
        auto& q = devs[r].q;
        const size_t row = static_cast<size_t>(ring.first);
        ::b70::gdn_fused::StepArgs a;
        a.qkvz_in = rk.d_qkvz + row * in_stride;
        a.in_row_stride = in_stride;
        a.conv_w = lw.ssm_conv1d;
        a.conv_state = lw.conv_state + ring.base * conv_snap_stride;
        a.conv_snap_stride = conv_snap_stride;
        a.conv_ring_n = ring.size;
        a.conv_ring_active = ring.active;
        a.g = g + row * hv_local;
        a.beta = beta + row * hv_local;
        a.z_base = z + row * z_stride;
        a.z_row_stride = z_stride;
        a.z_col_offset = z_off;
        a.ssm_norm = lw.ssm_norm;
        a.state_f16 = gdn_state_f16();
        a.ssm_snap_stride = ssm_snap_stride;
        if (wide_dcgdn_on) {
            a.ssm_state = ssm_layer(rk, lw, ring.ssm_base + ring.ssm_active);
            if (ring.rows >= 2) {   // a one-row span is always committed: update the slab in place
                const auto kept = gdn_replay_slice(rk, lw);
                a.final_only_dst = ssm_layer(rk, lw, ring.ssm_base + (ring.ssm_active ^ 1));
                a.q_store = kept.q + row * qk_dim;
                a.k_store = kept.k + row * qk_dim;
                a.v_store = kept.v + row * v_dim_loc;
            }
        } else {
            a.ssm_state = ssm_layer(rk, lw, ring.ssm_base);
            a.ssm_ring_n = n_ssm_slabs;
            a.ssm_ring_active = ring.ssm_active;
        }
        a.norm_out = rk.d_gdn_norm + row * v_dim_loc;
        if constexpr (HeadSize == 128) {
            if (lw.ssm_out.type == GGML_XEBIT4 && cfg.had_block == 128) {
                const auto meta = XeBit4MetaRegistry::instance().get(lw.ssm_out.ptr, v_dim_loc);
                a.xebit4_signs = xebit4_scratch_pool().get_signs(q, meta.had_seed,
                    meta.had_k_global > 0 ? meta.had_k_global : v_dim_loc);
                a.xebit4_sign_off = meta.had_k_off;
            }
        }
        a.M = ring.rows;
        a.eps = cfg.rms_eps;
        a.qk_arrive = rk.d_gdn_qk_arrive;
        a.qk_arrive_count = rk.gdn_qk_arrive_n;
        return a;
    }

    template<int HeadSize>
    void run_wide_gdn_ring(int r, const LayerShard& lw, const WideRing& ring,
                           const float* g, const float* beta, const float* z, int z_stride, int z_off,
                           int in_stride) {
        auto& rk = ranks[r];
        auto& q = devs[r].q;
        const size_t row = static_cast<size_t>(ring.first);
        auto a = wide_gdn_args<HeadSize>(r, lw, ring, g, beta, z, z_stride, z_off, in_stride);
        if (ring.fresh) {
            q.memset(a.conv_state + ring.active * conv_snap_stride, 0, size_t(conv_dim_loc) * 3 * sizeof(float));
            q.memset(ssm_layer(rk, lw, ring.ssm_base + ring.ssm_active), 0, ssm_layer_size() * ssm_bytes());
        }
        const auto& plan = rk.gdn_fused_plan;
        if (gdn_fused_on && plan.fusable() && plan.S() == HeadSize &&
            a.qk_arrive_count >= plan.counters_needed(1)) {
            ::b70::gdn_fused::launch_step<HeadSize>(q, plan, a);
            return;
        }
        float* qr = a.q_store ? a.q_store : rk.d_gdn_q + row * qk_dim;
        float* kr = a.k_store ? a.k_store : rk.d_gdn_k + row * qk_dim;
        float* vr = a.v_store ? a.v_store : rk.d_gdn_v + row * v_dim_loc;
        launch_conv1d_silu_l2norm_split_strided<HeadSize>(q, a.qkvz_in, in_stride, a.conv_w, a.conv_state,
            qr, kr, vr, ring.rows, hk_local, hv_local, a.eps, nullptr, conv_snap_stride, ring.size, ring.active);
        const auto work = load_gdn_work(r, a.ssm_state, a.final_only_dst, a.ssm_ring_active, std::max(a.ssm_ring_n, 1));
        launch_gdn_step_norm_sig_qwen4_impl<HeadSize>(q, qr, kr, vr, a.g, a.beta, a.z_base, z_stride, z_off,
            a.ssm_norm, work.state, a.norm_out, ring.rows, hk_local, hv_local, gdn_shard_qk ? 0 : r * hv_local,
            a.eps, nullptr, work.stride, a.ssm_ring_n, a.ssm_ring_active, work.final, cfg.hf_gdn_grouped ? H_v / H_k : 0,
            a.xebit4_signs, a.xebit4_sign_off);
        work.store(q, ring.rows);
    }

    void run_gdn_block_rank(int r, const LayerShard& lw, int M, bool save_snaps, bool wide = false,
                            CurPack cur_pack = CurPack::none, float* partial_override = nullptr,
                            const int32_t* slots = nullptr, const int32_t* pos_arr = nullptr,
                            SingleSlotTarget target = {0, -1, -1}) {
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        ProfAccum* pr = prof_for_rank(r);
        const int qkvz_stride = conv_dim_loc + v_dim_loc;
        const float* z_ptr = nullptr;
        int z_stride = 0, z_off = 0;

        // Deferred-Commit GDN (Wave-8B DC-GDN, generalises the MTP=1 lazy-M2 path to M = 2..MV_MAX):
        // route Q/K/V/g/beta of the verify rows into this layer's replay slice and let gdn_step write ONLY
        // S_M to the alternate SSM slab (final_only_dst). The active slab keeps S_0 untouched; commit either
        // flips the slab (all rows accepted) or replays the first k rows in place (replay_gdn_rank).
        // Legacy (B70_DCGDN=0 or plain --mtp): M == 2 with the state ring, exactly as before.
        // A single sequence on a wide graph uses slot 0's slab pair the same way (wide_dcgdn_on).
        const bool use_dc = (!wide) && save_snaps && (rk.d_gdn_replay_buf != nullptr) && (lw.rec_idx >= 0) &&
                            (deferred_gdn() ? (M >= 2 && M <= MV_MAX && n_ssm_slabs == 2)
                                            : (!wide_spec_layout() && M == 2 && n_state_slabs > 1));
        if (save_snaps && !wide) rk.dc_used = use_dc;  // read by commit_or_rollback_recurrent_states_rank
        float* q_buf    = rk.d_gdn_q;
        float* k_buf    = rk.d_gdn_k;
        float* v_buf    = rk.d_gdn_v;
        float* g_buf    = rk.d_g;
        float* beta_buf = rk.d_beta;
        if (use_dc) {
            const auto kept = gdn_replay_slice(rk, lw);
            q_buf    = kept.q;
            k_buf    = kept.k;
            v_buf    = kept.v;
            g_buf    = kept.g;
            beta_buf = kept.beta;
        } else if (wide && wide_dcgdn_on) {
            // The gates of every verify row go straight to the replay slice. The step stores Q/K/V of the spans that
            // may need a replay (two rows or more) itself.
            if (M > gdn_replay_rows) throw std::logic_error("Qwen4 wide verify exceeds the GDN replay rows");
            const auto kept = gdn_replay_slice(rk, lw);
            g_buf    = kept.g;
            beta_buf = kept.beta;
        }
        const int Md = ::b70::dispatch_m(M);  // Wave-8B VerifyScope: kernel-family selection only

        bool cur_rot_ready = cur_pack == CurPack::xebit_rotated && Md < 8;
        [[maybe_unused]] const sycl::half* cur_plane = nullptr;   // FP16(d_cur) left in the XMX scratch by the projection below
        [[maybe_unused]] const sycl::half* qkvz_f16 = nullptr;    // d_qkvz if the projection below wrote it as FP16
        if (lw.fused_qkv_z) {
            ScopedProfSink _(pr, "gdn_qkv_gate", static_cast<double>(lw.wqkv_z.nbytes));
            float* rot = dpas_m8_rotation(q, M, cfg.n_embd, wide, {{lw.wqkv_z, qkvz_stride}}, nullptr, false);
#ifndef B70_XE_LPG
            const bool f16_ok = gdn_qkv_f16_ok(q, rk, lw, qkvz_stride, M, wide, save_snaps && n_state_slabs > 1, q_buf, k_buf, v_buf);
            auto* const qkvz_h = reinterpret_cast<sycl::half*>(rk.d_qkvz);
            const bool wv_qkvz = wide_verify_xmx_base(q, M, wide) && qkvz_stride == 12288 && cfg.n_embd == 2048 &&
                aligned_hc(rk.d_cur) && aligned_hc(rk.d_qkvz);
            if (wv_qkvz && qwen4_wvxmx::xb_enabled() && wide_xb_weight(lw.wqkv_z, 12288, 2048) && xb_rotation_ok(lw.wqkv_z.ptr, 2048)) {
                // Wave-40, as the Q8_0_P branch below.
                const auto* p = wide_verify_rotation(q, lw.wqkv_z, rk.d_cur, M, cur_pack == CurPack::wide_rot_f16 && wide_rot_consumer(lw.wqkv_z));
                qwen4_wvxmx::launch_xb_dense_verify<2048>(q, {qwen4_wide::xmx_wide::XbW::of(lw.wqkv_z.ptr, 12288, 2048), {}, {}},
                                                          {rk.d_qkvz, nullptr, nullptr}, p, M);
            } else if (wv_qkvz && qwen4_wvxmx::q8_enabled() && wide_q8_weight(lw.wqkv_z, 12288, 2048) && aligned_hc(wide_q8_plane_64(q))) {
                const auto* p = wide_verify_plane(q, rk.d_cur, M, 2048, cur_pack == CurPack::wide_fp16);
                qwen4_wvxmx::launch_q8_dense_verify<2048>(q, {qwen4_wide::xmx_wide::Q8W{lw.wqkv_z.ptr, 12288}, {}, {}},
                                                          {rk.d_qkvz, nullptr, nullptr}, p, M);
            } else if (M <= 32 && use_wide_fast_ops(q, M, wide) && wide_xb_weight(lw.wqkv_z, qkvz_stride, 2048)) {
                namespace xw = qwen4_wide::xmx_wide;
                const auto* p = wide_xb_rotation(q, lw.wqkv_z, rk.d_cur, M, can_reuse_cur(cur_pack, GGML_XEBIT4));
                xw::launch_xb_dense<2, 2048>(q, {xw::XbW::of(lw.wqkv_z.ptr, qkvz_stride, 2048), {}, {}},
                                             {rk.d_qkvz, nullptr, nullptr}, p, M);
            } else if (use_wide_gguf_ops(q, M, wide) && wide_q8_weight(lw.wqkv_z, qkvz_stride, 2048) && wide_q8_scratch(q)) {
                namespace xw = qwen4_wide::xmx_wide;
                const auto* p = wide_q8_input(q, rk.d_cur, nullptr, M, 2048, cur_pack == CurPack::wide_fp16);
                xw::launch_q8_dense<2, 2048>(q, {xw::Q8W{lw.wqkv_z.ptr, qkvz_stride}, {}, {}}, {rk.d_qkvz, nullptr, nullptr}, p, M);
            } else if (!rot && !wide && Md < 8 && xb_shape(lw.wqkv_z, qkvz_stride, cfg.n_embd) &&
                       qwen4_m8::try_gdn_qkv(q, lw.wqkv_z.ptr, rk.d_cur, rk.d_qkvz, qkvz_stride, cfg.n_embd, M,
                                             can_reuse_cur(cur_pack, GGML_XEBIT4))) {
            } else if (M >= qwen4_wvx::kGdnQkvMinRows && wide_verify_xb(q, M, wide) && xb_shape(lw.wqkv_z, 12288, 2048) && qkvz_stride == 12288 && cfg.n_embd == 2048 &&
                       qwen4_wvx::launch_gdn_qkv(q, lw.wqkv_z.ptr, qwen4_m8::rotated_cur(q, lw.wqkv_z.ptr, rk.d_cur, 2048, M, can_reuse_cur(cur_pack, GGML_XEBIT4)),
                                                 rk.d_qkvz, M)) {
            } else if (const sycl::half* p =
                           q8p_prefill_ok(q, rk.tree_active, lw.wqkv_z, rk.d_cur, rk.d_qkvz, qkvz_stride, cfg.n_embd, M, wide)
                           ? q8p_prefill_plane(q, rk.d_cur, M, cfg.n_embd, can_reuse_cur(cur_pack, GGML_Q8_0_P)) : nullptr) {
                const Q8pRows a = q8p_int8_ok(qkvz_stride, cfg.n_embd, M) ? q8p_int8_plane(q, p, M, cfg.n_embd) : Q8pRows{};
                if (a.x && f16_ok) {
                    prof_emit(qwen4_q8p::launch_int8_f16out(q, lw.wqkv_z.ptr, a.x, a.scale, qkvz_h, qkvz_stride, cfg.n_embd, M));
                    qkvz_f16 = qkvz_h;
                } else {
                    q8p_project(q, lw.wqkv_z, p, a, rk.d_qkvz, M);
                }
                cur_plane = p;
            } else if (const XbRows a = xb_prefill_ok(q, rk.tree_active, lw.wqkv_z, rk.d_qkvz, qkvz_stride, cfg.n_embd, M, wide)
                                        ? xb_rows(q, cfg.n_embd, M) : XbRows{}; a.x) {
                xb_quantize_cur(q, lw.wqkv_z, rk.d_cur, a, M, can_reuse_cur(cur_pack, GGML_XEBIT4));
                if (f16_ok) {
                    prof_emit(qwen4_xb::launch_gemm_f16out(q, lw.wqkv_z.ptr, a.x, a.scale, qkvz_h, qkvz_stride, cfg.n_embd, M));
                    qkvz_f16 = qkvz_h;
                } else {
                    xb_project(q, lw.wqkv_z, a, rk.d_qkvz, M);
                }
            } else
#endif
            launch_cur_projection(q, lw.wqkv_z, rk.d_cur, rk.d_qkvz, qkvz_stride, cfg.n_embd, M, wide,
                                  can_reuse_cur(cur_pack, lw.wqkv_z.type), rot, cur_rot_ready);
            z_ptr = rk.d_qkvz;
            z_stride = qkvz_stride;
            z_off = conv_dim_loc;
        } else {
            float* rot = dpas_m8_rotation(q, M, cfg.n_embd, wide,
                                          {{lw.wqkv, conv_dim_loc}, {lw.wgate_z, v_dim_loc}}, nullptr, false);
            {
                ScopedProfSink _(pr, "gdn_qkv_gate", static_cast<double>(lw.wqkv.nbytes));
                launch_cur_projection(q, lw.wqkv, rk.d_cur, rk.d_qkvz, conv_dim_loc, cfg.n_embd, M, wide,
                                      can_reuse_cur(cur_pack, lw.wqkv.type), rot, cur_rot_ready);
            }
            float* z_sep = rk.d_qkvz + static_cast<size_t>(M) * conv_dim_loc;
            {
                ScopedProfSink _(pr, "gdn_qkv_gate", static_cast<double>(lw.wgate_z.nbytes));
                launch_cur_projection(q, lw.wgate_z, rk.d_cur, z_sep, v_dim_loc, cfg.n_embd, M, wide,
                                      lw.wqkv.leaves_reusable_input_for(lw.wgate_z), rot, cur_rot_ready);
            }
            z_ptr = z_sep;
            z_stride = v_dim_loc;
            z_off = 0;
        }

        // With 128-wide heads the recurrence can write signed FWHT rows straight to d_gdn_norm.
        float* out_rot = S == 128 ? dpas_m8_rotation(q, M, v_dim_loc, wide, {{lw.ssm_out, cfg.n_embd}},
                                                     nullptr, false, rk.d_gdn_norm) : nullptr;
        const bool xe_gdn_out = lw.ssm_out.type == GGML_XEBIT4 && S == 128 && cfg.had_block == 128;
        const bool gdn_xe_fuse_dec = xe_gdn_out && (Md <= 7 || out_rot);
        static const bool xmx_prefill_gdn = env_flag("B70_XMX_PREFILL", true);
        const bool gdn_xe_fuse_prf = xe_gdn_out && !gdn_xe_fuse_dec && xmx_prefill_gdn;
        const bool fuse_step = !wide && can_gdn_fused_rank(r, M, save_snaps, use_dc, gdn_xe_fuse_dec, gdn_xe_fuse_prf);
        bool fuse_ba_step = false;
        bool ba_done = false;
#ifndef B70_XE_LPG
        XbRows gdn_out_rows;   // set when the norm below has quantized the rows of the output projection
        Q8pRows gdn_out_q8p;   // the same for a Q8_0_P one
        if (prefill_fuse().ba && prefill_fuse_ok(q, rk.tree_active, M, wide) && lw.fused_ba && hv_local == qwen4_pf::kHeads &&
            cfg.n_embd == qwen4_pf::kE && (lw.w_ba.type == GGML_Q8_0_P || lw.w_ba.type == GGML_BF16) &&
            !lw.w_ba.dense_dpas_repacked && lw.w_ba.N == 2 * hv_local && lw.w_ba.K == cfg.n_embd &&
            aligned_hc(lw.w_ba.ptr) && aligned_hc(rk.d_cur) && lw.ssm_dt_bias && lw.ssm_a) {
            ScopedProfSink _(pr, "gdn_beta_alpha", static_cast<double>(lw.w_ba.nbytes) + static_cast<double>(M) * cfg.n_embd * (cur_plane ? 2.0 : 4.0));
            prof_emit(qwen4_pf::launch_beta_g(q, {lw.w_ba.ptr, lw.w_ba.type == GGML_Q8_0_P, rk.d_cur, cur_plane,
                                                  lw.ssm_dt_bias, lw.ssm_a, beta_buf, g_buf, M}));
            ba_done = true;
        }
#endif
        if (ba_done) {
        } else if (lw.fused_ba) {
            static const int simd_wide_max = env_int("B70_SIMD_WIDE_MAX", 32);
            static const bool esimd_decode_on = env_flag("B70_ESIMD_DECODE", true);
            static const bool xmx_prefill_on = env_flag("B70_XMX_PREFILL", true);
            const int fuse_m_max = wide ? ((simd_wide_max > 64) ? simd_wide_max : 64)
                                        : ((simd_wide_max > 4)  ? simd_wide_max : 4);
            const bool ba_bf16_esimd = esimd_decode_on && (lw.w_ba.type == GGML_BF16) && (cfg.n_embd % 1024 == 0);
            const bool ba_type_ok =
                (lw.w_ba.type == GGML_Q8_0_P && (cfg.n_embd % 64 == 0)) ||
                (lw.w_ba.type == GGML_Q8_0   && (cfg.n_embd % 32 == 0));
            const bool can_fuse_ba = ((Md <= fuse_m_max) && ba_type_ok) || ((Md <= 4) && ba_bf16_esimd);
            const bool can_fuse_ba_bf16_xmx = (!wide) && xmx_prefill_on && (Md >= 33) &&
                (lw.w_ba.type == GGML_BF16) && (2 * hv_local >= 16) && (cfg.n_embd % 256 == 0);
            if (can_fuse_ba) {
                // The plan already checked uniform V-head ownership. Only replace the Q8_0_P
                // BA reduction on the sequential step path, with its original dispatch threshold.
                // The separate fused BA kernel has an FP32-only state ABI.
                fuse_ba_step = !gdn_state_f16() && gdn_fuse_ba && fuse_step && S == 128 && lw.w_ba.type == GGML_Q8_0_P &&
                               cfg.n_embd > 0 && q.is_in_order();
                if (lw.w_ba.type == GGML_Q8_0_P && hv_local == 32 && !lw.w_ba.dense_dpas_repacked &&
                    aligned_hc(lw.w_ba.ptr) && aligned_hc(rk.d_cur) &&
                    (use_wide_fast_ops(q, M, wide) || use_wide_gguf_ops(q, M, wide))) {
                    ScopedProfSink _(pr, "gdn_beta_alpha", static_cast<double>(lw.w_ba.nbytes));
                    qwen4_wide::launch_wide_ba(q, lw.w_ba.ptr, rk.d_cur, lw.ssm_dt_bias, lw.ssm_a,
                                              beta_buf, g_buf, M);
                } else if (!fuse_ba_step) {
                    ScopedProfSink _(pr, "gdn_beta_alpha", static_cast<double>(lw.w_ba.nbytes));
                    if (!(hv_local == 32 && wide_verify_p3(q, M, wide, lw.w_ba, GGML_Q8_0_P, 64, 2048) && cfg.n_embd == 2048 &&
                          qwen4_wvp::launch_beta_alpha(q, lw.w_ba.ptr, rk.d_cur, lw.ssm_dt_bias, lw.ssm_a, beta_buf, g_buf, M)))
                    launch_gdn_beta_alpha_fused(q, lw.w_ba.ptr, rk.d_cur, lw.ssm_dt_bias, lw.ssm_a,
                                                beta_buf, g_buf, hv_local, cfg.n_embd, M, lw.w_ba.type,
                                                kernel_plan::gemv_runtime_plan());
                }
            } else if (can_fuse_ba_bf16_xmx) {
                ScopedProfSink _(pr, "gdn_beta_alpha", static_cast<double>(lw.w_ba.nbytes) + static_cast<double>(M) * hv_local * 16.0);
                launch_gdn_beta_alpha_xmx(q, lw.w_ba.type, lw.w_ba.ptr, rk.d_cur, lw.ssm_dt_bias, lw.ssm_a,
                                          beta_buf, g_buf, hv_local, cfg.n_embd, M, /*reuse_p=*/false,
                                          kernel_plan::gemv_runtime_plan());
            } else {
                {
                    ScopedProfSink _(pr, "gdn_beta_alpha", static_cast<double>(lw.w_ba.nbytes));
                    if (!(!wide && Md >= 33 && lw.w_ba.type == GGML_Q8_0_P &&
                          try_launch_gdn_beta_alpha_xmx_esimd(q, lw.w_ba.type, lw.w_ba.ptr, rk.d_cur, rk.d_ba_raw, 2 * hv_local, cfg.n_embd, M,
                                                              kernel_plan::gemv_runtime_plan()))) {
                        launch_gemm(q, lw.w_ba, rk.d_cur, rk.d_ba_raw, 2 * hv_local, cfg.n_embd, M);
                    }
                }
                {
                    ScopedProfSink _(pr, "gdn_beta_alpha", static_cast<double>(M) * hv_local * 16.0);
                    launch_gdn_beta_g_merged(q, rk.d_ba_raw, lw.ssm_dt_bias, lw.ssm_a, beta_buf, g_buf, M, hv_local);
                }
            }
        } else {
            float* b_raw = rk.d_ba_raw;
            float* a_raw = rk.d_ba_raw + static_cast<size_t>(M) * hv_local;
            {
                ScopedProfSink _(pr, "gdn_beta_alpha", static_cast<double>(lw.w_beta.nbytes));
                launch_gemm(q, lw.w_beta, rk.d_cur, b_raw, hv_local, cfg.n_embd, M);
            }
            {
                ScopedProfSink _(pr, "gdn_beta_alpha", static_cast<double>(lw.w_alpha.nbytes));
                launch_gemm(q, lw.w_alpha, rk.d_cur, a_raw, hv_local, cfg.n_embd, M);
            }
            {
                ScopedProfSink _(pr, "gdn_beta_alpha", static_cast<double>(M) * hv_local * 16.0);
                launch_gdn_beta_g(q, a_raw, b_raw, lw.ssm_dt_bias, lw.ssm_a, beta_buf, g_buf, M, hv_local);
            }
        }

        int in_stride = lw.fused_qkv_z ? qkvz_stride : conv_dim_loc;
        const bool conv_ring = (!wide) && save_snaps && (n_state_slabs > 1);
        const bool wide_ring = wide && wide_spec_layout();
        if (wide_ring) {
            // The ring writes every row's SSM state, the deferred pair one state per slot.
            int ssm_writes = M;
            if (wide_dcgdn_on) {
                ssm_writes = 1;
                for (int i = 1; i < M; ++i) ssm_writes += slots[i] != slots[i - 1];
            }
            const double state_bytes = 2.0 * (static_cast<double>(ssm_writes) * ssm_layer_size() * ssm_bytes() +
                                              static_cast<double>(M) * conv_dim_loc * 3 * sizeof(float));
            ScopedProfSink _(pr, "gdn_step", state_bytes);
            // Wave-41A: every slot in one launch, for both state layouts and widths. B70_WIDE_GDN_BATCH=0 launches once
            // per slot; B70_M7_RING=1 is the older name of the same switch.
            static const bool batch_on = [] {
                if (std::getenv("B70_WIDE_GDN_BATCH")) return env_flag("B70_WIDE_GDN_BATCH", true);
                if (std::getenv("B70_M7_RING")) return env_flag("B70_M7_RING", false);
                return true;
            }();
            auto batch = [&]<int HeadSize>() {
                if (!batch_on || !gdn_fused_on || !rk.gdn_fused_plan.fusable()) return false;
                const WideRing origin{0, 1, 0, n_state_slabs, 0, 0, 0, false};
                auto base = wide_gdn_args<HeadSize>(r, lw, origin, g_buf, beta_buf, z_ptr, z_stride, z_off, in_stride);
                if (wide_dcgdn_on) {
                    const auto kept = gdn_replay_slice(rk, lw);
                    base.q_store = kept.q;
                    base.k_store = kept.k;
                    base.v_store = kept.v;
                }
                return m7::gdn::try_launch<HeadSize>(q, rk.gdn_fused_plan, base, slots, pos_arr, M, slot_active_slab.data(),
                                                     wide_dcgdn_on ? slot_ssm_slab.data() : nullptr, wide_slots);
            };
            if (!(S == 128 ? batch.template operator()<128>() : batch.template operator()<64>())) {
                for_each_wide_ring(slots, pos_arr, M, [&](const WideRing& ring) {
                    if (S == 128) run_wide_gdn_ring<128>(r, lw, ring, g_buf, beta_buf, z_ptr, z_stride, z_off, in_stride);
                    else          run_wide_gdn_ring<64>(r, lw, ring, g_buf, beta_buf, z_ptr, z_stride, z_off, in_stride);
                });
            }
        } else if (wide) {
            if (!try_gdn_fused_wide_rank(r, lw, M, g_buf, beta_buf, z_ptr, z_stride, z_off, in_stride)) {
                {
                    const double conv_bytes = static_cast<double>(M) * static_cast<double>(conv_dim_loc) * 8.0 * 4.0;
                    ScopedProfSink _(pr, "gdn_conv1d", conv_bytes);
                    launch_conv1d_silu_split_strided_wide(q, rk.d_qkvz, in_stride, lw.ssm_conv1d,
                                                          lw.conv_state, conv_snap_stride,
                                                          q_buf, k_buf, v_buf,
                                                          M, qk_dim, v_dim_loc, rk.d_slots, rk.d_pos);
                }
                {
                    ScopedProfSink _(pr, "gdn_conv1d", static_cast<double>(M) * qk_dim * 8.0);
                    launch_head_l2_norm(q, q_buf, M, hk_local, S, cfg.rms_eps);
                }
                {
                    ScopedProfSink _(pr, "gdn_conv1d", static_cast<double>(M) * qk_dim * 8.0);
                    launch_head_l2_norm(q, k_buf, M, hk_local, S, cfg.rms_eps);
                }
                {
                    const double ssm_state_bytes = static_cast<double>(ssm_layer_size()) * ssm_bytes();
                    const double gdn_step_bytes  = 2.0 * static_cast<double>(M) * ssm_state_bytes;
                    const int hv_off = gdn_shard_qk ? 0 : (r * hv_local);
                    const int hf_v_per_k = cfg.hf_gdn_grouped ? (H_v / H_k) : 0;
                    ScopedProfSink _(pr, "gdn_step", gdn_step_bytes);
                    const auto work = load_gdn_work(r, ssm_layer(rk, lw), nullptr, 0, 1, rk.d_slots, M);
                    launch_gdn_step_qwen4_wide(q, q_buf, k_buf, v_buf, g_buf, beta_buf,
                                               work.state, work.stride, rk.d_gdn_out,
                                               M, hk_local, hv_local, S, hv_off, rk.d_slots, rk.d_pos, hf_v_per_k);
                    work.store(q, M);
                }
                {
                    ScopedProfSink _(pr, "gdn_norm_sig", static_cast<double>(M) * v_dim_loc * 12.0);
                    launch_gated_rmsnorm_sigmoid_strided(
                        q, rk.d_gdn_out, z_ptr, z_stride, z_off, lw.ssm_norm, rk.d_gdn_norm,
                        M, hv_local, S, cfg.rms_eps);
                }
            }
        } else if (fuse_step) {
            launch_gdn_fused_rank(r, lw, M, save_snaps, use_dc, gdn_xe_fuse_dec, q_buf, k_buf, v_buf, g_buf, beta_buf,
                                  z_ptr, z_stride, z_off, in_stride, fuse_ba_step, target);
        } else {
#ifndef B70_XE_LPG
            const auto half_of = [](float* p) { return reinterpret_cast<sycl::half*>(p); };
            // The state pointer is set below; its slab only has whole, 64-byte aligned layers.
            qwen4_gdn_v2::Step step16{half_of(q_buf), half_of(k_buf), half_of(v_buf), g_buf, beta_buf, rk.d_ssm_state_slab, rk.d_ssm_state_slab,
                                      half_of(rk.d_gdn_out), M, hk_local, hv_local, gdn_shard_qk ? 0 : (r * hv_local),
                                      cfg.hf_gdn_grouped ? (H_v / H_k) : 0};
            const bool step_f16 = qkvz_f16 && !save_snaps && !use_dc &&
                                  gdn_step_f16_ok(q, rk, lw, qkvz_f16 + z_off, z_stride, partial_override ? partial_override : rk.d_partial, step16, wide);
#endif
            {
                double conv_bytes = static_cast<double>(conv_dim_loc) * (6.0 + 2.0 * M + (conv_ring && M > 1 ? 3.0 * (M - 1) : 0.0)) * 4.0;
                ScopedProfSink _(pr, "gdn_conv1d", conv_bytes);
                float* conv_ptr = conv_ring
                    ? lw.conv_state
                    : (lw.conv_state + static_cast<size_t>(target.slab_or(rk.active_conv_slab)) * conv_snap_stride);
                if (rk.tree_active) {
                    // Wave-8I: per-row ancestor taps; row m's post-state -> ring slab active + m.
                    if (!conv_ring) throw std::logic_error("Qwen4: DDTree verify needs the conv state ring");
                    if (S == 128) {
                        launch_conv1d_silu_l2norm_split_tree<128>(
                            q, rk.d_qkvz, in_stride, lw.ssm_conv1d, lw.conv_state,
                            q_buf, k_buf, v_buf, M, hk_local, hv_local, cfg.rms_eps,
                            conv_snap_stride, n_state_slabs, rk.active_conv_slab, rk.tree);
                    } else {
                        launch_conv1d_silu_l2norm_split_tree<64>(
                            q, rk.d_qkvz, in_stride, lw.ssm_conv1d, lw.conv_state,
                            q_buf, k_buf, v_buf, M, hk_local, hv_local, cfg.rms_eps,
                            conv_snap_stride, n_state_slabs, rk.active_conv_slab, rk.tree);
                    }
#ifndef B70_XE_LPG
                } else if (prefill_fuse().conv1d && prefill_fuse_ok(q, rk.tree_active, M, wide) && S == 128 && !conv_ring &&
                           in_stride % 16 == 0 && in_stride >= conv_dim_loc && conv_dim_loc == (2 * hk_local + hv_local) * S &&
                           aligned_hc(rk.d_qkvz) && aligned_hc(lw.ssm_conv1d) && aligned_hc(q_buf) && aligned_hc(k_buf) && aligned_hc(v_buf)) {
                    const qwen4_pf::Conv<8> conv{rk.d_qkvz, lw.ssm_conv1d, conv_ptr, q_buf, k_buf, v_buf,
                                                 in_stride, M, hk_local, hv_local, cfg.rms_eps};
                    const qwen4_pf::Conv<8, sycl::half> conv16{qkvz_f16, lw.ssm_conv1d, conv_ptr, q_buf, k_buf, v_buf,
                                                               in_stride, M, hk_local, hv_local, cfg.rms_eps};
                    const qwen4_gdn_v2::ConvF16<8> conv_v2{qkvz_f16, lw.ssm_conv1d, conv_ptr, half_of(q_buf), half_of(k_buf), half_of(v_buf),
                                                           in_stride, M, hk_local, hv_local, cfg.rms_eps};
                    if (step_f16) prof_emit(qwen4_gdn_v2::launch_conv(q, conv_v2, conv_ptr, [](sycl::event e) { prof_emit(std::move(e)); }));
                    else if (qkvz_f16) prof_emit(qwen4_pf::launch_conv(q, conv16, conv_ptr, [](sycl::event e) { prof_emit(std::move(e)); }));
                    else          prof_emit(qwen4_pf::launch_conv(q, conv, conv_ptr, [](sycl::event e) { prof_emit(std::move(e)); }));
#endif
                } else if (S == 128) {
                    if (qkvz_f16) throw std::logic_error("Qwen4: an FP16 GDN projection needs the fused conv1d");
                    launch_conv1d_silu_l2norm_split_strided<128>(
                        q, rk.d_qkvz, in_stride, lw.ssm_conv1d, conv_ptr,
                        q_buf, k_buf, v_buf, M, hk_local, hv_local, cfg.rms_eps,
                        nullptr, conv_snap_stride,
                        conv_ring ? n_state_slabs : 0, rk.active_conv_slab);
                } else {
                    launch_conv1d_silu_l2norm_split_strided<64>(
                        q, rk.d_qkvz, in_stride, lw.ssm_conv1d, conv_ptr,
                        q_buf, k_buf, v_buf, M, hk_local, hv_local, cfg.rms_eps,
                        nullptr, conv_snap_stride,
                        conv_ring ? n_state_slabs : 0, rk.active_conv_slab);
                }
            }
            {
                const double ssm_state_bytes = static_cast<double>(ssm_layer_size()) * ssm_bytes();
                const bool ssm_ring = save_snaps && !use_dc && (n_ssm_slabs > 1);
                const double gdn_step_bytes = (ssm_ring
                    ? (static_cast<double>(1 + M) * ssm_state_bytes)
                    : (2.0 * ssm_state_bytes)) + (M <= 8 ? static_cast<double>(M) * v_dim_loc * 8.0 : 0.0);
                const int hv_off = gdn_shard_qk ? 0 : (r * hv_local);
                const int hf_v_per_k = cfg.hf_gdn_grouped ? (H_v / H_k) : 0;
                auto* input = ssm_layer(rk, lw, ssm_ring ? 0 : target.ssm_slab_or(rk.active_ssm_slab));
                auto* spare = use_dc ? ssm_layer(rk, lw, dcgdn_on ? (rk.active_ssm_slab ^ 1)
                                                                  : (rk.active_ssm_slab + 1) % n_ssm_slabs) : nullptr;
                // The nested operator scopes account for the arithmetic. Record
                // both conversion launches separately from idle time.
                ScopedProfSink io(gdn_state_f16() ? pr : nullptr, "gdn_state_io",
                                  double(ssm_layer_size()) * (sizeof(float) + sizeof(sycl::half)) *
                                  (ssm_ring ? 1 + M : 2));
                const auto work = load_gdn_work(r, input, spare, ssm_ring ? rk.active_ssm_slab : 0,
                                                ssm_ring ? n_ssm_slabs : 1);
                float* ssm_in_ptr = work.state;
                float* final_dst = work.final;
                if (M <= 8 && !gdn_xe_fuse_prf) {
                    const int8_t* xe_signs = nullptr;
                    int xe_sign_off = 0;
                    if (gdn_xe_fuse_dec) {
                        const XeBit4PtrMeta meta_out = XeBit4MetaRegistry::instance().get(lw.ssm_out.ptr, v_dim_loc);
                        xe_signs = xebit4_scratch_pool().get_signs(q, meta_out.had_seed, meta_out.had_k_global > 0 ? meta_out.had_k_global : v_dim_loc);
                        xe_sign_off = meta_out.had_k_off;
                    }
                    ScopedProfSink _(pr, "gdn_step", gdn_step_bytes);
                    if (rk.tree_active) {
                        // Wave-8I: DC-GDN tree verify (S_0 untouched; state slots for later children; the first
                        // leaf's post-state -> the spare slab).
                        if (!use_dc || !rk.d_gdn_tree_S)
                            throw std::logic_error("Qwen4: DDTree verify needs DC-GDN and the GDN tree scratch");
                        if (S == 128) {
                            launch_gdn_step_norm_sig_qwen4_tree<128>(
                                q, q_buf, k_buf, v_buf, g_buf, beta_buf,
                                z_ptr, z_stride, z_off, lw.ssm_norm,
                                ssm_in_ptr, rk.d_gdn_norm, M, hk_local, hv_local, hv_off, cfg.rms_eps,
                                final_dst, hf_v_per_k, xe_signs, xe_sign_off, rk.d_gdn_tree_S, rk.tree);
                        } else {
                            launch_gdn_step_norm_sig_qwen4_tree<64>(
                                q, q_buf, k_buf, v_buf, g_buf, beta_buf,
                                z_ptr, z_stride, z_off, lw.ssm_norm,
                                ssm_in_ptr, rk.d_gdn_norm, M, hk_local, hv_local, hv_off, cfg.rms_eps,
                                final_dst, hf_v_per_k, nullptr, 0, rk.d_gdn_tree_S, rk.tree);
                        }
                    } else if (S == 128) {
                        launch_gdn_step_norm_sig_qwen4_impl<128>(
                            q, q_buf, k_buf, v_buf, g_buf, beta_buf,
                            z_ptr, z_stride, z_off, lw.ssm_norm,
                            ssm_in_ptr, rk.d_gdn_norm, M, hk_local, hv_local, hv_off, cfg.rms_eps,
                            nullptr, work.stride,
                            ssm_ring ? n_ssm_slabs : 0, rk.active_ssm_slab, final_dst, hf_v_per_k,
                            xe_signs, xe_sign_off);
                    } else {
                        launch_gdn_step_norm_sig_qwen4_impl<64>(
                            q, q_buf, k_buf, v_buf, g_buf, beta_buf,
                            z_ptr, z_stride, z_off, lw.ssm_norm,
                            ssm_in_ptr, rk.d_gdn_norm, M, hk_local, hv_local, hv_off, cfg.rms_eps,
                            nullptr, work.stride,
                            ssm_ring ? n_ssm_slabs : 0, rk.active_ssm_slab, final_dst, hf_v_per_k);
                    }
                } else {
                    if (rk.tree_active) throw std::logic_error("Qwen4: DDTree verify reached the prefill GDN path");
                    {
                        ScopedProfSink _(pr, "gdn_step", gdn_step_bytes);
#ifndef B70_XE_LPG
                        if (step_f16) {
                            step16.state = ssm_in_ptr;
                            step16.dst = final_dst ? final_dst : ssm_in_ptr;
                            prof_emit(qwen4_gdn_fast::submit(q, step16));
                        } else
#endif
                        if (S == 128) {
                            run_gdn_prefill_rank_128(r, M, q_buf, k_buf, v_buf, g_buf, beta_buf,
                                                     ssm_in_ptr, final_dst, hv_off, hf_v_per_k, ssm_ring, work.stride);
                        } else {
                            launch_gdn_step_qwen4_impl<64>(
                                q, q_buf, k_buf, v_buf, g_buf, beta_buf,
                                ssm_in_ptr, rk.d_gdn_out, M, hk_local, hv_local, hv_off,
                                nullptr, work.stride,
                                ssm_ring ? n_ssm_slabs : 0, rk.active_ssm_slab, final_dst, hf_v_per_k, 0u, nullptr,
                                kernel_plan::ops_dispatch_plan());
                        }
                    }
#ifndef B70_XE_LPG
                    const sycl::half* z_f16 = qkvz_f16 ? qkvz_f16 + z_off : nullptr;
                    if (gdn_xe_fuse_prf && hv_local * S == v_dim_loc && z_stride % 16 == 0 && (z_f16 ? aligned_hc(z_f16) : aligned_hc(z_ptr + z_off)) && aligned_hc(rk.d_gdn_out) &&
                        xb_prefill_ok(q, rk.tree_active, lw.ssm_out, partial_override ? partial_override : rk.d_partial,
                                      cfg.n_embd, v_dim_loc, M, wide))
                        gdn_out_rows = xb_rows(q, v_dim_loc, M);
                    if (gdn_out_rows.x) {
                        ScopedProfSink _(pr, "gdn_norm_sig", static_cast<double>(M) * v_dim_loc * (z_f16 ? 7.0 : 9.0));
                        const auto norm = [&](const auto* z) {
                            prof_emit(step_f16 ? qwen4_gdn_v2::launch_norm_quant(q, step16.out, z_f16, z_stride, lw.ssm_norm,
                                                     xb_signs(q, lw.ssm_out.ptr, v_dim_loc), gdn_out_rows.x, gdn_out_rows.scale, v_dim_loc, M, cfg.rms_eps)
                                               : qwen4_xb::launch_gdn_norm_quant(q, rk.d_gdn_out, z, z_stride, lw.ssm_norm,
                                                                      xb_signs(q, lw.ssm_out.ptr, v_dim_loc), gdn_out_rows.x, gdn_out_rows.scale,
                                                                      v_dim_loc, M, cfg.rms_eps));
                        };
                        if (z_f16) norm(z_f16); else norm(z_ptr + z_off);
                    } else if (S == 128 && hv_local * S == v_dim_loc && (!z_f16 || aligned_hc(z_f16)) &&
                               q8p_fused_out_ok(q, rk.tree_active, lw.ssm_out, rk.d_gdn_out, z_ptr + z_off, z_stride,
                                                partial_override ? partial_override : rk.d_partial, cfg.n_embd, v_dim_loc, M, wide) &&
                               (gdn_out_q8p = q8p_int8_room(q, M, v_dim_loc)).x) {
                        ScopedProfSink _(pr, "gdn_norm_sig", static_cast<double>(M) * v_dim_loc * (z_f16 ? 7.0 : 9.0));
                        const auto norm = [&](const auto* z) {
                            prof_emit(step_f16 ? qwen4_gdn_v2::launch_norm_quant(q, step16.out, z_f16, z_stride, lw.ssm_norm, nullptr,
                                                     gdn_out_q8p.x, gdn_out_q8p.scale, v_dim_loc, M, cfg.rms_eps)
                                               : qwen4_xb::launch_gdn_norm_quant_q8p(q, rk.d_gdn_out, z, z_stride, lw.ssm_norm,
                                                                          gdn_out_q8p.x, gdn_out_q8p.scale, v_dim_loc, M, cfg.rms_eps));
                        };
                        if (z_f16) norm(z_f16); else norm(z_ptr + z_off);
                    } else if (z_f16) {   // the kernels below read FP32 gates: put them in the free half of d_qkvz
                        ScopedProfSink _(pr, "gdn_norm_sig", static_cast<double>(M) * v_dim_loc * 6.0);
                        float* z32 = rk.d_qkvz + static_cast<size_t>(M) * qkvz_stride / 2;
                        prof_emit(qwen4_xb::launch_widen(q, z_f16, z_stride, z32, v_dim_loc, M));
                        if (step_f16) {   // and FP32 rows in d_gdn_out; v is free by now
                            prof_emit(qwen4_xb::launch_widen(q, step16.out, v_dim_loc, v_buf, v_dim_loc, M));
                            prof_emit(q.memcpy(rk.d_gdn_out, v_buf, static_cast<size_t>(M) * v_dim_loc * sizeof(float)));
                        }
                        z_ptr = z32;
                        z_stride = v_dim_loc;
                        z_off = 0;
                    }
                    if (gdn_out_rows.x || gdn_out_q8p.x) {
                    } else
#endif
                    if (gdn_xe_fuse_prf) {
                        const XeBit4PtrMeta meta_out = XeBit4MetaRegistry::instance().get(lw.ssm_out.ptr, v_dim_loc);
                        const int8_t* xe_signs = xebit4_scratch_pool().get_signs(q, meta_out.had_seed, meta_out.had_k_global > 0 ? meta_out.had_k_global : v_dim_loc);
                        const int mpad_xe = xebit4_xmx_mpad(M);
                        sycl::half* P_rot = xebit4_scratch_pool().acquire_rot_f16(q, static_cast<size_t>(mpad_xe) * static_cast<size_t>(v_dim_loc));
                        ScopedProfSink _(pr, "gdn_norm_sig", static_cast<double>(M) * v_dim_loc * 10.0);
                        launch_gated_rmsnorm_sigmoid_fwht_f16_strided(
                            q, rk.d_gdn_out, z_ptr, z_stride, z_off, lw.ssm_norm, xe_signs, meta_out.had_k_off,
                            P_rot, M, mpad_xe, hv_local, cfg.rms_eps);
                    } else {
                        ScopedProfSink _(pr, "gdn_norm_sig", static_cast<double>(M) * v_dim_loc * 12.0);
                        launch_gated_rmsnorm_sigmoid_strided(
                            q, rk.d_gdn_out, z_ptr, z_stride, z_off, lw.ssm_norm, rk.d_gdn_norm,
                            M, hv_local, S, cfg.rms_eps);
                    }
                }
                work.store(q, M);
            }
        }
        {
            ScopedProfSink _(pr, "gdn_out", static_cast<double>(lw.ssm_out.nbytes));
            float* p_out = partial_override ? partial_override : rk.d_partial;
            // Other head sizes emit unrotated normalized rows. Rotate once after the recurrence.
            if (S != 128) {
                out_rot = dpas_m8_rotation(q, M, v_dim_loc, wide, {{lw.ssm_out, cfg.n_embd}}, nullptr, false);
                if (out_rot) launch_xebit4_fwht_f32(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), rk.d_gdn_norm, out_rot, M, v_dim_loc,
                                                   XeBit4MetaRegistry::instance().get(lw.ssm_out.ptr, v_dim_loc));
            }
#ifndef B70_XE_LPG
            const bool wv_out = wide_verify_xmx_out(q, M, wide, rk.d_gdn_norm, v_dim_loc, p_out);   // wide: out_rot is null
            if (gdn_out_rows.x) {
                xb_project(q, lw.ssm_out, gdn_out_rows, p_out, M);
            } else if (gdn_out_q8p.x) {
                q8p_project(q, lw.ssm_out, nullptr, gdn_out_q8p, p_out, M);
            } else if (wv_out && qwen4_wvxmx::xb_enabled() && wide_xb_weight(lw.ssm_out, 2048, 4096) && xb_rotation_ok(lw.ssm_out.ptr, 4096) &&
                (!(wide_ring && xe_gdn_out) || aligned_hc(wide_q8_plane_64(q)))) {
                const sycl::half* p = nullptr;
                if (wide_ring && xe_gdn_out) {
                    // The ring recurrence has emitted rotated FP32 rows: never rotate those again.
                    sycl::half* plane = wide_q8_plane_64(q);
                    qwen4_wvxmx::launch_pack(q, rk.d_gdn_norm, plane, M, 4096);
                    p = plane;
                } else {
                    p = wide_verify_rotation(q, lw.ssm_out, rk.d_gdn_norm, M, false);
                }
                qwen4_wvxmx::launch_xb_dense_verify<4096>(q, {qwen4_wide::xmx_wide::XbW::of(lw.ssm_out.ptr, 2048, 4096), {}, {}},
                                                          {p_out, nullptr, nullptr}, p, M);
            } else if (wv_out && qwen4_wvxmx::q8_enabled() && wide_q8_weight(lw.ssm_out, 2048, 4096) && aligned_hc(wide_q8_plane_64(q))) {
                const auto* p = wide_verify_plane(q, rk.d_gdn_norm, M, 4096, false);
                qwen4_wvxmx::launch_q8_dense_verify<4096>(q, {qwen4_wide::xmx_wide::Q8W{lw.ssm_out.ptr, 2048}, {}, {}},
                                                          {p_out, nullptr, nullptr}, p, M);
            } else
#endif
            if (out_rot) {
                prof_emit(xebit4_dpas_m8::launch(q, lw.ssm_out.ptr, out_rot, p_out, cfg.n_embd, v_dim_loc, M));
            } else if ((!wide || wide_ring) && xe_gdn_out) {
#ifndef B70_XE_LPG
                if (!wide && Md <= 7 && xb_shape(lw.ssm_out, cfg.n_embd, v_dim_loc) &&
                    qwen4_m8::try_out(q, lw.ssm_out.ptr, rk.d_gdn_norm, p_out, cfg.n_embd, v_dim_loc, M, /*after_gate=*/false)) {
                } else if (wide_verify_xb(q, M, wide) && cfg.n_embd == 2048 && v_dim_loc == 4096 && xb_shape(lw.ssm_out, 2048, 4096) &&
                           qwen4_wvx::launch_out(q, lw.ssm_out.ptr, rk.d_gdn_norm, p_out, M)) {
                } else
#endif
                if (Md <= 7 || wide_ring) {  // the recurrence emitted FWHT-rotated rows
                    launch_xebit4_gemm(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), lw.ssm_out.ptr, rk.d_gdn_norm, p_out, cfg.n_embd, v_dim_loc, M,
                                       nullptr, false, /*reuse_rot=*/true, /*X_prerot_f32=*/rk.d_gdn_norm);
                } else {
                    launch_xebit4_gemm(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), lw.ssm_out.ptr, rk.d_gdn_norm, p_out, cfg.n_embd, v_dim_loc, M,
                                       nullptr, false, /*reuse_rot=*/env_flag("B70_XMX_PREFILL", true));
                }
#ifndef B70_XE_LPG
            } else if (M <= 32 && use_wide_fast_ops(q, M, wide) && v_dim_loc == 4096 &&
                       wide_xb_weight(lw.ssm_out, cfg.n_embd, 4096)) {
                namespace xw = qwen4_wide::xmx_wide;
                const auto* p = wide_xb_rotation(q, lw.ssm_out, rk.d_gdn_norm, M, false);
                xw::launch_xb_dense<8, 4096>(q, {xw::XbW::of(lw.ssm_out.ptr, cfg.n_embd, 4096), {}, {}},
                                             {p_out, nullptr, nullptr}, p, M);
            } else if (use_wide_gguf_ops(q, M, wide) && v_dim_loc == 4096 && wide_q8_weight(lw.ssm_out, cfg.n_embd, 4096) &&
                       wide_q8_scratch(q)) {
                namespace xw = qwen4_wide::xmx_wide;
                const auto* p = wide_q8_input(q, rk.d_gdn_norm, nullptr, M, 4096, false);
                xw::launch_q8_dense<4, 4096>(q, {xw::Q8W{lw.ssm_out.ptr, lw.ssm_out.N}, {}, {}}, {p_out, nullptr, nullptr}, p, M);
#endif
            } else {
                if (!try_q8p_prefill(q, rk.tree_active, lw.ssm_out, rk.d_gdn_norm, p_out, cfg.n_embd, v_dim_loc, M, wide))
                    launch_output_projection(q, lw.ssm_out, rk.d_gdn_norm, p_out, cfg.n_embd, v_dim_loc, M, wide, nullptr, false);
            }
        }
    }

    // Wave-8X: one fused launch (shared/xe2_gdn_fused.hpp) for the non-wide conv1d + L2 + recurrence + gated norm
    // chain of run_gdn_block_rank, M < 16: decode, MTP ring verify, DC-GDN chain and DDTree verify, prompt tails.
    // Same state / replay / output contract and the same bits as the chain (0 ULP); it routes exactly where the chain
    // takes its sequential kernels: not the M >= 16 chunked prefill GDN, not the XeBit4 fp16 FWHT prefill operand.
    // B70_GDN_FUSED=0 (read at init: no plan, no counters) keeps the chain.
    bool can_gdn_fused_rank(int r, int M, bool save_snaps, bool use_dc, bool gdn_xe_fuse_dec, bool gdn_xe_fuse_prf) const {
        const auto& rk = ranks[r];
        const auto& plan = rk.gdn_fused_plan;
        if (!gdn_fused_on || !plan.fusable() || M < 1 || M >= 16 || M > ::b70::gdn_fused::kMaxRows) return false;
        if (rk.gdn_qk_arrive_n < plan.counters_needed(1)) return false;
        if (plan.S() != S) return false;
        if (gdn_xe_fuse_prf || (gdn_xe_fuse_dec && M > 8)) return false;
        const bool conv_ring = save_snaps && (n_state_slabs > 1);
        return !rk.tree_active || (use_dc && rk.d_gdn_tree_S && conv_ring);
    }

    void launch_gdn_fused_rank(int r, const LayerShard& lw, int M, bool save_snaps, bool use_dc, bool gdn_xe_fuse_dec,
                               float* q_buf, float* k_buf, float* v_buf, float* g_buf, float* beta_buf,
                               const float* z_ptr, int z_stride, int z_off, int in_stride, bool fuse_ba_step,
                               SingleSlotTarget target) {
        auto& rk = ranks[r];
        const auto& plan = rk.gdn_fused_plan;
        const bool conv_ring = save_snaps && (n_state_slabs > 1);
        const bool ssm_ring = save_snaps && !use_dc && (n_ssm_slabs > 1);
        auto& q = devs[r].q;
        ProfAccum* pr = prof_for_rank(r);

        ::b70::gdn_fused::StepArgs a;
        a.qkvz_in = rk.d_qkvz;
        a.in_row_stride = in_stride;
        a.conv_w = lw.ssm_conv1d;
        a.conv_state = conv_ring ? lw.conv_state
                                 : (lw.conv_state + static_cast<size_t>(target.slab_or(rk.active_conv_slab)) * conv_snap_stride);
        a.conv_snap_stride = conv_snap_stride;
        a.conv_ring_n = conv_ring ? n_state_slabs : 0;
        a.conv_ring_active = rk.active_conv_slab;
        a.g = g_buf;
        a.beta = beta_buf;
        a.z_base = z_ptr;
        a.z_row_stride = z_stride;
        a.z_col_offset = z_off;
        a.ssm_norm = lw.ssm_norm;
        a.state_f16 = gdn_state_f16();
        a.ssm_state = ssm_layer(rk, lw, ssm_ring ? 0 : target.ssm_slab_or(rk.active_ssm_slab));
        a.ssm_snap_stride = ssm_snap_stride;
        a.ssm_ring_n = ssm_ring ? n_ssm_slabs : 0;
        a.ssm_ring_active = rk.active_ssm_slab;
        a.final_only_dst = use_dc ? ssm_layer(rk, lw, dcgdn_on ? (rk.active_ssm_slab ^ 1)
                                                                : (rk.active_ssm_slab + 1) % n_ssm_slabs) : nullptr;
        a.norm_out = rk.d_gdn_norm;
        if (gdn_xe_fuse_dec) {
            const XeBit4PtrMeta meta_out = XeBit4MetaRegistry::instance().get(lw.ssm_out.ptr, v_dim_loc);
            a.xebit4_signs = xebit4_scratch_pool().get_signs(q, meta_out.had_seed, meta_out.had_k_global > 0 ? meta_out.had_k_global : v_dim_loc);
            a.xebit4_sign_off = meta_out.had_k_off;
        }
        if (use_dc) {   // DC-GDN / lazy-M2 replay rows (replay_gdn_rank reads them on a partial accept)
            a.q_store = q_buf;
            a.k_store = k_buf;
            a.v_store = v_buf;
        }
        a.M = M;
        a.eps = cfg.rms_eps;
        a.qk_arrive = rk.d_gdn_qk_arrive;
        a.qk_arrive_count = rk.gdn_qk_arrive_n;

        const double ssm_state_bytes = static_cast<double>(ssm_layer_size()) * ssm_bytes();
        const double bytes = (ssm_ring ? static_cast<double>(1 + M) * ssm_state_bytes : 2.0 * ssm_state_bytes) +
                             static_cast<double>(conv_dim_loc) * (6.0 + 2.0 * M) * 4.0 +
                             static_cast<double>(M) * v_dim_loc * 8.0;
        ScopedProfSink _(pr, "gdn_fused", bytes + (fuse_ba_step ? static_cast<double>(lw.w_ba.nbytes) : 0.0));
        if (fuse_ba_step) {
            // DC (including DDTree) replays these per-layer rows on partial acceptance.
            launch_gdn_fused_ba_step(q, plan, a, lw.w_ba.ptr, rk.d_cur, lw.ssm_dt_bias, lw.ssm_a, cfg.n_embd,
                                     use_dc ? beta_buf : nullptr, use_dc ? g_buf : nullptr,
                                     rk.tree_active ? rk.d_gdn_tree_S : nullptr, rk.tree,
                                     quality_mode != QualityMode::Lossless && gdn_fused_v2 && !wide_dcgdn_on);
        } else if (rk.tree_active) {
            if (S == 128) ::b70::gdn_fused::launch_step_tree<128>(q, plan, a, rk.d_gdn_tree_S, rk.tree);
            else          ::b70::gdn_fused::launch_step_tree<64>(q, plan, a, rk.d_gdn_tree_S, rk.tree);
        } else {
            if (S == 128) ::b70::gdn_fused::launch_step<128>(q, plan, a);
            else          ::b70::gdn_fused::launch_step<64>(q, plan, a);
        }
    }

    // Wave-8X: one fused launch for the wide (continuous batching) GDN chain: conv1d (per-slot, fresh slots from zero),
    // the two per-head L2 norms, the per-slot recurrence and the gated norm. Same bits as the wide chain.
    bool try_gdn_fused_wide_rank(int r, const LayerShard& lw, int B, const float* g_buf, const float* beta_buf,
                                 const float* z_ptr, int z_stride, int z_off, int in_stride) {
        auto& rk = ranks[r];
        const auto& plan = rk.gdn_fused_plan;
        if (!gdn_fused_on || !plan.fusable() || B < 1 || B > MAX_WIDE_SLOTS || B > ::b70::gdn_fused::kMaxWideRows) return false;
        if (rk.gdn_qk_arrive_n < plan.counters_needed(B)) return false;   // B <= wide_slots: never taken
        if (plan.S() != S) return false;
        auto& q = devs[r].q;
        ProfAccum* pr = prof_for_rank(r);
        ::b70::gdn_fused::WideArgs a;
        a.qkvz_in = rk.d_qkvz;
        a.in_row_stride = in_stride;
        a.conv_w = lw.ssm_conv1d;
        a.conv_state = lw.conv_state;
        a.conv_slot_stride = conv_snap_stride;
        a.g = g_buf;
        a.beta = beta_buf;
        a.z_base = z_ptr;
        a.z_row_stride = z_stride;
        a.z_col_offset = z_off;
        a.ssm_norm = lw.ssm_norm;
        a.state_f16 = gdn_state_f16();
        a.ssm_state = ssm_layer(rk, lw);
        a.ssm_slot_stride = ssm_snap_stride;
        a.norm_out = rk.d_gdn_norm;
        a.d_slots = rk.d_slots;
        a.d_pos = rk.d_pos;
        a.B = B;
        a.eps = cfg.rms_eps;
        a.qk_arrive = rk.d_gdn_qk_arrive;
        a.qk_arrive_count = rk.gdn_qk_arrive_n;
        const double bytes = 2.0 * static_cast<double>(B) * static_cast<double>(ssm_layer_size()) * ssm_bytes() +
                             static_cast<double>(B) * static_cast<double>(conv_dim_loc) * 8.0 * 4.0;
        ScopedProfSink _(pr, "gdn_fused", bytes);
        if (S == 128) ::b70::gdn_fused::launch_wide<128>(q, plan, a);
        else          ::b70::gdn_fused::launch_wide<64>(q, plan, a);
        return true;
    }

    // DC-GDN partial-accept replay (Wave-8B; generalises the MTP=1 M=1 replay): the active SSM slab still
    // holds S_0, untouched by the verify (which wrote only S_M to the other slab). Feed the first k stored
    // verify rows (q/k/v/g/beta, gdn_replay_rows-strided slices) through the recurrence in place. Lossless mode
    // uses the verify reduction order, as does a wide graph in every mode (its state must match the batched wide steps).
    // Balanced and Speed can otherwise use the ESIMD reduction.
    // Wave-8I: row_map4 != 0 replays the verify rows of a DDTree path (step j reads stored row nibble j).
    void replay_gdn_rank(int r, int k, uint32_t row_map4 = 0u) {
        if (k <= 0) return;
        static const bool use_replay_esimd = env_flag("B70_GDN_REPLAY_ESIMD", true);
        const bool lossless_mode = quality_mode == QualityMode::Lossless || wide_dcgdn_on;
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        ProfAccum* pr = prof_for_rank(r);
        const int hv_off = gdn_shard_qk ? 0 : (r * hv_local);
        const int hf_v_per_k = cfg.hf_gdn_grouped ? (H_v / H_k) : 0;
        const double ssm_state_bytes = static_cast<double>(ssm_layer_size()) * ssm_bytes();
        for (int l = 0; l < n_trunk; ++l) {
            const auto& lw = rk.layers[l];
            if (!lw.is_recurrent) continue;
            const auto [q_buf, k_buf, v_buf, g_buf, beta_buf] = gdn_replay_slice(rk, lw);
            ScopedProfSink _(pr, "mtp_gdn_replay", 2.0 * ssm_state_bytes);
            const auto work = load_gdn_work(r, ssm_layer(rk, lw, rk.active_ssm_slab));
            float* ssm_ptr = work.state;
            const bool replayed = !lossless_mode && use_replay_esimd &&
                launch_gdn_replay_esimd(q, q_buf, k_buf, v_buf, g_buf, beta_buf, ssm_ptr, rk.d_gdn_out,
                                        k, S, hk_local, hv_local, hv_off, hf_v_per_k, row_map4);
            if (!replayed && S == 128) {
                launch_gdn_step_qwen4_impl<128>(q, q_buf, k_buf, v_buf, g_buf, beta_buf,
                                                ssm_ptr, rk.d_gdn_out, k, hk_local, hv_local, hv_off,
                                                nullptr, 0, 0, 0, nullptr, hf_v_per_k, row_map4, &rk.gdn_xmx_ws,
                                                kernel_plan::ops_dispatch_plan());
            } else if (!replayed) {
                launch_gdn_step_qwen4_impl<64>(q, q_buf, k_buf, v_buf, g_buf, beta_buf,
                                               ssm_ptr, rk.d_gdn_out, k, hk_local, hv_local, hv_off,
                                               nullptr, 0, 0, 0, nullptr, hf_v_per_k, row_map4, nullptr,
                                               kernel_plan::ops_dispatch_plan());
            }
            work.store(q, 1);
        }
    }

    // Wave-41A: the replay of a wide deferred-commit verify. The active slab of a slot that kept only part of its rows
    // still holds S_0: run its kept rows through the recurrence in place, one launch per layer for all such slots.
    // Bit-identical to the state the ring layout stores for that row, in every quality mode.
    void replay_wide_gdn_rank(int r, const int32_t* slots, const int* offsets, const int* accepted, int B) {
        static_assert(MAX_WIDE_MTP_SLOTS <= m7::gdn::Batch::kMaxSpans && MAX_WIDE_SLOTS <= m7::gdn::Batch::kMaxTotalRows);
        const auto spans = m7::gdn::replay_spans(slots, offsets, accepted, B, slot_ssm_slab.data());
        if (spans.count == 0) return;
        auto& rk = ranks[r];
        ProfAccum* pr = prof_for_rank(r);
        for (int l = 0; l < n_trunk; ++l) {
            const auto& lw = rk.layers[l];
            if (!lw.is_recurrent) continue;
            const auto kept = gdn_replay_slice(rk, lw);
            m7::gdn::ReplayArgs a;
            a.k = kept.k;
            a.v = kept.v;
            a.g = kept.g;
            a.beta = kept.beta;
            a.ssm_state = ssm_layer(rk, lw);
            a.ssm_snap_stride = ssm_snap_stride;
            a.H_k = hk_local;
            a.H_v = hv_local;
            a.hv_offset = gdn_shard_qk ? 0 : (r * hv_local);
            a.hf_v_per_k = cfg.hf_gdn_grouped ? (H_v / H_k) : 0;
            a.state_f16 = gdn_state_f16();
            ScopedProfSink _(pr, "mtp_gdn_replay", 2.0 * spans.count * static_cast<double>(ssm_layer_size()) * ssm_bytes());
            if (S == 128) m7::gdn::launch_replay<128>(devs[r].q, a, spans);
            else          m7::gdn::launch_replay<64>(devs[r].q, a, spans);
        }
    }

    // Wave-8I DDTree commit of the QSA layers after a branching verify that accepted path[0 .. k) (path4): move the
    // accepted rows' K/V and raw indexer keys from slots pos0 + path[j] to pos0 + j (pure byte copies, in place), then
    // pool the indexer blocks the committed rows complete with the chain kernel (the tree verify pooled nothing into
    // idx_k_pooled). Rejected rows' slots past pos0 + k are overwritten before any later step reads them.
    void commit_qsa_tree_rank(int r, int pos0, int k, uint32_t path4) {
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        ProfAccum* pr = prof_for_rank(r);
        const bool moved = !ddtree_path_identity(path4, k);
        ScopedProfSink _(pr, "ddtree_commit", 0.0);
        for (int l = 0; l < n_trunk; ++l) {
            const auto& lw = rk.layers[static_cast<size_t>(l)];
            if (lw.is_recurrent) continue;
            const int kv_loc = (lw.kv_heads > 0) ? lw.kv_heads : kv_local;
            const size_t kv_dim = static_cast<size_t>(kv_loc) * static_cast<size_t>(cfg.head_dim);
            if (moved) {
                if (!q8_kv) {
                    launch_ddtree_compact_rows<sycl::half>(q, lw.k_f16, lw.v_f16, kv_dim, static_cast<size_t>(pos0), 0, path4, k);
                } else {
                    launch_ddtree_compact_rows<int8_t>(q, lw.k_q8, lw.v_q8, kv_dim, static_cast<size_t>(pos0), 0, path4, k);
                    launch_ddtree_compact_rows<sycl::half>(q, lw.k_sc, lw.v_sc, kv_dim / 32u, static_cast<size_t>(pos0), 0, path4, k);
                }
            }
            if (lw.has_qsa && qsa_can_trigger) {
                if (moved) {
                    launch_ddtree_compact_rows<float>(q, lw.idx_k_raw_ring, nullptr, static_cast<size_t>(idx_dim),
                                                      static_cast<size_t>(pos0), raw_ring_cap, path4, k);
                }
                const QsaKpoolPlan pl = qsa_kpool_plan_chunk(pos0, k, kpool, top_k);
                const int n_new = pl.b_last_excl - pl.b_first;
                if (n_new > 0) {
                    launch_qsa_pool_blocks_128(q, lw.idx_k_raw_ring, raw_ring_cap, lw.idx_k_norm, lw.idx_k_pooled,
                                               pl.b_first, n_new, kpool, cfg.rms_eps, cfg.rope_theta);
                }
            }
        }
    }

    // Wave-8I DDTree commit on rank r after a branching verify of M_ver rows that accepted path[0 .. k_accept).
    //   conv / PLE rings: row path[k - 1]'s post-state sits in slab active + path[k - 1] -> rotate the index;
    //   DC-GDN: the spare slab holds the first leaf's post-state -> flip when the path is exactly 0 .. first leaf,
    //           else replay the path's stored rows from S_0 (still untouched in the active slab);
    //   QSA: commit_qsa_tree_rank.
    void commit_tree_rank(int r, int M_ver, int k_accept, uint32_t path4, int pos0, int final_row) {
        if (k_accept < 1 || k_accept > M_ver || M_ver > MV_MAX || n_state_slabs < M_ver)
            throw std::logic_error("Qwen4Graph: DDTree commit with k_accept outside 1..M_ver");
        auto& rk = ranks[r];
        const int last = ddt_nib(path4, k_accept - 1);
        if (last >= M_ver) throw std::logic_error("Qwen4Graph: DDTree commit path leaves the verify block");
        rk.active_conv_slab = (rk.active_conv_slab + last) % n_state_slabs;
        rk.active_ple_slab  = (rk.active_ple_slab  + last) % n_state_slabs;
        if (n_rec_layers > 0) {
            if (!rk.dc_used || !dcgdn_on) throw std::logic_error("Qwen4Graph: DDTree verify did not take DC-GDN");
            rk.dc_used = false;
            if (last == final_row) rk.active_ssm_slab ^= 1;
            else replay_gdn_rank(r, k_accept, path4);
        }
        commit_qsa_tree_rank(r, pos0, k_accept, path4);
    }

    // Rare M=1 DeltaNet replay on MTP=1 draft rejection (~1.6% of steps): computes exact S_1 in-place on active_ssm_slab
    void replay_gdn_m1_rank(int r) { replay_gdn_rank(r, 1); }

    void run_ffn_block_rank(int r, const LayerShard& lw, int M,
                            const char* prof_override = nullptr, CurPack cur_pack = CurPack::none,
                            float* partial_override = nullptr, bool wide = false, bool wide_mtp = false) {
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        float* p_out = partial_override ? partial_override : rk.d_partial;
        ProfAccum* pr = prof_for_rank(r);
        if (lw.is_moe) {
            if (!moe_layout_valid) throw std::runtime_error("Interrupted MoE weight conversion; reload Qwen4");
            const int e_lo   = lw.moe_e_lo;
            const int e_hi   = lw.moe_e_hi;
            const int l_ff   = lw.moe_ff_loc;
            const int l_ep_w = lw.moe_ep_w;
            const int l_exp  = e_hi - e_lo;
            const char* l_rtr = prof_override ? prof_override : "moe_router";
            const char* l_gu  = prof_override ? prof_override : "moe_gate_up";
            const char* l_dn  = prof_override ? prof_override : "moe_down";
            const char* l_xmx = prof_override ? prof_override : "moe_ffn_xmx";
            const char* l_sgu = prof_override ? prof_override : "shexp_gate_up";
            const char* l_sdn = prof_override ? prof_override : "shexp_down";
            const char* l_sga = prof_override ? prof_override : "shexp_gate_add";
            const int Md = ::b70::dispatch_m(M);  // Wave-8B VerifyScope: kernel-family selection only
            const bool vmode = ::b70::verify_mode_on();
            // Consume the HC pack before another operation can reuse its scratch.
            bool shexp_gu_done = false;
            std::optional<shexp_dpas_m8::LaunchArgs> shexp_dpas;
            std::optional<q80p_shexp_dpas_m8::LaunchArgs> q8p_shexp_dpas;
            // Select both stages before changing the activation format. The down stage reads
            // d_act and the first M floats of d_up after the routed experts have written p_out.
            auto try_shexp_dpas_gu = [&](const DevWeight* routed_rot) {
                static const bool enabled = env_flag("B70_SHEXP_DPAS_NONLOSSLESS", true);
                const auto& gu = lw.w_gate_shexp;
                const auto& down = lw.w_down_shexp;
                if (gu.type == GGML_Q8_0_P) {
                    const bool fused = lw.fused_shexp_gu;
                    const auto& up = lw.w_up_shexp;
                    if (quality_mode == QualityMode::Lossless || !q8p_shexp_dpas_enabled ||
                        cfg.is_xebit4_hf || wide || wide_mtp || !lw.has_shexp || M > prefill_mb_cap ||
                        down.type != GGML_Q8_0_P || down.N != cfg.n_embd || gu.K != cfg.n_embd ||
                        down.K > shexp_ff || (!fused && (up.type != GGML_Q8_0_P || !up.ptr ||
                                                        up.K != gu.K || up.N != down.K))) return;

                    const q80p_shexp_dpas_m8::LaunchArgs args{
                        gu.ptr, fused ? nullptr : up.ptr, down.ptr, rk.d_cur, lw.w_gate_inp_shexp,
                        reinterpret_cast<sycl::half*>(rk.d_act), rk.d_up, p_out, gu.K, down.K, M};
                    if (!q80p_shexp_dpas_m8::can_launch(q, args) || gu.N != (fused ? 2 : 1) * down.K) return;

                    ScopedProfSink _(pr, l_sgu, static_cast<double>(gu.nbytes + (fused ? 0 : up.nbytes)));
                    prof_emit(q80p_shexp_dpas_m8::launch_gate_up(q, args));
                    shexp_gu_done = true;
                    q8p_shexp_dpas = args;
                    return;
                }
                if (!qwen4_shexp_dpas_eligible(quality_mode, enabled, wide || wide_mtp, M, cfg.n_embd,
                                               lw.has_shexp, lw.fused_shexp_gu, gu, down) ||
                    !q.is_in_order() || M > prefill_mb_cap || down.K > shexp_ff) return;

                auto& registry = XeBit4MetaRegistry::instance();
                const auto gu_meta = registry.get(gu.ptr, gu.K);
                const auto dn_meta = registry.get(down.ptr, down.K);
                if (!shexp_dpas_m8::valid_sign_slice(gu_meta.had_block, gu_meta.had_k_global, gu_meta.had_k_off, gu.K) ||
                    !shexp_dpas_m8::valid_sign_slice(dn_meta.had_block, dn_meta.had_k_global, dn_meta.had_k_off, down.K)) return;

                auto& pool = xebit4_scratch_pool();
                float* rot = pool.acquire_rot_f32(q, size_t(M) * gu.K);
                // d_act and d_up are separate [prefill_mb_cap, >= shexp_ff] FP32 allocations.
                // Routed MoE uses d_moe_act. The optional sigmoid vector is uploaded as FP32.
                const shexp_dpas_m8::LaunchArgs args{
                    gu.ptr, down.ptr, rot, rk.d_cur, lw.w_gate_inp_shexp,
                    pool.get_signs(q, dn_meta.had_seed, dn_meta.had_k_global),
                    reinterpret_cast<sycl::half*>(rk.d_act), rk.d_up, p_out, gu.K, down.K, M,
                    dn_meta.had_block, dn_meta.had_k_global, dn_meta.had_k_off};
                if (!shexp_dpas_m8::can_launch(q.is_in_order(), args)) return;

                // Decode HC packs FP32; at Md=8 the HC pack can instead hold FP16.
                // Decode routed gate/up also leaves its FP32 input in the pool until MoE down.
                const bool hc_rot = cur_pack == CurPack::xebit_rotated && Md < 8;
                const bool routed_computed_rot = routed_rot && !(hc_rot && lw.w_down_exps.type == GGML_XEBIT4);
                const auto src = routed_computed_rot ? registry.get(routed_rot->ptr, gu.K)
                                                     : XeBit4PtrMeta{cfg.had_seed, gu.K, 0, cfg.had_block};
                const bool reuse = (routed_rot || hc_rot) && src.had_seed == gu_meta.had_seed &&
                    src.had_block == gu_meta.had_block && src.had_k_global == gu_meta.had_k_global &&
                    src.had_k_off == gu_meta.had_k_off;
                ScopedProfSink _(pr, l_sgu, static_cast<double>(gu.nbytes));
                if (!reuse) launch_xebit4_fwht_f32(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), rk.d_cur, rot, M, gu.K, gu_meta);
                prof_emit(shexp_dpas_m8::launch_gate_up(q, args));
                shexp_gu_done = true;
                shexp_dpas = args;
            };
            // Wave-8E speed mode: active experts per token (cfg.expert_used_count unless pruned). Every
            // router/gate-up/down call of this layer uses the same value, so d_exp_ids / d_exp_wts rows
            // have stride eff_top_k throughout (buffers are sized for cfg.expert_used_count).
            const int eff_top_k = moe_top_k();
#ifndef B70_XE_LPG
            // Wave-26I: the fused router, and the shared-expert down launch that needs the sigmoids it leaves in
            // d_router_logits[0..M-1]. Nothing in between writes d_router_logits.
            const bool pf_router = prefill_fuse().router && prefill_fuse_ok(q, rk.tree_active, M, wide || wide_mtp) && M >= qwen4_pf::kRouterMinRows &&
                cfg.expert_count == qwen4_pf::kExperts && cfg.n_embd == qwen4_pf::kE && (eff_top_k == 6 || eff_top_k == 8) &&
                eff_top_k <= cfg.expert_used_count && lw.w_router.type == GGML_BF16 && !lw.w_router.dense_dpas_repacked &&
                lw.w_router.N == cfg.expert_count && lw.w_router.K == cfg.n_embd && aligned_hc(lw.w_router.ptr) &&
                aligned_hc(rk.d_cur) && aligned_hc(rk.d_router_logits);
            const bool pf_shexp_down = pf_router && prefill_fuse().shexp && lw.has_shexp && aligned_hc(lw.w_gate_inp_shexp) &&
                !lw.w_down_shexp.dense_dpas_repacked && lw.w_down_shexp.N == cfg.n_embd && lw.w_down_shexp.K == qwen4_pf::kSff &&
                lw.w_gate_shexp.N == (lw.fused_shexp_gu ? 2 : 1) * qwen4_pf::kSff && aligned_hc(lw.w_down_shexp.ptr) &&
                aligned_hc(rk.d_act) && aligned_hc(p_out);
            bool shexp_act_rotated = false;   // Wave-26K: d_act holds the FP16 rotated rows of the down projection
#endif
            // Plain wide only emits this pack for matching fused XeBit4 shared
            // and routed gates. Read it before MoE down can overwrite scratch.
            const bool wide_rot = cur_pack == CurPack::xebit_rotated && fast_wide_hc(q, M, wide, wide_mtp);
#ifndef B70_XE_LPG
            // Wave-25U: gate + up + SwiGLU in one launch. It leaves FP32 d_act and the sigmoid gates in d_up,
            // which the routed experts do not touch, for the fused down launch below.
            std::decay_t<decltype(XeBit4MetaRegistry::instance().get(nullptr, 0))> wide_shexp_meta{};
            const bool wide_shexp = wide_rot && M <= 32 && use_wide_fast_ops(q, M, wide, wide_mtp) && lw.has_shexp &&
                lw.fused_shexp_gu && lw.w_gate_inp_shexp && M <= prefill_mb_cap && shexp_ff >= 512 &&
                wide_xb_weight(lw.w_gate_shexp, 1024, 2048) && wide_xb_weight(lw.w_down_shexp, 2048, 512) &&
                [&]() {
                    wide_shexp_meta = XeBit4MetaRegistry::instance().get(lw.w_down_shexp.ptr, 512);
                    return shexp_dpas_m8::valid_sign_slice(wide_shexp_meta.had_block, wide_shexp_meta.had_k_global,
                                                           wide_shexp_meta.had_k_off, 512);
                }();
            // Wave-26B: the same two launches for a fused Q8_0_P shared expert.
            const bool wide_q8_shexp = lw.has_shexp && lw.fused_shexp_gu && lw.w_gate_inp_shexp && shexp_ff >= 512 &&
                use_wide_gguf_ops(q, M, wide, wide_mtp) && wide_q8_weight(lw.w_gate_shexp, 1024, 2048) &&
                wide_q8_weight(lw.w_down_shexp, 2048, 512) && aligned_hc(rk.d_act) && wide_q8_scratch(q);
            // Wave-40: the same two launches for a multi-slot verify step. The routed experts in between write neither d_act nor d_up.
            const bool wv_ffn = !wide_mtp && wide_verify_xmx_base(q, M, wide) && cfg.n_embd == 2048 && aligned_hc(rk.d_cur);
            const bool wv_shexp = wv_ffn && lw.has_shexp && lw.fused_shexp_gu && lw.w_gate_inp_shexp && shexp_ff >= 512 &&
                ((reinterpret_cast<uintptr_t>(lw.w_gate_inp_shexp) & 15u) == 0u) &&
                aligned_hc(rk.d_act) && aligned_hc(rk.d_up) && aligned_hc(p_out);
            const bool wv_xb_shexp = wv_shexp && qwen4_wvxmx::xb_enabled() && wide_xb_weight(lw.w_gate_shexp, 1024, 2048) &&
                wide_xb_weight(lw.w_down_shexp, 2048, 512) && xb_rotation_ok(lw.w_gate_shexp.ptr, 2048) && [&]() {
                    wide_shexp_meta = XeBit4MetaRegistry::instance().get(lw.w_down_shexp.ptr, 512);
                    return shexp_dpas_m8::valid_sign_slice(wide_shexp_meta.had_block, wide_shexp_meta.had_k_global,
                                                           wide_shexp_meta.had_k_off, 512);
                }();
            const bool wv_q8_shexp = wv_shexp && qwen4_wvxmx::q8_enabled() && wide_q8_weight(lw.w_gate_shexp, 1024, 2048) &&
                wide_q8_weight(lw.w_down_shexp, 2048, 512) && aligned_hc(wide_q8_plane_64(q));
            // The pool still holds the FP16 rotation of HC up.
            bool hc_rot_f16 = cur_pack == CurPack::wide_rot_f16;
            if (wv_xb_shexp) {
                ScopedProfSink _(pr, l_sgu, static_cast<double>(lw.w_gate_shexp.nbytes));
                hc_rot_f16 = hc_rot_f16 && wide_rot_consumer(lw.w_gate_shexp);   // else rotated anew, over it
                const auto* p = wide_verify_rotation(q, lw.w_gate_shexp, rk.d_cur, M, hc_rot_f16);
                qwen4_wvxmx::launch_xb_shexp_gate_up(q, lw.w_gate_shexp.ptr, p, rk.d_cur, lw.w_gate_inp_shexp, rk.d_act, rk.d_up, M);
                shexp_gu_done = true;
            } else if (wv_q8_shexp) {
                ScopedProfSink _(pr, l_sgu, static_cast<double>(lw.w_gate_shexp.nbytes));
                const auto* p = wide_verify_plane(q, rk.d_cur, M, 2048, cur_pack == CurPack::wide_fp16);
                qwen4_wvxmx::launch_q8_shexp_gate_up(q, lw.w_gate_shexp.ptr, p, rk.d_cur, lw.w_gate_inp_shexp, rk.d_act, rk.d_up, M);
                shexp_gu_done = true;
            } else if (wide_shexp) {
                ScopedProfSink _(pr, l_sgu, static_cast<double>(lw.w_gate_shexp.nbytes));
                const auto* p = wide_xb_rotation(q, lw.w_gate_shexp, rk.d_cur, M, true);
                qwen4_wide::xmx_wide::launch_xb_shexp_gate_up(q, lw.w_gate_shexp.ptr, p, rk.d_cur, lw.w_gate_inp_shexp,
                                                             rk.d_act, rk.d_up, M);
                shexp_gu_done = true;
            } else if (wide_q8_shexp) {
                ScopedProfSink _(pr, l_sgu, static_cast<double>(lw.w_gate_shexp.nbytes));
                const auto* p = wide_q8_input(q, rk.d_cur, nullptr, M, 2048, cur_pack == CurPack::wide_fp16);
                qwen4_wide::xmx_wide::launch_q8_shexp_gate_up(q, lw.w_gate_shexp.ptr, p, rk.d_cur, lw.w_gate_inp_shexp,
                                                             rk.d_act, rk.d_up, M);
                shexp_gu_done = true;
            } else if (const XbRows a = pf_shexp_down && M >= 1024 && lw.fused_shexp_gu && can_reuse_cur(cur_pack, GGML_XEBIT4) &&
                           lw.w_down_shexp.type == GGML_XEBIT4 && xb_rotation_ok(lw.w_down_shexp.ptr, qwen4_xb::kSff) &&
                           xb_prefill_ok(q, rk.tree_active, lw.w_gate_shexp, rk.d_act, 2 * qwen4_xb::kSff, 2048, M, wide || wide_mtp)
                           ? xb_rows(q, 2048, M) : XbRows{}; a.x) {
                ScopedProfSink _(pr, l_sgu, static_cast<double>(lw.w_gate_shexp.nbytes));
                xb_quantize_cur(q, lw.w_gate_shexp, rk.d_cur, a, M, true);
                prof_emit(qwen4_xb::launch_shexp_gate_up(q, lw.w_gate_shexp.ptr, a.x, a.scale, xb_signs(q, lw.w_down_shexp.ptr, qwen4_xb::kSff),
                                                         reinterpret_cast<sycl::half*>(rk.d_act), M));
                shexp_act_rotated = shexp_gu_done = true;
            } else
#endif
            if (lw.has_shexp && ((!wide && Md >= 33) || wide_rot) && can_reuse_cur(cur_pack, lw.w_gate_shexp.type)) {
                const int sff = lw.fused_shexp_gu ? (lw.w_gate_shexp.N / 2) : lw.w_gate_shexp.N;
                if (lw.w_gate_shexp.type == GGML_BF16 && (lw.fused_shexp_gu || lw.w_up_shexp.type == GGML_BF16) &&
                    (cfg.n_embd >= 1024) && ((cfg.n_embd % 1024) == 0)) {
                    const double sgu_b = lw.fused_shexp_gu
                        ? static_cast<double>(lw.w_gate_shexp.nbytes)
                        : static_cast<double>(lw.w_gate_shexp.nbytes + lw.w_up_shexp.nbytes);
                    ScopedProfSink _(pr, l_sgu, sgu_b);
                    launch_shexp_gate_up_swiglu_xmx(q, lw.w_gate_shexp.type, lw.w_gate_shexp.ptr,
                                                    lw.fused_shexp_gu ? nullptr : lw.w_up_shexp.ptr,
                                                    rk.d_cur, rk.d_act, sff, cfg.n_embd, M, /*reuse_p=*/((M % 32) == 0), true,
                                                    kernel_plan::gemv_runtime_plan());
                } else if (lw.fused_shexp_gu) {
                    {
                        ScopedProfSink _(pr, l_sgu, static_cast<double>(lw.w_gate_shexp.nbytes));
#ifndef B70_XE_LPG
                        // can_reuse_cur() above: the FP16 cur is still in the scratch.
                        if (const sycl::half* p =
                                q8p_prefill_ok(q, rk.tree_active, lw.w_gate_shexp, rk.d_cur, rk.d_gate, 2 * sff, cfg.n_embd, M, wide)
                                ? q8p_prefill_plane(q, rk.d_cur, M, cfg.n_embd, true) : nullptr)
                            q8p_project(q, lw.w_gate_shexp, p,
                                        !wide_mtp && q8p_int8_ok(2 * sff, cfg.n_embd, M) ? q8p_int8_plane(q, p, M, cfg.n_embd) : Q8pRows{},
                                        rk.d_gate, M);
                        else if (const XbRows a = xb_prefill_ok(q, rk.tree_active, lw.w_gate_shexp, rk.d_gate, 2 * sff, cfg.n_embd, M, wide || wide_mtp)
                                                  ? xb_rows(q, cfg.n_embd, M) : XbRows{}; a.x) {
                            xb_quantize_cur(q, lw.w_gate_shexp, rk.d_cur, a, M, true);
                            xb_project(q, lw.w_gate_shexp, a, rk.d_gate, M);
                        } else
#endif
                        launch_gemm_normed_xmx(q, lw.w_gate_shexp, rk.d_cur, rk.d_gate, 2 * sff, cfg.n_embd, M, true);
                    }
                    {
                        ScopedProfSink _(pr, l_sgu, static_cast<double>(M) * sff * 12.0);
                        launch_swiglu(q, rk.d_gate, nullptr, rk.d_act, M, sff, /*fused_gate_up=*/true);
                    }
                } else {
                    {
                        ScopedProfSink _(pr, l_sgu, static_cast<double>(lw.w_gate_shexp.nbytes));
                        launch_gemm_normed_xmx(q, lw.w_gate_shexp, rk.d_cur, rk.d_gate, sff, cfg.n_embd, M, true);
                    }
                    {
                        ScopedProfSink _(pr, l_sgu, static_cast<double>(lw.w_up_shexp.nbytes));
                        launch_gemm_normed_xmx(q, lw.w_up_shexp, rk.d_cur, rk.d_up, sff, cfg.n_embd, M, lw.w_gate_shexp.leaves_reusable_input_for(lw.w_up_shexp));
                    }
                    {
                        ScopedProfSink _(pr, l_sgu, static_cast<double>(M) * sff * 12.0);
                        launch_swiglu(q, rk.d_gate, rk.d_up, rk.d_act, M, sff, false);
                    }
                }
                shexp_gu_done = true;
            }
            static const bool use_fused_rtr = env_flag("B70_ESIMD_DECODE", true) && env_flag("B70_FUSED_ROUTER", false);
            bool router_done = false;
#ifndef B70_XE_LPG
            if (pf_router) {
                ScopedProfSink _(pr, l_rtr, static_cast<double>(lw.w_router.nbytes) + static_cast<double>(M) * cfg.n_embd * 4.0);
                const float* gate = pf_shexp_down ? lw.w_gate_inp_shexp : nullptr;
                prof_emit(qwen4_pf::launch_router(q, {lw.w_router.ptr, rk.d_cur, gate, rk.d_exp_ids, rk.d_exp_wts,
                                                      rk.d_router_logits, M, eff_top_k}));
                router_done = true;
            } else if (wv_ffn && qwen4_wvxmx::router_enabled() && cfg.expert_count == 256 && (eff_top_k == 6 || eff_top_k == 8) &&
                       lw.w_router.type == GGML_BF16 && !lw.w_router.dense_dpas_repacked && lw.w_router.N == 256 && lw.w_router.K == 2048 &&
                       aligned_hc(lw.w_router.ptr) && aligned_hc(rk.d_router_logits)) {
                ScopedProfSink _(pr, l_rtr, static_cast<double>(lw.w_router.nbytes) + static_cast<double>(M) * cfg.expert_count * 4.0);
                qwen4_wvxmx::launch_router(q, lw.w_router.ptr, rk.d_cur, rk.d_router_logits, M);
                const sycl::nd_range<1> range(M * 16, 16);
                if (eff_top_k == 6)
                    prof_emit(q.parallel_for(range, qwen4_wide::WideTop6{rk.d_router_logits, rk.d_exp_ids, rk.d_exp_wts}));
                else
                    prof_emit(q.parallel_for(range, qwen4_wide::WideTop8{rk.d_router_logits, rk.d_exp_ids, rk.d_exp_wts}));
                router_done = true;
            }
#endif
            if (router_done) {
            } else if (cfg.expert_count == 256 && (eff_top_k == 6 || eff_top_k == 8) && lw.w_router.type == GGML_BF16 &&
                !lw.w_router.dense_dpas_repacked && aligned_hc(lw.w_router.ptr) && aligned_hc(rk.d_cur) &&
                (use_wide_fast_ops(q, M, wide, wide_mtp) || use_wide_gguf_ops(q, M, wide, wide_mtp))) {
                ScopedProfSink _(pr, l_rtr, static_cast<double>(lw.w_router.nbytes) +
                                            static_cast<double>(M) * cfg.expert_count * 4.0);
#ifndef B70_XE_LPG
                if (M <= 32) {
                    qwen4_wide::xmx_wide::launch_router(q, lw.w_router.ptr, rk.d_cur, rk.d_router_logits, M);
                } else
#endif
                {
                    // The original final 1..4 rows use a different summation order.
                    // Keep that dispatch intact even when ESIMD decode is disabled.
                    const int tail = M % 8 <= 4 ? M % 8 : 0;
                    const int bulk = M - tail;
                    qwen4_wide::launch_router_logits(q, lw.w_router.ptr, rk.d_cur, rk.d_router_logits, bulk);
                    if (tail) launch_gemv_kpar<GGML_BF16>(q, lw.w_router.ptr, rk.d_cur + bulk * 2048,
                                                          rk.d_router_logits + bulk * 256, 256, 2048, tail, nullptr, false,
                                                          kernel_plan::gemv_runtime_plan());
                }
                const sycl::nd_range<1> range(M * 16, 16);
                if (eff_top_k == 6)
                    prof_emit(q.parallel_for(range, qwen4_wide::WideTop6{rk.d_router_logits, rk.d_exp_ids, rk.d_exp_wts}));
                else
                    prof_emit(q.parallel_for(range, qwen4_wide::WideTop8{rk.d_router_logits, rk.d_exp_ids, rk.d_exp_wts}));
            } else if (use_fused_rtr && (!wide || vmode) && M >= 1 && (M <= 4 || vmode) &&
                lw.w_router.type == GGML_BF16 &&
                cfg.expert_count == 256 && eff_top_k <= 16 &&
                (cfg.n_embd % 512) == 0 &&
                ((reinterpret_cast<uintptr_t>(lw.w_router.ptr) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(rk.d_cur) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(rk.d_router_logits) & 15u) == 0u)) {
                ScopedProfSink _(pr, l_rtr, static_cast<double>(lw.w_router.nbytes) +
                                            static_cast<double>(M) * cfg.expert_count * 4.0);
                if (vmode) {
                    // Verify: one M=1 fused-router launch per row, exactly as serial decode runs it.
                    const size_t ek = static_cast<size_t>(eff_top_k);
                    for (int m = 0; m < M; ++m) {
                        launch_fused_moe_router_topk_bf16_256(
                            q, reinterpret_cast<const uint16_t*>(lw.w_router.ptr),
                            rk.d_cur + static_cast<size_t>(m) * cfg.n_embd,
                            rk.d_router_logits + static_cast<size_t>(m) * cfg.expert_count,
                            reinterpret_cast<int32_t*>(rk.d_draft_prob + 3),
                            rk.d_exp_ids + static_cast<size_t>(m) * ek, rk.d_exp_wts + static_cast<size_t>(m) * ek,
                            cfg.n_embd, 1, eff_top_k);
                    }
                } else {
                    launch_fused_moe_router_topk_bf16_256(
                        q, reinterpret_cast<const uint16_t*>(lw.w_router.ptr),
                        rk.d_cur, rk.d_router_logits,
                        reinterpret_cast<int32_t*>(rk.d_draft_prob + 3),
                        rk.d_exp_ids, rk.d_exp_wts,
                        cfg.n_embd, M, eff_top_k);
                }
            } else {
                {
                    ScopedProfSink _(pr, l_rtr, static_cast<double>(lw.w_router.nbytes));
                    if (!wide && Md >= 33 && lw.w_router.type == GGML_BF16 && (cfg.n_embd % 32) == 0) {
                        if (wide_mtp || vmode || !m7::router::try_launch(q, lw.w_router.ptr, rk.d_cur,
                                rk.d_router_logits, M, cfg.expert_count, cfg.n_embd)) {
                            launch_gemm_normed_xmx(q, lw.w_router, rk.d_cur, rk.d_router_logits,
                                                   cfg.expert_count, cfg.n_embd, M, /*reuse_p=*/false, nullptr, false, true);
                        }
                    } else if (!(cfg.expert_count == 256 && cfg.n_embd == 2048 && wide_verify_p3(q, M, wide, lw.w_router, GGML_BF16, 256, 2048) &&
                                 qwen4_wvp::launch_router(q, lw.w_router.ptr, rk.d_cur, rk.d_router_logits, M))) {
                        launch_gemm(q, lw.w_router, rk.d_cur, rk.d_router_logits, cfg.expert_count, cfg.n_embd, M, nullptr, false, false, wide);
                    }
                }
                {
                    ScopedProfSink _(pr, l_rtr, static_cast<double>(M) * cfg.expert_count * 4.0);
                    launch_moe_route(q, rk.d_router_logits, M, cfg.expert_count, eff_top_k,
                                     false, true, nullptr, rk.d_exp_ids, rk.d_exp_wts, kernel_plan::ops_dispatch_plan());
                }
            }
            const qwen4_wide::MoeBatch batch{wide_slots, M, wide, wide_mtp || vmode || wide_spec_layout()};
            const bool wide_xe = batch.plain() && cfg.is_xebit4_hf && lw.fused_moe_gu &&
                lw.w_gate_exps.type == GGML_XEBIT4 && lw.w_down_exps.type == GGML_XEBIT4;
            if ((vmode || wide_xe) && M > 1 && r == 0 && w8y_route_stats::on()) {
                std::vector<int32_t> ids(static_cast<size_t>(M) * static_cast<size_t>(eff_top_k));
                q.memcpy(ids.data(), rk.d_exp_ids, ids.size() * sizeof(int32_t));
                q.wait_and_throw();
                w8y_route_stats::add(ids, M, eff_top_k);
            }

            const double exp_active_est = std::min<double>(
                static_cast<double>(l_exp),
                static_cast<double>(M) * static_cast<double>(eff_top_k) / static_cast<double>(l_ep_w)
            );
            const double gu_exp_bytes = static_cast<double>(lw.w_gate_exps.expert_bytes) +
                                        (lw.fused_moe_gu ? 0.0 : static_cast<double>(lw.w_up_exps.expert_bytes));
            const double dn_exp_bytes = static_cast<double>(lw.w_down_exps.expert_bytes);
            // Both raw I-quant dispatches reuse GateUp's plan. Only the two-pass path needs global slots.
            const bool use_iq_grouped_dn = M > 8;
            auto launch_iq_down = [&](const iquant_moe_small_m::PreparedPlan& iq_plan) {
                ScopedProfSink _(pr, l_dn, exp_active_est * dn_exp_bytes);
                const auto& down = lw.w_down_exps;
                if (use_iq_grouped_dn) {
                    iquant_moe_small_m::launch_down_and_reduce(
                        q, down.type, down.ptr, rk.d_moe_act, rk.d_exp_ids, rk.d_exp_wts, p_out,
                        M, eff_top_k, cfg.n_embd, l_ff, false, e_lo, e_hi, iq_plan);
                } else if (iquant_moe_verify_down_enabled && iquant_moe_small_m::can_launch_verify_down(
                               q, down.type, down.ptr, rk.d_moe_act, rk.d_exp_ids, rk.d_exp_wts, p_out,
                               M, eff_top_k, cfg.n_embd, l_ff, e_lo, e_hi)) {
                    iquant_moe_small_m::launch_verify_down_and_reduce(
                        q, down.type, down.ptr, rk.d_moe_act, rk.d_exp_ids, rk.d_exp_wts, p_out,
                        M, eff_top_k, cfg.n_embd, l_ff, false, e_lo, e_hi, iq_plan);
                } else {
                    launch_moe_down_reduce(
                        q, down.type, down.ptr, rk.d_moe_act, rk.d_exp_ids, rk.d_exp_wts, p_out,
                        M, eff_top_k, cfg.n_embd, l_ff, false, e_lo, e_hi, false, kernel_plan::gemv_runtime_plan());
                }
            };
            // Shared-expert gate/up of an XeBit4 layer right after the routed gate/up, which left FWHT(d_cur) in x_rot_f32.
            auto xb_shexp_gu_from_rot = [&] {
                if (shexp_gu_done || !lw.has_shexp || !lw.fused_shexp_gu ||
                    lw.w_gate_exps.type != GGML_XEBIT4 || lw.w_gate_shexp.type != GGML_XEBIT4) return;
                const int sff = lw.w_gate_shexp.N / 2;
                ScopedProfSink _(pr, l_sgu, static_cast<double>(lw.w_gate_shexp.nbytes));
#ifndef B70_XE_LPG
                // Wave-25Y: same bits, rows spread over work-groups. The rotation is the one the routed gate/up left.
                if (!qwen4_m8::try_shexp_gate_up(q, lw.w_gate_shexp.ptr, rk.d_act, sff, cfg.n_embd, M) &&
                    !(wide_verify_xb(q, M, wide) && xb_shape(lw.w_gate_shexp, 1024, 2048) && cfg.n_embd == 2048 &&
                      qwen4_wvx::launch_gate_up(q, lw.w_gate_shexp.ptr, xebit4_scratch_pool().acquire_rot_f32(q, size_t(M) * 2048), rk.d_act, M)))
#endif
                launch_xebit4_shexp_gate_up_swiglu(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), lw.w_gate_shexp.ptr, rk.d_cur, rk.d_act,
                                                   sff, cfg.n_embd, M, /*reuse_rot=*/true);
                shexp_gu_done = true;
            };
            // Wave-39 A2: the routed experts of a 16..64-row verify step in one grouped pass. It leaves FWHT(d_cur) in
            // x_rot_f32, as the M = 1 gate/up does, unless it reads the FP16 rotation of HC up. False: nothing was launched.
            auto try_wide_verify_xb_moe = [&]() -> bool {
#ifndef B70_XE_LPG
                if (!wide || wide_mtp || !vmode || quality_mode == QualityMode::Lossless || tp != 1 || !q.is_in_order() ||
                    !cfg.is_xebit4_hf || !lw.fused_moe_gu || lw.w_gate_exps.type != GGML_XEBIT4 || lw.w_down_exps.type != GGML_XEBIT4 ||
                    M < 16 || M > 64 || !qwen4_wide::wide_verify_moe_enabled()) return false;
                ScopedProfSink _(pr, l_xmx, exp_active_est * (gu_exp_bytes + dn_exp_bytes));
                // xb_shexp_gu_from_rot() needs the FP32 rotation if the shared expert is still to run.
                const bool reuse_rot = hc_rot_f16 && wide_rot_consumer(lw.w_gate_exps) && (shexp_gu_done || !lw.has_shexp);
                return qwen4_wide::try_grouped_mt1(q, lw.w_gate_exps.ptr, lw.w_down_exps.ptr, rk.d_cur, rk.d_exp_ids, rk.d_exp_wts,
                    p_out, M, eff_top_k, l_ff, cfg.n_embd, e_lo, e_hi, cfg.expert_count,
                    reuse_rot, /*wide_verify=*/true,
                    /*rot_f32_ready=*/(cur_pack == CurPack::xebit_rotated && wide_rot_consumer(lw.w_gate_exps)));
#else
                return false;
#endif
            };
            // Every kernel that takes one gate/up type is off limits to a mixed layer.
            const bool mixed_gu = qwen4_mixed_gu::is_mixed(lw.fused_moe_gu, lw.w_gate_exps.type, lw.w_up_exps.type);
            auto launch_mixed_gu = [&] {
                qwen4_mixed_gu::launch_mixed_gate_up(q, lw.w_gate_exps, lw.w_up_exps, rk.d_cur, rk.d_exp_ids, rk.d_moe_act,
                                                     M, eff_top_k, l_ff, cfg.n_embd, e_lo, e_hi);
            };
            const auto layout = lw.moe_layout;
            if (layout.down != MoeReader::Raw) {
                // A repacked tensor must use its matching reader for every M, including wide prefill.
                if (quality_mode == QualityMode::Lossless || !rk.kquant_moe_storage ||
                    (layout.uses(MoeReader::Kquant) && !kquant_moe_enabled) ||
                    (layout.uses(MoeReader::Iq3) && (!iq3_moe_enabled || !rk.has_iq3_moe_grids)) ||
                    (layout.uses(MoeReader::Iq12) && (!iq12_moe_enabled || !rk.has_iq12_moe_grids)))
                    throw std::logic_error("Qwen4 MoE layout does not match the active mode");
                if (!shexp_gu_done) try_shexp_dpas_gu(nullptr);
                const bool down_only = layout.gu == MoeReader::Raw;
                if (mixed_gu && !down_only) throw std::logic_error("Qwen4 mixed MoE gate/up cannot use a packed reader");
                const uint8_t* up = lw.fused_moe_gu ? nullptr : lw.w_up_exps.ptr;
                if (down_only) {
                    // The fused prefill path also consumes down weights. Run only its gate/up stage
                    // here; both existing GU readers scatter FP32 to [M, eff_top_k, l_ff].
                    ScopedProfSink _(pr, l_gu, exp_active_est * gu_exp_bytes);
                    if (mixed_gu) {
                        launch_mixed_gu();   // the down-only reader below still runs, once
                    } else if (!wide && iquant_moe_grouped_enabled && M >= 2 && (l_ff >= 256 || M > 8) &&
                        iquant_moe_small_m::can_launch_gate_up(
                            q, lw.w_gate_exps.type, lw.w_gate_exps.ptr, up, rk.d_cur,
                            rk.d_exp_ids, rk.d_moe_act, M, eff_top_k, l_ff, cfg.n_embd, e_lo, e_hi)) {
                        (void)iquant_moe_small_m::prepare_and_launch_gate_up(
                            q, lw.w_gate_exps.type, false, lw.w_gate_exps.ptr, up, rk.d_cur,
                            rk.d_exp_ids, rk.d_moe_act, M, eff_top_k, l_ff, cfg.n_embd, e_lo, e_hi, 0, false,
                            iq3s_gu_stats_sink());
                    } else if (wide) {
                        launch_moe_gate_up_act_scalar(q, lw.w_gate_exps.type, false, lw.w_gate_exps.ptr, up, rk.d_cur,
                                                      rk.d_exp_ids, rk.d_moe_act, M, eff_top_k, l_ff, cfg.n_embd, e_lo, e_hi,
                                                      kernel_plan::gemv_runtime_plan());
                    } else {
                        launch_moe_gate_up_act(q, lw.w_gate_exps.type, false, lw.w_gate_exps.ptr, up, rk.d_cur,
                                               rk.d_exp_ids, rk.d_moe_act, M, eff_top_k, l_ff, cfg.n_embd, e_lo, e_hi, true,
                                               kernel_plan::gemv_runtime_plan());
                    }
                }
                auto* storage = rk.kquant_moe_storage;
                const auto ws = KquantMoeStorage::view(storage, rk.has_iq3_moe_grids,
                    rk.has_iq12_moe_grids ? reinterpret_cast<sycl::half*>(rk.d_moe_act) : nullptr);
                const bool grouped = M > KquantMoeStorage::rows && kquant_grouped_prefill &&
                    layout.gu == MoeReader::Kquant && layout.down == MoeReader::Kquant &&
                    lw.w_down_exps.type != GGML_Q8_0;
                const int batch = grouped ? M : KquantMoeStorage::rows;
                bool prefill_done = false;
#ifndef B70_XE_LPG
                if (grouped && prefill_fast_on && !wide && !wide_mtp && !vmode && tp == 1 &&
                    !cfg.is_xebit4_hf && up && cfg.expert_count == 256 && e_lo == 0 && e_hi == 256 && l_ff == 512 &&
                    cfg.n_embd == 2048 && hc_dim == 8192 && M <= prefill_mb_cap && eff_top_k <= cfg.expert_used_count &&
                    lw.w_up_exps.type == lw.w_gate_exps.type &&
                    rk.d_exp_ids && rk.d_exp_wts &&
                    !(reinterpret_cast<uintptr_t>(rk.d_exp_ids) & 3u) &&
                    !(reinterpret_cast<uintptr_t>(rk.d_exp_wts) & 3u) &&
                    qwen4_wide::xmx_wide::pf_moe_ok(q, lw.w_gate_exps.type, lw.w_down_exps.type,
                        {lw.w_gate_exps.ptr, up, lw.w_down_exps.ptr, rk.d_cur, rk.d_moe_act, rk.d_hc_gate, p_out}, M, eff_top_k)) {
                    // The FP16 slots [M * top_k, E] fit d_hc_gate [prefill_mb_cap, 4 * E] FP32, which HC pre has consumed.
                    namespace xw = qwen4_wide::xmx_wide;
                    auto plan = KquantMoeStorage::grouped_plan(storage, M * eff_top_k, 0, 256);
                    plan.m_tile = 32;
                    plan.max_tiles = moe_max_tiles_bound(M * eff_top_k, 32, 0, 256);
                    auto* act = reinterpret_cast<sycl::half*>(rk.d_moe_act);
                    // Gate/up and down must agree on the format of the activations, so one flag decides for both.
                    const bool approx = quality_mode != QualityMode::Lossless && !::b70::verify_mode_on();
                    const bool kq_i8 = kq_int8_prefill_on && approx && xw::kq_pf_ok(lw.w_gate_exps.type, lw.w_down_exps.type, eff_top_k);
                    {
                        ScopedProfSink _(pr, l_gu, exp_active_est * gu_exp_bytes);
                        if (approx && kq_fast_v2 >= 1 && eff_top_k >= 2) xw::launch_kq_pf_plan(q, rk.d_exp_ids, plan, M, eff_top_k);
                        else launch_moe_group_plan(q, rk.d_exp_ids, M, eff_top_k, 0, 256, plan.m_tile, plan);
                        if (kq_i8) xw::launch_kq_pf_gate_up(q, lw.w_gate_exps.type, lw.w_gate_exps.ptr, up, rk.d_cur, rk.d_moe_act, plan, M, eff_top_k, kq_fast_v2 >= 2);
                        else xw::launch_pf_moe_gate_up(q, lw.w_gate_exps.type, lw.w_gate_exps.ptr, up, rk.d_cur, act, plan, M * eff_top_k);
                    }
                    ScopedProfSink _(pr, l_dn, exp_active_est * dn_exp_bytes);
                    if (kq_i8) xw::launch_kq_pf_down(q, lw.w_down_exps.type, lw.w_down_exps.ptr, rk.d_moe_act, reinterpret_cast<sycl::half*>(rk.d_hc_gate),
                                                     rk.d_exp_wts, p_out, plan, M, eff_top_k, kq_fast_v2 >= 2);
                    else xw::launch_pf_moe_down(q, lw.w_down_exps.type, lw.w_down_exps.ptr, act, reinterpret_cast<sycl::half*>(rk.d_hc_gate),
                                                rk.d_exp_ids, rk.d_exp_wts, p_out, plan, M, eff_top_k);
                    prefill_done = true;
                }
#endif
                for (int m0 = prefill_done ? M : 0; m0 < M; m0 += batch) {
                    const int rows = std::min(batch, M - m0);
                    const size_t row = size_t(m0) * cfg.n_embd, pair = size_t(m0) * eff_top_k;
                    const auto* ids = rk.d_exp_ids + pair;
                    const auto* wts = rk.d_exp_wts + pair;
                    const auto ev = [&] {
                        if (grouped) {
                            if (!q.is_in_order() || M > prefill_mb_cap)
                                throw std::logic_error("Qwen4 grouped MoE needs ordered rank scratch");
                            const auto plan = KquantMoeStorage::grouped_plan(storage, M * eff_top_k, e_lo, e_hi);
                            {
                                ScopedProfSink _(pr, l_gu, 0);
#ifndef B70_XE_LPG
                                // Wave-26C: the same tiles from a rank sort.
                                if (use_wide_gguf_ops(q, M, wide, wide_mtp) && cfg.expert_count == 256 &&
                                    e_lo == 0 && e_hi == 256 &&
                                    M * eff_top_k <= qwen4_wide::xmx_wide::RoutePlan::MaxRoutes) {
                                    qwen4_wide::xmx_wide::launch_route_plan(q, ids, M, eff_top_k, plan);
                                } else
#endif
                                launch_moe_group_plan(q, ids, M, eff_top_k, e_lo, e_hi, plan.m_tile, plan);
                            }
                            // Shared-expert down has not yet written d_shexp_out. Its M*E floats fit
                            // FP16 X plus FP32 sums for every 32 elements. HC pre has consumed d_hc_gate.
                            const size_t x_elems = size_t(M) * cfg.n_embd;
                            const kquant_moe_dpas::MoeDpasScratchM8 grouped_ws{
                                .d_n_unique = plan.d_num_tiles, .d_u_exp = plan.d_tile_exp,
                                .d_u_cnt = plan.d_tile_len, .d_u_tok = plan.d_sorted_tok,
                                .d_u_slot = plan.d_sorted_slot, .d_px = reinterpret_cast<sycl::half*>(rk.d_shexp_out),
                                .d_sx_t = rk.d_shexp_out + x_elems / 2,
                                .d_act_hf = reinterpret_cast<sycl::half*>(rk.d_moe_act), .d_down_slot = rk.d_hc_gate};
                            return kquant_moe_dpas::launch_kquant_moe_grouped_prefill(
                                q, lw.w_gate_exps.type, lw.w_down_exps.type, lw.w_gate_exps.ptr, up,
                                lw.w_down_exps.ptr, rk.d_cur, ids, wts, p_out, grouped_ws, plan.d_tile_start,
                                plan.max_tiles, size_t(prefill_mb_cap) * hc_dim, M, eff_top_k, cfg.n_embd,
                                l_ff, cfg.n_embd, e_lo, e_hi,
                                [&](const sycl::event& down, const sycl::event& reduce, int width) {
                                    if (pr) {
                                        pr->add_event(l_dn, down, exp_active_est * dn_exp_bytes * width / cfg.n_embd);
                                        pr->add_event(l_dn, reduce, 0);
                                    }
                                }, kernel_plan::kquant_down_plan());
                        }
                        if (layout.uses(MoeReader::Iq12)) {
                            const iq12_moe_dpas::MoeIq12ScratchM8 ws12{
                                ws, storage->iq12.s, storage->iq12.xs, storage->iq12.xxs, storage->iq12.m};
                            return iq12_moe_dpas::launch_iquant_moe_ffn_dpas_m8(
                                q, lw.w_gate_exps.type, lw.w_down_exps.type, lw.w_gate_exps.ptr, up, lw.w_down_exps.ptr,
                                rk.d_cur + row, down_only ? rk.d_moe_act + pair * l_ff : nullptr,
                                ids, wts, p_out + row, ws, ws12, rows, eff_top_k, cfg.n_embd, l_ff, e_lo, e_hi);
                        }
                        if (down_only) {
                            return iq3_moe_dpas::launch_iq3_moe_down_dpas_m8_f32(
                                q, lw.w_down_exps.type, lw.w_down_exps.ptr, rk.d_moe_act + pair * l_ff,
                                ids, wts, p_out + row, ws, rows, eff_top_k, cfg.n_embd, l_ff, false, e_lo, e_hi);
                        }
                        if (layout.down == MoeReader::Iq3) {
                            return iq3_moe_dpas::launch_iq3_moe_ffn_dpas_m8(
                                q, lw.w_gate_exps.type, lw.w_down_exps.type, lw.w_gate_exps.ptr, up, lw.w_down_exps.ptr,
                                rk.d_cur + row, ids, wts, p_out + row, ws,
                                rows, eff_top_k, cfg.n_embd, l_ff, cfg.n_embd, false, e_lo, e_hi);
                        }
                        return kquant_moe_dpas::launch_kquant_moe_ffn_dpas_m8(
                            q, lw.w_gate_exps.type, lw.w_down_exps.type, lw.w_gate_exps.ptr, up, lw.w_down_exps.ptr,
                            rk.d_cur + row, ids, wts, p_out + row, ws,
                            rows, eff_top_k, cfg.n_embd, l_ff, cfg.n_embd, false, e_lo, e_hi,
                            kernel_plan::kquant_down_plan());
                    }();
                    if (pr) {
                        const double experts = std::min<double>(l_exp, double(rows * eff_top_k) / l_ep_w);
                        pr->add_event(down_only ? l_dn : l_gu, ev.pack, 0);
                        if (!down_only) pr->add_event(l_gu, ev.gate_up, experts * gu_exp_bytes);
                        if (!grouped) {
                            pr->add_event(l_dn, ev.down, experts * dn_exp_bytes);
                            pr->add_event(l_dn, ev.reduce, 0);
                        }
                    }
                }
            } else if (wide_xe) {
                // One GPU grouping plan for both stages. Each tile shares the expert
                // across up to eight pairs, then reduces in the original top-k order.
                // The BF16 router does not touch the XeBit4 rotation pool.
                if (batch.grouped(wide_fast_b32, quality_mode, q8_kv, tp, cfg.n_embd, l_ff,
                                  cfg.expert_count, eff_top_k) && q.is_in_order()) {
                    ScopedProfSink _(pr, l_xmx, exp_active_est * (gu_exp_bytes + dn_exp_bytes));
#ifndef B70_XE_LPG
                    if (!qwen4_wide::try_grouped_mt1(q, lw.w_gate_exps.ptr, lw.w_down_exps.ptr,
                            rk.d_cur, rk.d_exp_ids, rk.d_exp_wts, p_out,
                            M, eff_top_k, l_ff, cfg.n_embd, e_lo, e_hi, cfg.expert_count, wide_rot))
#endif
                    {
                        launch_moe_ffn_xebit4_xmx(q, lw.w_gate_exps.ptr, lw.w_down_exps.ptr,
                            rk.d_cur, rk.d_exp_ids, rk.d_exp_wts, p_out,
                            M, eff_top_k, l_ff, cfg.n_embd, false, e_lo, e_hi, cfg.expert_count, wide_rot,
                            kernel_plan::gemv_runtime_plan());
                    }
                } else {
                    // Same two calls as launch_moe_ffn(exact_fp32=true), with separate
                    // event sinks so the control and Lossless have comparable buckets.
                    {
                        ScopedProfSink _(pr, l_gu, exp_active_est * gu_exp_bytes);
                        launch_xebit4_moe_gate_up_act_esimd(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), lw.w_gate_exps.ptr, rk.d_cur, rk.d_exp_ids,
                            rk.d_moe_act, M, eff_top_k, l_ff, cfg.n_embd, e_lo, e_hi);
                    }
                    {
                        ScopedProfSink _(pr, l_dn, exp_active_est * dn_exp_bytes);
                        launch_xebit4_moe_down_reduce_esimd(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), lw.w_down_exps.ptr, rk.d_moe_act, rk.d_exp_ids,
                            rk.d_exp_wts, p_out, M, eff_top_k, cfg.n_embd, l_ff, false, e_lo, e_hi);
                    }
                }
            } else if (try_wide_verify_xb_moe()) {
                xb_shexp_gu_from_rot();
            } else if (Md == 1 || (Md <= 7 && lw.w_gate_exps.type == GGML_XEBIT4)) {
                const uint8_t* up_exps = lw.fused_moe_gu ? nullptr : lw.w_up_exps.ptr;
                const bool gu_same_type = lw.fused_moe_gu || lw.w_up_exps.type == lw.w_gate_exps.type;
                const bool use_iq_grouped =
                    !wide && iquant_moe_grouped_enabled && M >= 2 && (l_ff >= 256 || M > 8) &&
                    lw.w_gate_exps.type != GGML_XEBIT4 && gu_same_type &&
                    iquant_moe_small_m::can_launch_ffn(
                        q, lw.w_gate_exps.type, lw.w_down_exps.type,
                        lw.w_gate_exps.ptr, up_exps, lw.w_down_exps.ptr,
                        rk.d_cur, rk.d_exp_ids, rk.d_exp_wts, rk.d_moe_act, p_out,
                        M, eff_top_k, l_ff, cfg.n_embd, cfg.n_embd, e_lo, e_hi);
                if (use_iq_grouped) {
                    iquant_moe_small_m::PreparedPlan iq_plan{};
                    {
                        ScopedProfSink _(pr, l_gu, exp_active_est * gu_exp_bytes);
                        iq_plan = iquant_moe_small_m::prepare_and_launch_gate_up(
                            q, lw.w_gate_exps.type, false, lw.w_gate_exps.ptr, up_exps,
                            rk.d_cur, rk.d_exp_ids, rk.d_moe_act,
                            M, eff_top_k, l_ff, cfg.n_embd, e_lo, e_hi,
                            use_iq_grouped_dn ? cfg.n_embd : 0, false, iq3s_gu_stats_sink());
                    }
                    try_shexp_dpas_gu(nullptr);
                    launch_iq_down(iq_plan);
                } else {
                bool moe_act_rot = false;
                bool moe_w8g_grouped = false;  // Wave-8G grouped M = 6..8 gate-up ran; down must use the grouped path
                if (lw.w_gate_exps.type == GGML_XEBIT4 && lw.w_down_exps.type == GGML_XEBIT4 && lw.fused_moe_gu) {
                    ScopedProfSink _(pr, l_gu, exp_active_est * gu_exp_bytes);
                    // Wave-8G: unique-expert grouped gate-up (writes the unrotated activation; X_rot stays FWHT(d_cur)
                    // for the shared-expert gate-up below). Per-row bits equal the M = 1 kernels.
                    if ((cfg.n_embd % 32) == 0 && (l_ff / 64) >= 4) {
                        moe_w8g_grouped = try_launch_xebit4_moe_grouped_gu_w8g(
                            q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), lw.w_gate_exps.ptr, lw.w_down_exps.ptr, rk.d_cur, rk.d_exp_ids, rk.d_moe_act,
                            M, eff_top_k, l_ff, cfg.n_embd, cfg.n_embd, e_lo, e_hi,
                            /*reuse_rot=*/cur_pack == CurPack::xebit_rotated);
                    }
                    if (!moe_w8g_grouped) {
                        moe_act_rot = launch_xebit4_moe_gate_up_act_fwht_esimd(
                            q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), lw.w_gate_exps.ptr, lw.w_down_exps.ptr, rk.d_cur, rk.d_exp_ids, rk.d_moe_act,
                            M, eff_top_k, l_ff, cfg.n_embd, e_lo, e_hi, /*reuse_rot=*/cur_pack == CurPack::xebit_rotated);
                    }
                    if (!moe_w8g_grouped && !moe_act_rot) {
                        launch_xebit4_moe_gate_up_act_esimd(
                            q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), lw.w_gate_exps.ptr, rk.d_cur, rk.d_exp_ids, rk.d_moe_act,
                            M, eff_top_k, l_ff, cfg.n_embd, e_lo, e_hi, /*reuse_rot=*/cur_pack == CurPack::xebit_rotated);
                    }
                } else if (mixed_gu) {
                    ScopedProfSink _(pr, l_gu, exp_active_est * gu_exp_bytes);
                    launch_mixed_gu();
                } else {
                    ScopedProfSink _(pr, l_gu, exp_active_est * gu_exp_bytes);
                    launch_moe_gate_up_act(q, lw.w_gate_exps.type, false,
                                           lw.w_gate_exps.ptr, lw.fused_moe_gu ? nullptr : lw.w_up_exps.ptr,
                                           rk.d_cur, rk.d_exp_ids, rk.d_moe_act,
                                           M, eff_top_k, l_ff, cfg.n_embd, e_lo, e_hi, false,
                                           kernel_plan::gemv_runtime_plan());
                }
                // For XeBit4 M<=7: run fused shared-expert Gate+Up+SwiGLU immediately while x_rot_f32 holds FWHT(d_cur)!
                try_shexp_dpas_gu(lw.fused_moe_gu && lw.w_gate_exps.type == GGML_XEBIT4 ? &lw.w_gate_exps : nullptr);
                xb_shexp_gu_from_rot();
                {
                    ScopedProfSink _(pr, l_dn, exp_active_est * dn_exp_bytes);
                    if (moe_w8g_grouped) {
                        launch_xebit4_moe_grouped_down_w8g(
                            q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), lw.w_down_exps.ptr, rk.d_moe_act, rk.d_exp_wts, p_out,
                            M, eff_top_k, cfg.n_embd, l_ff, false, e_lo, e_hi);
                    } else if (lw.w_down_exps.type == GGML_XEBIT4) {
                        launch_xebit4_moe_down_reduce_esimd(
                            q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), lw.w_down_exps.ptr, rk.d_moe_act, rk.d_exp_ids, rk.d_exp_wts, p_out,
                            M, eff_top_k, cfg.n_embd, l_ff, false, e_lo, e_hi, /*act_already_rot=*/moe_act_rot);
                    } else {
                        // Q5_K and Q6_K select their decode ESIMD kernel only for actual M <= 8.
                        const bool tiled = wide && vmode &&
                            (lw.w_down_exps.type == GGML_Q5_K || lw.w_down_exps.type == GGML_Q6_K);
                        const int tile = tiled ? ::b70::kVerifyChunkMax : M;
                        for (int off = 0; off < M; off += tile) {
                            const size_t pair = size_t(off) * eff_top_k;
                            launch_moe_down_reduce(q, lw.w_down_exps.type, lw.w_down_exps.ptr,
                                                   rk.d_moe_act + pair * l_ff, rk.d_exp_ids + pair, rk.d_exp_wts + pair,
                                                   p_out + size_t(off) * cfg.n_embd, std::min(tile, M - off), eff_top_k,
                                                   cfg.n_embd, l_ff, false, e_lo, e_hi, false,
                                                   kernel_plan::gemv_runtime_plan());
                        }
                    }
                }
                }
            } else {
                try_shexp_dpas_gu(nullptr);
                const uint8_t* up_exps = lw.fused_moe_gu ? nullptr : lw.w_up_exps.ptr;
                const bool gu_same_type = lw.fused_moe_gu || lw.w_up_exps.type == lw.w_gate_exps.type;
                const bool iq1s_exact = quality_mode == QualityMode::Lossless &&
                    (lw.w_gate_exps.type == GGML_IQ1_S || lw.w_down_exps.type == GGML_IQ1_S);
                if (!wide && iquant_moe_grouped_enabled && M >= 2 && (l_ff >= 256 || M > 8) &&
                    M * eff_top_k <= 512 && (Md < 64 || iq1s_exact) && gu_same_type &&
                    iquant_moe_small_m::can_launch_ffn(
                        q, lw.w_gate_exps.type, lw.w_down_exps.type,
                        lw.w_gate_exps.ptr, up_exps, lw.w_down_exps.ptr,
                        rk.d_cur, rk.d_exp_ids, rk.d_exp_wts, rk.d_moe_act, p_out,
                        M, eff_top_k, l_ff, cfg.n_embd, cfg.n_embd, e_lo, e_hi)) {
                    iquant_moe_small_m::PreparedPlan iq_plan{};
                    {
                        ScopedProfSink _(pr, l_gu, exp_active_est * gu_exp_bytes);
                        iq_plan = iquant_moe_small_m::prepare_and_launch_gate_up(
                            q, lw.w_gate_exps.type, false, lw.w_gate_exps.ptr, up_exps,
                            rk.d_cur, rk.d_exp_ids, rk.d_moe_act,
                            M, eff_top_k, l_ff, cfg.n_embd, e_lo, e_hi,
                            use_iq_grouped_dn ? cfg.n_embd : 0, false, iq3s_gu_stats_sink());
                    }
                    launch_iq_down(iq_plan);
                } else {
#ifndef B70_XE_LPG
                bool xb_pf_done = false;
                // Wave-26L. The shared-expert gate/up above has already read the HC rotation, or rebuilds its own below.
                if (xebit4_prefill_fast_on && ::b70::xebit4_int8_prefill_enabled() && quality_mode != QualityMode::Lossless &&
                    !wide && !wide_mtp && !vmode && tp == 1 &&
                    cfg.is_xebit4_hf && lw.fused_moe_gu && lw.w_gate_exps.type == GGML_XEBIT4 && lw.w_down_exps.type == GGML_XEBIT4 &&
                    cfg.expert_count == 256 && e_lo == 0 && e_hi == 256 && l_ff == 512 && cfg.n_embd == 2048 && hc_dim == 8192 &&
                    M <= prefill_mb_cap && eff_top_k <= cfg.expert_used_count) {
                    namespace xw = qwen4_wide::xmx_wide;
                    // Scratch: d_moe_act [M * top_k, 512] FP32, d_hc_gate [M, 4 * E] FP32, which HC pre has consumed, and the
                    // pool's INT8 rows, whose earlier consumers have been launched.
                    const XbRows xr = int64_t(M) * eff_top_k >= xw::kXbPfMinRoutes ? xb_rows(q, 2048, M) : XbRows{};
                    const xw::XbPfArgs args{lw.w_gate_exps.ptr, lw.w_down_exps.ptr, rk.d_cur, rk.d_exp_ids, rk.d_exp_wts,
                                            reinterpret_cast<int8_t*>(rk.d_moe_act), reinterpret_cast<sycl::half*>(rk.d_hc_gate),
                                            p_out, M, eff_top_k, cur_pack == CurPack::xebit_rotated && wide_rot_consumer(lw.w_gate_exps), xr.x, xr.scale};
                    if (xw::xb_pf_ok(q, args)) {
                        MoeGroupPlan plan;
                        {
                            ScopedProfSink _(pr, l_gu, exp_active_est * gu_exp_bytes);
                            plan = xebit4_plan_v2 && !::b70::verify_mode_on() && xw::KqBufs::fits(eff_top_k)
                                ? xw::launch_xb_pf_gate_up(q, args, [&](const MoeGroupPlan& p) { xw::launch_kq_pf_plan(q, args.ids, p, M, eff_top_k); })
                                : xw::launch_xb_pf_gate_up(q, args);
                        }
                        ScopedProfSink _(pr, l_dn, exp_active_est * dn_exp_bytes);
                        xw::launch_xb_pf_down(q, args, plan);
                        xb_pf_done = true;
                    }
                }
                if (!xb_pf_done)
#endif
                {
                if (mixed_gu) {
                    // The stagewise tail of launch_moe_ffn, with the same FP32 policy for down.
                    const bool exact_fp32 = wide || vmode || iq1s_exact || quality_mode == QualityMode::Lossless;
                    {
                        ScopedProfSink _(pr, l_gu, exp_active_est * gu_exp_bytes);
                        launch_mixed_gu();
                    }
                    ScopedProfSink _(pr, l_dn, exp_active_est * dn_exp_bytes);
                    launch_moe_down_reduce(q, lw.w_down_exps.type, lw.w_down_exps.ptr, rk.d_moe_act, rk.d_exp_ids, rk.d_exp_wts,
                                           p_out, M, eff_top_k, cfg.n_embd, l_ff, false, e_lo, e_hi, !exact_fp32,
                                           kernel_plan::gemv_runtime_plan(), exact_fp32);
                } else {
                ScopedProfSink _(pr, l_xmx, exp_active_est * (gu_exp_bytes + dn_exp_bytes));
                launch_moe_ffn(q, lw.w_gate_exps.type, lw.w_down_exps.type, false,
                               lw.w_gate_exps.ptr, up_exps, lw.w_down_exps.ptr,
                               rk.d_cur, rk.d_exp_ids, rk.d_exp_wts, rk.d_moe_act, p_out,
                               M, eff_top_k, l_ff, cfg.n_embd, false, e_lo, e_hi, cfg.expert_count,
                               /*exact_fp32=*/(wide || iq1s_exact),
                               /*reuse_rot_f16=*/(cur_pack == CurPack::xebit_rotated && !wide),
                               kernel_plan::gemv_runtime_plan());
                }
                }
                }
            }
            if (cfg.expert_weights_scale != 1.0f) {
                const float sc = cfg.expert_weights_scale;
                const size_t cnt = static_cast<size_t>(M) * cfg.n_embd;
                const int wg = 256;
                const size_t glob = ((cnt + wg - 1) / wg) * wg;
                float* p = p_out;
                ScopedProfSink _(pr, l_dn, static_cast<double>(cnt) * 8.0);
                prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
                    size_t i = it.get_global_id(0);
                    if (i < cnt) p[i] *= sc;
                }));
            }
            if (lw.has_shexp) {
                const int sff = lw.fused_shexp_gu ? (lw.w_gate_shexp.N / 2) : lw.w_gate_shexp.N;
                static const bool esimd_decode_on = env_flag("B70_ESIMD_DECODE", true);
                const bool sgu_bf16_ok = (lw.w_gate_shexp.type == GGML_BF16 && (cfg.n_embd % 1024 == 0));
                const bool sgu_type_ok =
                    (lw.fused_shexp_gu || (lw.w_gate_shexp.type == lw.w_up_shexp.type)) &&
                    ((lw.w_gate_shexp.type == GGML_Q8_0_P && (cfg.n_embd % 64 == 0)) ||
                     (lw.w_gate_shexp.type == GGML_Q8_0   && (cfg.n_embd % 32 == 0)) ||
                     (lw.w_gate_shexp.raw_q5_k() && (lw.fused_shexp_gu || lw.w_up_shexp.raw_q5_k()) &&
                      cfg.n_embd % 256 == 0) ||
                     sgu_bf16_ok);
                const bool can_fuse_sgu = (Md <= 7) && sgu_type_ok && (!sgu_bf16_ok || esimd_decode_on);
                const bool can_fuse_sgu_xmx = (Md >= 8) && sgu_type_ok && (cfg.n_embd >= 1024) && ((cfg.n_embd % 1024) == 0);
                const double sgu_bytes = lw.fused_shexp_gu
                    ? static_cast<double>(lw.w_gate_shexp.nbytes)
                    : static_cast<double>(lw.w_gate_shexp.nbytes + lw.w_up_shexp.nbytes);
                if (!shexp_gu_done && can_fuse_sgu) {
                    ScopedProfSink _(pr, l_sgu, sgu_bytes);
                    if (!(lw.fused_shexp_gu && cfg.n_embd == 2048 && wide_verify_p3(q, M, wide, lw.w_gate_shexp, GGML_Q8_0_P, 1024, 2048) &&
                          qwen4_wvp::launch_gate_up(q, lw.w_gate_shexp.ptr, rk.d_cur, rk.d_act, M)))
                    launch_shexp_gate_up_swiglu(q, lw.w_gate_shexp.type, lw.w_gate_shexp.ptr,
                                                lw.fused_shexp_gu ? nullptr : lw.w_up_shexp.ptr,
                                                rk.d_cur, rk.d_act, sff, cfg.n_embd, M, kernel_plan::gemv_runtime_plan());
                } else if (!shexp_gu_done && can_fuse_sgu_xmx) {
                    ScopedProfSink _(pr, l_sgu, sgu_bytes);
                    launch_shexp_gate_up_swiglu_xmx(q, lw.w_gate_shexp.type, lw.w_gate_shexp.ptr,
                                                    lw.fused_shexp_gu ? nullptr : lw.w_up_shexp.ptr,
                                                    rk.d_cur, rk.d_act, sff, cfg.n_embd, M, false, !wide,
                                                    kernel_plan::gemv_runtime_plan());
                } else if (!shexp_gu_done && lw.fused_shexp_gu) {
                    {
                        ScopedProfSink _(pr, l_sgu, static_cast<double>(lw.w_gate_shexp.nbytes));
                        if (cur_pack != CurPack::none ||
                            !try_q5k_prefill(q, rk.tree_active, lw.w_gate_shexp, rk.d_cur, rk.d_gate, 2 * sff, cfg.n_embd, M, wide || wide_mtp))
                            launch_gemm_normed_xmx(q, lw.w_gate_shexp, rk.d_cur, rk.d_gate, 2 * sff, cfg.n_embd, M, /*reuse_p=*/false, nullptr, false, !wide);
                    }
                    {
                        ScopedProfSink _(pr, l_sgu, static_cast<double>(M) * sff * 12.0);
                        launch_swiglu(q, rk.d_gate, nullptr, rk.d_act, M, sff, /*fused_gate_up=*/true);
                    }
                } else if (!shexp_gu_done) {
                    {
                        ScopedProfSink _(pr, l_sgu, static_cast<double>(lw.w_gate_shexp.nbytes));
                        launch_gemm_normed_xmx(q, lw.w_gate_shexp, rk.d_cur, rk.d_gate, sff, cfg.n_embd, M, false, nullptr, false, !wide);
                    }
                    {
                        ScopedProfSink _(pr, l_sgu, static_cast<double>(lw.w_up_shexp.nbytes));
                        launch_gemm_normed_xmx(q, lw.w_up_shexp, rk.d_cur, rk.d_up, sff, cfg.n_embd, M, lw.w_gate_shexp.leaves_reusable_input_for(lw.w_up_shexp), nullptr, false, !wide);
                    }
                    {
                        ScopedProfSink _(pr, l_sgu, static_cast<double>(M) * sff * 12.0);
                        launch_swiglu(q, rk.d_gate, rk.d_up, rk.d_act, M, sff, false);
                    }
                }
                bool shexp_down_fused = false;
#ifndef B70_XE_LPG
                if (wv_xb_shexp) {
                    ScopedProfSink _(pr, l_sdn, static_cast<double>(lw.w_down_shexp.nbytes));
                    const int8_t* signs = xebit4_scratch_pool().get_signs(q, wide_shexp_meta.had_seed, wide_shexp_meta.had_k_global) + wide_shexp_meta.had_k_off;
                    if ((reinterpret_cast<uintptr_t>(signs) & 3u) != 0u) throw std::runtime_error("Qwen4: unaligned XeBit4 signs");
                    qwen4_wvxmx::launch_xb_shexp_down(q, lw.w_down_shexp.ptr, rk.d_act, rk.d_up, signs, p_out, M);
                    shexp_down_fused = true;
                } else if (wv_q8_shexp) {
                    ScopedProfSink _(pr, l_sdn, static_cast<double>(lw.w_down_shexp.nbytes));
                    qwen4_wvxmx::launch_q8_shexp_down(q, lw.w_down_shexp.ptr, rk.d_act, rk.d_up, p_out, M);
                    shexp_down_fused = true;
                } else if (wide_shexp) {
                    ScopedProfSink _(pr, l_sdn, static_cast<double>(lw.w_down_shexp.nbytes));
                    const int8_t* signs = xebit4_scratch_pool().get_signs(q, wide_shexp_meta.had_seed, wide_shexp_meta.had_k_global);
                    qwen4_wide::xmx_wide::launch_xb_shexp_down(q, lw.w_down_shexp.ptr, rk.d_act, rk.d_up,
                                                              signs + wide_shexp_meta.had_k_off, p_out, M);
                    shexp_down_fused = true;
                } else if (wide_q8_shexp) {
                    ScopedProfSink _(pr, l_sdn, static_cast<double>(lw.w_down_shexp.nbytes));
                    qwen4_wide::xmx_wide::launch_q8_shexp_down(q, lw.w_down_shexp.ptr, rk.d_act, rk.d_up, p_out, M);
                    shexp_down_fused = true;
                } else
#endif
                if (q8p_shexp_dpas) {
                    ScopedProfSink _(pr, l_sdn, static_cast<double>(lw.w_down_shexp.nbytes));
                    prof_emit(q80p_shexp_dpas_m8::launch_down(q, *q8p_shexp_dpas));
                    shexp_down_fused = true;
                } else if (shexp_dpas) {
                    ScopedProfSink _(pr, l_sdn, static_cast<double>(lw.w_down_shexp.nbytes));
                    prof_emit(shexp_dpas_m8::launch_down(q, *shexp_dpas));
                    shexp_down_fused = true;
                } else if ((!wide || vmode) && lw.w_down_shexp.type == GGML_XEBIT4 && Md <= 8 &&
                    (sff == 512 || sff == 256 || sff == 128) && cfg.n_embd == 2048) {
                    ScopedProfSink _(pr, l_sdn, static_cast<double>(lw.w_down_shexp.nbytes));
#ifndef B70_XE_LPG
                    // Wave-25Y: one launch for every M = 1..8 (M = 7..8 ran a prep and a down launch), same bits.
                    shexp_down_fused = qwen4_m8::try_shexp_down(q, lw.w_down_shexp.ptr, rk.d_act, rk.d_cur,
                                                                lw.w_gate_inp_shexp, p_out, cfg.n_embd, sff, M);
                    if (!shexp_down_fused && sff == 512 && wide_verify_xb(q, M, wide) && xb_shape(lw.w_down_shexp, 2048, 512)) {
                        const auto meta = XeBit4MetaRegistry::instance().get(lw.w_down_shexp.ptr, sff);
                        if (meta.had_block == 128) {
                            auto& pool = xebit4_scratch_pool();
                            // The last reader of the layer's rotated d_cur has been launched, so its scratch is free.
                            shexp_down_fused = qwen4_wvx::launch_down(q, lw.w_down_shexp.ptr, rk.d_act, rk.d_cur, lw.w_gate_inp_shexp,
                                pool.get_signs(q, meta.had_seed, meta.had_k_global > 0 ? meta.had_k_global : sff) + meta.had_k_off,
                                p_out, pool.acquire_rot_f32(q, qwen4_wvx::down_scratch(M)), M);
                        }
                    }
                    if (!shexp_down_fused)
#endif
                    shexp_down_fused = launch_xebit4_shexp_down_gate_add_esimd(
                        q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), lw.w_down_shexp.ptr, rk.d_act, rk.d_cur, lw.w_gate_inp_shexp, p_out, cfg.n_embd, sff, M);
                }
#ifndef B70_XE_LPG
                if (shexp_act_rotated && shexp_down_fused) throw std::logic_error("Qwen4: rotated shared-expert rows reached another down path");
                if (!shexp_down_fused && pf_shexp_down) {
                    const double bytes = static_cast<double>(lw.w_down_shexp.nbytes) + static_cast<double>(M) * cfg.n_embd * 8.0;
                    if (shexp_act_rotated) {
                        ScopedProfSink _(pr, l_sdn, bytes);
                        prof_emit(qwen4_pf::launch_down<true>(q, lw.w_down_shexp.ptr, reinterpret_cast<const sycl::half*>(rk.d_act),
                                                              rk.d_router_logits, p_out, M));
                        shexp_down_fused = true;
                    } else if (const Q8pRows a = lw.w_down_shexp.type == GGML_Q8_0_P && q8p_int8_ok(cfg.n_embd, sff, M) &&
                                   q8p_prefill_ok(q, rk.tree_active, lw.w_down_shexp, rk.d_act, p_out, cfg.n_embd, sff, M, wide || wide_mtp)
                                   ? q8p_int8_f32(q, rk.d_act, M, sff) : Q8pRows{}; a.x) {
                        ScopedProfSink _(pr, l_sdn, bytes);
                        prof_emit(qwen4_q8p::launch_int8_add(q, lw.w_down_shexp.ptr, a.x, a.scale, rk.d_router_logits, p_out, cfg.n_embd, sff, M));
                        shexp_down_fused = true;
                    } else if (lw.w_down_shexp.type == GGML_Q8_0_P) {
                        sycl::ext::oneapi::bfloat16* p = nullptr;
                        float* sx = nullptr;
                        xmx_scratch_pool().acquire(q, static_cast<size_t>(M) * sff, 0, p, sx);
                        if (aligned_hc(p)) {
                            ScopedProfSink _(pr, l_sdn, bytes);
                            auto* x = reinterpret_cast<sycl::half*>(p);
                            prof_emit(qwen4_q8p::launch_pack(q, rk.d_act, x, M, sff));
                            prof_emit(qwen4_pf::launch_down<false>(q, lw.w_down_shexp.ptr, x, rk.d_router_logits, p_out, M));
                            shexp_down_fused = true;
                        }
                    } else if (lw.w_down_shexp.type == GGML_XEBIT4 && xb_rotation_ok(lw.w_down_shexp.ptr, sff)) {
                        const int mpad = xebit4_xmx_mpad(M);
                        sycl::half* x = xebit4_scratch_pool().acquire_rot_f16(q, static_cast<size_t>(mpad) * sff);
                        if (aligned_hc(x)) {
                            ScopedProfSink _(pr, l_sdn, bytes);
                            launch_xebit4_fwht_f16(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), rk.d_act, x, M, mpad, sff, XeBit4MetaRegistry::instance().get(lw.w_down_shexp.ptr, sff));
                            prof_emit(qwen4_pf::launch_down<true>(q, lw.w_down_shexp.ptr, x, rk.d_router_logits, p_out, M));
                            shexp_down_fused = true;
                        }
                    }
                }
#endif
                if (!shexp_down_fused) {
                    {
                        ScopedProfSink _(pr, l_sdn, static_cast<double>(lw.w_down_shexp.nbytes));
                        if (try_q8p_prefill(q, rk.tree_active, lw.w_down_shexp, rk.d_act, rk.d_shexp_out, cfg.n_embd, sff, M, wide || wide_mtp) ||
                            try_q5k_prefill(q, rk.tree_active, lw.w_down_shexp, rk.d_act, rk.d_shexp_out, cfg.n_embd, sff, M, wide || wide_mtp)) {
                        } else if (sff == 512 && cfg.n_embd == 2048 && wide_verify_p3(q, M, wide, lw.w_down_shexp, GGML_Q8_0_P, 2048, 512) &&
                                   qwen4_wvp::launch_down(q, lw.w_down_shexp.ptr, rk.d_act, rk.d_shexp_out, M)) {
                        } else if (!wide && Md >= 64) {
                            launch_gemm_normed_xmx(q, lw.w_down_shexp, rk.d_act, rk.d_shexp_out, cfg.n_embd, sff, M, false, nullptr, false, true);
                        } else {
                            launch_gemm(q, lw.w_down_shexp, rk.d_act, rk.d_shexp_out, cfg.n_embd, sff, M, nullptr, false, false, wide);
                        }
                    }
                    {
                        ScopedProfSink _(pr, l_sga, static_cast<double>(M) * cfg.n_embd * 16.0);
                        launch_add_sigmoid_gated_shexp(q, rk.d_cur, lw.w_gate_inp_shexp, rk.d_shexp_out, p_out, M, cfg.n_embd);
                    }
                }
            }
        } else {
            const int d_ff = lw.wgate.N;
            launch_gemm(q, lw.wgate, rk.d_cur, rk.d_gate, d_ff, cfg.n_embd, M);
            launch_gemm(q, lw.wup,   rk.d_cur, rk.d_up,   d_ff, cfg.n_embd, M);
            launch_swiglu(q, rk.d_gate, rk.d_up, rk.d_act, M, d_ff, false);
            launch_gemm(q, lw.wdown, rk.d_act, p_out, cfg.n_embd, d_ff, M, nullptr, false);
        }
    }

    // Wave-10B target sampling request (see sample_target_rows_rank).
    struct TargetSampleReq {
        int rows = 0;
        uint64_t abs_pos[MV_MAX]{};
        std::vector<std::vector<int32_t>> hist;   // filled on rank 0 only
        const JsonVerifyPlan* plan = nullptr;    // null for a single prompt/decode row
    };
    int32_t sample_picks_[MV_MAX]{};

    // #228: the status copy precedes the final D2H on the same in-order queue.
    // A failing rank aborts the existing rendezvous before anyone can consume
    // the records. Sampling without greedy logits already drains the queue here.
    void read_head_rank(int r, void* dst, const void* src, size_t bytes, ProfAccum* pr,
                        const char* label, const char* abort_msg) {
        auto& q = devs[r].q;
        auto ready = [&] {
            if (tp > 1) {
                allreduce.check_p2p_timeout(r);
                allreduce.barrier.arrive(abort_msg);
            }
        };
        auto* timeout = allreduce.p2p_gpu_pending[r] ? &allreduce.p2p_gpu_timeout[r] : nullptr;
        if (bytes && !pr && allreduce.raw_l0_d2h_sync(r, dst, src, bytes, timeout)) {
            ready();
            return;
        }
        allreduce.enqueue_p2p_timeout(r, q);
        if (!bytes) {
            q.wait_and_throw();
        } else if (!pr && (allreduce.eventless_memcpy || devs[r].discard_events)) {
            sycl::ext::oneapi::experimental::memcpy(q, dst, src, bytes);
            q.wait_and_throw();
        } else {
            sycl::event ev = q.memcpy(dst, src, bytes);
            const double sync_t0 = pr ? now_s() : 0.0;
            sync_event_bounded(ev, allreduce.poll_us);
            ready();
            if (pr) {
                pr->add_host(tp > 1 ? "tp_argmax" : "argmax_wait", (now_s() - sync_t0) * 1e3);
                pr->add_event(label, std::move(ev), static_cast<double>(bytes), /*count_in_busy=*/false);
            }
            return;
        }
        ready();
    }

    // Vocab-sharded LM head + exact global deterministic argmax for B_out rows (1 <= B_out <= MAX_LOGIT_BATCH).
    // When use_mtp_res && use_mtp_shortlist, scores the compact lossless MTP draft shortlist (80K Q6_K_P rows)
    // and maps winner index -> global vocab ID via rk.d_shortlist_map (target trunk always verifies full vocab!).
    // Must be called concurrently by all `tp` ranks inside allreduce.run_parallel()!
    // Wave-8E relaxed acceptance (speed mode only): with draft_toks (n_draft <= MV_MAX - 1 tokens, the draft
    // checked against row j is draft_toks[j]) a 16-lane gather writes each draft's logit next to the argmax
    // records, so the single packed D2H carries it (no extra transfer); the TP merge is a max over ranks
    // (only the owning shard has a finite value). out_best_vals[b] / out_draft_vals[j] receive the exact
    // target logits. draft_toks == nullptr (lossless/balanced) leaves this path exactly as before.
    template <class PreD2HFn>
    void run_lm_head_argmax_rank_overlap(int r, bool use_mtp_res, int row_offset, int B_out, int32_t* out_ids,
                                         PreD2HFn&& while_gpu_runs, bool wide = false,
                                         const int32_t* draft_toks = nullptr, int n_draft = 0,
                                         float* out_best_vals = nullptr, float* out_draft_vals = nullptr,
                                         const DdTreePlan* draft_tree = nullptr,
                                         const TargetSampleReq* sreq = nullptr) {
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        ProfAccum* pr = prof_for_rank(r);
        const char* l_lm  = use_mtp_res ? "mtp_lm_head" : "lm_head";
        const char* l_arg = use_mtp_res ? "mtp_lm_head" : "argmax";
        const char* l_hc  = use_mtp_res ? "mtp_lm_head" : nullptr;
        const char* l_d2h = (tp > 1) ? "tp_argmax" : "argmax";

        const bool use_short = use_mtp_res && use_mtp_shortlist && (rk.mtp_v_count > 0);
        const DenseWeight& lm_w = use_short ? rk.mtp_lm_head_short : rk.lm_head;
        const int v_cnt       = use_short ? rk.mtp_v_count       : rk.v_count;
        const int32_t* id_map = use_short ? rk.d_shortlist_map   : nullptr;
        const int v_off       = id_map ? 0 : (use_short ? rk.mtp_v_start : rk.v_start);

        const float* src_hc = (use_mtp_res ? rk.d_mtp_res_hc : rk.d_res_hc) + static_cast<size_t>(row_offset) * hc_dim;
        const HCWeights& hw = use_mtp_res ? rk.layers[n_trunk].mtp_hc_head : rk.hc_head;
        // At <= 6 rows the XeBit4 draft head consumes the FP32 rotation. Let a
        // compatible HC up kernel produce it directly, as on the single-slot path.
        const bool rotate_hc = lm_w.type == GGML_XEBIT4 &&
            (!wide || (wide_spec_layout() && (::b70::verify_mode_on() || (use_short && B_out <= 6))));
        const CurPack lm_rot_ready = run_hc_mix_rank(r, src_hc, hw, B_out, false, l_hc, false, false,
                                                     rotate_hc, nullptr, nullptr, wide);
        {
            ScopedProfSink _(pr, l_lm, static_cast<double>(lm_w.nbytes));
            if (lm_w.type == GGML_XEBIT4) {
                launch_xebit4_gemm(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), lm_w.ptr, rk.d_cur, rk.d_logits, v_cnt, cfg.n_embd, B_out, nullptr, false, lm_rot_ready == CurPack::xebit_rotated);
            } else {
#ifndef B70_XE_LPG
                // Wave-25S: one FP16 plane (GRF 128) instead of two BF16 planes. No gain at 16 rows, so keep that path.
                if (!use_mtp_res && B_out >= 24 && B_out <= 32 && lm_w.type == GGML_Q8_0_P && !lm_w.dense_dpas_repacked &&
                    lm_w.N == v_cnt && lm_w.K == cfg.n_embd && aligned_hc(lm_w.ptr) && aligned_hc(rk.d_logits) &&
                    use_wide_fast_ops(q, B_out, wide)) {
                    launch_gemm_xmx_dpas<GGML_Q8_0_P, 2, 8, true>(q, lm_w.ptr, rk.d_cur, rk.d_logits, v_cnt, cfg.n_embd, B_out,
                                                                  nullptr, false, false, kernel_plan::gemv_runtime_plan());
                } else if (!use_mtp_res && lm_w.type == GGML_Q6_K && lm_w.dense_dpas_repacked && lm_w.N == v_cnt &&
                           v_cnt % 16 == 0 && lm_w.K == 2048 && aligned_hc(lm_w.ptr) && aligned_hc(rk.d_logits) &&
                           use_wide_gguf_ops(q, B_out, wide) && wide_q8_scratch(q)) {
                    // Wave-26B: one pass over the repacked head for all rows, not one per eight.
                    const auto* p = wide_q8_input(q, rk.d_cur, nullptr, B_out, 2048, false);
                    qwen4_wide::xmx_wide::launch_head_q6k(q, lm_w.ptr, p, rk.d_logits, v_cnt, B_out);
                } else if (!use_mtp_res && cfg.n_embd == 2048 && wide_verify_p3(q, B_out, wide) && lm_w.type == GGML_Q8_0_P &&
                           !lm_w.dense_dpas_repacked && lm_w.N == v_cnt && lm_w.K == 2048 && qwen4_wvp::head_q8p_enabled() &&
                           qwen4_wvp::launch_head_q8p(q, lm_w.ptr, rk.d_cur, wide_q8_plane(q), rk.d_logits, v_cnt, B_out)) {
                    // Wave-39 A3: one FP16 DPAS pass for all rows.
                } else if (!use_mtp_res && try_wide_verify_dense(q, lm_w, rk.d_cur, rk.d_logits, v_cnt, cfg.n_embd, B_out, wide)) {
                } else if (!use_mtp_res && cfg.n_embd == 2048 && wide_verify_p3(q, B_out, wide) && lm_w.type == GGML_Q6_K &&
                           lm_w.dense_dpas_repacked && lm_w.N == v_cnt && lm_w.K == 2048 &&
                           qwen4_wvp::launch_head(q, lm_w.ptr, rk.d_cur, wide_q8_plane(q), rk.d_logits, v_cnt, B_out)) {
                } else
#endif
                launch_gemm(q, lm_w, rk.d_cur, rk.d_logits, v_cnt, cfg.n_embd, B_out);
            }
        }
        // Full-vocab rows only (the MTP shortlist maps indices, so it never gathers draft logits).
        const int n_gather = (draft_toks != nullptr && id_map == nullptr && !wide)
            ? std::min(std::min(n_draft, B_out), MV_MAX) : 0;
        // Wave-16L: with a sampling request and no logit consumer, sample_target_rows_rank overwrites every
        // out_ids[b], so the greedy argmax (B_out * v_cnt floats) and its D2H are dead. Rank-uniform condition.
        const bool need_greedy_argmax = (sreq == nullptr || out_best_vals != nullptr || n_gather > 0);
        if (need_greedy_argmax) {
            ScopedProfSink _(pr, l_arg, static_cast<double>(B_out) * v_cnt * 4.0);
            launch_argmax_val_batched(q, rk.d_logits, B_out, v_cnt, v_off,
                                      rk.d_argmax_ids, rk.d_argmax_vals,
                                      rk.d_argmax_tmp_vals, rk.d_argmax_tmp_ids, id_map);
        }
        if (n_gather > 0 && draft_tree != nullptr) {
            // Wave-8I: draft j is tree node j + 1, scored on its parent's row.
            DdTreeToks8 dt{};
            uint32_t rows4 = 0u;
            for (int j = 0; j < n_gather; ++j) {
                dt.ids[j] = draft_toks[j];
                rows4 |= static_cast<uint32_t>(ddt_parent(*draft_tree, j + 1)) << (4 * j);
            }
            launch_gather_draft_logits_tree(q, rk.d_logits, v_cnt, v_off, dt, rows4, n_gather,
                                            reinterpret_cast<float*>(rk.d_argmax_buf + 2 * logit_batch_cap));
        } else if (n_gather > 0) {
            InlineTokens8 dt{};
            for (int j = 0; j < n_gather; ++j) dt.ids[j] = draft_toks[j];
            launch_gather_draft_logits(q, rk.d_logits, v_cnt, v_off, dt, n_gather,
                                       reinterpret_cast<float*>(rk.d_argmax_buf + 2 * logit_batch_cap));
        }

        // Execute overlapped CPU work while blk.40 + mtp_lm_head + argmax are running on GPU!
        while_gpu_runs();

        const unsigned phase = rk.reducer_phase;
        rk.reducer_phase ^= 1u;
        if (!need_greedy_argmax) {
            // Same ordering as the D2H path: every rank's lm_head is complete before rank 0 samples its logits.
            read_head_rank(r, nullptr, nullptr, 0, pr, l_d2h, "Qwen4: peer aborted at argmax");
            if (out_draft_vals)
                for (int j = 0; j < n_draft; ++j) out_draft_vals[j] = -1e38f;
            sample_target_rows_rank(r, use_mtp_res, B_out, *sreq, out_ids);
            return;
        }
        uint32_t* records = argmax_pair_host.data() + phase * tp * ARGMAX_STRIDE;
        uint32_t* dst_pair = records + static_cast<size_t>(r) * ARGMAX_STRIDE;
        const size_t pair_bytes = sizeof(uint32_t) * static_cast<size_t>(2 * logit_batch_cap + (n_gather > 0 ? MV_MAX : 0));
        read_head_rank(r, dst_pair, rk.d_argmax_buf, pair_bytes, pr, l_d2h, "Qwen4: peer aborted at argmax");

        for (int b = 0; b < B_out; ++b) {
            float best_v = -1e38f;
            int32_t best_i = 0;
            for (int k = 0; k < tp; ++k) {
                const uint32_t* kp = records + static_cast<size_t>(k) * ARGMAX_STRIDE;
                int32_t id = 0;
                float v = 0.0f;
                std::memcpy(&id, kp + b, sizeof(int32_t));
                std::memcpy(&v,  kp + logit_batch_cap + b, sizeof(float));
                if (k == 0 || v > best_v || (v == best_v && id < best_i)) {
                    best_v = v;
                    best_i = id;
                }
            }
            out_ids[b] = best_i;
            if (out_best_vals) out_best_vals[b] = best_v;
        }
        if (out_draft_vals) {
            for (int j = 0; j < n_draft; ++j) {
                float dv = -1e38f;
                if (j < n_gather) {
                    for (int k = 0; k < tp; ++k) {
                        const uint32_t* kp = records + static_cast<size_t>(k) * ARGMAX_STRIDE;
                        float v = 0.0f;
                        std::memcpy(&v, kp + 2 * logit_batch_cap + j, sizeof(float));
                        if (v > dv) dv = v;
                    }
                }
                out_draft_vals[j] = dv;
            }
        }
        if (sreq != nullptr) [[unlikely]] sample_target_rows_rank(r, use_mtp_res, B_out, *sreq, out_ids);
    }

    void run_lm_head_argmax_rank(int r, bool use_mtp_res, int row_offset, int B_out, int32_t* out_ids, bool wide = false,
                                 const int32_t* draft_toks = nullptr, int n_draft = 0,
                                 float* out_best_vals = nullptr, float* out_draft_vals = nullptr,
                                 const DdTreePlan* draft_tree = nullptr, const TargetSampleReq* sreq = nullptr) {
        run_lm_head_argmax_rank_overlap(r, use_mtp_res, row_offset, B_out, out_ids, []() noexcept {}, wide,
                                        draft_toks, n_draft, out_best_vals, out_draft_vals, draft_tree, sreq);
    }

    // ---- Wave-10B target sampling. Rows of rk.d_logits (full target vocab, shard [v_start, v_start + v_count)
    // per rank) are sampled once by rank 0 over all ranks' queues (<= 2 KiB/row/rank to the host, never a full
    // logit gather); peers wait at one barrier and read the shared picks. Row m samples at abs_pos[m] with the
    // penalty window hist[m] (history + that row's draft ancestors), so verify row m == the spec=0 step.

    // Only rank 0 touches the cursor's mask cache. Publish the pruned chain width
    // before any rank selects its verify kernels or GDN snapshot count. Trees keep
    // their physical slots, including unreachable nodes. The worker commits emitted
    // tokens, so neither the anchor nor speculative rows advance the live cursor here.
    int prepare_json_verify_rank(int r, std::optional<JsonVerifyPlan>& plan, const int32_t* ver_toks,
                                 int nd, const qdf2::DdTreeMeta* tree = nullptr) {
        if (r == 0) {
            try {
                plan = tree ? json_tree_plan(ver_toks, 1 + nd, [&](int i) { return tree->parent[i]; })
                            : json_verify_plan(ver_toks, 1 + nd);
                if (!plan->rows()) throw sampler::JsonDeadEnd();
            } catch (...) {
                if (tp > 1) allreduce.barrier.abort();
                throw;
            }
        }
        if (tp > 1) allreduce.barrier.arrive("Qwen4: peer aborted at JSON verify planning");
        return plan->rows() - 1;
    }

    // Chain (tree == nullptr): row m sits at pos0 + m with ancestors ver_toks[1..m]; DDTree: pos0 + depth(m),
    // ancestors = the nodes on the root -> m path (root excluded; the root token is already in the history).
    void fill_verify_sample_req(TargetSampleReq& req, int r, int pos0, const int32_t* ver_toks, int M,
                                const std::optional<JsonVerifyPlan>& plan, const DdTreePlan* tree = nullptr) const {
        if (M < 1 || M > MV_MAX) throw std::runtime_error("Qwen4 sampling: verify rows out of range");
        req.rows = M;
        for (int m = 0; m < M; ++m)
            req.abs_pos[m] = static_cast<uint64_t>(pos0 + (tree ? ddt_depth(*tree, m) : m));
        req.hist.clear();
        if (r != 0) return;
        req.plan = plan ? &*plan : nullptr;
        req.hist.resize(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) {
            int32_t anc[MV_MAX];
            int n_anc = 0;
            if (tree) {
                for (int nd = m; nd > 0 && n_anc < MV_MAX; nd = ddt_parent(*tree, nd)) anc[n_anc++] = ver_toks[nd];
                std::reverse(anc, anc + n_anc);
            } else {
                for (int j = 1; j <= m; ++j) anc[n_anc++] = ver_toks[j];
            }
            req.hist[static_cast<size_t>(m)] = sampling_row_history(anc, static_cast<size_t>(n_anc));
        }
    }

    void sample_target_rows_rank(int r, bool use_mtp_res, int B_out, const TargetSampleReq& req, int32_t* out_ids) {
        if (use_mtp_res || B_out != req.rows || B_out > MV_MAX) {
            if (tp > 1) allreduce.barrier.abort();
            throw std::runtime_error("Qwen4 sampling: request does not match the target head rows");
        }
        if (r == 0) {
            try {
                std::vector<sampler::RankLogits> rl;
                rl.reserve(static_cast<size_t>(tp));
                for (int k = 0; k < tp; ++k)
                    rl.push_back(sampler::RankLogits{&devs[k].q, ranks[k].d_logits,
                                                     static_cast<uint32_t>(ranks[k].v_count),
                                                     static_cast<uint32_t>(ranks[k].v_start)});
                uint32_t picks[MV_MAX];
                sample_target_rows_tp(rl, static_cast<uint32_t>(B_out), req.abs_pos, req.hist, picks, req.plan);
                // Check row 0 eagerly; speculative rows > 0 only fail if accepted.
                if (json_active() && B_out > 0) sampler::check_masked_token(picks[0]);
                for (int b = 0; b < B_out; ++b)
                    sample_picks_[b] = picks[b] == sampler::kNoToken ? (json_active() ? -1 : 0) : static_cast<int32_t>(picks[b]);
            } catch (...) {
                if (tp > 1) allreduce.barrier.abort();
                throw;
            }
        }
        if (tp > 1) allreduce.barrier.arrive("Qwen4: peer aborted at target sampling");
        for (int b = 0; b < B_out; ++b) out_ids[b] = sample_picks_[b];
    }

    // Exact global softmax p_max + argmax over B=1 row (for Adaptive MTP draft on TP=1, TP=2, OR TP=4!).
    // Packs (best_id, max_logit, sum_exp) into one 12-byte record per rank.
    // Also overlaps CPU PLE dequant via while_gpu_runs() when blk.40 runs locally with 0 AllReduces!
    template <class PreD2HFn>
    void run_lm_head_argmax_prob_rank_overlap(int r, bool use_mtp_res, int row_offset, ArgmaxProbResult& out_res,
                                              PreD2HFn&& while_gpu_runs) {
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        ProfAccum* pr = prof_for_rank(r);
        const char* l_lm  = use_mtp_res ? "mtp_lm_head" : "lm_head";
        const char* l_arg = use_mtp_res ? "mtp_lm_head" : "argmax";
        const char* l_hc  = use_mtp_res ? "mtp_lm_head" : nullptr;
        const char* l_d2h = (tp > 1) ? "tp_argmax" : "mtp_draft_d2h";

        const bool use_short = use_mtp_res && use_mtp_shortlist && (rk.mtp_v_count > 0);
        const DenseWeight& lm_w = use_short ? rk.mtp_lm_head_short : rk.lm_head;
        const int v_cnt       = use_short ? rk.mtp_v_count       : rk.v_count;
        const int32_t* id_map = use_short ? rk.d_shortlist_map   : nullptr;
        const int v_off       = id_map ? 0 : (use_short ? rk.mtp_v_start : rk.v_start);

        const float* src_hc = (use_mtp_res ? rk.d_mtp_res_hc : rk.d_res_hc) + static_cast<size_t>(row_offset) * hc_dim;
        const HCWeights& hw = use_mtp_res ? rk.layers[n_trunk].mtp_hc_head : rk.hc_head;
        const CurPack lm_rot_ready = run_hc_mix_rank(r, src_hc, hw, 1, false, l_hc, false, false, lm_w.type == GGML_XEBIT4);
        {
            ScopedProfSink _(pr, l_lm, static_cast<double>(lm_w.nbytes));
            if (lm_w.type == GGML_XEBIT4) {
                launch_xebit4_gemm(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), lm_w.ptr, rk.d_cur, rk.d_logits, v_cnt, cfg.n_embd, 1, nullptr, false, lm_rot_ready == CurPack::xebit_rotated);
            } else {
                launch_gemm(q, lm_w, rk.d_cur, rk.d_logits, v_cnt, cfg.n_embd, 1);
            }
        }
        {
            ScopedProfSink _(pr, l_arg, static_cast<double>(v_cnt) * 4.0);
            int32_t* d_id  = reinterpret_cast<int32_t*>(rk.d_draft_prob);
            float*   d_max = reinterpret_cast<float*>(rk.d_draft_prob + 1);
            float*   d_se  = reinterpret_cast<float*>(rk.d_draft_prob + 2);
            launch_argmax_prob_batched(q, rk.d_logits, 1, v_cnt, v_off,
                                       d_id, d_max, d_se,
                                       rk.d_argmax_tmp_vals, rk.d_argmax_tmp_ids, rk.d_argmax_tmp_sums, id_map);
        }

        // Execute overlapped CPU work while blk.40 + mtp_lm_head + argmax_prob are running on GPU!
        while_gpu_runs();

        const unsigned phase = rk.reducer_phase;
        rk.reducer_phase ^= 1u;
        uint32_t* records = h_draft_prob.data() + phase * tp * DRAFT_PROB_STRIDE;
        uint32_t* dst3 = records + static_cast<size_t>(r) * DRAFT_PROB_STRIDE;
        constexpr size_t d2h_bytes = 3u * sizeof(uint32_t);
        read_head_rank(r, dst3, rk.d_draft_prob, d2h_bytes, pr, l_d2h, "Qwen4: peer aborted at draft argmax_prob");

        int32_t ids[4]{};
        float maxs[4]{};
        float sums[4]{};
        for (int k = 0; k < tp; ++k) {
            const uint32_t* kp = records + static_cast<size_t>(k) * DRAFT_PROB_STRIDE;
            std::memcpy(&ids[k],  kp + 0, sizeof(int32_t));
            std::memcpy(&maxs[k], kp + 1, sizeof(float));
            std::memcpy(&sums[k], kp + 2, sizeof(float));
        }
        out_res = combine_tp_argmax_prob(ids, maxs, sums, tp);
    }

    void run_lm_head_argmax_prob_rank(int r, bool use_mtp_res, int row_offset, ArgmaxProbResult& out_res) {
        run_lm_head_argmax_prob_rank_overlap(r, use_mtp_res, row_offset, out_res, []() noexcept {});
    }

    // Read-only PLE n-grams from slot_token_history[slot][0..pos0-1] + tokens[0..M-1].
    void compute_ple_rows_window(int pos0, const int32_t* tokens, int M, int32_t* out_rows, int slot = 0) const {
        const auto& hist0 = slot_token_history[slot];
        const int pre_len = std::min(pos0, cfg.ple_ngram_size - 1);
        int32_t win[MAX_PREFILL_CHUNK_1X + 8];
        for (int i = 0; i < pre_len; ++i) {
            win[i] = hist0[static_cast<size_t>(pos0 - pre_len + i)];
        }
        std::memcpy(win + pre_len, tokens, sizeof(int32_t) * static_cast<size_t>(M));
        ple_compute_ngram_rows(
            win, pre_len, M,
            cfg.ple_ngram_size, cfg.ple_heads_per_ngram, cfg.ple_eos_token_id,
            cfg.ple_layer_multipliers.data(), cfg.ple_head_offsets.data(), cfg.ple_head_vocab_sizes.data(),
            out_rows
        );
    }

    // Hash the unsubmitted suffix, using the anchor and preceding draft tokens when needed.
    void compute_ple_rows_suffix(int pos0, const int32_t* tokens, int M, int32_t* out_rows,
                                int first_tok, int slot = 0) const {
        int32_t win[MAX_PREFILL_CHUNK_1X + 8];
        const int pre_len = wide_ple::suffix_window(win, slot_token_history[slot].data(), pos0, tokens,
                                                   M, first_tok, cfg.ple_ngram_size);
        ple_compute_ngram_rows(
            win, pre_len, M - first_tok,
            cfg.ple_ngram_size, cfg.ple_heads_per_ngram, cfg.ple_eos_token_id,
            cfg.ple_layer_multipliers.data(), cfg.ple_head_offsets.data(), cfg.ple_head_vocab_sizes.data(),
            out_rows + size_t(first_tok) * cfg.ple_n_heads
        );
    }

    // Wave-8I: PLE n-gram rows of a DDTree verify block (row r hashes its own ancestor path + the committed history).
    void compute_ple_rows_tree(int pos0, const int32_t* tokens, const qdf2::DdTreeMeta& tm, int M, int32_t* out_rows) const {
        const auto& hist0 = slot_token_history[0];
        if (hist0.size() < static_cast<size_t>(pos0)) throw std::logic_error("Qwen4: DDTree PLE rows need the full history");
        ple_compute_ngram_rows_tree(hist0.data(), pos0, tokens, tm.parent, tm.depth, M,
                                    cfg.ple_ngram_size, cfg.ple_heads_per_ngram, cfg.ple_eos_token_id,
                                    cfg.ple_layer_multipliers.data(), cfg.ple_head_offsets.data(),
                                    cfg.ple_head_vocab_sizes.data(), out_rows);
    }

    // Deduplicate and LBA-sort 4 KiB page offsets for cache-missed PLE rows so madvise(MADV_WILLNEED)
    // issues 0 syscalls on PLERowCache hits and at most 1 syscall per cold OS page on misses!
    void build_dedup_ple_pages(const int32_t* rows, int n_rows, std::vector<uint64_t>& out_pages) const {
        out_pages.clear();
        if (!ple_madvise || !has_ple || !ple_owned_file || n_rows <= 0) return;
        out_pages.reserve(static_cast<size_t>(n_rows));
        for (int i = 0; i < n_rows; ++i) {
            const int32_t row = rows[i];
            if (row < 0 || static_cast<int64_t>(row) >= ple_n_rows) {
                throw std::out_of_range("PLE hash row index out of range");
            }
            if (ple_cache.likely_hit(row)) continue;
            if (ple_vram_on && ple_vram_find(ple_vram_segs, row) != nullptr) continue;   // read from VRAM
            const uint64_t off = static_cast<uint64_t>(row) * static_cast<uint64_t>(ple_row_bytes);
            const uint64_t p_lo = off & ~uint64_t(4095u);
            out_pages.push_back(p_lo);
            const uint64_t p_hi = (off + static_cast<uint64_t>(ple_row_bytes) - 1u) & ~uint64_t(4095u);
            if (p_hi != p_lo) out_pages.push_back(p_hi);
        }
        std::sort(out_pages.begin(), out_pages.end());
        out_pages.erase(std::unique(out_pages.begin(), out_pages.end()), out_pages.end());
    }

    // Wave-8J: advise (WILLNEED) the deduplicated, sorted 4 KiB pages of rows[0, n_rows) the row cache will likely
    // miss; called by each PLE worker part for its own rows. Returns false when nothing was advised (no owned table,
    // B70_PLE_MADVISE=0, or every row a likely hit), so the caller falls back to per-row advice.
    bool advise_ple_row_pages(const int32_t* rows, int n_rows, bool use_pread) const {
        thread_local std::vector<uint64_t> pages;   // pageable scratch, kept per worker thread
        build_dedup_ple_pages(rows, n_rows, pages);
        if (pages.empty()) return false;
        for (const uint64_t pg : pages) {
            if (use_pread) ple_owned_file->advise_fd_willneed(ple_file_off + pg, 4096u);
            else           ple_owned_file->advise_willneed(ple_table_ptr + pg, 4096u);
        }
        return true;
    }

    void prefetch_ple_rows(const int32_t* rows, int n_rows) const {
        if (!ple_madvise || !has_ple || n_rows <= 0) return;
        if (ple_is_sharded) {
            if (ple_sharded_files.empty()) return;
            for (int i = 0; i < n_rows; ++i) {
                const int32_t row = rows[i];
                if (row < 0 || static_cast<int64_t>(row) >= ple_n_rows) {
                    throw std::out_of_range("PLE hash row index out of range");
                }
                if (ple_cache.likely_hit(row)) continue;
                if (ple_vram_on && ple_vram_find(ple_vram_segs, row) != nullptr) continue;   // read from VRAM
                int fidx = 0;
                const uint64_t foff = ple_row_file_off(row, fidx);
                const MappedFile* mf = ple_file_for_idx(fidx);
                if (mf) mf->advise_willneed(mf->data + static_cast<size_t>(foff), ple_row_bytes);
            }
            return;
        }
        if (!ple_owned_file) return;
        if (n_rows <= 16) {
            for (int i = 0; i < n_rows; ++i) {
                int32_t row = rows[i];
                if (row < 0 || static_cast<int64_t>(row) >= ple_n_rows) {
                    throw std::out_of_range("PLE hash row index out of range");
                }
                if (ple_cache.likely_hit(row)) continue;
                if (ple_vram_on && ple_vram_find(ple_vram_segs, row) != nullptr) continue;   // read from VRAM
                ple_owned_file->advise_willneed(ple_table_ptr + static_cast<size_t>(row) * ple_row_bytes, ple_row_bytes);
            }
            return;
        }
        std::vector<uint64_t> pages;
        build_dedup_ple_pages(rows, n_rows, pages);
        for (uint64_t pg : pages) {
            ple_owned_file->advise_willneed(ple_table_ptr + pg, 4096u);
        }
    }

    // Thread-safe dequantize of disjoint PLE row range [i0, i1) into persistent pageable ple_host_buf.
    // Checks lock-free pageable RAM cache first (0-ULP exact, 0 syscalls on hit).
    // When use_pread is true (POSIX default), LBA-sorts misses, coalesces duplicates, and reads via
    // lockless concurrent pread() (zero mmap_lock / PTE / TLB shootdowns across decode & prefill!).
    // With --ple-vram, rows held in VRAM come from their owner card (ple_vram_fetch) and only the others from NVMe.
    void dequant_ple_range(const int32_t* rows, int i0, int i1, bool do_prefetch, bool use_pread = false) {
        if (i1 <= i0) return;
        if (ple_vram_on) ple_vram_fetch(rows, i0, i1, -1);
        dequant_ple_range_nvme(rows, i0, i1, do_prefetch, use_pread);
    }

    // NVMe / page-cache / row-cache path for slots [i0, i1) whose rows are NOT VRAM-resident (all rows when
    // --ple-vram is off).
    void dequant_ple_range_nvme(const int32_t* rows, int i0, int i1, bool do_prefetch, bool use_pread = false) {
        if (i1 <= i0) return;
        const int cnt = i1 - i0;
        const bool use_cache = ple_cache.enabled && (ple_row_bytes <= 512u);
        uint8_t raw_local[512];
        int miss_stack[128];
        std::vector<int> miss_vec;
        int* miss_idx = miss_stack;
        if (cnt > 128) {
            miss_vec.resize(static_cast<size_t>(cnt));
            miss_idx = miss_vec.data();
        }
        int n_miss = 0;

#ifndef _WIN32
        const MappedFile* mf0 = ple_file_for_idx(0);
        const bool do_pread = use_pread && mf0 && (mf0->fd >= 0) && (ple_row_bytes <= sizeof(raw_local));
#else
        (void)use_pread;
        const bool do_pread = false;
#endif

        for (int i = i0; i < i1; ++i) {
            const int32_t row = rows[i];
            if (row < 0 || static_cast<int64_t>(row) >= ple_n_rows) {
                throw std::out_of_range("PLE hash row index out of range");
            }
            if (ple_vram_on && ple_vram_find(ple_vram_segs, row) != nullptr) continue;   // owner card fills it
            if (use_cache && ple_cache.lookup(row, raw_local)) {
                float* dst = ple_host_buf.data() + static_cast<size_t>(i) * ple_head_dim;
                dequant_row(ple_table_type, raw_local, dst, ple_head_dim);
                if (ple_scale != 1.0f) {
                    for (int d = 0; d < ple_head_dim; ++d) dst[d] *= ple_scale;
                }
            } else {
                miss_idx[n_miss++] = i;
                if (do_prefetch) {
                    int fidx = 0;
                    const uint64_t foff = ple_row_file_off(row, fidx);
                    const MappedFile* mf = ple_file_for_idx(fidx);
                    if (mf) {
                        if (do_pread) {
                            if (ple_fadvise) mf->advise_fd_willneed(foff, ple_row_bytes);
                        } else if (ple_madvise) {
                            mf->advise_willneed(mf->data + static_cast<size_t>(foff), ple_row_bytes);
                        }
                    }
                }
            }
        }
#ifndef _WIN32
        if (do_pread && n_miss > 0) {
            if (n_miss > 1) {
                if (ple_is_sharded && !ple_shard_physical_order) {
                    ple_sharded_tbl.sort_miss_slots(rows, miss_idx, n_miss, i0, cnt);
                } else {
                    std::sort(miss_idx, miss_idx + n_miss, [&](int a, int b) {
                        return rows[a] < rows[b];
                    });
                }
            }
            int32_t last_row = -1;
            for (int m = 0; m < n_miss; ++m) {
                const int i = miss_idx[m];
                const int32_t row = rows[i];
                if (row != last_row) {
                    if (!use_cache || !ple_cache.lookup(row, raw_local)) {
                        ple_read_row_pread(row, raw_local);
                        if (use_cache) ple_cache.insert(row, raw_local);
                    }
                    last_row = row;
                }
                float* dst = ple_host_buf.data() + static_cast<size_t>(i) * ple_head_dim;
                dequant_row(ple_table_type, raw_local, dst, ple_head_dim);
                if (ple_scale != 1.0f) {
                    for (int d = 0; d < ple_head_dim; ++d) dst[d] *= ple_scale;
                }
            }
            return;
        }
#endif
        for (int m = 0; m < n_miss; ++m) {
            const int i = miss_idx[m];
            const int32_t row = rows[i];
            const uint8_t* src = ple_row_mmap_ptr(row);
            float* dst = ple_host_buf.data() + static_cast<size_t>(i) * ple_head_dim;
            dequant_row(ple_table_type, src, dst, ple_head_dim);
            if (use_cache) ple_cache.insert(row, src);
            if (ple_scale != 1.0f) {
                for (int d = 0; d < ple_head_dim; ++d) dst[d] *= ple_scale;
            }
        }
    }

    // Dequantize rank r's disjoint slice of PLE rows [row_start, n_rows_total) into persistent pageable ple_host_buf
    // Every caller runs this on all tp ranks for the same rows (the shared buffer is complete only then), so with
    // --ple-vram each rank gathers the resident rows its own card holds over the whole range (one round trip, no
    // lock contention) and still reads its index slice of the non-resident rows from NVMe.
    void dequant_ple_slice_rank(int r, const int32_t* rows, int n_rows_total, bool do_prefetch, int row_start = 0) {
        const int span = n_rows_total - row_start;
        if (span <= 0) return;
        if (ple_vram_on) ple_vram_fetch(rows, row_start, n_rows_total, r);
        const int i0 = row_start + (span * r) / tp;
        const int i1 = row_start + (span * (r + 1)) / tp;
        dequant_ple_range_nvme(rows, i0, i1, do_prefetch, ple_use_pread);
    }

    // ---- R3 --ple-vram: gather, activation and release ----

    // Fill ple_host_buf for every slot i in [i0, i1) whose row is VRAM-resident on card `only_rank` (all cards when
    // only_rank < 0): per card, upload the row codes, gather the raw rows on the card's side queue, copy them back
    // and dequantize them with the NVMe path's own dequant_row() (+ ple_scale), so the result is bit-identical.
    // Owners are locked in ascending order (no deadlock between concurrent callers) and their gathers overlap.
    void ple_vram_fetch(const int32_t* rows, int i0, int i1, int only_rank) {
        if (!ple_vram_on || i1 <= i0) return;
        const int r_lo = (only_rank >= 0) ? only_rank : 0;
        const int r_hi = (only_rank >= 0) ? std::min(only_rank + 1, tp) : tp;
        std::array<std::unique_lock<std::mutex>, TP_MAX_RANKS> locks;
        std::array<int, TP_MAX_RANKS> counts{};
        try {
            // Opt-in A/B for large all-owner gathers (prefill pool, part 0 on TP). Leave the per-rank decode,
            // NVMe worker partitions and layer-0 overlap unchanged. Bucket in original slot order; do not dedup.
            static const bool classify_once = env_flag("B70_PLE_VRAM_CLASSIFY_ONCE", false);
            if (classify_once && only_rank < 0 && tp > 1 && i1 - i0 >= 256) {
                for (int o = r_lo; o < r_hi; ++o) {
                    PleVramCard& vc = *ple_vram_ranks[static_cast<size_t>(o)];
                    if (!vc.active) continue;
                    locks[static_cast<size_t>(o)] = std::unique_lock<std::mutex>(vc.mu);
                    vc.h_codes.clear();
                    vc.h_slot.clear();
                }
                for (int i = i0; i < i1; ++i) {
                    const PleVramSeg* s = ple_vram_find(ple_vram_segs, rows[i]);
                    if (!s) continue;  // unchanged NVMe path validates and fills these slots
                    PleVramCard& vc = *ple_vram_ranks[static_cast<size_t>(s->rank)];
                    vc.h_codes.push_back(ple_vram_code(*s, rows[i]));
                    vc.h_slot.push_back(i);
                }
                for (int o = r_lo; o < r_hi; ++o) {
                    if (!locks[static_cast<size_t>(o)].owns_lock()) continue;
                    counts[static_cast<size_t>(o)] = -1;  // drain on any partial submit
                    counts[static_cast<size_t>(o)] =
                        ple_vram_card_submit_prepared(*ple_vram_ranks[static_cast<size_t>(o)], ple_row_bytes);
                }
            } else {
                for (int o = r_lo; o < r_hi; ++o) {
                    PleVramCard& vc = *ple_vram_ranks[static_cast<size_t>(o)];
                    if (!vc.active) continue;
                    locks[static_cast<size_t>(o)] = std::unique_lock<std::mutex>(vc.mu);
                    counts[static_cast<size_t>(o)] = -1;   // the catch below drains this card if submit throws midway
                    counts[static_cast<size_t>(o)] = ple_vram_card_submit(vc, ple_vram_segs, rows, i0, i1, o, ple_row_bytes);
                }
            }
            for (int o = r_lo; o < r_hi; ++o) {
                const int n = counts[static_cast<size_t>(o)];
                if (n > 0) {
                    ple_vram_card_finish(*ple_vram_ranks[static_cast<size_t>(o)], n, ple_row_bytes, ple_table_type,
                                         ple_head_dim, ple_scale, ple_host_buf.data());
                }
                counts[static_cast<size_t>(o)] = 0;
                if (locks[static_cast<size_t>(o)].owns_lock()) locks[static_cast<size_t>(o)].unlock();
            }
        } catch (...) {
            // Never release a card's lock with a copy into its pageable staging still in flight.
            for (int o = r_lo; o < r_hi; ++o) {
                if (counts[static_cast<size_t>(o)] == 0) continue;
                try { ple_vram_ranks[static_cast<size_t>(o)]->q->wait(); } catch (...) {}
            }
            throw;
        }
    }

    // Rows from `row` to the end of its safetensors shard (sharded tables: one pread never crosses a shard).
    int64_t ple_rows_left_in_shard(int64_t row) const {
        for (const PleShardSpan& sp : ple_sharded_tbl.shards) {
            if (row >= sp.row_start && row < sp.row_start + sp.n_rows) return sp.row_start + sp.n_rows - row;
        }
        throw std::out_of_range("PLE sharded row outside every shard");
    }

    // Free every --ple-vram device allocation (failed activation, or a later fallback). No gather is in flight.
    void ple_vram_release() noexcept {
        ple_vram_on = false;
        for (auto& vr : ple_vram_ranks) {
            if (vr && vr->q) { try { vr->q->wait(); } catch (...) {} }
        }
        for (const PleVramAllocRec& rec : ple_vram_allocs) {
            DeviceContext& d = devs[static_cast<size_t>(rec.rank)];
            auto it = std::find(d.allocs.begin(), d.allocs.end(), rec.ptr);
            if (it == d.allocs.end()) continue;
            bool freed = false;
            try { sycl::free(rec.ptr, d.ctx); freed = true; } catch (...) {}
            if (freed) {
                d.allocs.erase(it);
                d.total_vram_bytes -= std::min(d.total_vram_bytes, rec.bytes);
            }
        }
        ple_vram_allocs.clear();
        ple_vram_segs.clear();
        ple_vram_ranks.clear();
    }

    template <typename T>
    T* ple_vram_alloc(int r, size_t count) {
        ple_vram_allocs.reserve(ple_vram_allocs.size() + 1u);     // cannot throw after USM acquisition
        T* p = devs[static_cast<size_t>(r)].alloc_dev<T>(count);  // enforces the B70_MEM_RESERVE_MB reserve
        ple_vram_allocs.push_back(PleVramAllocRec{r, static_cast<void*>(p), count * sizeof(T)});
        return p;
    }

    // --ple-vram / B70_PLE_VRAM activation, run at the very end of construction (weights, KV, scratch, P2P, the
    // prewarm's pools and DFlash are allocated, so the budget sees the final static footprint). Per card the budget
    // is min(vram_limit() - tracked use, free VRAM - reserve - margin): the B70_MEM_RESERVE_MB reserve (512 MiB)
    // stays free on both measures and B70_PLE_VRAM_MARGIN_MB (512 MiB) is left for runtime pool growth. Anything that
    // does not fit, fails to allocate or fails to read falls back to the NVMe path with a message; never an OOM.
    void ple_vram_init() {
        const PleVramMode mode = ple_vram_mode_from_env();
        if (mode == PleVramMode::Off || !has_ple) return;
#if !defined(__linux__)
        std::fprintf(stderr, "[qwen4] --ple-vram needs Linux pread/posix_fadvise; falling back to NVMe PLE\n");
        return;
#else
        constexpr double GiB = 1024.0 * 1024.0 * 1024.0;
        const int n_heads = cfg.ple_n_heads;
        const size_t rb = ple_row_bytes;
        if (rb == 0 || (rb & 1u) != 0u || n_heads <= 0 || ple_head_dim <= 0 || ple_host_buf.count == 0 ||
            tp > TP_MAX_RANKS || ple_n_rows <= 0 ||
            ple_n_rows - 1 > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            std::fprintf(stderr, "[qwen4] --ple-vram: unsupported PLE layout (row %zu B, rows %lld, tp %d); falling back to NVMe PLE\n",
                         rb, static_cast<long long>(ple_n_rows), tp);
            return;
        }
        const size_t cap_rows = ple_host_buf.count / static_cast<size_t>(ple_head_dim);   // prefill_chunk_cap x heads
        const size_t scratch = ple_vram_scratch_bytes(cap_rows, rb);
        const size_t reserve = static_cast<size_t>(std::max(0, env_int("B70_MEM_RESERVE_MB", env_int("INK_MEM_RESERVE_MB", 512)))) << 20;
        const size_t margin = static_cast<size_t>(std::max(0, env_int("B70_PLE_VRAM_MARGIN_MB", 512))) << 20;
        const double t0 = now_s();
        PleVramPlan plan;
        std::vector<size_t> avail(static_cast<size_t>(tp), 0u);
        try {
            bool free_known = true;
            size_t max_seg = size_t(2) << 30;   // <= 2 GiB per segment allocation
            for (int r = 0; r < tp; ++r) {
                const DeviceContext& d = devs[static_cast<size_t>(r)];
                const size_t lim = d.vram_limit();
                size_t a = (lim > d.total_vram_bytes) ? (lim - d.total_vram_bytes) : 0u;
                bool have_free = false;
                size_t fr = 0;
                try {
                    if (d.dev.has(sycl::aspect::ext_intel_free_memory)) {
                        fr = d.effective_free_mem(vmm_physical_bytes(r));
                        have_free = true;
                    }
                } catch (...) {}
                if (have_free) {
                    a = std::min(a, (fr > reserve + margin) ? (fr - reserve - margin) : size_t{0});
                } else {
                    free_known = false;   // untracked GPU memory unknown: refuse to admit heads on this rank
                    a = 0u;
                }
                avail[static_cast<size_t>(r)] = a;
                max_seg = std::min<size_t>(max_seg, d.dev.get_info<sycl::info::device::max_mem_alloc_size>());
            }
            const size_t min_avail = *std::min_element(avail.begin(), avail.end());
            plan = ple_vram_plan(cfg.ple_head_offsets, cfg.ple_head_vocab_sizes, n_heads, rb, ple_n_rows,
                                 avail, max_seg, scratch, mode == PleVramMode::Full);
            if (plan.heads_resident == 0 || (mode == PleVramMode::Full && !plan.full())) {
                std::fprintf(stderr,
                             "[qwen4] --ple-vram requested but found no placement (balanced estimate %.2f GiB/rank, minimum available %.2f GiB/rank); "
                             "falling back to NVMe PLE%s\n",
                             plan.full_need_max / GiB, min_avail / GiB,
                             free_known ? "" : " (free VRAM unknown: set ZES_ENABLE_SYSMAN=1)");
                if (mode == PleVramMode::Full && plan.heads_resident > 0) {
                    std::fprintf(stderr, "[qwen4]   B70_PLE_VRAM=partial would keep %d of %d PLE heads in VRAM\n",
                                 plan.heads_resident, plan.heads_total);
                }
                return;
            }
            for (int r = 0; r < tp; ++r) ple_vram_ranks.push_back(std::make_unique<PleVramCard>());
            std::vector<PleVramSeg> segs = plan.segs;
            for (PleVramSeg& s : segs) {
                s.dev = ple_vram_alloc<uint8_t>(s.rank, static_cast<size_t>(s.row_hi - s.row_lo) * rb);
            }
            for (int r = 0; r < tp; ++r) {
                if (plan.table_bytes[static_cast<size_t>(r)] == 0u) continue;
                PleVramCard& vr = *ple_vram_ranks[static_cast<size_t>(r)];
                DeviceContext& d = devs[static_cast<size_t>(r)];
                PleVramCard* vr_ptr = &vr;
                sycl::async_handler ah = [vr_ptr](sycl::exception_list el) {
                    for (std::exception_ptr ep : el) {
                        std::lock_guard<std::mutex> lk(vr_ptr->err_mu);
                        if (!vr_ptr->async_err) vr_ptr->async_err = ep;
                    }
                };
                vr.q.emplace(d.ctx, d.dev, ah, sycl::property_list{sycl::property::queue::in_order{}});
                vr.d_bases = ple_vram_alloc<uint64_t>(r, static_cast<size_t>(PLE_VRAM_MAX_SEGS_PER_RANK));
                vr.d_codes = ple_vram_alloc<uint32_t>(r, cap_rows);
                vr.d_raw = ple_vram_alloc<uint16_t>(r, cap_rows * (rb / 2u));
                vr.cap_rows = cap_rows;
                vr.h_codes.reserve(cap_rows);
                vr.h_slot.reserve(cap_rows);
                vr.h_raw.resize(cap_rows * rb);
                std::vector<uint64_t> hb(static_cast<size_t>(PLE_VRAM_MAX_SEGS_PER_RANK), 0u);
                for (const PleVramSeg& s : segs) {
                    if (s.rank == r) hb[static_cast<size_t>(s.local)] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(s.dev));
                }
                vr.q->memcpy(vr.d_bases, hb.data(), hb.size() * sizeof(uint64_t)).wait_and_throw();
                vr.check_async_err();
                vr.active = true;
            }
            ple_vram_upload(segs, rb,
                [&](int r) -> sycl::queue& { return *ple_vram_ranks[static_cast<size_t>(r)]->q; },
                [&](int64_t row, int64_t max_rows) {
                    PleVramRun run;
                    int fidx = 0;
                    run.foff = ple_row_file_off(static_cast<int32_t>(row), fidx);
                    run.mf = ple_file_for_idx(fidx);
                    run.rows = ple_is_sharded ? std::min(max_rows, ple_rows_left_in_shard(row)) : max_rows;
                    return run;
                });
            for (auto& vr : ple_vram_ranks) {
                if (vr->q) {
                    vr->q->wait_and_throw();
                    vr->check_async_err();
                }
            }
            ple_vram_segs = std::move(segs);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[qwen4] --ple-vram: activation failed (%s); falling back to NVMe PLE\n", e.what());
            ple_vram_release();
            return;
        }
        ple_vram_on = true;
        // The io_uring reader does not know resident rows; the pool / inline paths below it do.
        ple_uring.shutdown();
        if (plan.full()) {
            // Every row is VRAM-resident: the host row cache is never consulted again, give its pages back.
            ple_cache.enabled = false;
            ple_cache.meta.reset();
            std::vector<uint8_t>().swap(ple_cache.data);
        }
        std::fprintf(stderr, "[qwen4] --ple-vram: %d/%d PLE heads VRAM-resident (%s, %zu B rows, %zu segments) in %.1f s:",
                     plan.heads_resident, plan.heads_total, ggml_type_name(ple_table_type), rb, ple_vram_segs.size(),
                     now_s() - t0);
        for (int r = 0; r < tp; ++r) {
            std::fprintf(stderr, " card%d %.2f GiB (+%.0f MiB scratch, %.2f GiB budget)", devs[static_cast<size_t>(r)].card_idx,
                         plan.table_bytes[static_cast<size_t>(r)] / GiB,
                         plan.table_bytes[static_cast<size_t>(r)] ? scratch / (1024.0 * 1024.0) : 0.0,
                         avail[static_cast<size_t>(r)] / GiB);
        }
        std::fprintf(stderr, "%s\n", plan.full() ? "; NVMe PLE reads off" : "; other heads stay on NVMe");
#endif
    }

    // 1x Inline-token Layer-40 MTP block: passes tok in register (InlineTokens8, ZERO H2D memcpy!)
    // and writes (best_id [, max_logit, sum_exp]) into rk.d_draft_prob[0..2] (12B packed D2H when want_prob!).
    void run_mtp_layers_inline_rank0(int32_t tok, const float* h_in_dev, int mtp_pos0, bool want_prob, int draft_j = -1) {
        ensure_vmm_kv_rank(0, 0, mtp_pos0 + 1);
        auto& q = devs[0].q;
        auto& rk = ranks[0];
        ProfAccum* pr = prof_for_rank(0);
        const auto& lw = rk.layers[n_trunk];

        {
            InlineTokens8 it8;
            it8.ids[0] = tok;
            ScopedProfSink _(pr, "mtp_eh", static_cast<double>(rk.tok_embd.row_bytes));
            launch_embed_lookup(q, rk.tok_embd.type, rk.tok_embd.ptr, nullptr, rk.d_emb, 1, cfg.n_embd, 1.0f, it8);
        }
        if (lw.mtp_split_eh) {
            {
                ScopedProfSink _(pr, "mtp_eh", (hc_dim * 2.0 + cfg.n_embd * 2.0) * 4.0);
                launch_mtp_eh_norm_split(q, rk.d_emb, h_in_dev, lw.mtp_enorm, lw.mtp_hnorm,
                                         rk.d_cur, rk.d_mtp_eh_cat, 1, hc, cfg.n_embd, cfg.rms_eps);
            }
            {
                ScopedProfSink _(pr, "mtp_eh", static_cast<double>(lw.mtp_fc_emb.nbytes));
                launch_gemm(q, lw.mtp_fc_emb, rk.d_cur, rk.d_partial, cfg.n_embd, cfg.n_embd, 1);
            }
            {
                ScopedProfSink _(pr, "mtp_eh", static_cast<double>(lw.mtp_fc_hid.nbytes));
                launch_gemm(q, lw.mtp_fc_hid, rk.d_mtp_eh_cat, rk.d_mtp_res_hc, cfg.n_embd, cfg.n_embd, hc);
            }
            {
                ScopedProfSink _(pr, "mtp_eh", static_cast<double>(hc_dim) * 8.0);
                launch_mtp_add_emb_broadcast(q, rk.d_partial, rk.d_mtp_res_hc, 1, hc, cfg.n_embd);
            }
        } else {
            {
                ScopedProfSink _(pr, "mtp_eh", (hc_dim * 3.0 + cfg.n_embd) * 4.0);
                launch_mtp_eh_concat(q, rk.d_emb, h_in_dev, lw.mtp_enorm, lw.mtp_hnorm,
                                     rk.d_mtp_eh_cat, 1, hc, cfg.n_embd, cfg.rms_eps);
            }
            {
                ScopedProfSink _(pr, "mtp_eh", static_cast<double>(lw.mtp_eh_proj.nbytes));
                launch_gemm(q, lw.mtp_eh_proj,
                            rk.d_mtp_eh_cat, rk.d_mtp_res_hc, cfg.n_embd, 2 * cfg.n_embd, hc);
            }
        }

        const CurPack mtp_attn_rot = run_hc_mix_rank(0, rk.d_mtp_res_hc, lw.hc_attn, 1, true, "mtp_layer", false, false, true);
        run_qsa_block_rank(0, lw, 1, mtp_pos0, "mtp_layer", false, false, mtp_attn_rot, nullptr, draft_j,
                           mrope_text_rope_delta());
        {
            ScopedProfSink _(pr, "mtp_layer", (3.0 * hc_dim + cfg.n_embd) * 4.0);
            launch_hc_post_combine_and_norm(q, rk.d_mtp_res_hc, rk.d_partial, rk.d_hc_inject,
                                            lw.hc_ffn.norm, rk.d_hc_xn, 1, hc, cfg.n_embd, cfg.rms_eps);
        }

        const CurPack mtp_ffn_rot = run_hc_mix_rank(0, rk.d_mtp_res_hc, lw.hc_ffn, 1, true, "mtp_layer", /*skip_norm=*/true, false, true);
        run_ffn_block_rank(0, lw, 1, "mtp_layer", mtp_ffn_rot);
        {
            ScopedProfSink _(pr, "mtp_layer", (2.0 * hc_dim + cfg.n_embd) * 4.0);
            launch_hc_post_combine(q, rk.d_mtp_res_hc, rk.d_partial, rk.d_hc_inject, 1, hc, cfg.n_embd);
        }

        {
            const bool use_short  = use_mtp_shortlist && (rk.mtp_v_count > 0);
            const DenseWeight& lm_w = use_short ? rk.mtp_lm_head_short : rk.lm_head;
            const int v_cnt       = use_short ? rk.mtp_v_count       : rk.v_count;
            const int32_t* id_map = use_short ? rk.d_shortlist_map   : nullptr;
            const int v_off       = id_map ? 0 : (use_short ? rk.mtp_v_start : rk.v_start);

            const CurPack lm_rot_ready = run_hc_mix_rank(0, rk.d_mtp_res_hc, lw.mtp_hc_head, 1, false, "mtp_lm_head", false, false, lm_w.type == GGML_XEBIT4);
            {
                ScopedProfSink _(pr, "mtp_lm_head", static_cast<double>(lm_w.nbytes));
                if (lm_w.type == GGML_XEBIT4) {
                    launch_xebit4_gemm(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), lm_w.ptr, rk.d_cur, rk.d_logits, v_cnt, cfg.n_embd, 1, nullptr, false, lm_rot_ready == CurPack::xebit_rotated);
                } else {
                    launch_gemm(q, lm_w, rk.d_cur, rk.d_logits, v_cnt, cfg.n_embd, 1);
                }
            }
            {
                ScopedProfSink _(pr, "mtp_lm_head", static_cast<double>(v_cnt) * 4.0);
                int32_t* d_id  = reinterpret_cast<int32_t*>(rk.d_draft_prob);
                float*   d_max = reinterpret_cast<float*>(rk.d_draft_prob + 1);
                float*   d_se  = reinterpret_cast<float*>(rk.d_draft_prob + 2);
                if (want_prob) {
                    launch_argmax_prob_batched(q, rk.d_logits, 1, v_cnt, v_off,
                                               d_id, d_max, d_se,
                                               rk.d_argmax_tmp_vals, rk.d_argmax_tmp_ids, rk.d_argmax_tmp_sums, id_map);
                } else {
                    launch_argmax_val_batched(q, rk.d_logits, 1, v_cnt, v_off,
                                              d_id, d_max,
                                              rk.d_argmax_tmp_vals, rk.d_argmax_tmp_ids, id_map);
                }
            }
        }
    }

    // Callers validate positions before launch. Cache the common page-rounded prefix in tokens:
    // the replicated MTP layer can reach a page boundary before a sharded trunk layer.
    void ensure_vmm_kv_rank(int r, int slot, int end_pos) {
#if defined(B70_HAS_L0_BCS_INTEROP)
        auto& rk = ranks[r];
        if (!rk.vmm_kv || end_pos <= rk.vmm_slot_committed[slot]) return;
        if (end_pos > slot_ctx) throw std::out_of_range("Qwen4 VMM KV position exceeds slot context");
        const int n = rk.vmm_slots_per_buffer;
        const size_t start = n == 1 ? static_cast<size_t>(slot) * slot_ctx : 0;
        const int offset = n == 1 ? 0 : slot;
        size_t common_end = static_cast<size_t>(slot_ctx);
        for (size_t a = 0; a < vmm_row_bytes.size(); ++a) {
            const size_t row = vmm_row_bytes[a];
            const size_t needed = (start + end_pos) * row;
            const int k = 2 * static_cast<int>(a) * n + offset;
            const size_t k_bytes = rk.vmm_kv->ensure_committed(k, needed, true);
            const size_t v_bytes = rk.vmm_kv->ensure_committed(k + n, needed, true);
            common_end = std::min(common_end, std::min(k_bytes, v_bytes) / row - start);
        }
        rk.vmm_slot_committed[slot] = static_cast<int>(common_end);
#else
        (void)r; (void)slot; (void)end_pos;
#endif
    }

    void stage_wide_rows(int r, const int32_t* slots, const int32_t* positions, int rows) {
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (ranks[r].vmm_kv) {
            // Wave-25K s32: Q8 rows are 512 bytes, so the first 2 MiB page
            // covers all 36 ticks. Attribute first use and later page crossings
            // separately from the cached bounds check between the two uploads.
            auto* pr = prof_for_rank(r);
            const double start = pr ? now_s() : 0;
            bool grow = false;
            for (int i = 0; i < rows; ++i) {
                if (positions[i] < ranks[r].vmm_slot_committed[slots[i]]) continue;
                grow = true;
                ensure_vmm_kv_rank(r, slots[i], positions[i] + 1);
            }
            if (pr) pr->add_host(grow ? "wide_vmm_grow" : "wide_vmm_hit", (now_s() - start) * 1e3);
        }
#endif
        const size_t bytes = sizeof(int32_t) * static_cast<size_t>(rows);
        // The wide speculative layout uses host slot spans for QSA, GDN and PLE. No kernel
        // reads d_slots/d_pos in that layout, even when runtime draft depth is zero.
        if (!wide_spec_layout()) {
            sync_upload_slot(r, slot_upload_evs[r], slot_ev_valid[r]);
            sync_upload_slot(r, pos_upload_evs[r], pos_ev_valid[r]);
        }
        std::memcpy(h_slot_stage[r].data(), slots, bytes);
        std::memcpy(h_pos_stage[r].data(), positions, bytes);
        if (wide_spec_layout()) return;
        // Same validated host positions as d_pos. Reuse the maximum across QSA layers.
        const int last = rows > 0 ? *std::max_element(positions, positions + rows) : -1;
        ranks[r].wide_max_len = std::min(last, slot_ctx - 1) + 1;
        enqueue_upload_slot(r, slot_upload_evs[r], ranks[r].d_slots, h_slot_stage[r].data(), bytes, &slot_ev_valid[r]);
        enqueue_upload_slot(r, pos_upload_evs[r], ranks[r].d_pos, h_pos_stage[r].data(), bytes, &pos_ev_valid[r]);
        if (auto* pr = prof_for_rank(r); pr == &prof_wide_decode) {
            pr->add_event("wide_rows", slot_upload_evs[r], bytes);
            pr->add_event("wide_rows", pos_upload_evs[r], bytes);
        }
    }

    // Output res_hc lands in rk.d_mtp_res_hc[0..M-1].
    // When !compute_last_logit (KV-only resync / prefill), skips Q/attn/Wo/MoE and BOTH TP AllReduces (0-ULP exact!).
    // When tp_local_mtp (TP>1 default), blk.40 runs locally with 0 AllReduces and overlaps CPU PLE dequant
    // inside mtp_lm_head + argmax/argmax_prob before the 12B/32B vocab-sharded D2H!
    template <class PreAttnArFn>
    void run_mtp_layers_rank_impl(int r, const int32_t* tokens, const float* h_in_dev, int M, int mtp_pos0,
                                  bool compute_last_logit, int32_t* out_draft_tok, PreAttnArFn&& pre_attn_ar,
                                  ArgmaxProbResult* out_prob = nullptr, bool wide = false, int draft_j = -1,
                                  const sycl::float2* mrope_cs_sn = nullptr, SingleSlotTarget target = {0, -1, -1}) {
        if (M > MAX_PREFILL_CHUNK) throw std::length_error("Qwen4: MTP staging capacity exceeded");
        validate_token_ids(tokens, M, cfg.vocab_size);
        if (!wide) ensure_vmm_kv_rank(r, target.slot, mtp_pos0 + M); // wide draft/resync already staged by slot
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        ProfAccum* pr = prof_for_rank(r);
        const auto& lw = rk.layers[n_trunk];
        const size_t x_elems = static_cast<size_t>(M) * cfg.n_embd;

        if (M <= 8) {
            InlineTokens8 it8;
            for (int i = 0; i < M; ++i) it8.ids[i] = tokens[i];
            ScopedProfSink _(pr, "mtp_eh", static_cast<double>(M) * static_cast<double>(rk.tok_embd.row_bytes));
            launch_embed_lookup(q, rk.tok_embd.type, rk.tok_embd.ptr, nullptr, rk.d_emb, M, cfg.n_embd, 1.0f, it8);
        } else {
            sync_upload_slot(r, mtp_tok_upload_evs[r], mtp_tok_ev_valid[r]);
            std::memcpy(h_mtp_tok_stage[r].data(), tokens, sizeof(int32_t) * static_cast<size_t>(M));
            enqueue_upload_slot(r, mtp_tok_upload_evs[r], rk.d_tokens, h_mtp_tok_stage[r].data(), sizeof(int32_t) * static_cast<size_t>(M), &mtp_tok_ev_valid[r]);
            if (pr) pr->add_event("mtp_eh", mtp_tok_upload_evs[0], sizeof(int32_t) * static_cast<double>(M));
            ScopedProfSink _(pr, "mtp_eh", static_cast<double>(M) * static_cast<double>(rk.tok_embd.row_bytes));
            launch_embed_lookup(q, rk.tok_embd.type, rk.tok_embd.ptr, rk.d_tokens, rk.d_emb, M, cfg.n_embd, 1.0f);
        }
        if (lw.mtp_split_eh) {
            {
                ScopedProfSink _(pr, "mtp_eh", static_cast<double>(M) * (hc_dim * 2.0 + cfg.n_embd * 2.0) * 4.0);
                launch_mtp_eh_norm_split(q, rk.d_emb, h_in_dev, lw.mtp_enorm, lw.mtp_hnorm,
                                         rk.d_cur, rk.d_mtp_eh_cat, M, hc, cfg.n_embd, cfg.rms_eps);
            }
            {
                ScopedProfSink _(pr, "mtp_eh", static_cast<double>(lw.mtp_fc_emb.nbytes));
                launch_gemm(q, lw.mtp_fc_emb, rk.d_cur, rk.d_partial, cfg.n_embd, cfg.n_embd, M);
            }
            {
                ScopedProfSink _(pr, "mtp_eh", static_cast<double>(lw.mtp_fc_hid.nbytes));
                launch_gemm(q, lw.mtp_fc_hid, rk.d_mtp_eh_cat, rk.d_mtp_res_hc, cfg.n_embd, cfg.n_embd, M * hc);
            }
            {
                ScopedProfSink _(pr, "mtp_eh", static_cast<double>(M) * hc_dim * 8.0);
                launch_mtp_add_emb_broadcast(q, rk.d_partial, rk.d_mtp_res_hc, M, hc, cfg.n_embd);
            }
        } else {
            {
                ScopedProfSink _(pr, "mtp_eh", static_cast<double>(M) * (hc_dim * 3.0 + cfg.n_embd) * 4.0);
                launch_mtp_eh_concat(q, rk.d_emb, h_in_dev, lw.mtp_enorm, lw.mtp_hnorm,
                                     rk.d_mtp_eh_cat, M, hc, cfg.n_embd, cfg.rms_eps);
            }
            {
                ScopedProfSink _(pr, "mtp_eh", static_cast<double>(lw.mtp_eh_proj.nbytes));
                if (!try_q5k_prefill(q, rk.tree_active, lw.mtp_eh_proj, rk.d_mtp_eh_cat, rk.d_mtp_res_hc,
                                     cfg.n_embd, 2 * cfg.n_embd, M * hc, wide))
                    launch_gemm(q, lw.mtp_eh_proj,
                                rk.d_mtp_eh_cat, rk.d_mtp_res_hc, cfg.n_embd, 2 * cfg.n_embd, M * hc);
            }
        }

        // Wide MTP uses the serial HC fallback policy. Exclude these rows from nonlossless DPAS.
        auto run_mtp_hc = [&](const HCWeights& hw, bool skip_norm, bool inject_dead = false) {
            run_hc_mix_rank(r, rk.d_mtp_res_hc, hw, M, true, "mtp_layer", skip_norm,
                            false, false, nullptr, nullptr, /*wide=*/false, /*wide_mtp=*/wide,
                            nullptr, 0, inject_dead);
        };
        // KV-only resync returns before launch_hc_post_combine_and_norm (the sole d_hc_inject reader). Fused
        // down_inject weights compute inject in the same kernel (hw.down is not even loaded), so only the split
        // inject GEMM + scale is dropped.
        run_mtp_hc(lw.hc_attn, false, /*inject_dead=*/!compute_last_logit);
        const int rope_delta = mrope_text_rope_delta();
        if (!compute_last_logit) {
            run_qsa_block_rank(r, lw, M, mtp_pos0, "mtp_layer", wide, /*kv_only=*/true, CurPack::none,
                               nullptr, -1, rope_delta, mrope_cs_sn, target);
            return;
        }
        run_qsa_block_rank(r, lw, M, mtp_pos0, "mtp_layer", wide, false, CurPack::none, nullptr, draft_j,
                           rope_delta, mrope_cs_sn, target);
        if (tp > 1 && !tp_local_mtp) {
            prof_allreduce_rank_overlap(r, "tp_allreduce_attn", rk.d_partial, x_elems,
                                        std::forward<PreAttnArFn>(pre_attn_ar));
        }

        {
            ScopedProfSink _(pr, "mtp_layer", static_cast<double>(M) * (3.0 * hc_dim + cfg.n_embd) * 4.0);
            launch_hc_post_combine_and_norm(q, rk.d_mtp_res_hc, rk.d_partial, rk.d_hc_inject,
                                            lw.hc_ffn.norm, rk.d_hc_xn, M, hc, cfg.n_embd, cfg.rms_eps);
        }

        run_mtp_hc(lw.hc_ffn, true);
        run_ffn_block_rank(r, lw, M, "mtp_layer", CurPack::none, nullptr, /*wide=*/false, /*wide_mtp=*/wide);
        if (tp > 1 && !tp_local_mtp) prof_allreduce_rank(r, "tp_allreduce_moe", rk.d_partial, x_elems);

        {
            ScopedProfSink _(pr, "mtp_layer", static_cast<double>(M) * (2.0 * hc_dim + cfg.n_embd) * 4.0);
            launch_hc_post_combine(q, rk.d_mtp_res_hc, rk.d_partial, rk.d_hc_inject, M, hc, cfg.n_embd);
        }

        // When blk.40 runs replicated locally (0 AllReduces), overlap CPU PLE dequant INSIDE
        // run_lm_head_argmax*_overlap right before tp_argmax D2H so mtp_lm_head launches immediately!
        if (wide && out_draft_tok) {
            run_lm_head_argmax_rank(r, true, 0, M, out_draft_tok, true);
        } else if (out_prob) {
            if (tp <= 1 || tp_local_mtp) {
                run_lm_head_argmax_prob_rank_overlap(r, /*use_mtp_res=*/true, M - 1, *out_prob,
                                                     std::forward<PreAttnArFn>(pre_attn_ar));
            } else {
                run_lm_head_argmax_prob_rank(r, /*use_mtp_res=*/true, M - 1, *out_prob);
            }
            if (out_draft_tok) *out_draft_tok = out_prob->best_id;
        } else if (out_draft_tok) {
            if (tp <= 1 || tp_local_mtp) {
                run_lm_head_argmax_rank_overlap(r, /*use_mtp_res=*/true, M - 1, 1, out_draft_tok,
                                                std::forward<PreAttnArFn>(pre_attn_ar));
            } else {
                run_lm_head_argmax_rank(r, /*use_mtp_res=*/true, M - 1, 1, out_draft_tok);
            }
        } else if (tp <= 1 || tp_local_mtp) {
            pre_attn_ar();
        }
    }

    void run_mtp_layers_rank(int r, const int32_t* tokens, const float* h_in_dev, int M, int mtp_pos0,
                             bool compute_last_logit, int32_t* out_draft_tok,
                             const sycl::float2* mrope_cs_sn = nullptr) {
        run_mtp_layers_rank_impl(r, tokens, h_in_dev, M, mtp_pos0, compute_last_logit, out_draft_tok,
                                 []() noexcept {}, nullptr, false, -1, mrope_cs_sn);
    }

    // S-Stage Compute || Dedicated Hardware-BCS AllReduce Prefill Pipeline (TP > 1, M >= 256, !wide, !save_snaps).
    // Splits M tokens into S micro-batches of at most prefill_mb_cap rows
    // using disjoint offsets into existing d_res_hc / d_hc_xn / d_hc_inject / d_partial / d_ple_emb.
    // Default fast path drives CCS rank threads 100% non-blocking ahead of GPU while dedicated spare-CCX
    // BCS worker threads (TPAsyncBcsEngine) execute hardware BCS D2H -> 4-core AVX-512 reduce -> H2D
    // synchronized directly on GPU via Level Zero hardware events (0.000 ms CPU stall, 0 bubble at S >= 3!).
    // Wave-8Y: DFlash-2 tap of prefill rows [row0, row0 + n) (qdf2 capture_rank writes rows [0, n); same TapCopyK
    // with the destination moved to row0), for one micro-batch of a pipelined chunk.
    void df2_capture_rows(int r, sycl::queue& q, const float* d_cur, int row0, int n, int j) {
        if (n <= 0 || row0 < 0 || row0 + n > df2->fcat_rows || j < 0 || j >= qdf2::NTAP)
            throw std::out_of_range("Qwen4: invalid DFlash-2 tap rows");
        float* dst = df2->rb[static_cast<size_t>(r)].fcat + static_cast<size_t>(row0) * qdf2::FCAT;
        const size_t total = static_cast<size_t>(n) * qdf2::E;
        constexpr size_t WG = qdf2::TapCopyK::WG;
        const size_t nwg = (total + WG - 1) / WG;
        prof_emit(q.parallel_for(sycl::nd_range<1>(nwg * WG, WG), qdf2::TapCopyK{d_cur, dst, n, j}));
    }

    void run_trunk_layers_pipelined_rank(int r, int M, int pos0, bool defer_ple_to_l0, bool async_ple_inflight,
                                         const int32_t* ple_rows, bool ple_already_prefetched, int ple_row_start,
                                         bool skip_df2_tap, bool retain_ple_upload, int rope_delta,
                                         const sycl::float2* mrope_cs_sn) {
        if (n_trunk <= 0) return;
        auto& q = devs[r].q;
        auto& qc = q_copy[r];
        auto& rk = ranks[r];
        ProfAccum* pr = prof_for_rank(r);

        static constexpr int MAX_PIPE_STAGES = 8;
        int M_mb[MAX_PIPE_STAGES]{};
        int off_mb[MAX_PIPE_STAGES]{};
        static const int req_stages = env_int("B70_TP_PIPE_STAGES", 0);
        const int min_s = std::max(2, (M + prefill_mb_cap - 1) / prefill_mb_cap);
        int S = min_s;
        if (req_stages > 0) {
            S = std::clamp(req_stages, min_s, std::min(M, MAX_PIPE_STAGES));
        }
        const int max_mb32 = ((M / 32) / S + (((M / 32) % S) ? 1 : 0)) * 32;
        if ((M % 32) == 0 && M >= 32 * S && max_mb32 <= prefill_mb_cap) {
            const int n32 = M / 32;
            const int base32 = n32 / S;
            const int rem32  = n32 % S;
            int off = 0;
            for (int s = 0; s < S; ++s) {
                const int m = (base32 + (s < rem32 ? 1 : 0)) * 32;
                off_mb[s] = off;
                M_mb[s]   = m;
                off += m;
            }
        } else {
            const int base = M / S;
            const int rem  = M % S;
            int off = 0;
            for (int s = 0; s < S; ++s) {
                const int m = base + (s < rem ? 1 : 0);
                off_mb[s] = off;
                M_mb[s]   = m;
                off += m;
            }
        }

        const int n_ple_rows = has_ple ? (M * cfg.ple_n_heads) : 0;
        const size_t ple_bytes = has_ple ? (static_cast<size_t>(M) * ple_emb_dim * sizeof(float)) : 0u;

        auto res_hc_mb  = [&](int s) -> float* { return rk.d_res_hc    + static_cast<size_t>(off_mb[s]) * hc_dim; };
        auto hc_xn_mb   = [&](int s) -> float* { return rk.d_hc_xn     + static_cast<size_t>(off_mb[s]) * hc_dim; };
        auto hc_inj_mb  = [&](int s) -> float* { return rk.d_hc_inject + static_cast<size_t>(off_mb[s]) * hc; };
        auto partial_mb = [&](int s) -> float* { return rk.d_partial   + static_cast<size_t>(off_mb[s]) * cfg.n_embd; };
        auto ple_emb_mb = [&](int s) -> float* { return rk.d_ple_emb   + static_cast<size_t>(off_mb[s]) * ple_emb_dim; };

        struct HcXnScratch {
            sycl::half* fp16 = nullptr;
            sycl::ext::oneapi::bfloat16* bf16 = nullptr;
            size_t bf16_plane = 0;
            bool ready() const noexcept { return fp16 != nullptr || bf16 != nullptr; }
        };
        auto acquire_hc_xn_p_mb = [&](int mh, const HCWeights& next_hw) -> HcXnScratch {
            HcXnScratch out;
            if (mh < 33 || cfg.n_embd != 2048) return out;
            const uint32_t wt = next_hw.fused_down_inject ? next_hw.down_inject.type : next_hw.down.type;
            if (wt == GGML_Q8_0_P || wt == GGML_Q8_0) {
                const size_t mpad32 = static_cast<size_t>(((mh + 31) / 32) * 32);
                sycl::ext::oneapi::bfloat16* dP = nullptr;
                float* dSX = nullptr;
                xmx_scratch_pool().acquire(q, mpad32 * static_cast<size_t>(hc_dim), 0, dP, dSX);
                out.fp16 = reinterpret_cast<sycl::half*>(dP);
            } else if (wt == GGML_BF16 && ((mh % 32) == 0)) {
                const size_t plane = static_cast<size_t>(mh) * static_cast<size_t>(hc_dim);
                sycl::ext::oneapi::bfloat16* dP = nullptr;
                float* dSX = nullptr;
                xmx_scratch_pool().acquire(q, 2u * plane, 0, dP, dSX);
                out.bf16 = dP;
                out.bf16_plane = plane;
            }
            return out;
        };

        auto run_ple_mb = [&](int l, int s) {
            const auto& lw = rk.layers[l];
            if (!lw.is_ple) return;
            const int mh = M_mb[s];
            {
                ScopedProfSink _(pr, "ple_key_val", static_cast<double>(lw.ple_key.nbytes));
                launch_gemm(q, lw.ple_key, ple_emb_mb(s), rk.d_ple_key, hc_dim, ple_emb_dim, mh);
            }
            {
                ScopedProfSink _(pr, "ple_key_val", static_cast<double>(lw.ple_value.nbytes));
                launch_gemm(q, lw.ple_value, ple_emb_mb(s), rk.d_ple_val, cfg.n_embd, ple_emb_dim, mh);
            }
            {
                ScopedProfSink _(pr, "ple_gate_norm", static_cast<double>(mh) * hc_dim * 16.0);
                launch_ple_gate_norm(q, rk.d_ple_key, res_hc_mb(s), rk.d_ple_val,
                                     lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv,
                                     rk.d_ple_gated, rk.d_ple_norm, mh, hc, cfg.n_embd, cfg.rms_eps);
            }
            {
                const double ple_conv_bytes = static_cast<double>(hc_dim) * (18.0 + 4.0 * mh) * 4.0;
                ScopedProfSink _(pr, "ple_conv_add", ple_conv_bytes);
                float* ple_st_ptr = lw.ple_conv_state + static_cast<size_t>(rk.active_ple_slab) * hc_dim * 9;
                launch_ple_dilated_conv1d_add(q, rk.d_ple_norm, rk.d_ple_gated, lw.ple_conv1d,
                                              ple_st_ptr, res_hc_mb(s), mh, hc_dim, nullptr,
                                              0, rk.active_ple_slab);
            }
        };

        auto run_attn_mb_noev = [&](int l, int s, bool skip_norm, bool xn_p_ready) {
            const auto& lw = rk.layers[l];
            const int mh = M_mb[s];
            const CurPack attn_cur_p_ready = run_hc_mix_rank(
                r, res_hc_mb(s), lw.hc_attn, mh, true, nullptr,
                /*skip_norm=*/skip_norm, /*reuse_xn_p=*/xn_p_ready, /*emit_cur_fp16=*/true,
                hc_xn_mb(s), hc_inj_mb(s));
            // DFlash-2 tap (as the flat loop): this micro-batch's attention-mix input, at its rows of the chunk.
            if (df2 && !skip_df2_tap) {
                const int tj = df2_tap_of_layer[static_cast<size_t>(l)];
                if (tj >= 0) df2_capture_rows(r, q, rk.d_cur, off_mb[s], mh, tj);
            }
            if (lw.is_recurrent) {
                run_gdn_block_rank(r, lw, mh, /*save_snaps=*/false, /*wide=*/false, attn_cur_p_ready, partial_mb(s));
            } else {
                run_qsa_block_rank(r, lw, mh, pos0 + off_mb[s], nullptr, /*wide=*/false, /*kv_only=*/false, attn_cur_p_ready,
                                   partial_mb(s), -1, rope_delta,
                                   mrope_cs_sn ? mrope_cs_sn + size_t(off_mb[s]) * (cfg.rope_dim / 2) : nullptr);
            }
        };

        auto run_ffn_mb_noev = [&](int l, int s) {
            const auto& lw = rk.layers[l];
            const int mh = M_mb[s];
            bool ffn_xn_p_ready = false;
            {
                const HcXnScratch ffn_p = acquire_hc_xn_p_mb(mh, lw.hc_ffn);
                ffn_xn_p_ready = ffn_p.ready();
                const double extra_b = ffn_p.bf16 ? (static_cast<double>(mh) * hc_dim * 4.0)
                                     : (ffn_p.fp16 ? (static_cast<double>(mh) * hc_dim * 2.0) : 0.0);
                ScopedProfSink _(pr, "hc_combine", static_cast<double>(mh) * (3.0 * hc_dim + cfg.n_embd) * 4.0 + extra_b);
                launch_hc_post_combine_and_norm(q, res_hc_mb(s), partial_mb(s), hc_inj_mb(s),
                                                lw.hc_ffn.norm, hc_xn_mb(s), mh, hc, cfg.n_embd, cfg.rms_eps,
                                                ffn_p.fp16, ffn_p.bf16, ffn_p.bf16_plane);
            }
            const CurPack ffn_cur_p_ready = run_hc_mix_rank(
                r, res_hc_mb(s), lw.hc_ffn, mh, true, nullptr,
                /*skip_norm=*/true, /*reuse_xn_p=*/ffn_xn_p_ready, /*emit_cur_fp16=*/lw.has_shexp,
                hc_xn_mb(s), hc_inj_mb(s));
            run_ffn_block_rank(r, lw, mh, nullptr, ffn_cur_p_ready, partial_mb(s));
        };

        auto run_hc_combine_ffn = [&](int l, int s, bool& norm_done, bool& xn_p_ready, bool allow_p16) {
            const int mh = M_mb[s];
            if (l + 1 < n_trunk && !rk.layers[l + 1].is_ple) {
                const HcXnScratch next_p = allow_p16 ? acquire_hc_xn_p_mb(mh, rk.layers[l + 1].hc_attn) : HcXnScratch{};
                xn_p_ready = next_p.ready();
                const double extra_b = next_p.bf16 ? (static_cast<double>(mh) * hc_dim * 4.0)
                                     : (next_p.fp16 ? (static_cast<double>(mh) * hc_dim * 2.0) : 0.0);
                ScopedProfSink _(pr, "hc_combine", static_cast<double>(mh) * (3.0 * hc_dim + cfg.n_embd) * 4.0 + extra_b);
                launch_hc_post_combine_and_norm(q, res_hc_mb(s), partial_mb(s), hc_inj_mb(s),
                                                rk.layers[l + 1].hc_attn.norm, hc_xn_mb(s), mh, hc, cfg.n_embd, cfg.rms_eps,
                                                next_p.fp16, next_p.bf16, next_p.bf16_plane);
                norm_done = true;
            } else {
                ScopedProfSink _(pr, "hc_combine", static_cast<double>(mh) * (2.0 * hc_dim + cfg.n_embd) * 4.0);
                launch_hc_post_combine(q, res_hc_mb(s), partial_mb(s), hc_inj_mb(s), mh, hc, cfg.n_embd);
                norm_done = false;
                xn_p_ready = false;
            }
        };

        auto finish_deferred_ple = [&]() {
            if (!defer_ple_to_l0) return;
            double pt0 = pr ? now_s() : 0.0;
            if (async_ple_inflight) {
                if (r == 0) ple_pool.wait_async();
                allreduce.barrier.arrive("Qwen4: peer aborted waiting for async PLE gather");
            } else {
                dequant_ple_slice_rank(r, ple_rows, n_ple_rows, !ple_already_prefetched, ple_row_start);
                allreduce.barrier.arrive("Qwen4: peer aborted after inline PLE gather");
            }
            upload_deferred_ple_rank(r, ple_bytes, retain_ple_upload);
            if (pr) {
                pr->add_host("ple_host_gather", (now_s() - pt0) * 1e3);
                pr->add_event("ple_host_gather", ple_upload_evs[r], static_cast<double>(ple_bytes));
            }
        };

#if defined(B70_HAS_L0_BCS_INTEROP)
        if (!active_prof && bcs_pipe.ready()) {
            // Zero-extra-thread Raw Level Zero Depth-S Lookahead Hardware-BCS Pipeline!
            // Keeps S micro-batches queued ahead on CCS (zero CPU oversubscription, zero SYCL event alloc,
            // Mode-0 BCS H2D -> ev_ar signaled before CCS waits).
            // Optional block-scaled prefill AllReduce D2H transport:
            //   B70_TP_PREFILL_Q16: -1=auto (by quality mode, below; the D2H quantization rounds partials),
            //                        0=FP32, 1=Q16 D2H+H2D, 2=Q16 D2H+FP32 H2D, 3=Q12_64 D2H+FP32 H2D (39.1% D2H)
            //   Wave-8F auto (4x P2048): lossless 2 (7,345 tok/s), balanced 1 (7,969), speed 3 (8,142).
            //   Wave-8Y: lossless is pinned to 0 (FP32 transport) regardless of the env request.
            static const int req_q16_mode = env_int("B70_TP_PREFILL_Q16", -1);
            // Wave-8Y: Lossless always moves FP32 partials (mode 0) -- any Q16/Q12 D2H rounds the target partials
            // before later layers and DFlash-2 taps consume them, so neither auto nor the env may pick it there.
            const int q16_mode = (quality_mode == QualityMode::Lossless) ? 0
                               : (req_q16_mode >= 0)                       ? req_q16_mode
                               : (quality_mode == QualityMode::Speed)      ? 3
                                                                           : 1;
            const bool use_q12 = (q16_mode == 3) && (rk.d_partial_q16 != nullptr)
                              && ((cfg.n_embd % static_cast<int>(TP_Q12_BLK)) == 0);
            const bool use_q16 = (q16_mode == 1 || q16_mode == 2) && (rk.d_partial_q16 != nullptr)
                              && ((cfg.n_embd % static_cast<int>(TP_Q16_BLK)) == 0);
            const bool q16_out_f32 = (q16_mode == 2 || q16_mode == 3);
            size_t q16_off[MAX_PIPE_STAGES]{};
            if (use_q16 || use_q12) {
                size_t cur_off = 0;
                for (int s = 0; s < S; ++s) {
                    q16_off[s] = cur_off;
                    const size_t el = static_cast<size_t>(M_mb[s]) * static_cast<size_t>(cfg.n_embd);
                    const size_t sb = use_q12 ? tp_q12_bytes(el) : tp_q16_bytes(el);
                    cur_off += (sb + 63u) & ~size_t(63u);
                }
            }
            auto q16_mb = [&](int s) -> uint8_t* { return rk.d_partial_q16 + q16_off[s]; };

            struct PendingAr {
                float*   buf_dev = nullptr;
                uint8_t* q16_dev = nullptr;
                size_t   elems   = 0;
                int      slot    = 0;
                int      dtag    = TPAllReduce::DIAG_OTHER;
            };
            PendingAr fifo[TPBcsPipe::MAX_SLOTS]{};
            int fifo_hd = 0, fifo_tl = 0, next_slot = 0;
            int attn_slot[MAX_PIPE_STAGES]{};
            int ffn_slot[MAX_PIPE_STAGES]{};

            auto push_and_pump = [&](int s, int dtag) -> int {
                const size_t elems = static_cast<size_t>(M_mb[s]) * static_cast<size_t>(cfg.n_embd);
                float* buf_dev = partial_mb(s);
                uint8_t* q_dev = (use_q16 || use_q12) ? q16_mb(s) : nullptr;
                if (use_q12)      launch_tp_pack_q12(q, buf_dev, q_dev, elems);
                else if (use_q16) launch_tp_pack_q16(q, buf_dev, q_dev, elems);
                const int slot = next_slot++ & (TPBcsPipe::MAX_SLOTS - 1);
                bcs_pipe.ccs_signal_comp(r, slot);
                fifo[fifo_hd++ & (TPBcsPipe::MAX_SLOTS - 1)] = PendingAr{buf_dev, q_dev, elems, slot, dtag};
                if (fifo_hd - fifo_tl >= S) {
                    const PendingAr& job = fifo[fifo_tl++ & (TPBcsPipe::MAX_SLOTS - 1)];
                    if (use_q12) {
                        bcs_pipe.run_bcs_ar_q12(r, job.slot, allreduce, job.q16_dev, job.buf_dev, job.elems, job.dtag);
                    } else if (use_q16) {
                        bcs_pipe.run_bcs_ar_q16(r, job.slot, allreduce, job.q16_dev, job.buf_dev, job.elems, job.dtag, q16_out_f32);
                    } else {
                        bcs_pipe.run_bcs_ar(r, job.slot, allreduce, job.buf_dev, job.elems, job.dtag);
                    }
                }
                return slot;
            };
            auto pop_one = [&]() {
                const PendingAr& job = fifo[fifo_tl++ & (TPBcsPipe::MAX_SLOTS - 1)];
                if (use_q12) {
                    bcs_pipe.run_bcs_ar_q12(r, job.slot, allreduce, job.q16_dev, job.buf_dev, job.elems, job.dtag);
                } else if (use_q16) {
                    bcs_pipe.run_bcs_ar_q16(r, job.slot, allreduce, job.q16_dev, job.buf_dev, job.elems, job.dtag, q16_out_f32);
                } else {
                    bcs_pipe.run_bcs_ar(r, job.slot, allreduce, job.buf_dev, job.elems, job.dtag);
                }
            };
            auto wait_and_unpack = [&](int s, int slot) {
                bcs_pipe.ccs_wait_ar(r, slot);
                if (use_q16 && !q16_out_f32) {
                    const size_t elems = static_cast<size_t>(M_mb[s]) * static_cast<size_t>(cfg.n_embd);
                    launch_tp_unpack_q16(q, q16_mb(s), partial_mb(s), elems);
                }
            };

            for (int l = 0; l < n_trunk; ++l) {
                if (l == first_ple_layer_ && defer_ple_to_l0) {
                    finish_deferred_ple();
                }
                const bool layer_is_ple = rk.layers[l].is_ple;
                for (int s = 0; s < S; ++s) {
                    bool norm_done = false;
                    bool xn_p_ready = false;
                    if (l > 0) {
                        wait_and_unpack(s, ffn_slot[s]);
                        run_hc_combine_ffn(l - 1, s, norm_done, xn_p_ready, !layer_is_ple);
                    }
                    if (layer_is_ple) {
                        run_ple_mb(l, s);
                        norm_done = false;
                        xn_p_ready = false;
                    }
                    run_attn_mb_noev(l, s, norm_done, xn_p_ready);
                    attn_slot[s] = push_and_pump(s, TPAllReduce::DIAG_ATTN);
                }
                for (int s = 0; s < S; ++s) {
                    wait_and_unpack(s, attn_slot[s]);
                    run_ffn_mb_noev(l, s);
                    ffn_slot[s] = push_and_pump(s, TPAllReduce::DIAG_MOE);
                }
            }
            for (int s = 0; s < S; ++s) {
                if (s > 0) pop_one();
                bool nd = false, xp = false;
                wait_and_unpack(s, ffn_slot[s]);
                run_hc_combine_ffn(n_trunk - 1, s, nd, xp, false);
            }
            return;
        }
#endif

        // SYCL q_copy S-stage Depth-S Lookahead fallback (used when B70_PROF=1 or B70_TP_RAW_BCS=0)
        auto run_ar_mb = [&](const char* lbl, int s, sycl::event& ev_comp_ready) -> sycl::event {
            const int dtag = (lbl && std::strstr(lbl, "moe")) ? TPAllReduce::DIAG_MOE
                           : (lbl && std::strstr(lbl, "attn")) ? TPAllReduce::DIAG_ATTN
                                                               : TPAllReduce::DIAG_OTHER;
            const size_t x_elems_s = static_cast<size_t>(M_mb[s]) * static_cast<size_t>(cfg.n_embd);
            sync_event_bounded(ev_comp_ready, allreduce.poll_us);
            sycl::event ev_d2h, ev_h2d;
            double t0 = pr ? now_s() : 0.0;
            allreduce.sum_overwrite_rank(r, qc, partial_mb(s), x_elems_s,
                                         pr ? &ev_d2h : nullptr, &ev_h2d, dtag);
            if (pr) {
                pr->add_host(lbl, (now_s() - t0) * 1e3);
                pr->add_sync_pair(lbl, std::move(ev_d2h), ev_h2d,
                                  static_cast<double>(x_elems_s) * sizeof(float) * 2.0,
                                  /*count_in_busy=*/false);
            }
            return ev_h2d;
        };

        struct SyclPendingAr {
            const char* lbl = nullptr;
            int mb = 0;
            bool is_ffn = false;
            sycl::event ev_comp;
        };
        SyclPendingAr sfifo[16]{};
        int shd = 0, stl = 0;
        sycl::event ev_ar_a[MAX_PIPE_STAGES];
        sycl::event ev_ar_f[MAX_PIPE_STAGES];

        auto spush_and_pump = [&](const char* lbl, int mb, bool is_ffn) {
            sfifo[shd++ & 15] = SyclPendingAr{lbl, mb, is_ffn, q.ext_oneapi_submit_barrier()};
            if (shd - stl >= S) {
                auto& j = sfifo[stl++ & 15];
                sycl::event ev_done = run_ar_mb(j.lbl, j.mb, j.ev_comp);
                if (j.is_ffn) ev_ar_f[j.mb] = std::move(ev_done);
                else          ev_ar_a[j.mb] = std::move(ev_done);
            }
        };
        auto spop_one = [&]() {
            auto& j = sfifo[stl++ & 15];
            sycl::event ev_done = run_ar_mb(j.lbl, j.mb, j.ev_comp);
            if (j.is_ffn) ev_ar_f[j.mb] = std::move(ev_done);
            else          ev_ar_a[j.mb] = std::move(ev_done);
        };

        for (int l = 0; l < n_trunk; ++l) {
            if (l == first_ple_layer_ && defer_ple_to_l0) {
                finish_deferred_ple();
            }
            const bool layer_is_ple = rk.layers[l].is_ple;
            for (int s = 0; s < S; ++s) {
                bool norm_done = false;
                bool xn_p_ready = false;
                if (l > 0) {
                    q.ext_oneapi_submit_barrier({ev_ar_f[s]});
                    run_hc_combine_ffn(l - 1, s, norm_done, xn_p_ready, !layer_is_ple);
                }
                if (layer_is_ple) {
                    run_ple_mb(l, s);
                    norm_done = false;
                    xn_p_ready = false;
                }
                run_attn_mb_noev(l, s, norm_done, xn_p_ready);
                spush_and_pump("tp_allreduce_attn", s, false);
            }
            for (int s = 0; s < S; ++s) {
                q.ext_oneapi_submit_barrier({ev_ar_a[s]});
                run_ffn_mb_noev(l, s);
                spush_and_pump("tp_allreduce_moe", s, true);
            }
        }
        for (int s = 0; s < S; ++s) {
            if (s > 0) spop_one();
            bool nd = false, xp = false;
            q.ext_oneapi_submit_barrier({ev_ar_f[s]});
            run_hc_combine_ffn(n_trunk - 1, s, nd, xp, false);
        }
    }

    // Inspect immutable layer metadata on every rank so that all workers take the same collectives.
    // Native XeBit4 HC weights have their own M-dependent GEMM dispatch. On XeBit4, asymmetric
    // shared-expert placement can also select a different HC-up/FWHT producer on different ranks.
    bool can_shard_flat_hc(int M) const {
        for (const auto& rk : ranks) {
            for (int l = 0; l < n_trunk; ++l) {
                const auto& lw = rk.layers[l];
                if (cfg.is_xebit4_hf && lw.has_shexp != ranks[0].layers[l].has_shexp) return false;
                for (const HCWeights* hw : {&lw.hc_attn, &lw.hc_ffn}) {
                    const auto& down = hw->fused_down_inject ? hw->down_inject : hw->down;
                    if (down.type == GGML_XEBIT4 || hw->up.type == GGML_XEBIT4 || hw->inject.type == GGML_XEBIT4 ||
                        !can_launch_tp_p2p_hc_combine_and_norm(tp, rk.d_res_hc, rk.d_hc_inject,
                                                               hw->norm, rk.d_hc_xn, M, hc, cfg.n_embd))
                        return false;
                }
            }
        }
        return true;
    }

    void gather_hc_rows_rank(int r, float* dst, int M, int first, int rows, int width) {
        auto& rk = ranks[r];
        auto& q = devs[r].q;
        const size_t count = static_cast<size_t>(rows) * width;
        auto gather = [&](const float* const* srcs, float*) {
            return launch_tp_p2p_hc_allgather(q, tp, srcs, dst, M, first, rows, width);
        };
        ProfAccum* pr = prof_for_rank(r);
        sycl::event mark, done;
        allreduce.allreduce_p2p_rank_custom(r, q, rk.p2p_partial.phase, count, [] {}, gather,
                                            pr ? &mark : nullptr, pr ? &done : nullptr);
        // The rendezvous retired every reader of the opposite phase. Producers may reuse it
        // while peers gather this phase; their next rendezvous retires these gather reads.
        rk.p2p_partial.flip();
        rk.d_partial = rk.p2p_partial.cur();
        if (pr) pr->add_sync_pair("tp_hc_allgather", std::move(mark), std::move(done), count * sizeof(float));
    }

    // PLE convolution uses neighbouring rows and carries state across chunks. The output head
    // and MTP also consume raw four-stream rows. Restore them through the existing IPC phases.
    void gather_hc_residual_rank(int r, int M, int row0, int rows) {
        auto& rk = ranks[r];
        const int max_rows = static_cast<int>(allreduce.p2p_cap / hc_dim);
        for (int first = 0; first < M; first += max_rows) {
            const int count = std::min(M - first, max_rows);
            const int begin = std::max(row0, first);
            const int end = std::min(row0 + rows, first + count);
            float* dst = rk.d_res_hc + static_cast<size_t>(first) * hc_dim;
            if (begin < end) {
                const size_t offset = static_cast<size_t>(begin - first) * hc_dim;
                const size_t bytes = static_cast<size_t>(end - begin) * hc_dim * sizeof(float);
                ScopedProfSink profile(prof_for_rank(r), "hc_residual_stage", 2.0 * bytes);
                prof_emit(devs[r].q.memcpy(rk.d_partial + offset, dst + offset, bytes));
            }
            gather_hc_rows_rank(r, dst, M, first, count, hc_dim);
        }
    }

    // Consumers such as shared-expert gate/up select their arithmetic from CurPack.
    // Recreate the full producer layout after gathering the FP32 rows.
    CurPack repack_gathered_hc_cur(int r, int M, CurPack pack) {
        if (pack == CurPack::none || (pack == CurPack::xmx_bf16 && M % 32 != 0)) return CurPack::none;
        auto& q = devs[r].q;
        const float* cur = ranks[r].d_cur;
        ScopedProfSink profile(prof_for_rank(r), "hc_cur_pack",
                               static_cast<double>(M) * cfg.n_embd * (pack == CurPack::xmx_bf16 ? 8.0 : 6.0));
        if (pack == CurPack::xebit_rotated) {
            const int padded = xebit4_xmx_mpad(M);
            auto* rot = xebit4_scratch_pool().acquire_rot_f16(q, static_cast<size_t>(padded) * cfg.n_embd);
            launch_xebit4_fwht_f16(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), cur, rot, M, padded, cfg.n_embd,
                                   XeBit4PtrMeta{cfg.had_seed, cfg.n_embd, 0, cfg.had_block});
        } else {
            const int padded = (M + 31) / 32 * 32;
            const size_t plane = static_cast<size_t>(padded) * cfg.n_embd;
            sycl::ext::oneapi::bfloat16* packed = nullptr;
            float* sx = nullptr;
            xmx_scratch_pool().acquire(q, pack == CurPack::xmx_fp16 ? plane : 2 * plane, 0, packed, sx);
            if (pack == CurPack::xmx_fp16) launch_xmx_split_x<1>(q, cur, packed, nullptr, M, padded, cfg.n_embd);
            else launch_xmx_split_x<2>(q, cur, packed, nullptr, M, padded, cfg.n_embd);
        }
        return pack;
    }

    // Run 40 trunk layers on rank r (called concurrently by all `tp` ranks inside allreduce.run_parallel()).
    // The historical after_l0_hook name covers PLE completion only. Submit all non-PLE
    // layers before waiting, with inline TP gathers overlapping the last MoE reduction.
    // If `tokens == nullptr`, assumes `rk.d_tokens[0..M-1]` is ALREADY populated on GPU.
    template <class AfterL0Fn, class AfterInitFn = std::nullptr_t>
    void run_trunk_layers_rank_impl(int r, const int32_t* tokens, int M, int pos0, bool save_snaps,
                                    const int32_t* ple_rows, bool ple_already_prefetched,
                                    bool async_ple_inflight, AfterL0Fn&& after_l0_hook,
                                    const int32_t* slots = nullptr, const int32_t* pos_arr = nullptr,
                                    bool wide = false, int ple_row_start = 0, bool skip_df2_tap = false,
                                    bool retain_ple_upload = false, AfterInitFn after_init_hook = nullptr,
                                    const std::vector<PictureSpan>* picture_spans = nullptr,
                                    SingleSlotTarget target = {0, -1, -1}, int df2_skip = 0,
                                    int layer_start = 0, int layer_end = -1, SliceCarry* carry = nullptr) {
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        // K1 phase 2 runs layers [layer_start, layer_end) of a WC chunk only. For layer_start > 0 the caller has put d_res_hc and
        // d_hc_xn back as the layer before left them, and `carry` says what they hold. What belongs to the chunk rather than to a
        // layer (tokens, K/V pages, embedding, PLE staging) happens in its first slice, which holds every PLE layer.
        const int l_end = layer_end < 0 ? n_trunk : layer_end;
        const bool resume = layer_start > 0;
        if ((resume || l_end != n_trunk) &&
            (!carry || tp != 1 || wide || save_snaps || picture_spans || (resume && (tokens || ple_rows || async_ple_inflight)) ||
             slice_ple_end() < 0 || (resume ? layer_start : l_end) < slice_ple_end() || layer_start >= l_end || l_end > n_trunk))
            throw std::logic_error("Qwen4: invalid layer slice");
        ProfAccum* pr = prof_for_rank(r);
        const size_t x_elems = static_cast<size_t>(M) * cfg.n_embd;
        const int n_ple_rows = has_ple ? (M * cfg.ple_n_heads) : 0;
        const size_t ple_bytes = has_ple ? (static_cast<size_t>(M) * ple_emb_dim * sizeof(float)) : 0u;
        const bool defer_ple_to_l0 = can_defer_ple_to_l0();
        const int ple_wait_layer = first_ple_layer_ - 1;
        const bool decode_hc = !wide || (wide_spec_layout() && ::b70::verify_mode_on());
        const bool gguf_ops = use_wide_gguf_ops(q, M, wide);
        const bool fast_hc = fast_wide_hc(q, M, wide);
        const qwen4_wide::MoeBatch batch{wide_slots, M, wide, wide_spec_layout() || ::b70::verify_mode_on()};
        const bool wide_fwht = fast_hc && aligned_hc(rk.d_hc_xn) && aligned_hc(rk.d_hc_gate) &&
                               aligned_hc(rk.d_cur) && cfg.had_block == 128;

        if (has_ple && !resume && !async_ple_inflight && !defer_ple_to_l0) {
            sync_upload_slot(r, ple_upload_evs[r], ple_ev_valid[r]);
            if (tp > 1) allreduce.barrier.arrive("Qwen4: peer aborted before PLE stage reuse");
            double pt0 = pr ? now_s() : 0.0;
            if (tp == 1 && ple_n_threads > 1) {
                PLETaskCtx tc;
                tc.set(this, ple_rows, ple_row_start, n_ple_rows, !ple_already_prefetched, ple_use_pread);
                ple_pool.run_sync_parallel(&ple_task_thunk, &tc, ple_n_threads);
            } else {
                dequant_ple_slice_rank(r, ple_rows, n_ple_rows, !ple_already_prefetched, ple_row_start);
            }
            if (tp > 1) allreduce.barrier.arrive("Qwen4: peer aborted after PLE gather");
            enqueue_upload_slot(r, ple_upload_evs[r], rk.d_ple_emb, ple_host_buf.data(), ple_bytes, &ple_ev_valid[r]);
            if (pr) {
                pr->add_host("ple_host_gather", (now_s() - pt0) * 1e3);
                pr->add_event("ple_host_gather", ple_upload_evs[0], static_cast<double>(ple_bytes));
            }
        }

        const bool inline_tok = (tokens != nullptr) && (M <= 8);
        InlineTokens8 it8;
        if (inline_tok) {
            for (int i = 0; i < M; ++i) it8.ids[i] = tokens[i];
        } else if (tokens != nullptr) {
            sync_upload_slot(r, tok_upload_evs[r], tok_ev_valid[r]);
            std::memcpy(h_tok_stage[r].data(), tokens, sizeof(int32_t) * static_cast<size_t>(M));
            enqueue_upload_slot(r, tok_upload_evs[r], rk.d_tokens, h_tok_stage[r].data(), sizeof(int32_t) * static_cast<size_t>(M), &tok_ev_valid[r]);
            if (pr) pr->add_event("embed_init", tok_upload_evs[0], sizeof(int32_t) * static_cast<double>(M));
        }
        if (wide) stage_wide_rows(r, slots, pos_arr, M);
        else if (!resume) ensure_vmm_kv_rank(r, target.slot, pos0 + M); // includes pipelined prefill and all verify rows
        if (!resume) {
            ScopedProfSink _(pr, "embed_init", static_cast<double>(M) * static_cast<double>(rk.tok_embd.row_bytes));
            launch_embed_lookup(q, rk.tok_embd.type, rk.tok_embd.ptr,
                                inline_tok ? nullptr : rk.d_tokens, rk.d_emb, M, cfg.n_embd, 1.0f, it8);
        }
        const sycl::float2* mrope_cs_sn = picture_spans ? rk.d_mrope_cs_sn : nullptr;
        const int rope_delta = mrope_text_rope_delta();
        if (picture_spans) {
            // Install the full embedding before HC broadcasts it, including on the sharded and pipelined paths.
            try {
                for (const auto& span : *picture_spans)
                    q.memcpy(rk.d_emb + size_t(span.row) * cfg.n_embd, r == 0 ? span.rank0_data : span.peer_data,
                             size_t(span.count) * cfg.n_embd * sizeof(float));
                q.wait_and_throw();
            } catch (...) {
                q.wait();
                throw;
            }
        }
        static const int pipe_min_m = env_int("B70_TP_PIPE_MIN_M", 256);
        const bool single_sequence = target.slot == 0 && wide_slots == 1;
        const bool pipeline = single_sequence && M >= 2 && !wide && !save_snaps &&
            (M > prefill_mb_cap || M >= pipe_min_m) && prefill_pipeline_available();
        static const bool sp_hc_enabled = env_flag("B70_TP_SP_HC", true);
        const bool sp_hc_active = single_sequence && sp_hc_enabled && !pipeline && !wide && !save_snaps && !rk.tree_active &&
            tp > 1 && M >= 64 * tp && cfg.n_embd == 2048 && hc == 4 &&
            use_p2p_allreduce(r, rk.d_partial, x_elems) && !tp_p2p_hc_per_stream_enabled() && can_shard_flat_hc(M);
        const int sp_m0 = sp_hc_active ? tp_hc_row_boundary(M, tp, r) : 0;
        const int sp_m = sp_hc_active ? tp_hc_row_boundary(M, tp, r + 1) - sp_m0 : M;
        const size_t x_offset = static_cast<size_t>(sp_m0) * cfg.n_embd;
        float* res = rk.d_res_hc + static_cast<size_t>(sp_m0) * hc_dim;
        float* xn = rk.d_hc_xn + static_cast<size_t>(sp_m0) * hc_dim;
        float* inj = rk.d_hc_inject + static_cast<size_t>(sp_m0) * hc;
        if (!resume) {
            const bool full_init = sp_hc_active && rk.layers[0].is_ple;
            const int init_rows = full_init ? M : sp_m;
            ScopedProfSink _(pr, "embed_init", static_cast<double>(init_rows) * (hc_dim + cfg.n_embd) * 4.0);
            launch_hc_init(q, full_init ? rk.d_emb : rk.d_emb + x_offset, full_init ? rk.d_res_hc : res,
                           init_rows, hc, cfg.n_embd);
        }
        if constexpr (!std::is_same_v<AfterInitFn, std::nullptr_t>) {
            if (r == 0) after_init_hook();
        }

        if (pipeline) {
            run_trunk_layers_pipelined_rank(r, M, pos0, defer_ple_to_l0, async_ple_inflight,
                                            ple_rows, ple_already_prefetched, ple_row_start, skip_df2_tap, retain_ple_upload,
                                            rope_delta, mrope_cs_sn);
            return;
        }

        if (M > prefill_mb_cap) throw std::length_error("Qwen4: flat trunk exceeds scratch capacity");
        bool attn_norm_done = resume && carry->norm_done;
        bool attn_xn_p_ready = false;
        HcXn attn_xn_format = resume ? carry->xn_format : HcXn::fp32;
        struct HcXnScratchFlat {
            sycl::half* fp16 = nullptr;
            sycl::ext::oneapi::bfloat16* bf16 = nullptr;
            size_t bf16_plane = 0;
            bool ready() const noexcept { return fp16 != nullptr || bf16 != nullptr; }
        };
        auto acquire_hc_xn_p = [&](const HCWeights& next_hw) -> HcXnScratchFlat {
            HcXnScratchFlat out;
            // Only the vectorized E=2048 combine kernel writes the FP16 copy.
            // Reserve the full 32-row input so the following typed down cannot
            // reallocate P, including partial tiles. PLE breaks this handoff.
            if (wide) {
                if (!(fast_hc || gguf_ops) || !wide_hc_weights(next_hw, true) || !aligned_hc(res) ||
                    !aligned_hc(rk.d_partial) || !aligned_hc(next_hw.norm) || !aligned_hc(xn)) return out;
            } else if (sp_m < 33 || cfg.n_embd != 2048) return out;
            const uint32_t wt = next_hw.fused_down_inject ? next_hw.down_inject.type : next_hw.down.type;
            if (wt == GGML_Q8_0_P || wt == GGML_Q8_0) {
                const size_t mpad32 = static_cast<size_t>(((sp_m + 31) / 32) * 32);
                sycl::ext::oneapi::bfloat16* dP = nullptr;
                float* dSX = nullptr;
                xmx_scratch_pool().acquire(q, mpad32 * static_cast<size_t>(hc_dim), 0, dP, dSX);
                if (wide && !aligned_hc(dP)) return out;
                out.fp16 = reinterpret_cast<sycl::half*>(dP);
            } else if (wt == GGML_BF16 && ((M % 32) == 0)) {
                const size_t plane = static_cast<size_t>(sp_m) * static_cast<size_t>(hc_dim);
                sycl::ext::oneapi::bfloat16* dP = nullptr;
                float* dSX = nullptr;
                xmx_scratch_pool().acquire(q, 2u * plane, 0, dP, dSX);
                out.bf16 = dP;
                out.bf16_plane = plane;
            }
            return out;
        };
        // Wave-26S: between two INT8 mixes the residual may stay packed as FP16 (qwen4_hc_res_fp16.hpp). Only
        // norm_fast(combine) and combine_last() read it so; every other reader of d_res_hc calls res_as_fp32() first,
        // and the last layer and the layer before a PLE layer leave it as FP32 through combine_last().
        bool res_packed = resume && carry->res_packed;
        auto res_as_fp32 = [&](const char* label) {
            if (!res_packed) return;
#ifndef B70_XE_LPG
            ScopedProfSink _(pr, label, static_cast<double>(sp_m) * 6.0 * hc_dim);
            prof_emit(qwen4_hc::res16::launch_unpack(q, res, sp_m));
#else
            (void)label;
#endif
            res_packed = false;
        };
        // res += block output, FP32 afterwards, no norm.
        auto combine_last = [&]() {
#ifndef B70_XE_LPG
            if (res_packed) {
                ScopedProfSink _(pr, "hc_combine", static_cast<double>(sp_m) * (6.0 * hc_dim + 4.0 * cfg.n_embd));
                prof_emit(qwen4_hc::res16::launch_combine_unpack(q, res, rk.d_partial + x_offset, inj, sp_m));
                res_packed = false;
                return;
            }
#endif
            ScopedProfSink _(pr, "hc_combine", static_cast<double>(sp_m) * (2.0 * hc_dim + cfg.n_embd) * 4.0);
            launch_hc_post_combine(q, res, rk.d_partial + x_offset, inj, sp_m, hc, cfg.n_embd);
        };
        // Wave-26G / 26O: the residual, normed, as an FP16-only or INT8-only Xn (COMBINE adds the block output first).
        // fp32, with nothing launched, when `weights` cannot take it; then Xn must be written by the FP32 path.
        auto norm_fast = [&](const HCWeights& weights, bool combine) -> HcXn {
            if (!hc_prefill_fast(q, r, weights, sp_m, true, wide, false, sp_hc_active)) {
                res_as_fp32(combine ? "hc_combine" : "hc_norm");
                return HcXn::fp32;
            }
            const HcXn format = hc_prefill_format();
#ifndef B70_XE_LPG
            const bool int8 = format == HcXn::int8;
            const float* block = rk.d_partial + x_offset;
            // hc_prefill_fast() has checked one card, not wide, not Lossless; the INT8 format, no verify mode.
            if (combine && int8 && qwen4_hc::res16::applicable(q, res, block, inj, xn, sp_m, prefill_mb_cap)) {
                ScopedProfSink _(pr, "hc_combine",
                                 static_cast<double>(sp_m) * ((res_packed ? 4.0 : 6.0) * hc_dim + 4.0 * cfg.n_embd + hc_dim));
                prof_emit(qwen4_hc::res16::launch_combine_norm(q, res, res_packed, block, inj, weights.norm, xn, sp_m, cfg.rms_eps));
                res_packed = true;
                return format;
            }
            res_as_fp32(combine ? "hc_combine" : "hc_norm");
            auto* xh = reinterpret_cast<sycl::half*>(xn);
            ScopedProfSink _(pr, combine ? "hc_combine" : "hc_norm",
                             static_cast<double>(sp_m) * ((combine ? 8.0 * hc_dim + 4.0 * cfg.n_embd : 4.0 * hc_dim) + (int8 ? 1.0 : 2.0) * hc_dim));
            if (int8)
                prof_emit(combine ? qwen4_hc::int8::launch_combine_norm(q, res, block, inj, weights.norm, xn, sp_m, cfg.rms_eps)
                                  : qwen4_hc::int8::launch_norm(q, res, weights.norm, xn, sp_m, cfg.rms_eps));
            else
                prof_emit(combine ? qwen4_hc::launch_combine_norm(q, res, block, inj, weights.norm, xh, sp_m, cfg.rms_eps)
                                  : qwen4_hc::launch_norm(q, res, weights.norm, xh, sp_m, cfg.rms_eps));
#endif
            return format;
        };
        auto mix = [&](const HCWeights& weights, bool norm_done, bool packed_xn, bool emit_cur, HcXn xn_format) {
            if (!norm_done) {
                xn_format = norm_fast(weights, false);
                norm_done = xn_format != HcXn::fp32;
            }
            const CurPack pack = run_hc_mix_rank(r, res, weights, sp_m, true, nullptr, norm_done, packed_xn,
                                                 emit_cur, xn, inj, wide, false,
                                                 sp_hc_active ? rk.d_partial + x_offset : nullptr,
                                                 sp_hc_active ? M : 0, false, xn_format);
            if (!sp_hc_active) return pack;
            gather_hc_rows_rank(r, rk.d_cur, M, 0, M, cfg.n_embd);
            return repack_gathered_hc_cur(r, M, pack);
        };
        for (int l = layer_start; l < l_end; ++l) {
            const auto& lw = rk.layers[l];

            if (lw.is_ple) {
                res_as_fp32("ple_gate_norm");   // combine_last() has done it already
                if (sp_hc_active && l > 0) gather_hc_residual_rank(r, M, sp_m0, sp_m);
#ifndef B70_XE_LPG
                // Wave-42: one pass over each weight for all rows, not one per eight; both read the same split of d_ple_emb.
                static const bool ple_xmx_on = env_flag("B70_QWEN4_WIDE_PLE_XMX", true);
                const auto ple_bf16 = [&](const DenseWeight& w, int n) {
                    return w.type == GGML_BF16 && !w.dense_dpas_repacked && w.N == n && w.K == ple_emb_dim && n % 32 == 0 && aligned_hc(w.ptr);
                };
                if (ple_xmx_on && quality_mode != QualityMode::Lossless && wide_verify_xmx_base(q, M, wide) && ple_emb_dim % 32 == 0 &&
                    ple_bf16(lw.ple_key, hc_dim) && ple_bf16(lw.ple_value, cfg.n_embd)) {
                    ScopedProfSink _(pr, "ple_key_val", static_cast<double>(lw.ple_key.nbytes + lw.ple_value.nbytes));
                    launch_gemm_xmx_dpas<GGML_BF16, 2, 8>(q, lw.ple_key.ptr, rk.d_ple_emb, rk.d_ple_key, hc_dim, ple_emb_dim, M,
                                                          nullptr, false, /*reuse_p=*/false, kernel_plan::gemv_runtime_plan());
                    launch_gemm_xmx_dpas<GGML_BF16, 2, 8>(q, lw.ple_value.ptr, rk.d_ple_emb, rk.d_ple_val, cfg.n_embd, ple_emb_dim, M,
                                                          nullptr, false, /*reuse_p=*/true, kernel_plan::gemv_runtime_plan());
                } else
#endif
                {
                    {
                        ScopedProfSink _(pr, "ple_key_val", static_cast<double>(lw.ple_key.nbytes));
                        launch_gemm(q, lw.ple_key, rk.d_ple_emb, rk.d_ple_key, hc_dim, ple_emb_dim, M, nullptr, false, false, wide);
                    }
                    {
                        ScopedProfSink _(pr, "ple_key_val", static_cast<double>(lw.ple_value.nbytes));
                        launch_gemm(q, lw.ple_value, rk.d_ple_emb, rk.d_ple_val, cfg.n_embd, ple_emb_dim, M, nullptr, false, false, wide);
                    }
                }
                {
                    ScopedProfSink _(pr, "ple_gate_norm", static_cast<double>(M) * hc_dim * 16.0);
                    launch_ple_gate_norm(q, rk.d_ple_key, rk.d_res_hc, rk.d_ple_val,
                                         lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv,
                                         rk.d_ple_gated, rk.d_ple_norm, M, hc, cfg.n_embd, cfg.rms_eps);
                }
                {
                    const bool ple_ring = (!wide) && save_snaps && (n_state_slabs > 1);
                    double ple_conv_bytes = wide
                        ? (static_cast<double>(M) * static_cast<double>(hc_dim) * 22.0 * 4.0)
                        : (static_cast<double>(hc_dim) * (18.0 + 4.0 * M + (ple_ring && M > 1 ? 9.0 * (M - 1) : 0.0)) * 4.0);
                    ScopedProfSink _(pr, "ple_conv_add", ple_conv_bytes);
                    if (wide && wide_spec_layout()) {
                        const size_t stride = size_t(hc_dim) * 9;
                        for_each_wide_ring(slots, pos_arr, M, [&](const WideRing& ring) {
                            float* state = lw.ple_conv_state + ring.base * stride;
                            if (ring.fresh) q.memset(state + ring.active * stride, 0, stride * sizeof(float));
                            const size_t offset = size_t(ring.first) * hc_dim;
                            launch_ple_dilated_conv1d_add(q, rk.d_ple_norm + offset, rk.d_ple_gated + offset,
                                lw.ple_conv1d, state, rk.d_res_hc + offset, ring.rows, hc_dim, nullptr,
                                ring.size, ring.active);
                        });
                    } else if (wide) {
                        launch_ple_dilated_conv1d_add_wide(q, rk.d_ple_norm, rk.d_ple_gated, lw.ple_conv1d,
                                                           lw.ple_conv_state, rk.d_res_hc, M, hc_dim,
                                                           rk.d_slots, rk.d_pos);
                    } else if (rk.tree_active) {
                        // Wave-8I: per-row ancestor taps; row m's post-state -> ring slab active + m.
                        if (!ple_ring) throw std::logic_error("Qwen4: DDTree verify needs the PLE state ring");
                        launch_ple_dilated_conv1d_add_tree(q, rk.d_ple_norm, rk.d_ple_gated, lw.ple_conv1d,
                                                           lw.ple_conv_state, rk.d_res_hc, M, hc_dim,
                                                           n_state_slabs, rk.active_ple_slab, rk.tree);
                    } else {
                        float* ple_st_ptr = ple_ring
                            ? lw.ple_conv_state
                            : lw.ple_conv_state + static_cast<size_t>(target.slab_or(rk.active_ple_slab)) * hc_dim * 9;
                        launch_ple_dilated_conv1d_add(q, rk.d_ple_norm, rk.d_ple_gated, lw.ple_conv1d,
                                                      ple_st_ptr, rk.d_res_hc, M, hc_dim, nullptr,
                                                      ple_ring ? n_state_slabs : 0, rk.active_ple_slab);
                    }
                }
                attn_norm_done = false;
                attn_xn_p_ready = false;
                attn_xn_format = HcXn::fp32;
            }

            // These XeBit4 projections already read one FP16 plane at M>=8.
            // Fuse just their common signed FWHT into the gated mean. Plain
            // wide QSA skips the indexer, so no projection intervenes.
            const bool rotate_attn = wide_fwht && (lw.is_recurrent
                ? lw.fused_qkv_z && lw.wqkv_z.N == conv_dim_loc + v_dim_loc && wide_rot_consumer(lw.wqkv_z)
                : lw.wq.N == 2 * h_local * cfg.head_dim && lw.wk.N == kv_local * cfg.head_dim &&
                  lw.wv.N == lw.wk.N && wide_rot_consumer(lw.wq) && wide_rot_consumer(lw.wk) && wide_rot_consumer(lw.wv));
            const CurPack attn_cur_p_ready = mix(lw.hc_attn, attn_norm_done, attn_xn_p_ready,
                                                 decode_hc || rotate_attn || gguf_ops, attn_xn_format);
            attn_norm_done = false;
            attn_xn_p_ready = false;
            attn_xn_format = HcXn::fp32;
            // Wave-8B DFlash-2 tap: layer target+1's attention-mix input is the hidden state layer `target` produced.
            if (df2 && (!wide || wide_spec_layout()) && !skip_df2_tap) {
                const int tj = df2_tap_of_layer[static_cast<size_t>(l)];
                if (tj >= 0) {
                    if (!wide && df2_skip > 0) {
                        df2_capture_rows(r, q, rk.d_cur + size_t(df2_skip) * cfg.n_embd, df2_skip, M - df2_skip, tj);
                    } else if (!wide) {
                        df2->capture_rank(r, q, rk.d_cur, M, tj);
                    } else {
                        // W may mix prompts of different lengths. Keep fcat in the target's
                        // row order and omit only spans known to fall outside that slot's WIN.
                        for (int i = 0; i < M;) {
                            while (i < M && pos_arr[i] < df2_slots[slots[i]].keep_from) ++i;
                            const int first = i;
                            while (i < M && pos_arr[i] >= df2_slots[slots[i]].keep_from) ++i;
                            if (i > first)
                                df2_capture_rows(r, q, rk.d_cur + size_t(first) * cfg.n_embd, first, i - first, tj);
                        }
                    }
                }
            }
            if (lw.is_recurrent) {
                run_gdn_block_rank(r, lw, M, save_snaps, wide, attn_cur_p_ready, nullptr, slots, pos_arr, target);
            } else {
                run_qsa_block_rank(r, lw, M, pos0, nullptr, wide, false, attn_cur_p_ready, nullptr, -1,
                                   rope_delta, mrope_cs_sn, target);
            }

            bool ffn_xn_p_ready = false;
            bool attn_hc_fused = false;
            auto get_ffn_p = [&]() { return acquire_hc_xn_p(lw.hc_ffn); };
            if (tp > 1) {
                attn_hc_fused = try_allreduce_p2p_hc_combine_norm_rank(
                    r, "tp_allreduce_attn", x_elems, M, lw.hc_ffn.norm, get_ffn_p, ffn_xn_p_ready, []() noexcept {}, sp_m0, sp_m);
                if (!attn_hc_fused) {
                    prof_allreduce_rank(r, "tp_allreduce_attn", rk.d_partial, x_elems);
                }
            }

            const HcXn ffn_xn_format = attn_hc_fused ? HcXn::fp32 : norm_fast(lw.hc_ffn, true);
            if (!attn_hc_fused && ffn_xn_format == HcXn::fp32) {
                const HcXnScratchFlat ffn_p = get_ffn_p();
                ffn_xn_p_ready = ffn_p.ready();
                const double extra_b = ffn_p.bf16 ? (static_cast<double>(sp_m) * hc_dim * 4.0)
                                     : (ffn_p.fp16 ? (static_cast<double>(sp_m) * hc_dim * 2.0) : 0.0);
                ScopedProfSink _(pr, "hc_combine", static_cast<double>(sp_m) * (3.0 * hc_dim + cfg.n_embd) * 4.0 + extra_b);
                launch_hc_post_combine_and_norm(q, res, rk.d_partial + x_offset, inj,
                                                lw.hc_ffn.norm, xn, sp_m, hc, cfg.n_embd, cfg.rms_eps,
                                                ffn_p.fp16, ffn_p.bf16, ffn_p.bf16_plane);
            }

            // HC writes [32,2048] halves, including zero padding. The shared
            // GEMM borrows those rows, then grouped MoE gathers into its own
            // pair scratch (E % 64 == 0). Both must use the same sign slice.
            const bool rotate_ffn = wide_fwht && lw.is_moe && lw.fused_moe_gu && lw.has_shexp &&
                lw.fused_shexp_gu && lw.w_router.type == GGML_BF16 && lw.w_down_exps.type == GGML_XEBIT4 &&
                batch.grouped(wide_fast_b32, quality_mode, q8_kv, tp, cfg.n_embd, lw.moe_ff_loc,
                              cfg.expert_count, moe_top_k()) &&
                lw.w_gate_exps.N == 2 * lw.moe_ff_loc && lw.w_gate_shexp.N <= 2 * shexp_ff &&
                wide_rot_consumer(lw.w_gate_exps) && wide_rot_consumer(lw.w_gate_shexp);
            const CurPack ffn_cur_p_ready = mix(lw.hc_ffn, true, ffn_xn_p_ready,
                                               ((decode_hc || gguf_ops) && lw.has_shexp) || rotate_ffn, ffn_xn_format);
            run_ffn_block_rank(r, lw, M, nullptr, ffn_cur_p_ready, nullptr, wide);

            const bool defer_l0_inline_tp = (l == ple_wait_layer) && defer_ple_to_l0 && (tp > 1) && !async_ple_inflight && (ple_rows != nullptr);
            const bool moe_gpu_barrier = defer_l0_inline_tp &&
                                         use_p2p_allreduce(r, rk.d_partial, x_elems) &&
                                         allreduce.p2p_gpu_barrier_would_run(x_elems, q);
            double l0_ple_host_ms = 0.0;
            auto l0_ple_overlap = [&]() {
                double pt0 = pr ? now_s() : 0.0;
                dequant_ple_slice_rank(r, ple_rows, n_ple_rows, !ple_already_prefetched, ple_row_start);
                if (pr) l0_ple_host_ms = (now_s() - pt0) * 1e3;
            };
            auto run_moe_ar = [&](auto&& on_overlap) {
                if (l + 1 < n_trunk && !rk.layers[l + 1].is_ple) {
                    // The packed copy of Xn lives in a shared scratch pool, so it does not cross the end of a slice: the next one
                    // packs the same values from the FP32 Xn.
                    auto get_next_p = [&]() { return l + 1 == l_end ? HcXnScratchFlat{} : acquire_hc_xn_p(rk.layers[l + 1].hc_attn); };
                    const bool moe_hc_fused = (tp > 1) && try_allreduce_p2p_hc_combine_norm_rank(
                        r, "tp_allreduce_moe", x_elems, M, rk.layers[l + 1].hc_attn.norm, get_next_p, attn_xn_p_ready, on_overlap, sp_m0, sp_m);
                    if (!moe_hc_fused) {
                        if (tp > 1) prof_allreduce_rank_overlap(r, "tp_allreduce_moe", rk.d_partial, x_elems, on_overlap);
                        attn_xn_format = norm_fast(rk.layers[l + 1].hc_attn, true);
                    }
                    if (!moe_hc_fused && attn_xn_format == HcXn::fp32) {
                        const HcXnScratchFlat next_p = get_next_p();
                        attn_xn_p_ready = next_p.ready();
                        const double extra_b = next_p.bf16 ? (static_cast<double>(sp_m) * hc_dim * 4.0)
                                             : (next_p.fp16 ? (static_cast<double>(sp_m) * hc_dim * 2.0) : 0.0);
                        ScopedProfSink _(pr, "hc_combine", static_cast<double>(sp_m) * (3.0 * hc_dim + cfg.n_embd) * 4.0 + extra_b);
                        launch_hc_post_combine_and_norm(q, res, rk.d_partial + x_offset, inj,
                                                        rk.layers[l + 1].hc_attn.norm, xn, sp_m, hc, cfg.n_embd, cfg.rms_eps,
                                                        next_p.fp16, next_p.bf16, next_p.bf16_plane);
                    }
                    attn_norm_done = true;
                } else {
                    const bool moe_hc_fused = (tp > 1) && try_allreduce_p2p_hc_combine_rank_overlap(
                        r, "tp_allreduce_moe", x_elems, M, on_overlap, sp_m0, sp_m);
                    if (!moe_hc_fused) {
                        if (tp > 1) prof_allreduce_rank_overlap(r, "tp_allreduce_moe", rk.d_partial, x_elems, on_overlap);
                        combine_last();
                    }
                    attn_xn_p_ready = false;
                    attn_xn_format = HcXn::fp32;
                }
            };
            if (defer_l0_inline_tp && !moe_gpu_barrier) {
                run_moe_ar(l0_ple_overlap);
            } else {
                run_moe_ar([]() noexcept {});
            }

            // Queue the upload immediately before the first layer that reads d_ple_emb.
            if (l == ple_wait_layer && tp == 1 && defer_ple_to_l0) {
                after_l0_hook();
                if (async_ple_inflight) {
                    double pt0 = pr ? now_s() : 0.0;
                    ple_pool.wait_async();
                    enqueue_upload_slot(0, ple_upload_evs[0], rk.d_ple_emb, ple_host_buf.data(), ple_bytes, &ple_ev_valid[0]);
                    if (pr) {
                        pr->add_host("ple_host_gather", (now_s() - pt0) * 1e3);
                        pr->add_event("ple_host_gather", ple_upload_evs[0], static_cast<double>(ple_bytes));
                    }
                } else if (ple_rows != nullptr) {
                    sync_upload_slot(0, ple_upload_evs[0], ple_ev_valid[0]);
                    double pt0 = pr ? now_s() : 0.0;
                    if (ple_row_start < n_ple_rows) {
                        if (ple_n_threads > 1 && ple_pool.n_bg > 0) {
                            const int span = n_ple_rows - ple_row_start;
                            const bool part_pages = ple_madvise && span > 16 && ple_owned_file != nullptr;
                            PLETaskCtx tc;
                            tc.set(this, ple_rows, ple_row_start, n_ple_rows, !ple_already_prefetched, ple_use_pread, part_pages);
                            ple_pool.run_sync_parallel(&ple_task_thunk, &tc, ple_n_threads);
                        } else {
                            dequant_ple_range(ple_rows, ple_row_start, n_ple_rows, !ple_already_prefetched, ple_use_pread);
                        }
                    }
                    enqueue_upload_slot(0, ple_upload_evs[0], rk.d_ple_emb, ple_host_buf.data(), ple_bytes, &ple_ev_valid[0]);
                    if (pr) {
                        pr->add_host("ple_host_gather", (now_s() - pt0) * 1e3);
                        pr->add_event("ple_host_gather", ple_upload_evs[0], static_cast<double>(ple_bytes));
                    }
                }
            } else if (l == ple_wait_layer && tp > 1 && defer_ple_to_l0) {
                double pt0 = pr ? now_s() : 0.0;
                if (async_ple_inflight) {
                    if (r == 0) ple_pool.wait_async();
                    allreduce.barrier.arrive("Qwen4: peer aborted waiting for async PLE gather");
                } else if (ple_rows == nullptr) {
                    // External / io_uring PLE gather: rank 0 finishes into ple_host_buf before peer H2D.
                    if (r == 0) after_l0_hook();
                    allreduce.barrier.arrive("Qwen4: peer aborted waiting for PLE uring gather");
                } else if (moe_gpu_barrier) {
                    // The GPU mailbox skipped the host callback. Gather disjoint slices before H2D.
                    dequant_ple_slice_rank(r, ple_rows, n_ple_rows, !ple_already_prefetched, ple_row_start);
                    allreduce.barrier.arrive("Qwen4: peer aborted after deferred PLE gather");
                }
                const double ut0 = pr ? now_s() : 0.0;
                upload_deferred_ple_rank(r, ple_bytes, retain_ple_upload);
                if (pr) {
                    const double host_ms = (!async_ple_inflight && ple_rows != nullptr && !moe_gpu_barrier)
                        ? (l0_ple_host_ms + (now_s() - ut0) * 1e3)
                        : ((now_s() - pt0) * 1e3);
                    pr->add_host("ple_host_gather", host_ms);
                    pr->add_event("ple_host_gather", ple_upload_evs[r], static_cast<double>(ple_bytes));
                }
            }
        }
        if (l_end != n_trunk) {   // the next slice goes on from d_res_hc and d_hc_xn as they are
            *carry = {attn_norm_done, res_packed, attn_xn_format};
            return;
        }
        res_as_fp32("hc_combine");   // lm_head, MTP and DFlash read FP32; combine_last() has done it already
        if (sp_hc_active) gather_hc_residual_rank(r, M, sp_m0, sp_m);
    }

    void run_trunk_layers_rank(int r, const int32_t* tokens, int M, int pos0, bool save_snaps,
                               const int32_t* ple_rows, bool ple_already_prefetched,
                               bool async_ple_inflight = false,
                               const int32_t* slots = nullptr, const int32_t* pos_arr = nullptr,
                               bool wide = false, int ple_row_start = 0, bool skip_df2_tap = false,
                               bool retain_ple_upload = false, const std::vector<PictureSpan>* picture_spans = nullptr,
                               SingleSlotTarget target = {0, -1, -1}, int df2_skip = 0) {
        run_trunk_layers_rank_impl(r, tokens, M, pos0, save_snaps, ple_rows, ple_already_prefetched,
                                   async_ple_inflight, []() noexcept {}, slots, pos_arr, wide, ple_row_start,
                                   skip_df2_tap, retain_ple_upload, nullptr, picture_spans, target, df2_skip);
    }

    // Zero-copy commit/rollback of GDN + PLE recurrent states on rank r after MTP verify (M_ver tokens, k_accept kept).
    // - conv_state & ple_conv_state: ALWAYS O(1) integer ring-slab rotation (0 bytes copied, 0.000 ms!).
    // - ssm_state (M_ver == 2, MTP=1): O(1) pointer swap on accept (98.4% -> 0.000 ms!), M=1 lazy replay on reject (1.6%).
    // - ssm_state (M_ver >= 3, MTP>=2): ALWAYS O(1) integer ring-slab rotation (0 bytes copied, 0.000 ms!).
    // - ssm_state with DC-GDN (DFlash, M_ver = 2..MV_MAX): all rows kept -> flip the 2-slab pair (S_M is already in the
    //   other slab); otherwise replay the first k_accept stored rows in place on the untouched S_0 slab.
    void commit_or_rollback_recurrent_states_rank(int r, int M_ver, int k_accept) {
        if (n_state_slabs <= 1) return;
        if (k_accept < 1 || k_accept > M_ver || M_ver > MV_MAX)
            throw std::logic_error("Qwen4Graph: commit with k_accept outside 1..M_ver");
        auto& rk = ranks[r];
        const int delta = k_accept - 1;
        rk.active_conv_slab = (rk.active_conv_slab + delta) % n_state_slabs;
        rk.active_ple_slab  = (rk.active_ple_slab  + delta) % n_state_slabs;

        if (n_rec_layers > 0) {
            if (rk.dc_used) {
                rk.dc_used = false;
                if (deferred_gdn()) {
                    if (k_accept == M_ver) rk.active_ssm_slab ^= 1;
                    else replay_gdn_rank(r, k_accept);
                } else if (k_accept == 2) {          // legacy MTP=1 lazy-M2 (M_ver == 2)
                    rk.active_ssm_slab = (rk.active_ssm_slab + 1) % n_ssm_slabs;
                } else {
                    replay_gdn_m1_rank(r);
                }
            } else {
                rk.active_ssm_slab = (rk.active_ssm_slab + delta) % n_ssm_slabs;
            }
        }
    }

    struct PrefillWireGuard {
        bool& flag;
        bool prev;
        PrefillWireGuard(bool& f, bool set_val) noexcept : flag(f), prev(f) { flag = set_val; }
        ~PrefillWireGuard() noexcept { flag = prev; }
    };

public:
    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        require_valid_weight_layout();
        refuse_active_slice(nullptr, 0);
        if (compute_logits && json_engine_ && json_engine_->stopped()) throw sampler::JsonDeadEnd();
        if (M <= 0 || M > prefill_chunk_cap) throw std::runtime_error("Invalid chunk size");
        if (M > max_ctx - cur_pos) throw std::runtime_error("Context limit exceeded (" + std::to_string(max_ctx) + ")");
        const bool has_picture = validate_prompt_tokens(tokens, M);

        const bool own_prof = prof_on && (active_prof == nullptr);
        double step_t0 = 0.0;
        std::map<std::string, ProfAccum::HostRow> saved_host_rows;
        if (own_prof) {
            ProfAccum* next_prof = (M <= 1) ? &prof_decode : prof_prefill_first_done ? &prof_prefill : &prof_prefill_first;
            saved_host_rows = next_prof->host_rows;
            step_t0 = now_s();
            active_prof = next_prof;
        }
        struct ActiveProfGuard {
            ProfAccum*& slot;
            bool active;
            std::map<std::string, ProfAccum::HostRow>& saved_host;
            ~ActiveProfGuard() noexcept {
                if (active && slot) {
                    slot->host_rows = std::move(saved_host);
                    slot->pending.clear();
                    slot = nullptr;
                }
            }
        } active_prof_guard{active_prof, own_prof, saved_host_rows};
        // Wave-8G: keep prompt prefill (M > 1, or any non-logit chunk, or pos0 == 0) on exact FP32 allreduce so
        // short prompts and tail prefill chunks never get BF16-rounded by the decode wire.
        PrefillWireGuard prefill_wire_guard(in_prefill_chunk, in_prefill_chunk || (M > 1) || !compute_logits || (cur_pos == 0));

        // Split at the graph boundary so each subchunk advances PLE, KV, MTP and history together.
        const int flat_rows = flat_prefill_rows();
        if (M > flat_rows && !prefill_pipeline_available()) {
            const int outer_future = prefill_future_tokens;
            struct FutureRestore {
                int& field;
                int prev;
                ~FutureRestore() noexcept { field = prev; }
            } future_restore{prefill_future_tokens, outer_future};
            int32_t last = -1;
            for (int off = 0; off < M; off += flat_rows) {
                const int rows = std::min(flat_rows, M - off);
                const int64_t rem_sub = static_cast<int64_t>(outer_future) + static_cast<int64_t>(M - (off + rows));
                prefill_future_tokens = (rem_sub > static_cast<int64_t>(std::numeric_limits<int>::max()))
                    ? std::numeric_limits<int>::max()
                    : static_cast<int>(rem_sub);
                last = forward_chunk(tokens + off, rows, compute_logits && off + rows == M);
            }
            if (own_prof) {
                for (auto& d : devs) d.q.wait_and_throw();
                active_prof->collect((now_s() - step_t0) * 1e3, M);
                if (active_prof == &prof_prefill_first) prof_prefill_first_done = true;
                active_prof = nullptr;
            }
            return last;
        }

        struct MixedChunk {
            std::vector<PictureSpan> spans;
            std::vector<int32_t> pic_clean;
            q35_vision::MropePlanner next;
        };
        std::optional<MixedChunk> mixed;
        if (has_picture) {
            mixed.emplace();
            scan_picture_tokens(tokens, M, mixed->pic_clean, mixed->spans);
            mixed->next = stage_picture_positions(tokens, M, mixed->spans);
            tokens = mixed->pic_clean.data();
        }
        const auto* picture_spans = mixed ? &mixed->spans : nullptr;
        // Wave-8Q (#134): DFlash-2 only attends the newest qdf2::WIN (2048) context positions.
        // When prefill() / sub-chunking guarantees `prefill_future_tokens` more prompt tokens follow
        // immediately before decode, skip tap capture (if the whole chunk is outside WIN) and K/V
        // injection for rows guaranteed to be outside WIN at decode start (0 bytes extra VRAM).
        static const bool df2_prefill_skip = env_flag("B70_DF2_PREFILL_SKIP", true);
        int df2_skip_rows = 0;
        if (df2 && df2_prefill_skip && prefill_future_tokens > 0) {
            const int64_t keep_start = static_cast<int64_t>(M) + static_cast<int64_t>(prefill_future_tokens)
                                     - static_cast<int64_t>(qdf2::WIN);
            if (keep_start > 0) {
                df2_skip_rows = static_cast<int>(std::min<int64_t>(static_cast<int64_t>(M), keep_start));
            }
        }
        const int pos0 = cur_pos;
        const int32_t next_tok = run_prefill_chunk(tokens, M, pos0, compute_logits, picture_spans, df2_skip_rows);

        slot_token_history[0].resize(static_cast<size_t>(pos0 + M));
        for (int i = 0; i < M; ++i) slot_token_history[0][static_cast<size_t>(pos0 + i)] = tokens[i];
        if (df2 && df2_skip_rows > 0) {
            df2_slots[0].valid_from = std::max(df2_slots[0].valid_from, pos0 + df2_skip_rows);
        }
        if (mixed) {
            mrope_ = mixed->next;
            mrope_history_end_ = pos0 + M;
            prompt_had_picture_ = true;
        } else if (prompt_had_picture_) {
            mrope_.plan_text(pos0);
        }
        cur_pos = pos0 + M;
        if (wide_mtp_loaded()) slot_has_mtp_h[0] = mtp_draft > 0;
        if (mtp_draft > 0) mtp_pos = cur_pos;

        if (own_prof) {
            for (int r = 0; r < tp; ++r) devs[r].q.wait();
            active_prof->collect((now_s() - step_t0) * 1e3, M);
            if (active_prof == &prof_prefill_first) prof_prefill_first_done = true;
            active_prof = nullptr;
        }
        return next_tok;
    }

private:
    // F/G and WC share the PLE staging lifetime, flat trunk, TP reductions and final-row head.
    int32_t run_prefill_chunk(const int32_t* tokens, int M, int pos0, bool compute_logits,
                              const std::vector<PictureSpan>* picture_spans, int df2_skip_rows,
                              SingleSlotTarget target = {0, -1, -1}) {
        const bool slot_prefill = target.state_slab >= 0;
        const bool skip_df2_tap = df2_skip_rows >= M;
        const int tap_start = slot_prefill ? df2_skip_rows : 0;
        const bool defer_ple_to_l0 = can_defer_ple_to_l0();
        static const int pipe_min_m = env_int("B70_TP_PIPE_MIN_M", 256);
        // Bound the compact map to 8192 input rows (128 KiB for 16 heads at M=512).
        const bool compact_prefill = prefill_ple_opt && tp == 1 && quality_mode != QualityMode::Lossless &&
                                     ple_use_pread && M >= 256 && M <= 512 && cfg.ple_n_heads <= 16;
        const bool use_uring_l0 = has_ple && defer_ple_to_l0 && ple_uring.enabled && !ple_vram_on &&
                                  (M <= 8 || compact_prefill) &&
                                  !(tp > 1 && M >= 2 && (M > prefill_mb_cap || M >= pipe_min_m) && prefill_pipeline_available());
        bool async_ple_started = false;
        if (has_ple) {
            for (int r = 0; r < tp; ++r) sync_upload_slot(r, ple_upload_evs[r], ple_ev_valid[r]);
        }
        if (has_ple && !use_uring_l0) {
            const int n_ple_rows = M * cfg.ple_n_heads;
            compute_ple_rows_window(pos0, tokens, M, ple_rows_buf.data(), target.slot);
            // On tp == 1 use async PLE pool for all M; on tp > 1 use spare-CCX async PLE pool for
            // prefill chunks (M >= 16) and keep small decode (M < 16) inline on TPWorkerPool's L3 CCX!
            if (defer_ple_to_l0 && ple_pool.n_bg > 0 && (tp == 1 || M >= 16)) {
                const bool use_pread_now = ple_use_pread;
                // Wave-8J: page dedup + advice run per part in the workers (advise_ple_row_pages), not here.
                const bool part_pages = ple_madvise && n_ple_rows > 16 && ple_owned_file != nullptr;
                const bool pf_flag = use_pread_now ? ple_fadvise : ple_madvise;   // per-row fallback
                ple_async_ctx.set(this, ple_rows_buf.data(), 0, n_ple_rows, pf_flag, use_pread_now, part_pages);
                ple_pool.start_async(&ple_task_thunk, &ple_async_ctx, ple_pool.n_bg);
                async_ple_started = true;
            } else {
                if (!ple_use_pread) prefetch_ple_rows(ple_rows_buf.data(), n_ple_rows);
            }
        }

        int32_t next_tok = -1;
        // The final row uses the live mask at abs_pos = cur_pos - 1 after this chunk.
        TargetSampleReq fc_req;
        const TargetSampleReq* fc_sreq = nullptr;
        if (!slot_prefill && compute_logits && logits_selection_active()) {
            fc_req.rows = 1;
            fc_req.abs_pos[0] = static_cast<uint64_t>(pos0 + M - 1);
            fc_req.hist.push_back(sampling_row_history());
            fc_sreq = &fc_req;
        }
        PleUringGuard uring_guard{ple_uring, use_uring_l0};
        double uring_submit_ms = 0.0;
        if (use_uring_l0) {
            const int n_ple_rows = M * cfg.ple_n_heads;
            const double st0 = prof_for_rank(0) ? now_s() : 0.0;
            compute_ple_rows_window(pos0, tokens, M, ple_rows_buf.data(), target.slot);
            if (compact_prefill) prefill_ple_rows.submit(this, ple_rows_buf.data(), n_ple_rows);
            else ple_uring.submit_range(this, ple_rows_buf.data(), 0, n_ple_rows);
            if (prof_for_rank(0)) uring_submit_ms = (now_s() - st0) * 1e3;
        }
        const bool verify = ::b70::detail::verify_mode_flag();
        allreduce.run_parallel([&](int r) {
            ::b70::VerifyScope vs(verify);
            if (use_uring_l0) {
                ProfAccum* pr = prof_for_rank(r);
                const size_t ple_bytes = static_cast<size_t>(M) * ple_emb_dim * sizeof(float);
                if (tp > 1 && pr && uring_submit_ms > 0.0) pr->add_host("ple_host_gather", uring_submit_ms);
                auto finish_ple_uring_l0 = [&]() {
                    if (tp > 1) ple_uring.finish_pending(this);
                    else finish_tp1_uring_ple_l0(ple_bytes, compute_logits, uring_submit_ms, compact_prefill);
                };
                run_trunk_layers_rank_impl(r, tokens, M, pos0, /*save_snaps=*/false,
                                           nullptr, /*ple_already_prefetched=*/true,
                                           /*async_ple_inflight=*/false, finish_ple_uring_l0,
                                           nullptr, nullptr, false, 0, skip_df2_tap, !compute_logits || (tp > 1),
                                           nullptr, picture_spans, target, tap_start);
            } else {
                run_trunk_layers_rank(r, tokens, M, pos0, /*save_snaps=*/false,
                                      has_ple ? ple_rows_buf.data() : nullptr,
                                      /*ple_already_prefetched=*/!async_ple_started,
                                      /*async_ple_inflight=*/async_ple_started,
                                      nullptr, nullptr, false, 0, skip_df2_tap, !compute_logits, picture_spans, target, tap_start);
            }

            // Keep Layer-40 MTP KV cache synchronized (exact llama.cpp/common/speculative.cpp:2036, 2155 alignment):
            //   - pos 0 receives (tokens[0], zeros) because reset() zeroes d_last_h
            //   - pos p > 0 receives (tokens[p], h_trunk[p - 1])
            // Invariant: mtp_pos == cur_pos ALWAYS (every 4-token kpool block boundary matches llama.cpp 100%)!
            if (slot_prefill && !df2 && mtp_draft > 0 && wide_spec_layout()) {
                auto& rk = ranks[r];
                // Only the trunk widens. Layer 40 shares the fixed-size MTP
                // staging buffers with serial prefill, including across WC seams.
                for (int done = 0; done < M; done += MAX_PREFILL_CHUNK) {
                    const int sub = std::min(MAX_PREFILL_CHUNK, M - done);
                    const float* hidden = wide_hidden_input(r, sub, [&](int i) -> WideHiddenRow {
                        if (done + i > 0) return {rk.d_res_hc, done + i - 1};
                        return {pos0 == 0 ? nullptr : rk.d_wide_mtp_h, target.slot};
                    });
                    run_mtp_layers_rank_impl(r, tokens + done, hidden, sub, pos0 + done, false, nullptr,
                                             []() noexcept {}, nullptr, false, -1, nullptr, target);
                }
                devs[r].q.memcpy(rk.d_wide_mtp_h + size_t(target.slot) * hc_dim,
                                 rk.d_res_hc + size_t(M - 1) * hc_dim, size_t(hc_dim) * sizeof(float));
            } else if (!slot_prefill && mtp_draft > 0) {
                ProfAccum* pr = prof_for_rank(r);
                double mtp_t0 = pr ? now_s() : 0.0;
                auto& q = devs[r].q;
                auto& rk = ranks[r];
                int done = 0;
                while (done < M) {
                    const int sub = std::min(MAX_PREFILL_CHUNK, M - done);
                    const float* h_in_ptr = nullptr;
                    if (done == 0) {
                        if (sub == 1) {
                            h_in_ptr = rk.d_last_h;
                        } else {
                            auto e1 = q.memcpy(rk.d_mtp_h_in, rk.d_last_h, static_cast<size_t>(hc_dim) * sizeof(float));
                            if (pr) pr->add_event("mtp_eh", std::move(e1), static_cast<double>(hc_dim) * sizeof(float) * 2.0);
                            auto e2 = q.memcpy(rk.d_mtp_h_in + hc_dim, rk.d_res_hc,
                                               static_cast<size_t>(sub - 1) * hc_dim * sizeof(float));
                            if (pr) pr->add_event("mtp_eh", std::move(e2), static_cast<double>(sub - 1) * hc_dim * sizeof(float) * 2.0);
                            h_in_ptr = rk.d_mtp_h_in;
                        }
                    } else {
                        h_in_ptr = rk.d_res_hc + static_cast<size_t>(done - 1) * hc_dim;
                    }
                    const auto* table = picture_spans ? rk.d_mrope_cs_sn + size_t(done) * (cfg.rope_dim / 2) : nullptr;
                    run_mtp_layers_rank(r, tokens + done, h_in_ptr, sub, pos0 + done, false, nullptr, table);
                    done += sub;
                }
                auto e3 = q.memcpy(rk.d_last_h,
                                   rk.d_res_hc + static_cast<size_t>(M - 1) * hc_dim,
                                   static_cast<size_t>(hc_dim) * sizeof(float));
                if (pr) {
                    pr->add_event("mtp_snapshot_save", std::move(e3), static_cast<double>(hc_dim) * sizeof(float) * 2.0);
                    pr->add_host("mtp_resync", (now_s() - mtp_t0) * 1e3);
                }
            }

            if (compute_logits) {
                int32_t tok_r = -1;
                run_lm_head_argmax_rank(r, /*use_mtp_res=*/false, M - 1, 1, &tok_r, /*wide=*/false,
                                        nullptr, 0, nullptr, nullptr, nullptr, fc_sreq);
                if (has_ple && devs[r].q.is_in_order()) ple_ev_valid[r] = 0; // In-order queue synced at argmax -> PLE upload complete!
                if (r == 0) {
                    next_tok = tok_r;
                }
            }
            // DFlash-2 context: committed rows within WIN of prefill end -> drafter K/V ring (including image trunk taps).
            if (df2 && df2_skip_rows < M) {
                df2->inject_rows_rank(r, devs[r].q, pos0 + df2_skip_rows, df2_skip_rows, M - df2_skip_rows,
                                      prof_for_rank(r), target.slot);
            }
        });
        uring_guard.disarm();
        return next_tok;
    }

    void validate_wide_rows(const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr, int B) const {
        if (json_active()) throw std::invalid_argument("Qwen4 JSON output requires a single sequence");
        if (B <= 0 || B > wide_slots || B > MAX_WIDE_SLOTS) {
            throw std::runtime_error("Invalid Qwen4 wide batch size " + std::to_string(B) +
                                     " (wide_slots=" + std::to_string(wide_slots) + ")");
        }
        if (!tokens || !slots || !pos_arr) {
            throw std::invalid_argument("Null buffer passed to Qwen4Graph::forward_wide_batch");
        }
        validate_token_ids(tokens, B, cfg.vocab_size);

        uint64_t seen_slots = 0u;
        for (int b = 0; b < B; ++b) {
            const int s = slots[b];
            const int p = pos_arr[b];
            if (s < 0 || s >= wide_slots) {
                throw std::out_of_range("Qwen4 wide slot index out of bounds: " + std::to_string(s));
            }
            const uint64_t bit = 1ULL << static_cast<unsigned>(s);
            if (seen_slots & bit) {
                throw std::invalid_argument("Duplicate slot ID in Qwen4Graph::forward_wide_batch: " + std::to_string(s));
            }
            seen_slots |= bit;
            if (p < 0 || p >= slot_ctx) {
                throw std::out_of_range("Qwen4 wide position out of bounds: " + std::to_string(p) +
                                        " (limit " + std::to_string(slot_ctx) + ")");
            }
            if (wide_spec_layout() && p != 0 && static_cast<size_t>(p) != slot_token_history[s].size()) {
                throw std::invalid_argument("Qwen4 wide speculative position must continue the slot or restart at zero");
            }
        }
    }

    // W / WM position zero starts a new sequence, even when another slot keeps decoding.
    // Recurrent kernels zero their selected starting slab before processing this first row.
    void wide_reset_slot(int slot, bool preserve_slab) {
        const bool reused = !slot_token_history[slot].empty();
        slot_token_history[slot].clear();
        if (!preserve_slab) slot_active_slab[slot] = slot_ssm_slab[slot] = 0;
        slot_has_mtp_h[slot] = false;
        df2_slots[slot] = {};
        if (slot == 0) {
            lookup.clear();
            lk_shadow.reset();
            lk_yield = qdf2::kLookupYieldInit;
        }
        if (!reused) return;
        df2->reset_slot(slot);
#if defined(B70_HAS_L0_BCS_INTEROP)
        for (int r = 0; r < tp; ++r) {
            auto& rk = ranks[r];
            const int n = rk.vmm_slots_per_buffer;
            // A flat reservation spans all slots. Its pages stay mapped until whole-graph reset.
            if (!rk.vmm_kv || n == 1) continue;
            devs[r].q.wait_and_throw();
            rk.vmm_slot_committed[slot] = 0;
            for (size_t i = 0; i < 2 * vmm_row_bytes.size(); ++i)
                rk.vmm_kv->release_slot(static_cast<int>(i) * n + slot);
        }
#endif
    }

    void clamp_df2_checkpoint_window(int slot) {
        if (slot_lcp_target[slot] > 0) {
            auto& keep_from = df2_slots[slot].keep_from;
            keep_from = std::min(keep_from, std::max(0, slot_lcp_target[slot] - qdf2::WIN));
        }
    }

    void hint_wide_prefill_end(int slot, int end) {
        next_prefill_end[slot] = end;
        clamp_df2_checkpoint_window(slot);
    }

    void prepare_wide_df2_slot(int slot, int pos, bool prompt_row, bool preserve_slab = false) {
        if (pos == 0) wide_reset_slot(slot, preserve_slab);
        // A cache hit starts WC at a positive position. Consume that request's
        // hint once too, without resetting its restored ring or recurrent slab.
        if (pos == 0 || (slot_lcp_armed[slot] && slot_lcp_saved[slot] == static_cast<size_t>(pos))) {
            static const bool skip = env_flag("B70_DF2_PREFILL_SKIP", true);
            df2_slots[slot].keep_from = skip ? std::max(0, next_prefill_end[slot] - qdf2::WIN) : 0;
            next_prefill_end[slot] = 0;
        }
        // A WM may end a hinted prefill early. The valid_from guard below keeps it
        // on target-only steps until a complete attention window has been injected.
        if (!prompt_row) df2_slots[slot].keep_from = 0;
    }

    struct WideStepProfile {
        ProfAccum*& active;
        const bool owns;
        const double start;

        WideStepProfile(ProfAccum*& current, ProfAccum& accumulator)
            : active(current), owns(accumulator.on && !current), start(owns ? now_s() : 0.0) {
            if (owns) active = &accumulator;
        }
        void collect(int emitted) const {
            if (owns) active->collect((now_s() - start) * 1e3, emitted);
        }
        ~WideStepProfile() {
            if (owns) {
                // A failed submission can leave uncollected events in this step.
                active->pending.clear();
                active = nullptr;
            }
        }
    };

    // Own both phases until the target consumes the suffix. The draft can throw
    // before offsets exist, and the trunk can throw before the first PLE layer.
    struct WidePleReads {
        Qwen4Graph& g;
        int B;
        int anchors = 0;
        const int* offsets = nullptr;
        PleUringGuard ring{g.ple_uring};
        bool pool = false;

        ~WidePleReads() noexcept {
            if (pool) {
                try { g.ple_pool.wait_async(); } catch (...) {}
            }
        }

        void finish() {
            if (pool) g.ple_pool.wait_async();
            if (ring.armed) g.ple_uring.finish_pending(&g);
            pool = false;
            ring.disarm();
        }

        template<class Emit>
        void ranges(int part, int parts, Emit emit) const {
            const int heads = g.cfg.ple_n_heads;
            if (offsets) {
                wide_ple::suffix_ranges(offsets, B, anchors, heads, part, parts, emit);
            } else {
                const int n = anchors * heads;
                emit(n * part / parts, n * (part + 1) / parts);
            }
        }

        static void gather(void* raw, int part, int parts) {
            auto& reads = *static_cast<WidePleReads*>(raw);
            auto& g = reads.g;
            reads.ranges(part, parts, [&](int lo, int hi) {
                PLETaskCtx tc;
                tc.set(&g, g.ple_rows_buf.data(), lo, hi, g.ple_use_pread ? g.ple_fadvise : g.ple_madvise,
                       g.ple_use_pread, g.ple_madvise && hi - lo > 16 && g.ple_owned_file != nullptr);
                ple_task_thunk(&tc, 0, 1);
            });
        }

        void start(const int* final_offsets = nullptr) {
            offsets = final_offsets;
            const int tokens = offsets ? offsets[B] - anchors : anchors;
            if (!tokens) return;
            // Avoid a synchronous mid-submit ring flush on large verify batches.
            if (g.ple_uring.enabled &&
                (g.ple_pool.n_bg == 0 || tokens * g.cfg.ple_n_heads <= PLEUringReader::MAX_PENDING)) {
                ring.armed = true;
                ranges(0, 1, [&](int lo, int hi) {
                    g.ple_uring.submit_range(&g, g.ple_rows_buf.data(), lo, hi);
                });
            } else {
                pool = true;
                g.ple_pool.start_async(&gather, this, g.ple_pool.n_bg);
            }
        }
    };

    // PLE row IDs are ready before entry. QSA consumes logical positions, while recurrent
    // layers consume contiguous same-slot runs and retain their intermediate ring states.
    template<class BeforeHead, class AfterHead>
    void run_wide_target(const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr,
                         int B, int32_t* out_next_tokens, BeforeHead&& before_head, AfterHead&& after_head,
                         bool skip_head = false, WidePleReads* prefetched = nullptr) {
        int avg_pos = 0;
        for (int i = 0; i < B; ++i) avg_pos += pos_arr[i];
        avg_pos /= B;
        // Plain W has no prompt/generation marker. Count full-head ticks together,
        // excluding masked prompt-only ticks and leaving speculative accounting alone.
        WideStepProfile profile(active_prof, wide_slots > MAX_WIDE_MTP_SLOTS && !skip_head
                                             ? prof_wide_decode : prof_decode);

        const bool defer_ple_to_l0 = can_defer_ple_to_l0();
        PleUringGuard plain_ring{ple_uring};
        bool async_ple_started = false;
        int ple_row_start = 0;
        if (prefetched) {
            // The upload still covers every row. Never run an inline gather over anchors.
            ple_row_start = B * cfg.ple_n_heads;
            if (!defer_ple_to_l0) prefetched->finish();
            async_ple_started = prefetched->pool;
        } else if (has_ple) {
            for (int r = 0; r < tp; ++r) sync_upload_slot(r, ple_upload_evs[r], ple_ev_valid[r]);
            const int n_ple_rows = B * cfg.ple_n_heads;
            if (wide_ple_ring.use(ple_uring.enabled, defer_ple_to_l0, ple_vram_on)) {
                // Submit once before rank work. Rank zero reaps at the same
                // pre-PLE barrier as speculative prefetch, including TP peers.
                plain_ring.armed = true;
                auto* pr = prof_for_rank(0);
                const double start = pr ? now_s() : 0;
                ple_uring.submit_range(this, ple_rows_buf.data(), 0, n_ple_rows);
                if (pr) pr->add_host("ple_uring_submit", (now_s() - start) * 1e3);
            } else if (defer_ple_to_l0 && ple_pool.n_bg > 0 && (tp == 1 || B >= 16)) {
                const bool use_pread_now = ple_use_pread;
                // Wave-8J: page dedup + advice run per part in the workers (advise_ple_row_pages), not here.
                const bool part_pages = ple_madvise && n_ple_rows > 16 && ple_owned_file != nullptr;
                const bool pf_flag = use_pread_now ? ple_fadvise : ple_madvise;   // per-row fallback
                ple_async_ctx.set(this, ple_rows_buf.data(), 0, n_ple_rows, pf_flag, use_pread_now, part_pages);
                ple_pool.start_async(&ple_task_thunk, &ple_async_ctx, ple_pool.n_bg);
                async_ple_started = true;
            } else {
                if (!ple_use_pread) prefetch_ple_rows(ple_rows_buf.data(), n_ple_rows);
            }
        }

        // Plain XeBit4 decode also needs serial arithmetic in Lossless. The prefill
        // family rounds FWHT to half and switches to cooperative K splits at 17
        // rows. Keep the real slot count and use the existing exact row chunks.
        const qwen4_wide::MoeBatch batch{wide_slots, B, true, wide_spec_layout()};
        const bool exact_rows = wide_spec_layout() || batch.exact_decode(quality_mode, cfg.is_xebit4_hf, tp);
        allreduce.run_parallel([&](int r) {
            {
                ::b70::VerifyScope exact(exact_rows);
                if (plain_ring.armed || (prefetched && prefetched->ring.armed)) {
                    // External gather hook runs on rank zero. TP peers wait at the
                    // trunk barrier and each upload the completed buffer there.
                    auto finish = [&]() {
                        if (tp > 1) ple_uring.finish_pending(this);
                        else finish_tp1_uring_ple_l0(size_t(B) * ple_emb_dim * sizeof(float), false);
                    };
                    run_trunk_layers_rank_impl(r, tokens, B, avg_pos, false, nullptr, true, false,
                                               finish, slots, pos_arr, /*wide=*/true, 0, false,
                                               /*retain_ple_upload=*/true);
                } else {
                    run_trunk_layers_rank(r, tokens, B, avg_pos, /*save_snaps=*/false,
                                          has_ple ? ple_rows_buf.data() : nullptr, !async_ple_started,
                                          async_ple_started, slots, pos_arr, /*wide=*/true, ple_row_start);
                }
            }
            // A queue drain or in-order argmax readback covers all earlier
            // uploads. Stale flags would wait again after the next token H2D
            // (a full queue wait on discard_events queues).
            auto uploads_done = [&] {
                tok_ev_valid[r] = slot_ev_valid[r] = pos_ev_valid[r] = 0;
                if (has_ple) ple_ev_valid[r] = 0;
            };
            before_head(r);
            if (skip_head) {
                // Wave-14A (#128 arm A): no row reads its next token. The trunk (and any blk.40 commit queued by
                // before_head) already wrote every slot's KV/GDN/QSA/PLE state; drain the in-order queue so the
                // PLE / token / slot uploads are complete before the host staging buffers are reused.
                allreduce.enqueue_p2p_timeout(r, devs[r].q);
                devs[r].q.wait_and_throw();
                allreduce.check_p2p_timeout(r);
                uploads_done();
                return;
            }
            int32_t local_out[MAX_WIDE_SLOTS]{};
            {
                ::b70::VerifyScope exact(exact_rows);
                run_lm_head_argmax_rank(r, false, 0, B, local_out, true);
            }
            if (devs[r].q.is_in_order()) uploads_done();
            after_head(r, local_out);
            if (r == 0) {
                std::memcpy(out_next_tokens, local_out, sizeof(int32_t) * static_cast<size_t>(B));
            }
        });
        // Do not mutate armed while TP workers may still be reading it.
        plain_ring.disarm();
        if (skip_head) std::fill_n(out_next_tokens, B, int32_t{-1});
        if (profile.owns) {
            for (int r = 0; r < tp; ++r) devs[r].q.wait_and_throw();
            profile.collect(B);
        }
    }

    struct WideHiddenRow {
        const float* base;  // null denotes the zero hidden at position zero
        int index;
    };

    // The EH norm/concat consumes all h_in before blk.40 writes d_mtp_res_hc
    // on this in-order queue. Dense slices (also from the preceding draft) can
    // therefore be read in place. Compact sparse or restarted slots into scratch.
    template<class RowAt>
    const float* wide_hidden_input(int r, int count, RowAt&& row_at) {
        if (count > MAX_PREFILL_CHUNK) throw std::length_error("Qwen4: MTP staging capacity exceeded");
        auto& rk = ranks[r];
        auto& q = devs[r].q;
        const size_t bytes = static_cast<size_t>(hc_dim) * sizeof(float);
        for (int i = 0; i < count;) {
            const auto row = row_at(i);
            int end = i + 1;
            while (end < count) {
                const auto next = row_at(end);
                if (next.base != row.base || (row.base && next.index != row.index + end - i)) break;
                ++end;
            }
            const float* src = row.base ? row.base + static_cast<size_t>(row.index) * hc_dim : nullptr;
            if (src && i == 0 && end == count) return src;
            auto* dst = rk.d_mtp_h_in + static_cast<size_t>(i) * hc_dim;
            auto ev = src ? q.memcpy(dst, src, (end - i) * bytes) : q.memset(dst, 0, (end - i) * bytes);
            if (auto* pr = prof_for_rank(r)) pr->add_event("mtp_eh", std::move(ev), (end - i) * bytes);
            i = end;
        }
        return rk.d_mtp_h_in;
    }

    // KV-only replay pairs each accepted draft input with its exact preceding trunk
    // hidden. The anchor KV was already written at draft depth zero. Stale speculative
    // suffixes lie beyond the committed position and are overwritten before use.
    void commit_wide_rows_rank(int r, const int32_t* tokens, const int32_t* slots, const int32_t* positions,
                               const int* offsets, const int* accepted, const int* drafted, int B) {
        std::array<int32_t, MAX_WIDE_SLOTS> sync_tokens{}, sync_slots{}, sync_pos{};
        std::array<int, MAX_WIDE_SLOTS> prev_rows{};
        int count = 0;
        if (wide_dcgdn_on && n_rec_layers > 0) replay_wide_gdn_rank(r, slots, offsets, accepted, B);
        if (df2) {
            if (wide_df2_batch_on && B >= 2 && B <= MAX_WIDE_MTP_SLOTS) {
                std::array<qdf2::BatchInjectDesc, MAX_WIDE_MTP_SLOTS> inj{};
                int n_inj = 0;
                for (int b = 0; b < B; ++b) {
                    if (offsets[b] == offsets[b + 1]) continue;
                    const int start = offsets[b];
                    const int slot = slots[start];
                    const int pos = positions[start];
                    const int skip = std::clamp(df2_slots[slot].keep_from - pos, 0, accepted[b] + 1);
                    const int nc = accepted[b] + 1 - skip;
                    if (nc > 0) inj[n_inj++] = {slot, pos + skip, start + skip, nc};
                }
                if (n_inj > 0)
                    df2->inject_rows_batch_rank(r, devs[r].q, inj.data(), n_inj, offsets[B], prof_for_rank(r));
            } else {
                for (int b = 0; b < B; ++b) {
                    if (offsets[b] == offsets[b + 1]) continue;
                    const int start = offsets[b];
                    const int slot = slots[start];
                    const int pos = positions[start];
                    const int skip = std::clamp(df2_slots[slot].keep_from - pos, 0, accepted[b] + 1);
                    df2->inject_rows_rank(r, devs[r].q, pos + skip, start + skip, accepted[b] + 1 - skip,
                                          prof_for_rank(r), slot);
                }
            }
        } else if (mtp_draft > 0) {
            for (int b = 0; b < B; ++b) {
                if (offsets[b] == offsets[b + 1]) continue; // zero output budget
                const int start = offsets[b];
                for (int k = drafted[b] > 0 ? 1 : 0; k <= accepted[b]; ++k) {
                    sync_tokens[count] = tokens[start + k];
                    sync_slots[count] = slots[start];
                    sync_pos[count] = positions[start] + k;
                    prev_rows[count++] = k == 0 ? -1 : start + k - 1;
                }
            }
        }

        const size_t bytes = static_cast<size_t>(hc_dim) * sizeof(float);
        auto& rk = ranks[r];
        auto& q = devs[r].q;
        if (count) {
            const float* hidden = wide_hidden_input(r, count, [&](int i) -> WideHiddenRow {
                if (sync_pos[i] == 0) return {nullptr, 0};
                if (prev_rows[i] >= 0) return {rk.d_res_hc, prev_rows[i]};
                return {rk.d_wide_mtp_h, sync_slots[i]};
            });
            stage_wide_rows(r, sync_slots.data(), sync_pos.data(), count);
            run_mtp_layers_rank_impl(r, sync_tokens.data(), hidden, count, 0, false, nullptr,
                                     []() noexcept {}, nullptr, true);
        }
        for (int b = 0; b < B;) {
            if (offsets[b] == offsets[b + 1]) { ++b; continue; }
            const int first = offsets[b], slot = slots[first], last = first + accepted[b];
            if (slot == 0) {
                const int active = (slot_active_slab[0] + accepted[b]) % n_state_slabs;
                rk.active_ple_slab = rk.active_conv_slab = active;
                // advance_wide_slots() moves slot_ssm_slab after every rank has committed.
                rk.active_ssm_slab = wide_dcgdn_on
                    ? m7::gdn::next_ssm_slab(slot_ssm_slab[0], offsets[b + 1] - first, 1 + accepted[b]) : active;
            }
            // In W every completed row usually belongs to the next physical slot.
            int end = b + 1;
            while (end < B && offsets[end] != offsets[end + 1] &&
                   slots[offsets[end]] == slot + end - b &&
                   offsets[end] + accepted[end] == last + end - b) ++end;
            if (mtp_draft > 0) {
                auto ev = q.memcpy(rk.d_wide_mtp_h + static_cast<size_t>(slot) * hc_dim,
                                   rk.d_res_hc + static_cast<size_t>(last) * hc_dim, bytes * (end - b));
                if (auto* pr = prof_for_rank(r)) pr->add_event("mtp_snapshot_save", std::move(ev), bytes * (end - b));
            }
            b = end;
        }
    }

    void advance_wide_slots(const int32_t* tokens, const int32_t* slots, const int32_t* positions,
                            const int* offsets, const int* accepted, int B) {
        for (int b = 0; b < B; ++b) {
            if (offsets[b] == offsets[b + 1]) continue;
            const int first = offsets[b], slot = slots[first], pos = positions[first];
            slot_active_slab[slot] = (slot_active_slab[slot] + accepted[b]) % n_state_slabs;
            // Full accept: S_M is in the spare slab. One row and partial accepts left the committed state in place.
            const int M_s = offsets[b + 1] - first, k_s = 1 + accepted[b];
            if (wide_dcgdn_on && M_s >= 2 && k_s == M_s) slot_ssm_slab[slot] ^= 1;
            slot_has_mtp_h[slot] = mtp_draft > 0;
            if (df2 && pos < df2_slots[slot].keep_from)
                df2_slots[slot].valid_from = std::min(df2_slots[slot].keep_from, pos + accepted[b] + 1);
            auto& hist = slot_token_history[slot];
            hist.resize(static_cast<size_t>(pos));
            hist.insert(hist.end(), tokens + first, tokens + first + 1 + accepted[b]);
            if (slot == 0) {
                cur_pos = static_cast<int>(hist.size());
                if (mtp_draft > 0) mtp_pos = cur_pos;
            }
        }
        wide_state_dirty = true;
    }

public:
    void forward_wide_batch(const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr,
                            int B, int32_t* out_next_tokens) override {
        forward_wide_batch_impl(tokens, slots, pos_arr, B, out_next_tokens, /*skip_head=*/false);
    }

    // Wave-14A (#128 arm A): a tick whose rows are all non-final prompt rows runs the full wide trunk (every
    // slot's KV/GDN/QSA/PLE/MTP state advances exactly as in W) and skips hc_head + lm_head + argmax.
    // B70_WIDE_SKIP_UNUSED_LM=0 keeps the head for A/B timing; outputs are then the W tokens.
    bool supports_wide_mask() const override { return true; }
    void forward_wide_batch_masked(const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr,
                                   int B, const uint8_t* needs_logits, int32_t* out_tokens) override {
        static const bool skip_unused = env_flag("B70_WIDE_SKIP_UNUSED_LM", true);
        bool any_needed = (needs_logits == nullptr);
        for (int b = 0; !any_needed && b < B; ++b) any_needed = needs_logits[b] != 0;
        forward_wide_batch_impl(tokens, slots, pos_arr, B, out_tokens, skip_unused && !any_needed && B > 0);
    }

    const bool wide_xmx_prefill_on = [] {
        const char* raw = std::getenv("B70_QWEN4_WIDE_XMX_PREFILL");
        if (!raw || !*raw) return true;
        std::string mode(raw);
        for (char& c : mode) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return mode != "0" && mode != "false" && mode != "off" && mode != "no";
    }();

    int legacy_slot_chunk_rows() const noexcept {
        return std::min(std::min(n_state_slabs, MV_MAX), std::min(MAX_WIDE_SLOTS, MAX_WIDE_MTP_SLOTS * MV_MAX));
    }
    int slot_chunk_rows() const noexcept {
        return wide_xmx_prefill_on ? flat_prefill_rows() : legacy_slot_chunk_rows();
    }
    bool supports_slot_prefill() const noexcept override {
        if (wide_xmx_prefill_on) return wide_slots > 1;
        return wide_slots > 1 && wide_spec_layout() && legacy_slot_chunk_rows() >= 2;
    }
    int32_t prefill_slot_chunk(int slot, int pos0, const int32_t* tokens, int M, bool compute_logits) override {
        require_valid_weight_layout();
        if (json_active()) throw std::invalid_argument("Qwen4 JSON output requires a single sequence");
        if (!supports_slot_prefill()) throw std::runtime_error("slot prefill unsupported");
        if (!tokens || M <= 0) throw std::invalid_argument("Qwen4 slot prefill: empty chunk");
        if (slot < 0 || slot >= wide_slots)
            throw std::out_of_range("Qwen4 slot prefill: slot out of bounds: " + std::to_string(slot));
        if (pos0 < 0 || M > slot_ctx - pos0)
            throw std::out_of_range("Qwen4 slot prefill: rows [" + std::to_string(pos0) + ", " +
                                    std::to_string(pos0 + M) + ") exceed limit " + std::to_string(slot_ctx));
        refuse_active_slice(nullptr, 0);
        if (pos0 != 0 && static_cast<size_t>(pos0) != slot_token_history[slot].size())
            throw std::invalid_argument("Qwen4 slot prefill must continue the slot or restart at zero");
        validate_token_ids(tokens, M, cfg.vocab_size);

        static const bool skip_unused = env_flag("B70_WIDE_SKIP_UNUSED_LM", true);
        const int cap = slot_chunk_rows();
        int32_t last = -1;
        int done = 0;
        while (done < M) {
            const int pos = pos0 + done;
            const int rows = std::min(cap, M - done);
            const bool final_rows = done + rows == M;
            const bool want = compute_logits && final_rows;
            last = slot_chunk_pass(slot, pos, tokens + done, rows, skip_unused && !want);
            done += rows;
        }
        return compute_logits ? last : -1;
    }

    // ---- K1 phase 2, serve `WCS` / `WCA`: see qwen4_prefill_slot_slice_step(). One pass of slot_chunk_pass_xmx() that returns to the
    // caller every prefill_layer_slice_ layers. Between two calls slice_job_ (host), the two stashes and the slot's own K/V and GDN
    // state carry the chunk. Every other buffer is scratch that a layer writes before it reads, so W / WN / WM / WR may use it for
    // other slots. That includes the PLE staging, as the first slice holds every PLE layer and waits for it. GDN and PLE layers change
    // their state in place: d_slice_*_backup holds the state at pos0 until the chunk is done.
    bool supports_prefill_slice() const noexcept {
        return prefill_layer_slice_ > 0 && tp == 1 && wide_slots > 1 && wide_xmx_prefill_on && slice_ple_end() >= 0 && !df2 &&
               mtp_draft == 0 && !json_active() && devs[0].q.is_in_order();
    }
    bool has_active_prefill_slice() const noexcept { return slice_job_.active; }

    bool prefill_slot_slice_step(int slot, int pos0, const int32_t* tokens, int M, bool compute_logits, Qwen4PrefillSliceStepResult& out) {
        if (!supports_prefill_slice()) return false;
        require_valid_weight_layout();
        const auto refuse = [](const std::string& why) { throw Qwen4PrefillSliceRefused("Qwen4: prefill slice: " + why); };
        SliceJob& job = slice_job_;
        if (!job.active) {
            if (slot < 0 || slot >= wide_slots) refuse("slot out of range");
            if (!tokens || M < 1 || M > slot_chunk_rows()) refuse("chunks of 1.." + std::to_string(slot_chunk_rows()) + " tokens");
            if (pos0 < 0 || M > slot_ctx - pos0) refuse("rows exceed the context");
            if (pos0 != 0 && static_cast<size_t>(pos0) != slot_token_history[slot].size())
                refuse("the chunk must continue the slot or restart at zero");
            SliceJob next;
            try {
                validate_token_ids(tokens, M, cfg.vocab_size);
                next.tokens.assign(tokens, tokens + M);
                ensure_slice_buffers(/*backup=*/pos0 > 0);
            } catch (const std::exception& e) {
                refuse(e.what());
            }
            const int state_slab = wide_spec_layout() ? slot * n_state_slabs + slot_active_slab[slot] : slot;
            next.slot = slot;
            next.pos0 = pos0;
            next.compute_logits = compute_logits;
            next.target = SingleSlotTarget{slot, state_slab, slot_ssm_slab_idx(slot)};
            next.cur_pos = pos0 == 0 && slot == 0 ? 0 : cur_pos;
            const bool keep_lcp_target = pos0 != 0 || (slot_lcp_armed[slot] && slot_lcp_saved[slot] == 0);
            next.lcp_target = keep_lcp_target ? slot_lcp_target[slot] : 0;
            next.lcp_saved = slot_lcp_saved[slot];
            next.lcp_armed = slot_lcp_armed[slot];
            if (pos0 > 0) copy_slice_backup(next.target, /*restore=*/false);   // waits. If it throws, the slot is as before
            next.active = true;
            job = std::move(next);
            // From here on the slot holds pos0 rows. A restart gives up its old sequence now: the first slice overwrites those rows.
            if (pos0 == 0) {
                slot_token_history[slot].clear();
                if (slot == 0) cur_pos = 0;
                if (!(slot_lcp_armed[slot] && slot_lcp_saved[slot] == 0)) slot_lcp_target[slot] = 0;   // as in slot_chunk_pass_xmx()
                slot_lcp_saved[slot] = 0;
            }
            slot_lcp_armed[slot] = false;
        } else if (slot != job.slot || pos0 != job.pos0 || M != static_cast<int>(job.tokens.size()) || compute_logits != job.compute_logits ||
                   (tokens && !std::equal(job.tokens.begin(), job.tokens.end(), tokens))) {
            refuse("the request differs from the active chunk (slot " + std::to_string(job.slot) + ", pos0 " + std::to_string(job.pos0) +
                   ", " + std::to_string(job.tokens.size()) + " tokens, logits " + std::to_string(int(job.compute_logits)) + ")");
        }
        static const bool skip_unused = env_flag("B70_WIDE_SKIP_UNUSED_LM", true);
        const int l0 = job.next_layer;
        const int l1 = l0 + std::min(l0 == 0 ? std::max(prefill_layer_slice_, slice_ple_end()) : prefill_layer_slice_, n_trunk - l0);
        const bool is_last = l1 == n_trunk;
        int32_t next_tok = -1;
        try {
            auto& q = devs[0].q;
            auto& rk = ranks[0];
            const size_t bytes = static_cast<size_t>(M) * hc_dim * sizeof(float);
            if (l0 > 0) {
                q.memcpy(rk.d_res_hc, d_slice_res_stash, bytes);
                q.memcpy(rk.d_hc_xn, d_slice_xn_stash, bytes);
            } else if (pos0 == 0) {
                zero_slot_recurrent(job.target);
            }
            PleUringGuard ple_ring{ple_uring};
            SlicePle ple;
            if (l0 == 0 && has_ple) ple = stage_slice_ple(job, ple_ring);
            const auto finish_ple_ring = [&]() {   // before the first PLE layer, if that is not layer 0
                if (ple_ring.armed) finish_tp1_uring_ple_l0(static_cast<size_t>(M) * ple_emb_dim * sizeof(float), false, 0.0, ple.compact);
            };
            {
                PrefillWireGuard wire(in_prefill_chunk, true);   // for this call only: it is part of WR's cache key
                const bool verify = ::b70::detail::verify_mode_flag();
                allreduce.run_parallel([&](int r) {
                    ::b70::VerifyScope vs(verify);
                    run_trunk_layers_rank_impl(r, l0 == 0 ? job.tokens.data() : nullptr, M, pos0, /*save_snaps=*/false, ple.rows,
                                               /*ple_already_prefetched=*/!ple.async, /*async_ple_inflight=*/ple.async, finish_ple_ring,
                                               nullptr, nullptr, /*wide=*/false, 0, /*skip_df2_tap=*/true, !compute_logits, nullptr,
                                               nullptr, job.target, 0, l0, l1, &job.carry);
                    if (is_last && (compute_logits || !skip_unused))
                        run_lm_head_argmax_rank(r, /*use_mtp_res=*/false, M - 1, 1, &next_tok, /*wide=*/false);
                });
            }
            if (!is_last) {
                q.memcpy(d_slice_res_stash, rk.d_res_hc, bytes);
                q.memcpy(d_slice_xn_stash, rk.d_hc_xn, bytes);
            }
            q.wait_and_throw();
            ple_ring.disarm();
            if (l0 == 0 && has_ple) {   // the staging is free for W on another slot
                ple_pool.wait_async();
                ple_ev_valid[0] = 0;
            }
            if (is_last) finish_slice_job();
        } catch (...) {
            drop_slice_job();
            throw;
        }
        if (is_last) job = {};
        else job.next_layer = l1;
        out = {is_last, is_last && compute_logits ? next_tok : -1, l1, n_trunk};
        return true;
    }

    bool abort_prefill_slot_slice(bool* rollback_failed = nullptr) noexcept {
        if (rollback_failed) *rollback_failed = false;
        if (!slice_job_.active) return false;
        const bool ok = drop_slice_job();
        if (!ok && rollback_failed) *rollback_failed = true;
        return true;
    }

private:
    struct SliceJob {
        bool active = false;
        bool compute_logits = false;
        int slot = -1;
        int pos0 = 0;
        int next_layer = 0;
        std::vector<int32_t> tokens;
        SingleSlotTarget target;
        SliceCarry carry;
        // For a chunk that is dropped.
        int cur_pos = 0;
        int lcp_target = 0;
        size_t lcp_saved = 0;
        bool lcp_armed = false;
    };
    SliceJob slice_job_;

    // Throws, before its caller changes anything, if a sliced chunk is under way in one of these slots. slots == nullptr: in any slot.
    void refuse_active_slice(const int32_t* slots, int n) const {
        if (!slice_job_.active || (slots && std::find(slots, slots + n, slice_job_.slot) == slots + n)) return;
        throw Qwen4PrefillSliceRefused(std::string(kQwen4ActiveSliceText) + " (slot " + std::to_string(slice_job_.slot) + ", layer " +
                                       std::to_string(slice_job_.next_layer) + " of " + std::to_string(n_trunk) + ")");
    }

    void log_prefill_layer_slice() const {
        if (prefill_layer_slice_ <= 0) return;
        const char* why = tp != 1 ? "needs a single card" : wide_slots <= 1 ? "needs --slots 2 or more"
                        : !wide_xmx_prefill_on ? "B70_QWEN4_WIDE_XMX_PREFILL is off"
                        : slice_ple_end() < 0 ? "a per-layer embedding is outside the trunk or has no state"
                        : df2 ? "a DFlash-2 drafter is attached" : mtp_draft != 0 ? "MTP is on"
                        : json_active() ? "JSON output is active" : !devs[0].q.is_in_order() ? "queue is not in order" : nullptr;
        if (why) std::fprintf(stderr, "[Qwen4] B70_PREFILL_LAYER_SLICE=%d: off (%s)\n", prefill_layer_slice_, why);
        else     std::fprintf(stderr, "[Qwen4] B70_PREFILL_LAYER_SLICE=%d: WCS runs %d layers in slices, the first of %d\n", prefill_layer_slice_, n_trunk,
                              std::min(n_trunk, std::max(prefill_layer_slice_, slice_ple_end())));
    }

    // Layers that the first slice has at least: through the last PLE layer. 0 without PLE. -1, not supported: a PLE layer outside the
    // trunk or without its conv state, or none at all.
    int slice_ple_end() const noexcept {
        if (!has_ple) return 0;
        for (size_t l = static_cast<size_t>(n_trunk); l < cfg.layer_is_ple.size(); ++l)
            if (cfg.layer_is_ple[l]) return -1;
        int end = -1;
        for (int l = 0; l < static_cast<int>(ranks[0].layers.size()); ++l) {
            const auto& lw = ranks[0].layers[l];
            if (!lw.is_ple) continue;
            if (l >= n_trunk || !lw.ple_conv_state) return -1;
            end = l + 1;
        }
        return end;
    }

    // Calls f(state of the slab, offset in the backup) for every PLE layer and returns the floats of all.
    template <class F>
    size_t each_slice_ple_state(int state_slab, F&& f) const {
        const size_t stride = static_cast<size_t>(hc_dim) * 9;
        size_t off = 0;
        if (has_ple) {
            for (int l = 0; l < n_trunk; ++l) {
                const auto& lw = ranks[0].layers[l];
                if (!lw.is_ple) continue;
                f(lw.ple_conv_state + static_cast<size_t>(state_slab) * stride, off);
                off += stride;
            }
        }
        return off;
    }

    // Starts the PLE gather of the chunk the way run_prefill_chunk() does on one card: on the ring, in the pool, or (neither) in the trunk.
    struct SlicePle {
        const int32_t* rows = nullptr;
        bool async = false;
        bool compact = false;
    };
    SlicePle stage_slice_ple(const SliceJob& job, PleUringGuard& ring) {
        const int M = static_cast<int>(job.tokens.size()), n_rows = M * cfg.ple_n_heads;
        sync_upload_slot(0, ple_upload_evs[0], ple_ev_valid[0]);
        compute_ple_rows_window(job.pos0, job.tokens.data(), M, ple_rows_buf.data(), job.slot);
        SlicePle ple;
        ple.compact = prefill_ple_opt && quality_mode != QualityMode::Lossless && ple_use_pread && M >= 256 && M <= 512 && cfg.ple_n_heads <= 16;
        if (can_defer_ple_to_l0() && ple_uring.enabled && !ple_vram_on && (M <= 8 || ple.compact)) {
            ring.armed = true;   // first: a submit that fails half way has to be drained too
            if (ple.compact) prefill_ple_rows.submit(this, ple_rows_buf.data(), n_rows);
            else ple_uring.submit_range(this, ple_rows_buf.data(), 0, n_rows);
            return ple;
        }
        ple.rows = ple_rows_buf.data();
        if (can_defer_ple_to_l0() && ple_pool.n_bg > 0) {
            ple_async_ctx.set(this, ple.rows, 0, n_rows, ple_use_pread ? ple_fadvise : ple_madvise, ple_use_pread,
                              ple_madvise && n_rows > 16 && ple_owned_file != nullptr);
            ple_pool.start_async(&ple_task_thunk, &ple_async_ctx, ple_pool.n_bg);
            ple.async = true;
        } else if (!ple_use_pread) {
            prefetch_ple_rows(ple.rows, n_rows);
        }
        return ple;
    }

    // Sized for the longest chunk and the widest state format, so that a later chunk or `O mode` never outgrows them.
    void ensure_slice_buffers(bool backup) {
        auto& d = devs[0];
        const size_t max_sz = std::numeric_limits<size_t>::max();
        const auto mul_ok = [&](size_t a, size_t b, size_t& out) {
            if (a != 0 && b > max_sz / a) return false;
            out = a * b;
            return true;
        };
        const auto add_to = [&](size_t& acc, size_t v) {
            if (v > max_sz - acc) return false;
            acc += v;
            return true;
        };
        size_t stash = 0, floats = 0, bytes = 0;
        const bool gdn = backup && n_rec_layers > 0;
        const size_t ple = backup ? each_slice_ple_state(0, [](float*, size_t) {}) : 0;
        if (!mul_ok(static_cast<size_t>(prefill_chunk_cap), static_cast<size_t>(hc_dim), stash) ||
            (!d_slice_res_stash && !add_to(floats, stash)) ||
            (!d_slice_xn_stash && !add_to(floats, stash)) ||
            (gdn && !d_slice_conv_backup && !add_to(floats, conv_snap_stride)) ||
            (gdn && !d_slice_ssm_backup && !add_to(floats, ssm_snap_stride)) ||
            (ple > 0 && !d_slice_ple_conv_backup && !add_to(floats, ple)) ||
            !mul_ok(floats, sizeof(float), bytes))
            throw std::runtime_error("slice buffer size overflow");
        if (floats == 0) return;
        const size_t lim = d.vram_limit(), pages = vmm_physical_bytes(0);   // total_vram_bytes does not count the K/V pages
        if (!vram_alloc_fits(lim > pages ? lim - pages : 0, d.total_vram_bytes, bytes))
            throw std::runtime_error("no room for the slice buffers");
        if (!d_slice_res_stash) d_slice_res_stash = d.alloc_dev<float>(stash);
        if (!d_slice_xn_stash) d_slice_xn_stash = d.alloc_dev<float>(stash);
        if (gdn && !d_slice_conv_backup) d_slice_conv_backup = d.alloc_dev<float>(conv_snap_stride);
        if (gdn && !d_slice_ssm_backup) d_slice_ssm_backup = d.alloc_dev<float>(ssm_snap_stride);
        if (ple > 0 && !d_slice_ple_conv_backup) d_slice_ple_conv_backup = d.alloc_dev<float>(ple);
    }

    // The slot's recurrent state to the backup or back, and waits for it.
    void copy_slice_backup(const SingleSlotTarget& target, bool restore) {
        auto& q = devs[0].q;
        const auto copy = [&](float* slab, float* saved, size_t bytes) { q.memcpy(restore ? slab : saved, restore ? saved : slab, bytes); };
        if (n_rec_layers > 0) {
            copy(ranks[0].d_conv_state_slab + static_cast<size_t>(target.state_slab) * conv_snap_stride, d_slice_conv_backup,
                 conv_snap_stride * sizeof(float));
            copy(ssm_at(ranks[0].d_ssm_state_slab, static_cast<size_t>(target.ssm_slab) * ssm_snap_stride), d_slice_ssm_backup,
                 ssm_snap_stride * ssm_bytes());
        }
        each_slice_ple_state(target.state_slab, [&](float* state, size_t off) {
            copy(state, d_slice_ple_conv_backup + off, static_cast<size_t>(hc_dim) * 9 * sizeof(float));
        });
        q.wait_and_throw();
    }
    void zero_slot_recurrent(const SingleSlotTarget& target) {
        auto& q = devs[0].q;
        each_slice_ple_state(target.state_slab, [&](float* state, size_t) { q.memset(state, 0, static_cast<size_t>(hc_dim) * 9 * sizeof(float)); });
        if (n_rec_layers <= 0) return;
        q.memset(ranks[0].d_conv_state_slab + static_cast<size_t>(target.state_slab) * conv_snap_stride, 0, conv_snap_stride * sizeof(float));
        q.memset(ssm_at(ranks[0].d_ssm_state_slab, static_cast<size_t>(target.ssm_slab) * ssm_snap_stride), 0, ssm_snap_stride * ssm_bytes());
    }

    // The host half of slot_chunk_pass_xmx() after its trunk, without MTP and DFlash-2.
    void finish_slice_job() {
        const int slot = slice_job_.slot, new_pos = slice_job_.pos0 + static_cast<int>(slice_job_.tokens.size());
        auto& hist = slot_token_history[slot];
        hist.insert(hist.end(), slice_job_.tokens.begin(), slice_job_.tokens.end());
        if (wide_spec_layout()) slot_has_mtp_h[slot] = false;
        if (slot == 0) cur_pos = new_pos;
        wide_state_dirty = true;
        if (wide_host_cache_active() && slot_lcp_target[slot] > 0 && new_pos >= slot_lcp_target[slot]) {
            if (new_pos == slot_lcp_target[slot] && save_slot_host_snapshot(slot, -1, 0))
                slot_lcp_saved[slot] = static_cast<size_t>(new_pos);
            slot_lcp_target[slot] = 0;
        }
    }

    // The slot goes back to its pos0 rows, and to what the last WR planned for it, so that the chunk can be sent again. K/V rows from
    // pos0 on are stale, as after a failed pass. If the card cannot restore the recurrent state, the slot is emptied instead.
    bool drop_slice_job() noexcept {
        try { ple_pool.wait_async(); } catch (...) {}   // the first slice may have failed before its PLE gather was waited for
        bool drained = false;
        try { devs[0].q.wait_and_throw(); drained = true; } catch (...) {}   // takes the errors of the failed slice, so that the copy below sees only its own
        if (has_ple && drained && !ple_ev_valid.empty()) ple_ev_valid[0] = 0;
        const SliceJob job = std::move(slice_job_);
        slice_job_ = {};
        auto& hist = slot_token_history[job.slot];
        if (hist.size() > static_cast<size_t>(job.pos0)) hist.resize(static_cast<size_t>(job.pos0));
        if (job.slot == 0) cur_pos = job.cur_pos;
        slot_lcp_target[job.slot] = job.lcp_target;
        slot_lcp_saved[job.slot] = job.lcp_saved;
        slot_lcp_armed[job.slot] = job.lcp_armed;
        try {
            if (job.pos0 > 0) {
                copy_slice_backup(job.target, /*restore=*/true);
            } else {
                zero_slot_recurrent(job.target);   // F on slot 0 does not zero it
                devs[0].q.wait_and_throw();
            }
            return true;
        } catch (...) {
            std::fprintf(stderr, "[Qwen4] WARN: slot %d emptied, its recurrent state could not be restored\n", job.slot);
            hist.clear();
            if (job.slot == 0) cur_pos = 0;
            wide_state_dirty = true;
            return false;
        }
    }

    int32_t slot_chunk_pass(int slot, int pos, const int32_t* toks, int rows, bool skip_head) {
        refuse_active_slice(nullptr, 0);
        return wide_xmx_prefill_on ? slot_chunk_pass_xmx(slot, pos, toks, rows, skip_head)
                                   : slot_chunk_pass_legacy(slot, pos, toks, rows, skip_head);
    }

    int32_t slot_chunk_pass_xmx(int slot, int pos, const int32_t* toks, int rows, bool skip_head) {
        const bool spec = wide_spec_layout();
        if (pos == 0 && !(slot_lcp_armed[slot] && slot_lcp_saved[slot] == 0)) {
            slot_lcp_target[slot] = 0;
            slot_lcp_saved[slot] = 0;
        }
        int df2_skip = 0;
        if (df2 && spec) {
            // A restart can release this slot's VMM pages. Remap only after the reset.
            prepare_wide_df2_slot(slot, pos, true, /*preserve_slab=*/true);
            clamp_df2_checkpoint_window(slot);
            df2_skip = std::clamp(df2_slots[slot].keep_from - pos, 0, rows);
        }
        slot_lcp_armed[slot] = false;
        const int state_slab = spec ? slot * n_state_slabs + slot_active_slab[slot] : slot;
        const int ssm_slab = slot_ssm_slab_idx(slot);
        if (pos == 0) {
            // GDN pools are [slab][recurrent layer][state], with their own slab counts per slot.
            // PLE has a separate pool per layer and shares the conv ring's index.
            const size_t slab = static_cast<size_t>(state_slab);
            const size_t ple_stride = static_cast<size_t>(hc_dim) * 9;
            for (int r = 0; r < tp; ++r) {
                auto& rk = ranks[r];
                auto& q = devs[r].q;
                if (n_rec_layers > 0) {
                    q.memset(rk.d_conv_state_slab + slab * conv_snap_stride, 0, conv_snap_stride * sizeof(float));
                    q.memset(ssm_at(rk.d_ssm_state_slab, size_t(ssm_slab) * ssm_snap_stride), 0, ssm_snap_stride * ssm_bytes());
                }
                if (has_ple) {
                    for (int l = 0; l < n_trunk; ++l) {
                        auto& lw = rk.layers[l];
                        if (lw.is_ple && lw.ple_conv_state) q.memset(lw.ple_conv_state + slab * ple_stride, 0, ple_stride * sizeof(float));
                    }
                }
                if (!q.is_in_order()) q.wait_and_throw();
            }
        }

        // The flat trunk ensures VMM through pos + rows on each rank, including blk.40.
        int32_t predicted;
        {
            // Restore the decode wire before computing the same cache key as WR.
            PrefillWireGuard wire(in_prefill_chunk, true);
            predicted = run_prefill_chunk(toks, rows, pos, !skip_head, nullptr, df2_skip,
                                          SingleSlotTarget{slot, state_slab, ssm_slab});
        }
        auto& hist = slot_token_history[slot];
        hist.resize(static_cast<size_t>(pos));
        hist.insert(hist.end(), toks, toks + rows);
        if (spec) {
            slot_has_mtp_h[slot] = mtp_draft > 0;
            if (df2 && df2_skip > 0) df2_slots[slot].valid_from = pos + df2_skip;
        }
        if (slot == 0) {
            cur_pos = pos + rows;
            if (mtp_draft > 0) mtp_pos = cur_pos;
        }
        wide_state_dirty = true;

        // Only exact WC boundaries have the requested GDN, PLE and DF2 state.
        const int new_pos = pos + rows;
        if (wide_host_cache_active() && slot_lcp_target[slot] > 0 && new_pos >= slot_lcp_target[slot]) {
            if (new_pos == slot_lcp_target[slot] && save_slot_host_snapshot(slot, -1, 0))
                slot_lcp_saved[slot] = static_cast<size_t>(new_pos);
            slot_lcp_target[slot] = 0;
            slot_lcp_armed[slot] = false;
        }
        return predicted;
    }

    // One trunk pass of `rows` contiguous rows of `slot` starting at `pos`: WM's full-accept shape with no
    // drafts (blk.40 KV for every row, like W's commit), followed by the same slot advance as WM.
    int32_t slot_chunk_pass_legacy(int slot, int pos, const int32_t* toks, int rows, bool skip_head) {
        if (pos == 0 && rows > 1) {
            // Only the legacy ring needs a separate restart row.
            slot_chunk_pass_legacy(slot, 0, toks, 1, env_flag("B70_WIDE_SKIP_UNUSED_LM", true));
            ++pos;
            ++toks;
            --rows;
        }
        std::array<int32_t, MAX_WIDE_SLOTS> row_slots{}, row_pos{}, predicted{};
        for (int i = 0; i < rows; ++i) {
            row_slots[i] = slot;
            row_pos[i] = pos + i;
        }
        if (df2) prepare_wide_df2_slot(slot, pos, true);
        if (has_ple) compute_ple_rows_window(pos, toks, rows, ple_rows_buf.data(), slot);
        std::array<int, MAX_WIDE_MTP_SLOTS + 1> offsets{};
        std::array<int, MAX_WIDE_MTP_SLOTS> accepted{}, drafted{};
        offsets[0] = 0;
        offsets[1] = rows;
        accepted[0] = rows - 1;
        run_wide_target(toks, row_slots.data(), row_pos.data(), rows, predicted.data(), [&](int r) {
            commit_wide_rows_rank(r, toks, row_slots.data(), row_pos.data(), offsets.data(),
                                  accepted.data(), drafted.data(), 1);
        }, [](int, const int32_t*) {}, skip_head);
        advance_wide_slots(toks, row_slots.data(), row_pos.data(), offsets.data(), accepted.data(), 1);
        return skip_head ? -1 : predicted[rows - 1];
    }

    void forward_wide_batch_impl(const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr,
                                 int B, int32_t* out_next_tokens, bool skip_head) {
        require_valid_weight_layout();
        if (!out_next_tokens) throw std::invalid_argument("Missing wide output buffer");
        if (tokens && slots && pos_arr && B > 0 && B <= wide_slots && B <= MAX_WIDE_SLOTS) refuse_active_slice(slots, B);
        validate_wide_rows(tokens, slots, pos_arr, B);
        refuse_active_slice(slots, B);
        if (df2 && wide_slots > 1)
            for (int b = 0; b < B; ++b) prepare_wide_df2_slot(slots[b], pos_arr[b], true);
        if (has_ple) {
            ple_compute_ngram_rows_wide(slot_token_history, tokens, slots, pos_arr, B,
                                        cfg.ple_ngram_size, cfg.ple_heads_per_ngram, cfg.ple_eos_token_id,
                                        cfg.ple_layer_multipliers.data(), cfg.ple_head_offsets.data(),
                                        cfg.ple_head_vocab_sizes.data(), ple_rows_buf.data());
        }
        std::array<int, MAX_WIDE_SLOTS + 1> offsets{};
        std::array<int, MAX_WIDE_SLOTS> zero{};
        const bool commit = wide_spec_layout();
        if (commit) {
            for (int b = 0; b <= B; ++b) offsets[b] = b;
        }
        run_wide_target(tokens, slots, pos_arr, B, out_next_tokens, [&](int r) {
            // The trunk hidden is ready and plain W commits all rows. Queue blk.40
            // before the target head so its existing argmax readback drains both.
            if (commit) commit_wide_rows_rank(r, tokens, slots, pos_arr, offsets.data(), zero.data(), zero.data(), B);
        }, [](int, const int32_t*) {}, skip_head);
        if (commit) {
            advance_wide_slots(tokens, slots, pos_arr, offsets.data(), zero.data(), B);
        } else {
            for (int b = 0; b < B; ++b) {
                auto& hist = slot_token_history[slots[b]];
                hist.resize(static_cast<size_t>(pos_arr[b] + 1), cfg.ple_eos_token_id);
                hist[pos_arr[b]] = tokens[b];
            }
            wide_state_dirty = true;
        }
    }

public:
    void forward_wide_batch_mtp(const int32_t* cur_tokens, const int32_t* slots, const int32_t* positions,
                                const int32_t* max_new, int B, std::vector<std::vector<int32_t>>& out_tokens,
                                int* out_drafted = nullptr, int* out_accepted = nullptr) override {
        require_valid_weight_layout();
        WideStepProfile profile(active_prof, prof_wide_mtp);
        if (!wide_spec_loaded()) throw std::logic_error("Qwen4 wide speculation is unavailable");
        if (!max_new) throw std::invalid_argument("Missing wide MTP output budgets");
        if (cur_tokens && slots && positions && B > 0 && B <= wide_slots && B <= MAX_WIDE_SLOTS) refuse_active_slice(slots, B);
        validate_wide_rows(cur_tokens, slots, positions, B);
        refuse_active_slice(slots, B);
        std::array<int, MAX_WIDE_MTP_SLOTS + 1> offsets{};
        std::array<int, MAX_WIDE_MTP_SLOTS> depths{}, accepted{};
        std::array<int32_t, MAX_WIDE_SLOTS> tokens{}, row_slots{}, row_pos{}, predicted{};
        for (int b = 0; b < B; ++b)
            if (max_new[b] < 0) throw std::invalid_argument("Negative wide speculative output budget");
        const double draft_t0 = profile.owns ? now_s() : 0.0;
        const bool dflash = wide_df2_loaded();
        std::array<bool, MAX_WIDE_MTP_SLOTS> proposed{};
        std::array<std::array<int32_t, qdf2::MAX_DRAFT>, MAX_WIDE_MTP_SLOTS> df2_draft_buf{};
        std::array<WideDf2BatchItem, MAX_WIDE_MTP_SLOTS> df2_items{};
        int n_df2_act = 0;
        for (int b = 0; b < B; ++b) {
            if (max_new[b] == 0) continue;
            const int slot = slots[b], pos = positions[b];
            const int budget = std::min(max_new[b] - 1, slot_ctx - pos - 1);
            if (dflash) {
                prepare_wide_df2_slot(slot, pos, false);
                const auto& state = df2_slots[slot];
                if (budget > 0 && pos > 0 && state.valid_from <= std::max(0, pos - qdf2::WIN + 1)) {
                    df2_items[n_df2_act++] = {b, slot, pos, cur_tokens[b], budget};
                }
            } else if (pos > 0 && slot_has_mtp_h[slot]) {
                depths[b] = std::min(mtp_draft, budget);
            }
        }
        static const bool prefetch_on = env_flag("B70_QWEN4_WIDE_DF2_PLE_PREFETCH", true);
        const bool prefetch = prefetch_on && has_ple && !ple_vram_on && (ple_pool.n_bg > 0 || ple_uring.enabled);
        WidePleReads reads{*this, B};
        if (prefetch) {
            reads.anchors = wide_ple::pack_anchors(max_new, B, [&](int b, int packed) {
                compute_ple_rows_window(positions[b], cur_tokens + b, 1,
                                        ple_rows_buf.data() + packed * cfg.ple_n_heads, slots[b]);
            });
            if (reads.anchors) {
                // Cache hits can write host staging immediately on submission.
                for (int r = 0; r < tp; ++r) sync_upload_slot(r, ple_upload_evs[r], ple_ev_valid[r]);
                reads.start();
            }
        }
        if (dflash && n_df2_act > 0) {
            if (n_df2_act == 1 || !wide_df2_batch_on) {
                for (int j = 0; j < n_df2_act; ++j) {
                    const auto& it = df2_items[j];
                    depths[it.b_idx] = wide_df2_draft(it.slot, it.pos, it.anchor, it.budget,
                                                      df2_draft_buf[it.b_idx].data());
                    proposed[it.b_idx] = true;
                }
            } else {
                wide_df2_draft_batch(df2_items.data(), n_df2_act, df2_draft_buf, depths.data());
                for (int j = 0; j < n_df2_act; ++j) proposed[df2_items[j].b_idx] = true;
            }
        }
        for (int b = 0; b < B; ++b) {
            const int start = offsets[b];
            offsets[b + 1] = start;
            if (max_new[b] == 0) continue;
            const int slot = slots[b], pos = positions[b];
            tokens[start] = cur_tokens[b];
            if (dflash && proposed[b]) {
                std::copy_n(df2_draft_buf[b].data(), depths[b], tokens.data() + start + 1);
            }
            for (int k = 0; k <= depths[b]; ++k) {
                const int row = offsets[b + 1]++;
                row_slots[row] = slot;
                row_pos[row] = pos + k;
            }
        }
        out_tokens.assign(B, {});
        if (out_drafted) *out_drafted = 0;
        if (out_accepted) *out_accepted = 0;
        const int rows = offsets[B];
        if (!rows) return;

        // Remember each slot's previous blk.40 output row across compaction.
        std::array<int, MAX_WIDE_MTP_SLOTS> prev_draft_row{};
        for (int d = 0; d < mtp_draft; ++d) {
            std::array<int, MAX_WIDE_MTP_SLOTS> owners{};
            std::array<int32_t, MAX_WIDE_MTP_SLOTS> dt{}, ds{}, dp{};
            int live = 0;
            for (int b = 0; b < B; ++b) {
                if (depths[b] <= d) continue;
                owners[live] = b;
                dt[live] = tokens[offsets[b] + d];
                ds[live] = slots[b];
                dp[live++] = positions[b] + d;
            }
            if (!live) break;
            allreduce.run_parallel([&](int r) {
                auto& rk = ranks[r];
                const float* hidden = wide_hidden_input(r, live, [&](int i) -> WideHiddenRow {
                    if (d == 0) return {rk.d_wide_mtp_h, ds[i]};
                    return {rk.d_mtp_res_hc, prev_draft_row[owners[i]]};
                });
                stage_wide_rows(r, ds.data(), dp.data(), live);
                std::array<int32_t, MAX_WIDE_MTP_SLOTS> ids{};
                run_mtp_layers_rank_impl(r, dt.data(), hidden, live, 0, true, ids.data(),
                                         []() noexcept {}, nullptr, true);
                if (r == 0)
                    for (int i = 0; i < live; ++i) tokens[offsets[owners[i]] + d + 1] = ids[i];
            });
            for (int i = 0; i < live; ++i) prev_draft_row[owners[i]] = i;
        }

        const double verify_t0 = profile.owns ? now_s() : 0.0;
        if (profile.owns) active_prof->add_host(dflash ? "df2_draft" : "mtp_draft", (verify_t0 - draft_t0) * 1e3);
        if (prefetch) {
            // Workers may still be reading the packed IDs and writing the packed embeddings.
            const double wait_t0 = profile.owns ? now_s() : 0.0;
            reads.finish();
            wide_ple::scatter_anchors(ple_rows_buf.data(), cfg.ple_n_heads, offsets.data(), B, reads.anchors);
            wide_ple::scatter_anchors(ple_host_buf.data(), ple_emb_dim, offsets.data(), B, reads.anchors);
            if (profile.owns) active_prof->add_host("ple_anchor_wait", (now_s() - wait_t0) * 1e3);
            for (int b = 0; b < B; ++b) {
                if (!depths[b]) continue;
                compute_ple_rows_suffix(positions[b], tokens.data() + offsets[b], depths[b] + 1,
                                        ple_rows_buf.data() + offsets[b] * cfg.ple_n_heads, 1, slots[b]);
            }
            reads.start(offsets.data());
        } else {
            for (int b = 0; has_ple && b < B; ++b) {
                if (max_new[b] == 0) continue;
                compute_ple_rows_window(positions[b], tokens.data() + offsets[b], depths[b] + 1,
                                        ple_rows_buf.data() + offsets[b] * cfg.ple_n_heads, slots[b]);
            }
        }
        run_wide_target(tokens.data(), row_slots.data(), row_pos.data(), rows, predicted.data(),
                        [](int) {}, [&](int r, const int32_t* target) {
            const double replay_t0 = (profile.owns && r == 0) ? now_s() : 0.0;
            // Argmax returns the same globally reduced IDs on every rank. Each rank
            // can queue its exact KV replay here, without another worker dispatch.
            std::array<int, MAX_WIDE_MTP_SLOTS> kept{};
            for (int b = 0; b < B; ++b) {
                const int first = offsets[b];
                while (kept[b] < depths[b] && target[first + kept[b]] == tokens[first + kept[b] + 1]) ++kept[b];
            }
            commit_wide_rows_rank(r, tokens.data(), row_slots.data(), row_pos.data(), offsets.data(),
                                  kept.data(), depths.data(), B);
            devs[r].q.wait_and_throw();
            if (r == 0) {
                accepted = kept;
                if (profile.owns) {
                    active_prof->add_host(dflash ? "df2_verify" : "mtp_verify", (replay_t0 - verify_t0) * 1e3);
                    active_prof->add_host(dflash ? "df2_commit" : "mtp_resync", (now_s() - replay_t0) * 1e3);
                }
            }
        }, /*skip_head=*/false, prefetch ? &reads : nullptr);
        int emitted = 0;
        for (int b = 0; b < B; ++b) {
            if (max_new[b] == 0) continue;
            const int first = offsets[b];
            out_tokens[b].assign(predicted.begin() + first, predicted.begin() + first + accepted[b] + 1);
            emitted += accepted[b] + 1;
            if (dflash) {
                df2_count_step(depths[b], accepted[b] + 1);
                if (proposed[b]) df2_slots[slots[b]].observe(accepted[b]);
            }
            if (out_drafted) *out_drafted += depths[b];
            if (out_accepted) *out_accepted += accepted[b];
        }
        advance_wide_slots(tokens.data(), row_slots.data(), row_pos.data(), offsets.data(), accepted.data(), B);
        profile.collect(emitted);
    }

    void decode_step_mtp(int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens,
                         int* out_drafted = nullptr, int* out_accepted = nullptr,
                         const std::vector<int32_t>* stop_ids = nullptr) override {
        require_valid_weight_layout();
        if (max_new <= 0 || (json_engine_ && json_engine_->stopped())) {
            if (out_drafted) *out_drafted = 0;
            if (out_accepted) *out_accepted = 0;
            out_tokens.clear();
            return;
        }
        validate_token_ids(&cur_tok, 1, cfg.vocab_size);
        if (df2) {
            decode_step_dflash(cur_tok, max_new, out_tokens, out_drafted, out_accepted, stop_ids);
            return;
        }
        if (mtp_draft <= 0 || cur_pos <= 0) {
            if (out_drafted) *out_drafted = 0;
            if (out_accepted) *out_accepted = 0;
            out_tokens.assign(1, forward_chunk(&cur_tok, 1, true));
            return;
        }
        const int nd = std::min(mtp_draft, std::min(max_new - 1, max_ctx - cur_pos - 1));
        if (nd <= 0) {
            if (out_drafted) *out_drafted = 0;
            if (out_accepted) *out_accepted = 0;
            out_tokens.assign(1, forward_chunk(&cur_tok, 1, true));
            return;
        }

        const bool own_prof = prof_on && (active_prof == nullptr);
        double step_t0 = 0.0;
        if (own_prof) {
            active_prof = &prof_decode;
            step_t0 = now_s();
        }

        const int pos0 = cur_pos;
        const int saved_mtp_pos = mtp_pos; // == pos0
        const int M_ver = 1 + nd;
        const bool defer_ple_to_l0 = can_defer_ple_to_l0();

        auto is_stop_tok = [&](int32_t id) -> bool {
            if (stop_ids) {
                for (int32_t s : *stop_ids) if (s == id) return true;
                return false;
            }
            return (cfg.eos_id >= 0 && id == cfg.eos_id) || (cfg.eot_id >= 0 && id == cfg.eot_id);
        };

        int32_t final_ver_toks[MAX_MTP_DRAFT + 1]{};
        int final_k_accept = 1;
        // A masked or sampled target must match exactly, even in speed mode.
        const bool use_sampler = logits_selection_active();
        const float delta = (use_sampler || prompt_had_picture_) ? 0.0f : speed_delta;
        std::optional<JsonVerifyPlan> json_plan;
        int final_relaxed = 0;

        if (tp == 1) {
            // === Fast 1x Zero-Stall Overlapped-PLE + Adaptive/Fixed MTP Pipeline ===
            //   1. Async background PLE gather (7-thread lockless pread on PLERowCache misses) of ver_toks[0]
            //      runs DURING Draft 0; each ver_toks[j] (j >= 1) runs DURING Draft j (0.003 ms GPU stall!).
            //   2. Zero H2D token memcpys anywhere (InlineTokens8 registers in Draft, Verify, AND Resync!).
            //   3. Adaptive MTP reads packed 12B (id, max, sum_exp) after each draft for exact softmax p_max stopping.
            //   4. After drafting stops at cur_nd, ONLY the single last kept token ver_toks[cur_nd] (16 rows!)
            //      runs asynchronously during Verify embed_init + Layer 0 (0 rows if dropped or cur_nd == 0!).
            //   5. Zero-copy ring-slab / MTP=1 lazy-replay commit/rollback + zero-H2D KV-only MTP resync!
            auto& q = devs[0].q;
            auto& rk = ranks[0];
            ProfAccum* pr = prof_for_rank(0);
            const bool ple_pf_flag = ple_use_pread ? ple_fadvise : ple_madvise;

            int32_t ver_toks[MAX_MTP_DRAFT + 1]{};
            ver_toks[0] = cur_tok;

            int ple_done_tok = -1;     // highest token index j whose PLE is already dequantized (or inflight)
            bool ple_inflight = false;
            const bool use_uring_mtp = has_ple && defer_ple_to_l0 && ple_uring.enabled;
            if (use_uring_mtp) {
                sync_upload_slot(0, ple_upload_evs[0], ple_ev_valid[0]);
                compute_ple_rows_window(pos0, ver_toks, 1, ple_rows_buf.data());
                ple_uring.submit_range(this, ple_rows_buf.data(), 0, cfg.ple_n_heads);
                ple_done_tok = 0;
            } else if (has_ple && defer_ple_to_l0 && ple_pool.n_bg > 0) {
                sync_upload_slot(0, ple_upload_evs[0], ple_ev_valid[0]);
                compute_ple_rows_window(pos0, ver_toks, 1, ple_rows_buf.data());
                ple_async_ctx.set(this, ple_rows_buf.data(), 0, cfg.ple_n_heads, /*do_prefetch=*/ple_pf_flag, ple_use_pread);
                ple_pool.start_async(&ple_task_thunk, &ple_async_ctx, ple_pool.n_bg);
                ple_done_tok = 0;
                ple_inflight = true;
            }

            // 1. Draft up to nd tokens (fixed or confidence-gated adaptive), overlapping ver_toks[j] PLE with Draft j!
            double draft_t0 = pr ? now_s() : 0.0;
            int cur_nd = 0;
            float cum_prob = 1.0f;
            const bool want_prob = mtp_adaptive.enabled;
            for (int j = 0; j < nd; ++j) {
                // Wave-16L: on the last draft p_max only feeds keep_draft (continue_next/cum_prob die with the
                // loop). TP=1 has no min_d override, so skip the softmax only where adaptive_mtp_step_decision
                // keeps unconditionally: d == 0 without tau_skip, or d > 0 without drop_tail. Same picks.
                const bool last_keep_only = (j + 1 == nd) &&
                    (j > 0 ? !mtp_adaptive.drop_tail : !(mtp_adaptive.tau_skip > 0.0f));
                const bool step_want_prob = want_prob && !last_keep_only;
                const size_t d2h_bytes = step_want_prob ? (3u * sizeof(uint32_t)) : sizeof(int32_t);
                const float* h_src = (j == 0) ? rk.d_last_h : rk.d_mtp_res_hc;
                run_mtp_layers_inline_rank0(ver_toks[j], h_src, saved_mtp_pos + j, step_want_prob, j);

                // While GPU executes Draft j (~0.53 ms), submit ver_toks[j] PLE (j >= 1) without blocking!
                if (j > 0 && use_uring_mtp) {
                    compute_ple_rows_suffix(pos0, ver_toks, j + 1, ple_rows_buf.data(), j);
                    const int row_lo = j * cfg.ple_n_heads;
                    const int row_hi = (j + 1) * cfg.ple_n_heads;
                    ple_uring.submit_range(this, ple_rows_buf.data(), row_lo, row_hi);
                    ple_done_tok = j;
                } else if (j > 0 && has_ple && defer_ple_to_l0 && ple_pool.n_bg > 0) {
                    if (ple_inflight) {
                        ple_pool.wait_async();
                        ple_inflight = false;
                    }
                    compute_ple_rows_suffix(pos0, ver_toks, j + 1, ple_rows_buf.data(), j);
                    const int row_lo = j * cfg.ple_n_heads;
                    const int row_hi = (j + 1) * cfg.ple_n_heads;
                    ple_async_ctx.set(this, ple_rows_buf.data(), row_lo, row_hi, /*do_prefetch=*/ple_pf_flag, ple_use_pread);
                    ple_pool.start_async(&ple_task_thunk, &ple_async_ctx, ple_pool.n_bg);
                    ple_done_tok = j;
                    ple_inflight = true;
                }

                uint32_t* dst_p = h_draft_prob.data();
                if (!pr && (allreduce.eventless_memcpy || devs[0].discard_events)) {
                    sycl::ext::oneapi::experimental::memcpy(q, dst_p, rk.d_draft_prob, d2h_bytes);
                    q.wait();
                } else {
                    sycl::event ev_d = q.memcpy(dst_p, rk.d_draft_prob, d2h_bytes);
                    sync_event_bounded(ev_d, allreduce.poll_us);
                    if (pr) pr->add_event("mtp_draft_d2h", std::move(ev_d), static_cast<double>(d2h_bytes), /*count_in_busy=*/false);
                }

                int32_t draft_tok = 0;
                std::memcpy(&draft_tok, dst_p + 0, sizeof(int32_t));
                if (step_want_prob) {
                    float local_se = 1.0f;
                    std::memcpy(&local_se, dst_p + 2, sizeof(float));
                    const float p_max = (local_se > 0.0f) ? (1.0f / local_se) : 0.0f;
                    const auto dec = adaptive_mtp_step_decision(mtp_adaptive, j, nd, p_max, cum_prob);
                    cum_prob = dec.new_cum_prob;
                    if (dec.keep_draft) {
                        ver_toks[j + 1] = draft_tok;
                        cur_nd = j + 1;
                    }
                    if (!dec.continue_next) break;
                } else {
                    ver_toks[j + 1] = draft_tok;
                    cur_nd = j + 1;
                }
            }
            if (pr) pr->add_host("mtp_draft", (now_s() - draft_t0) * 1e3);

            // 2. Verify M_ver_cur = 1 + cur_nd tokens in ONE batched trunk pass (InlineTokens8 -> zero H2D!)
            if (json_active()) cur_nd = prepare_json_verify_rank(0, json_plan, ver_toks, cur_nd);
            const int M_ver_cur = 1 + cur_nd;
            const size_t ple_bytes = has_ple ? (static_cast<size_t>(M_ver_cur) * ple_emb_dim * sizeof(float)) : 0u;
            double ver_t0 = pr ? now_s() : 0.0;

            auto finish_ple_uring_after_l0 = [&]() {
                if (!has_ple) return;
                double pt0 = pr ? now_s() : 0.0;
                if (ple_done_tok < cur_nd) {
                    compute_ple_rows_suffix(pos0, ver_toks, M_ver_cur, ple_rows_buf.data(), ple_done_tok + 1);
                    const int row_lo = (ple_done_tok + 1) * cfg.ple_n_heads;
                    const int row_hi = M_ver_cur * cfg.ple_n_heads;
                    ple_uring.submit_range(this, ple_rows_buf.data(), row_lo, row_hi);
                }
                ple_uring.finish_pending(this);
                if (!pr && (allreduce.eventless_memcpy || devs[0].discard_events) && n_trunk > 1) {
                    sycl::ext::oneapi::experimental::memcpy(q, rk.d_ple_emb, ple_host_buf.data(), ple_bytes);
                } else {
                    enqueue_upload_slot(0, ple_upload_evs[0], rk.d_ple_emb, ple_host_buf.data(), ple_bytes, &ple_ev_valid[0]);
                    if (pr) {
                        pr->add_host("ple_host_gather", (now_s() - pt0) * 1e3);
                        pr->add_event("ple_host_gather", ple_upload_evs[0], static_cast<double>(ple_bytes));
                    }
                }
            };

            // Start the remaining token now if the pool is free. Otherwise after_l0_hook
            // waits for the pending read and gathers the suffix before the first PLE layer.
            bool last_ple_async = false;
            bool defer_inflight_to_after_l0 = false;
            if (!use_uring_mtp && has_ple && defer_ple_to_l0 && ple_pool.n_bg > 0) {
                if (!ple_inflight || ple_pool.is_done()) {
                    if (ple_inflight) {
                        ple_pool.wait_async();
                        ple_inflight = false;
                    }
                    if (ple_done_tok < cur_nd) {
                        compute_ple_rows_suffix(pos0, ver_toks, M_ver_cur, ple_rows_buf.data(), ple_done_tok + 1);
                        const int row_lo = (ple_done_tok + 1) * cfg.ple_n_heads;
                        const int row_hi = M_ver_cur * cfg.ple_n_heads;
                        ple_async_ctx.set(this, ple_rows_buf.data(), row_lo, row_hi, /*do_prefetch=*/ple_pf_flag, ple_use_pread);
                        ple_pool.start_async(&ple_task_thunk, &ple_async_ctx, ple_pool.n_bg);
                        ple_inflight = true;
                    }
                    last_ple_async = true;
                } else {
                    defer_inflight_to_after_l0 = true;
                }
            }

            auto finish_ple_after_l0 = [&]() {
                if (!has_ple) return;
                double pt0 = pr ? now_s() : 0.0;
                if (ple_inflight) {
                    ple_pool.wait_async();
                    ple_inflight = false;
                }
                if (ple_done_tok < cur_nd) {
                    compute_ple_rows_suffix(pos0, ver_toks, M_ver_cur, ple_rows_buf.data(), ple_done_tok + 1);
                    const int row_lo = (ple_done_tok + 1) * cfg.ple_n_heads;
                    const int row_hi = M_ver_cur * cfg.ple_n_heads;
                    PLETaskCtx tc;
                    tc.set(this, ple_rows_buf.data(), row_lo, row_hi, /*do_prefetch=*/ple_pf_flag, ple_use_pread);
                    ple_pool.run_sync_parallel(&ple_task_thunk, &tc, ple_n_threads);
                }
                enqueue_upload_slot(0, ple_upload_evs[0], rk.d_ple_emb, ple_host_buf.data(), ple_bytes, &ple_ev_valid[0]);
                if (pr) {
                    pr->add_host("ple_host_gather", (now_s() - pt0) * 1e3);
                    pr->add_event("ple_host_gather", ple_upload_evs[0], static_cast<double>(ple_bytes));
                }
            };

            auto finish_ple_sync_fallback = [&]() {
                if (!has_ple) return;
                double pt0 = pr ? now_s() : 0.0;
                sync_upload_slot(0, ple_upload_evs[0], ple_ev_valid[0]);
                compute_ple_rows_window(pos0, ver_toks, M_ver_cur, ple_rows_buf.data());
                PLETaskCtx tc;
                tc.set(this, ple_rows_buf.data(), 0, M_ver_cur * cfg.ple_n_heads, /*do_prefetch=*/ple_pf_flag, ple_use_pread);
                ple_pool.run_sync_parallel(&ple_task_thunk, &tc, ple_n_threads);
                enqueue_upload_slot(0, ple_upload_evs[0], rk.d_ple_emb, ple_host_buf.data(), ple_bytes, &ple_ev_valid[0]);
                if (pr) {
                    pr->add_host("ple_host_gather", (now_s() - pt0) * 1e3);
                    pr->add_event("ple_host_gather", ple_upload_evs[0], static_cast<double>(ple_bytes));
                }
            };

            int32_t pred_toks[MAX_MTP_DRAFT + 1]{};
            float best_vals[MAX_MTP_DRAFT + 1]{};
            float draft_vals[MAX_MTP_DRAFT + 1]{};
            const bool relax = (delta > 0.0f) && (cur_nd > 0);
            {
                // Wave-8Y: the verify trunk + target argmax pick the kernel families M = 1 decode picks (as the
                // DFlash-2 verify does), so MTP = 1/2/3 reproduce MTP = 0 bit for bit. Drafting and the MTP
                // resync stay outside the scope.
                ::b70::VerifyScope vs;
                if (use_uring_mtp) {
                    run_trunk_layers_rank_impl(0, ver_toks, M_ver_cur, pos0, /*save_snaps=*/(cur_nd > 0),
                                               nullptr, /*ple_already_prefetched=*/true,
                                               /*async_ple_inflight=*/false, finish_ple_uring_after_l0);
                } else if (!has_ple || last_ple_async) {
                    run_trunk_layers_rank_impl(0, ver_toks, M_ver_cur, pos0, /*save_snaps=*/(cur_nd > 0),
                                               nullptr, /*ple_already_prefetched=*/true,
                                               /*async_ple_inflight=*/last_ple_async, []() noexcept {});
                    ple_inflight = false;
                } else if (defer_inflight_to_after_l0) {
                    run_trunk_layers_rank_impl(0, ver_toks, M_ver_cur, pos0, /*save_snaps=*/(cur_nd > 0),
                                               nullptr, /*ple_already_prefetched=*/true,
                                               /*async_ple_inflight=*/false, finish_ple_after_l0);
                } else if (defer_ple_to_l0) {
                    run_trunk_layers_rank_impl(0, ver_toks, M_ver_cur, pos0, /*save_snaps=*/(cur_nd > 0),
                                               nullptr, /*ple_already_prefetched=*/true,
                                               /*async_ple_inflight=*/false, finish_ple_sync_fallback);
                } else {
                    compute_ple_rows_window(pos0, ver_toks, M_ver_cur, ple_rows_buf.data());
                    run_trunk_layers_rank_impl(0, ver_toks, M_ver_cur, pos0, /*save_snaps=*/(cur_nd > 0),
                                               ple_rows_buf.data(), /*ple_already_prefetched=*/false,
                                               /*async_ple_inflight=*/false, []() noexcept {});
                }

                if (relax) {
                    run_lm_head_argmax_rank(0, /*use_mtp_res=*/false, 0, M_ver_cur, pred_toks, /*wide=*/false,
                                            ver_toks + 1, cur_nd, best_vals, draft_vals);
                } else if (use_sampler) {
                    TargetSampleReq sreq;
                    fill_verify_sample_req(sreq, 0, pos0, ver_toks, M_ver_cur, json_plan);
                    run_lm_head_argmax_rank(0, /*use_mtp_res=*/false, 0, M_ver_cur, pred_toks, /*wide=*/false,
                                            nullptr, 0, nullptr, nullptr, nullptr, &sreq);
                } else {
                    run_lm_head_argmax_rank(0, /*use_mtp_res=*/false, 0, M_ver_cur, pred_toks);
                }
            }
            if (has_ple) ple_ev_valid[0] = 0; // In-order queue synced at argmax -> Layer-0 PLE upload is guaranteed complete!
            if (pr) pr->add_host("mtp_verify", (now_s() - ver_t0) * 1e3);

            // 3. Deterministic target verification (delta == 0: exact greedy, 100% lossless bit-exact vs MTP=0!)
            int32_t emit[MAX_MTP_DRAFT + 1]{};
            const int k_accept = spec_accept(ver_toks, pred_toks, cur_nd, max_new, delta,
                                             relax ? best_vals : nullptr, relax ? draft_vals : nullptr,
                                             is_stop_tok, emit, &final_relaxed);
            if (json_active()) {
                for (int j = 0; j < k_accept; ++j) if (emit[j] < 0) throw sampler::JsonDeadEnd();
            }
            out_tokens.assign(emit, emit + k_accept);
            if (out_drafted) *out_drafted = cur_nd;
            if (out_accepted) *out_accepted = k_accept - 1;
            for (int j = 0; j < M_ver_cur; ++j) final_ver_toks[j] = ver_toks[j];
            final_k_accept = k_accept;

            // 4. Zero-copy commit/rollback + zero-H2D InlineTokens8 Layer-40 KV-only MTP resync!
            if (cur_nd > 0) {
                commit_or_rollback_recurrent_states_rank(0, M_ver_cur, k_accept);
            }
            {
                const float* last_src = rk.d_res_hc + static_cast<size_t>(k_accept - 1) * hc_dim;
                const size_t last_bytes = static_cast<size_t>(hc_dim) * sizeof(float);
                if (!pr && (allreduce.eventless_memcpy || devs[0].discard_events)) {
                    sycl::ext::oneapi::experimental::memcpy(q, rk.d_last_h, last_src, last_bytes);
                } else {
                    auto e = q.memcpy(rk.d_last_h, last_src, last_bytes);
                    if (pr) pr->add_event("mtp_snapshot_save", std::move(e), static_cast<double>(last_bytes) * 2.0);
                }
            }
            if (k_accept >= 2) {
                double rs_t0 = pr ? now_s() : 0.0;
                const int n_sync = k_accept - 1;
                run_mtp_layers_rank(0, ver_toks + 1, rk.d_res_hc, n_sync, pos0 + 1, /*compute_last_logit=*/false, nullptr);
                if (pr) pr->add_host("mtp_resync", (now_s() - rs_t0) * 1e3);
            }
        } else {
            // === Multi-Card TP=2 / TP=4 Speculative Pipeline ===
            // With B70_TP_LOCAL_MTP=1 (default): Replicated unsharded blk.40 (0 attn/moe AllReduces!) +
            // Vocab-sharded 80K mtp_lm_head (4x HBM BW!) + exact TP global Adaptive MTP + multi-draft
            // same-CCX lockless pread() PLE overlap + KV-only resync!
            const bool pre_dequant_ple = has_ple && defer_ple_to_l0;
            if (has_ple) {
                for (int r = 0; r < tp; ++r) {
                    sync_upload_slot(r, ple_upload_evs[r], ple_ev_valid[r]);
                }
            }

            allreduce.run_parallel([&](int r) {
                auto& q = devs[r].q;
                auto& rk = ranks[r];
                ProfAccum* pr = prof_for_rank(r);

                // 1. Draft up to nd tokens autoregressively with Layer-40 MTP at exact positions pos0 .. pos0 + nd - 1.
                // Overlap each already-known ver_toks[j]'s PLE slice inside Draft j!
                int32_t ver_toks[MAX_MTP_DRAFT + 1]{};
                ver_toks[0] = cur_tok;

                int32_t local_ple_stack[MAX_LOGIT_BATCH * 64];
                std::vector<int32_t> local_ple_vec;
                int32_t* local_ple_ptr = nullptr;
                if (has_ple) {
                    const int n_ple = M_ver * cfg.ple_n_heads;
                    if (n_ple <= static_cast<int>(sizeof(local_ple_stack) / sizeof(local_ple_stack[0]))) {
                        local_ple_ptr = local_ple_stack;
                    } else {
                        local_ple_vec.resize(static_cast<size_t>(n_ple));
                        local_ple_ptr = local_ple_vec.data();
                    }
                }

                double draft_t0 = pr ? now_s() : 0.0;
                int cur_nd = 0;
                int ple_done_tok = -1;
                float cum_prob = 1.0f;
                for (int j = 0; j < nd; ++j) {
                    const float* h_src = (j == 0) ? rk.d_last_h : rk.d_mtp_res_hc;
                    int32_t draft_tok = 0;
                    ArgmaxProbResult prob_res{};
                    const bool last_keep_only = (j + 1 == nd) && (!mtp_adaptive.drop_tail || j < mtp_drop_tail_min_d);
                    ArgmaxProbResult* prob_ptr = (mtp_adaptive.enabled && !last_keep_only) ? &prob_res : nullptr;
                    if (pre_dequant_ple) {
                        if (j == 0) {
                            run_mtp_layers_rank_impl(r, &ver_toks[0], h_src, 1, saved_mtp_pos,
                                                     /*compute_last_logit=*/true, &draft_tok, [&]() {
                                compute_ple_rows_window(pos0, ver_toks, 1, local_ple_ptr);
                                dequant_ple_slice_rank(r, local_ple_ptr, cfg.ple_n_heads, /*do_prefetch=*/ple_use_pread ? ple_fadvise : true, 0);
                            }, prob_ptr, false, j);
                        } else {
                            const int row_lo = j * cfg.ple_n_heads;
                            const int row_hi = (j + 1) * cfg.ple_n_heads;
                            run_mtp_layers_rank_impl(r, &ver_toks[j], h_src, 1, saved_mtp_pos + j,
                                                     /*compute_last_logit=*/true, &draft_tok, [&]() {
                                compute_ple_rows_window(pos0, ver_toks, j + 1, local_ple_ptr);
                                dequant_ple_slice_rank(r, local_ple_ptr, row_hi, /*do_prefetch=*/ple_use_pread ? ple_fadvise : true, row_lo);
                            }, prob_ptr, false, j);
                        }
                        ple_done_tok = j;
                    } else {
                        run_mtp_layers_rank_impl(r, &ver_toks[j], h_src, 1, saved_mtp_pos + j,
                                                 /*compute_last_logit=*/true, &draft_tok, []() noexcept {}, prob_ptr, false, j);
                    }
                    if (mtp_adaptive.enabled && !last_keep_only) {
                        auto dec = adaptive_mtp_step_decision(mtp_adaptive, j, nd, prob_res.p_max, cum_prob);
                        cum_prob = dec.new_cum_prob;
                        if (j + 1 < mtp_min_nd) {
                            dec.keep_draft = true;
                            dec.continue_next = (j + 1 < nd);
                        } else if (!dec.keep_draft && j < mtp_drop_tail_min_d) {
                            dec.keep_draft = true;
                        }
                        if (dec.keep_draft) {
                            ver_toks[j + 1] = draft_tok;
                            cur_nd = j + 1;
                        }
                        if (!dec.continue_next) break;
                    } else {
                        ver_toks[j + 1] = draft_tok;
                        cur_nd = j + 1;
                    }
                }
                if (pr) pr->add_host("mtp_draft", (now_s() - draft_t0) * 1e3);

                // 2. Verify all M_ver_cur = 1 + cur_nd tokens in ONE batched trunk forward pass
                if (json_active()) cur_nd = prepare_json_verify_rank(r, json_plan, ver_toks, cur_nd);
                const int M_ver_cur = 1 + cur_nd;
                double ver_t0 = pr ? now_s() : 0.0;
                const int ple_start_row = pre_dequant_ple ? (std::min(ple_done_tok + 1, M_ver_cur) * cfg.ple_n_heads) : 0;
                if (has_ple && (!pre_dequant_ple || ple_start_row < M_ver_cur * cfg.ple_n_heads)) {
                    compute_ple_rows_window(pos0, ver_toks, M_ver_cur, local_ple_ptr);
                }
                int32_t pred_toks[MAX_MTP_DRAFT + 1]{};
                float best_vals[MAX_MTP_DRAFT + 1]{};
                float draft_vals[MAX_MTP_DRAFT + 1]{};
                const bool relax = (delta > 0.0f) && (cur_nd > 0);
                {
                    // Wave-8Y: verify under VerifyScope on this rank's thread (M = 1 kernel families), as TP = 1.
                    ::b70::VerifyScope vs;
                    run_trunk_layers_rank(r, ver_toks, M_ver_cur, pos0, /*save_snaps=*/(cur_nd > 0),
                                          local_ple_ptr, /*ple_already_prefetched=*/false,
                                          /*async_ple_inflight=*/false, nullptr, nullptr, false,
                                          /*ple_row_start=*/ple_start_row);
                    if (relax) {
                        run_lm_head_argmax_rank(r, /*use_mtp_res=*/false, 0, M_ver_cur, pred_toks, /*wide=*/false,
                                                ver_toks + 1, cur_nd, best_vals, draft_vals);
                    } else if (use_sampler) {
                        TargetSampleReq sreq;
                        fill_verify_sample_req(sreq, r, pos0, ver_toks, M_ver_cur, json_plan);
                        run_lm_head_argmax_rank(r, /*use_mtp_res=*/false, 0, M_ver_cur, pred_toks, /*wide=*/false,
                                                nullptr, 0, nullptr, nullptr, nullptr, &sreq);
                    } else {
                        run_lm_head_argmax_rank(r, /*use_mtp_res=*/false, 0, M_ver_cur, pred_toks);
                    }
                }
                if (pr) pr->add_host("mtp_verify", (now_s() - ver_t0) * 1e3);

                // 3. Deterministic target verification on every rank (identical pred_toks, ver_toks & logits ->
                // identical k, 0 extra barrier!). delta == 0: exact greedy, emit == pred_toks.
                int32_t emit[MAX_MTP_DRAFT + 1]{};
                int n_relaxed = 0;
                const int k_accept = spec_accept(ver_toks, pred_toks, cur_nd, max_new, delta,
                                                 relax ? best_vals : nullptr, relax ? draft_vals : nullptr,
                                                 is_stop_tok, emit, &n_relaxed);
                if (json_active()) {
                    for (int j = 0; j < k_accept; ++j) {
                        if (emit[j] < 0) {
                            if (tp > 1) allreduce.barrier.abort();
                            throw sampler::JsonDeadEnd();
                        }
                    }
                }
                if (r == 0) {
                    out_tokens.assign(emit, emit + k_accept);
                    if (out_drafted) *out_drafted = cur_nd;
                    if (out_accepted) *out_accepted = k_accept - 1;
                    for (int j = 0; j < M_ver_cur; ++j) final_ver_toks[j] = ver_toks[j];
                    final_k_accept = k_accept;
                    final_relaxed = n_relaxed;
                }

                // 4. Zero-copy commit or rollback recurrent states & KV-only Layer-40 MTP sync (0 TP AllReduces!)
                if (cur_nd > 0) {
                    commit_or_rollback_recurrent_states_rank(r, M_ver_cur, k_accept);
                }
                const float* last_src = rk.d_res_hc + static_cast<size_t>(k_accept - 1) * hc_dim;
                const size_t last_bytes = static_cast<size_t>(hc_dim) * sizeof(float);
                if (pr || !allreduce.raw_l0_h2d_async(r, rk.d_last_h, last_src, last_bytes)) {
                    if (!pr && (allreduce.eventless_memcpy || devs[r].discard_events)) {
                        sycl::ext::oneapi::experimental::memcpy(q, rk.d_last_h, last_src, last_bytes);
                    } else {
                        auto e = q.memcpy(rk.d_last_h, last_src, last_bytes);
                        if (pr) pr->add_event("mtp_snapshot_save", std::move(e), 2.0 * last_bytes);
                    }
                }

                if (k_accept >= 2) {
                    double rs_t0 = pr ? now_s() : 0.0;
                    const int n_sync = k_accept - 1;
                    run_mtp_layers_rank(r, ver_toks + 1, rk.d_res_hc, n_sync, pos0 + 1, /*compute_last_logit=*/false, nullptr);
                    if (pr) pr->add_host("mtp_resync", (now_s() - rs_t0) * 1e3);
                }
            });
        }

        spec_relaxed_tot += final_relaxed;
        if (wide_mtp_loaded()) {
            slot_has_mtp_h[0] = true;
            slot_active_slab[0] = ranks[0].active_conv_slab;
            if (wide_dcgdn_on) slot_ssm_slab[0] = ranks[0].active_ssm_slab;
        }
        if (prompt_had_picture_) mrope_.plan_text(pos0);
        cur_pos = pos0 + final_k_accept;
        mtp_pos = cur_pos;
        slot_token_history[0].resize(static_cast<size_t>(cur_pos));
        for (int i = 0; i < final_k_accept; ++i) {
            slot_token_history[0][static_cast<size_t>(pos0 + i)] = final_ver_toks[i];
        }

        if (own_prof) {
            for (int r = 0; r < tp; ++r) devs[r].q.wait();
            active_prof->collect((now_s() - step_t0) * 1e3, static_cast<int>(out_tokens.size()));
            active_prof = nullptr;
        }
    }

private:
    // [phase][draft row][rank][TOPK] host record of every rank's top-16 (TP > 1 merge).
    size_t df2_cand_index(unsigned ph, int row, int r) const noexcept {
        const size_t rows_per_phase = static_cast<size_t>(df2 ? df2->num_slots : 1) * qdf2::MAX_DRAFT;
        return ((static_cast<size_t>(ph) * rows_per_phase + static_cast<size_t>(row)) * static_cast<size_t>(tp) +
                static_cast<size_t>(r)) * qdf2::TOPK;
    }

    static void merge_topk16_local(const qdf2::Cand* lists, int n_lists, qdf2::Cand* out) {
        std::array<qdf2::Cand, TP_MAX_RANKS * qdf2::TOPK> all;
        const auto end = std::copy_n(lists, n_lists * qdf2::TOPK, all.begin());
        std::partial_sort(all.begin(), all.begin() + qdf2::TOPK, end, qdf2::cand_better);
        std::copy_n(all.begin(), qdf2::TOPK, out);
    }

    // Each rank scores its vocab slice; rank zero walks the globally merged lattice.
    // Double buffering lets the subsequent collective start while peers finish reading a proposal.
    qdf2::WalkResult df2_propose_rank(int r, int slot, int pos, int32_t anchor,
                                     const qdf2::WalkParams& wp, unsigned phase) {
        auto& q = devs[r].q;
        auto* pr = prof_for_rank(r);
        const int n = wp.n_draft;
        {
            ::b70::DrafterScope ds;
            df2->forward_topk_rank(r, q, pos, anchor, n, ranks[r].tok_embd, df2_lm_slice(r, slot), pr, slot);
        }
        if (tp == 1) return df2->select_rank0(q, n, anchor, nullptr, wp, pr, slot, &allreduce);

        std::array<qdf2::Cand, qdf2::MAX_DRAFT * qdf2::TOPK> local{};
        df2->read_topk_rank(r, q, n, local.data(), pr, slot, &allreduce);
        for (int i = 0; i < n; ++i)
            std::copy_n(local.data() + i * qdf2::TOPK, qdf2::TOPK,
                        df2_host_cands.data() + df2_cand_index(phase, i, r));
        allreduce.barrier.arrive("Qwen4 DFlash-2: peer aborted before the top-16 merge");
        auto merge_rows = [&](int begin, int end) {
            for (int i = begin; i < end; ++i)
                merge_topk16_local(df2_host_cands.data() + df2_cand_index(phase, i, 0), tp,
                                   local.data() + i * qdf2::TOPK);
        };
        if (df2->has_fast_host_select(n) && n > 1) {
            const int begin = r * (n / tp) + std::min(r, n % tp);
            const int end = begin + n / tp + (r < n % tp);
            if (begin < end) {
                // Each row depends on its predecessor's IDs. Merge the boundary row locally
                // so the workers can start scoring without a second merge rendezvous.
                merge_rows(std::max(0, begin - 1), end);
                df2->host_selector_scores_rows(begin, end, anchor, local.data());
            }
            allreduce.barrier.arrive("Qwen4 DFlash-2: peer aborted during host selection");
            if (r == 0) df2_host_walk[phase] = df2->walk_host_selector(wp);
        } else if (r == 0) {
            merge_rows(0, n);
            df2_host_walk[phase] = df2->select_rank0(q, n, anchor, local.data(), wp, pr, slot);
        }
        allreduce.barrier.arrive("Qwen4 DFlash-2: peer aborted before the draft broadcast");
        return df2_host_walk[phase];
    }

    struct WideDf2BatchItem {
        int b_idx = 0;
        int slot = 0;
        int pos = 0;
        int32_t anchor = 0;
        int budget = 0;
    };

    void wide_df2_draft_batch(const WideDf2BatchItem* items, int n_act,
                              std::array<std::array<int32_t, qdf2::MAX_DRAFT>, MAX_WIDE_MTP_SLOTS>& draft_buf,
                              int* depths) {
        std::array<qdf2::BatchSlotDesc, MAX_WIDE_MTP_SLOTS> descs{};
        std::array<qdf2::WalkParams, MAX_WIDE_MTP_SLOTS> wps{};
        int n_tot = 0;
        for (int j = 0; j < n_act; ++j) {
            const auto& it = items[j];
            const int n = std::min({it.budget, spec_max, df2_adaptive ? df2_adapt_depth(it.slot) : spec_max});
            df2_shortlist_scan(it.anchor, it.slot);
            descs[j] = {it.slot, it.pos, it.anchor, n};
            wps[j] = {n, 0, df2_pmin, 1.0f, cfg.vocab_size};
            n_tot += n;
        }
        const unsigned phase = df2_phase++ & 1u;
        allreduce.run_parallel([&](int r) {
            auto& q = devs[r].q;
            auto* pr = prof_for_rank(r);
            std::array<qdf2::Qwen4DFlash2::LmSlice, MAX_WIDE_MTP_SLOTS> lms{};
            for (int j = 0; j < n_act; ++j) lms[j] = df2_lm_slice(r, descs[j].slot);
            {
                ::b70::DrafterScope ds;
                df2->forward_topk_batch_rank(r, q, descs.data(), n_act, ranks[r].tok_embd, lms.data(), pr,
                                             quality_mode != QualityMode::Lossless);
            }
            if (tp == 1) {
                std::array<qdf2::WalkResult, MAX_WIDE_MTP_SLOTS> wrs{};
                df2->select_batch_rank0(q, descs.data(), n_act, nullptr, wps.data(), wrs.data(), pr);
                for (int j = 0; j < n_act; ++j) {
                    const auto& wr = wrs[j];
                    if (wr.n_out < 0 || wr.n_out > descs[j].n)
                        throw std::logic_error("invalid batched wide DFlash-2 chain");
                    depths[items[j].b_idx] = wr.n_out;
                    std::copy_n(wr.draft, wr.n_out, draft_buf[items[j].b_idx].data());
                }
                return;
            }
            std::array<qdf2::Cand, MAX_WIDE_MTP_SLOTS * qdf2::MAX_DRAFT * qdf2::TOPK> local{};
            df2->read_topk_batch_rank(r, q, n_tot, local.data(), pr);
            for (int i = 0; i < n_tot; ++i)
                std::copy_n(local.data() + i * qdf2::TOPK, qdf2::TOPK,
                            df2_host_cands.data() + df2_cand_index(phase, i, r));
            allreduce.barrier.arrive("Qwen4 DFlash-2: peer aborted before the batched top-16 merge");
            if (r == 0) {
                for (int i = 0; i < n_tot; ++i)
                    qdf2::merge_topk16(df2_host_cands.data() + df2_cand_index(phase, i, 0), tp,
                                       local.data() + i * qdf2::TOPK);
                df2->select_batch_rank0(q, descs.data(), n_act, local.data(), wps.data(),
                                        df2_host_batch_walk[phase].data(), pr);
                for (int j = 0; j < n_act; ++j) {
                    const auto& wr = df2_host_batch_walk[phase][j];
                    if (wr.n_out < 0 || wr.n_out > descs[j].n)
                        throw std::logic_error("invalid batched wide DFlash-2 chain");
                    depths[items[j].b_idx] = wr.n_out;
                    std::copy_n(wr.draft, wr.n_out, draft_buf[items[j].b_idx].data());
                }
            }
        });
    }

    int wide_df2_draft(int slot, int pos, int32_t anchor, int budget, int32_t* drafts) {
        const int n = std::min({budget, spec_max, df2_adaptive ? df2_adapt_depth(slot) : spec_max});
        df2_shortlist_scan(anchor, slot);
        const qdf2::WalkParams wp{n, 0, df2_pmin, 1.0f, cfg.vocab_size};
        const unsigned phase = df2_phase++ & 1u;
        int count = 0;
        // Finish each chain before the next slot reuses the drafter scratch.
        allreduce.run_parallel([&](int r) {
            const auto wr = df2_propose_rank(r, slot, pos, anchor, wp, phase);
            if (r == 0) {
                if (wr.n_out < 0 || wr.n_out > n) throw std::logic_error("invalid wide DFlash-2 chain");
                count = wr.n_out;
                std::copy_n(wr.draft, count, drafts);
            }
        });
        return count;
    }

    // Wave-8C / Wave-20E adaptive depth from the accepted-drafts EWMA (thresholds sit between integer means).
    int df2_adapt_depth(int slot = 0, bool for_tree = false) const noexcept {
        const float e = df2_slots[slot].acc_ewma;
        if (e < 0.85f) return 2;
        if (!for_tree || !df2_tree_adapt) {
            if (e < 1.55f) return 3;
            if (e < 2.35f) return 4;
            if (e < 3.15f) return 5;
            return spec_max;
        }
        const bool fast_tp = df2_fast_adapt && tp > 1;
        if (e < (fast_tp ? 1.75f : 1.45f)) return 3;
        if (tp == 1 && cfg.is_xebit4_hf) {
            // Skip M=5 where possible: M=6 reaches the Wave-8G grouped XeBit4 path.
            const float thr7 = df2_tree_e7 > 0.0f ? df2_tree_e7 : 2.15f;
            if (e < thr7) return std::min(5, spec_max);
            return spec_max;
        }
        const float def_e5 = fast_tp ? 1.95f : (tp > 1 ? 1.75f : 1.95f);
        const float def_e7 = fast_tp ? 2.45f : (tp > 1 ? 2.05f : 2.45f);
        const float thr5 = df2_tree_e5 > 0.0f ? df2_tree_e5 : def_e5;
        const float thr7 = std::max(thr5, df2_tree_e7 > 0.0f ? df2_tree_e7 : def_e7);
        if (e < thr5) return std::min(4, spec_max);
        if (e < thr7) return std::min(5, spec_max);
        return spec_max;
    }

    // Wave-8I: slot_depth >= 0 (a DDTree step) counts the per-depth slot stats over the tree's depth, not its node count.
    void df2_count_step(int drafted, int emitted, int slot_depth = -1) noexcept {
        ++df2_tot_steps;
        df2_tot_drafted += drafted;
        df2_tot_accepted += emitted - 1;
        df2_tot_emitted += emitted;
        ++df2_steps;
        df2_drafted += drafted;
        df2_accepted += std::max(0, emitted - 1);
        df2_emitted += emitted;
        const int slots_n = (slot_depth >= 0) ? slot_depth : drafted;
        for (int s = 0; s < slots_n && s < qdf2::MAX_DRAFT; ++s) {
            ++df2_slot_drafted[static_cast<size_t>(s)];
            if (s < emitted - 1) ++df2_slot_accepted[static_cast<size_t>(s)];
        }
    }

    // Per-request acceptance line on stderr (--serve or B70_DF2_STATS=1); called by reset() and the destructor.
    void df2_finish_request_stats() noexcept {
        if (!df2 || df2_steps <= 0) return;
        if (df2_stats) {
            char slots[160];
            int off = 0;
            for (int s = 0; s < qdf2::MAX_DRAFT && off < static_cast<int>(sizeof(slots)); ++s) {
                const long long d = df2_slot_drafted[static_cast<size_t>(s)];
                const double a = (d > 0) ? static_cast<double>(df2_slot_accepted[static_cast<size_t>(s)]) / static_cast<double>(d) : 0.0;
                const int w = std::snprintf(slots + off, sizeof(slots) - static_cast<size_t>(off), "%s%.2f", s ? "," : "", a);
                if (w < 0) break;
                off += w;
            }
            // Wave-8E: speed-mode suffix only when a lossy lever is active (the lossless line is unchanged).
            char speed_sfx[96] = "";
            if (speed_topk > 0 || speed_delta > 0.0f || df2_relaxed > 0) {
                std::snprintf(speed_sfx, sizeof(speed_sfx), " | speed topk=%d delta=%.3f relaxed=%lld",
                              moe_top_k(), static_cast<double>(speed_delta), df2_relaxed);
            }
            // Wave-8G: the counters above cover every step (DFlash-2 and lookup drafted); this suffix is the
            // lookup-drafted subset (DFlash-2 alone = totals minus lookup).
            char lk_sfx[192] = "";
            if ((wide_slots == 1 && lookup.enabled()) || lk_steps > 0) {
                const long long ses_d = lk_tot_drafted + lk_drafted;
                std::snprintf(lk_sfx, sizeof(lk_sfx),
                              " | lookup n=%d steps=%lld drafted=%lld accepted=%lld accept=%.3f yield=%.2f/df2 %.2f "
                              "session steps=%lld accept=%.3f",
                              lookup.n(), lk_steps, lk_drafted, lk_accepted,
                              (lk_drafted > 0) ? static_cast<double>(lk_accepted) / static_cast<double>(lk_drafted) : 0.0,
                              static_cast<double>(lk_yield), static_cast<double>(df2_slots[0].yield), lk_tot_steps + lk_steps,
                              (ses_d > 0) ? static_cast<double>(lk_tot_accepted + lk_accepted) / static_cast<double>(ses_d)
                                          : 0.0);
            }
            // Wave-8H: drafter passes on the draft shortlist vs. widened to the full head (shortlist on only).
            char sl_sfx[96] = "";
            if (df2_sl.on()) {
                std::snprintf(sl_sfx, sizeof(sl_sfx), " | shortlist=%d+%d passes=%lld widened_passes=%lld",
                              df2_sl.prefix_n, df2_sl.tail_n, df2_sl_steps, df2_sl_wide_steps);
            } else if (df2_mtp_widenable()) {
                std::snprintf(sl_sfx, sizeof(sl_sfx), " | mtp_shortlist passes=%lld widened_passes=%lld",
                              df2_sl_steps, df2_sl_wide_steps);
            }
            // Wave-8I: DDTree steps (branching trees verified), steps won off the first-child chain, avg tree nodes.
            char tree_sfx[160] = "";
            if (ddtree_on || df2_tree_steps > 0) {
                std::snprintf(tree_sfx, sizeof(tree_sfx),
                              " | ddtree tree_steps=%lld tree_branch_wins=%lld avg_nodes=%.2f session tree_steps=%lld "
                              "tree_branch_wins=%lld",
                              df2_tree_steps, df2_tree_branch_wins,
                              (df2_tree_steps > 0) ? static_cast<double>(df2_tree_nodes) / static_cast<double>(df2_tree_steps)
                                                   : 0.0,
                              df2_tot_tree_steps + df2_tree_steps, df2_tot_tree_branch_wins + df2_tree_branch_wins);
            }
            std::fprintf(stderr,
                         "[b70_engine] DFlash-2 %s: steps=%lld drafted=%lld accepted=%lld emitted=%lld AL=%.3f "
                         "accept=%.3f avg_drafted=%.3f slot_accept=[%s] | session steps=%lld AL=%.3f%s%s%s%s\n",
                         wide_slots == 1 ? "request" : "wide interval", df2_steps, df2_drafted, df2_accepted, df2_emitted,
                         static_cast<double>(df2_emitted) / static_cast<double>(df2_steps),
                         (df2_drafted > 0) ? static_cast<double>(df2_accepted) / static_cast<double>(df2_drafted) : 0.0,
                         static_cast<double>(df2_drafted) / static_cast<double>(df2_steps),
                         slots, df2_tot_steps,
                         static_cast<double>(df2_tot_emitted) / static_cast<double>(df2_tot_steps), speed_sfx, lk_sfx,
                         sl_sfx, tree_sfx);
            std::fflush(stderr);
        }
        df2_tot_tree_steps += df2_tree_steps;
        df2_tot_tree_branch_wins += df2_tree_branch_wins;
        df2_tree_steps = df2_tree_branch_wins = df2_tree_nodes = 0;
        lk_tot_steps += lk_steps;
        lk_tot_drafted += lk_drafted;
        lk_tot_accepted += lk_accepted;
        lk_steps = lk_drafted = lk_accepted = 0;
        df2_relaxed = 0;
        df2_steps = df2_drafted = df2_accepted = df2_emitted = 0;
        df2_sl_steps = df2_sl_wide_steps = 0;
        df2_slot_drafted.fill(0);
        df2_slot_accepted.fill(0);
    }

    // Wave-8B DFlash-2 speculative step (TP = 1/2/4):
    //   1. draft: drafter block at P0 = cur_pos (anchor cur_tok + n mask slots) -> per-rank top-16 of the target LM
    //      head -> host merge (TP > 1) -> rank-0 selector score + lattice walk -> nd <= n drafts, broadcast via host;
    //   2. verify M = 1 + nd rows under VerifyScope (kernel families of M = 1, DC-GDN keeps S_0 untouched);
    //   3. acceptance (identical on every rank): exact greedy; Wave-8E speed mode (speed_delta > 0) also accepts a
    //      draft whose target logit is within speed_delta of the target argmax (spec_accept, dispatch_m.hpp);
    //   4. commit/rollback recurrent state, then the deferred drafter-context inject of the k committed rows.
    // Wave-8G: when the prompt-lookup index proposes >= 2 drafts and its yield keeps up (qdf2::lookup_wins), step 1
    // is replaced by those host tokens (no drafter pass, no top-16 merge, no walk); steps 2-4 are unchanged, and
    // the inject still runs so the drafter's K/V ring stays continuous for the next DFlash-2 step.
    void decode_step_dflash(int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens,
                            int* out_drafted, int* out_accepted, const std::vector<int32_t>* stop_ids) {
        int n_req = std::min(spec_max, std::min(max_new - 1, max_ctx - cur_pos - 1));
        if (kpool > 0 && top_k > 0) {
            const int n_top_pool = (top_k + kpool - 1) / kpool;
            const int first_sparse_pos = (n_top_pool + 1) * kpool - 1;
            if (cur_pos < first_sparse_pos && cur_pos + n_req >= first_sparse_pos) {
                n_req = std::min(n_req, first_sparse_pos - 1 - cur_pos);
            }
        }
        // Wave-8G: lookup drafts cost no drafter pass, so they keep the full (bounded) depth.
        const int n_req_full = std::min(n_req, qdf2::MAX_DRAFT);
        // Wave-8C adaptive depth: decided here on the host, before the rank threads start.
        const bool tree_elig = ddtree_on && !prompt_had_picture_ &&
                               slot_token_history[0].size() >= static_cast<size_t>(cur_pos);
        if (df2_adaptive) n_req = std::min(n_req, df2_adapt_depth(0, tree_elig));
        const int df2_need_lo = std::max(0, cur_pos - qdf2::WIN + 1);
        if (n_req <= 0 || cur_pos <= 0 || df2_slots[0].valid_from > df2_need_lo) {
            if (out_drafted) *out_drafted = 0;
            if (out_accepted) *out_accepted = 0;
            out_tokens.assign(1, forward_chunk(&cur_tok, 1, true));
            df2_count_step(0, 1);
            // Wave-8G: keep a pending shadow proposal aligned with the committed stream.
            const int shadow_score = lk_shadow.feed(out_tokens.data(), 1);
            if (shadow_score >= 0) lk_yield = qdf2::lookup_ewma(lk_yield, static_cast<float>(shadow_score));
            return;
        }

        const bool own_prof = prof_on && (active_prof == nullptr);
        double step_t0 = 0.0;
        if (own_prof) {
            active_prof = &prof_decode;
            step_t0 = now_s();
        }

        const int pos0 = cur_pos;
        const unsigned ph = df2_phase & 1u;
        df2_phase ^= 1u;
        qdf2::WalkParams wp{n_req, 0, df2_pmin, 1.0f, cfg.vocab_size};

        auto is_stop_tok = [&](int32_t id) -> bool {
            if (stop_ids) {
                for (int32_t s : *stop_ids) if (s == id) return true;
                return false;
            }
            return (cfg.eos_id >= 0 && id == cfg.eos_id) || (cfg.eot_id >= 0 && id == cfg.eot_id);
        };

        if (has_ple) {
            for (int r = 0; r < tp; ++r) sync_upload_slot(r, ple_upload_evs[r], ple_ev_valid[r]);
        }

        // Wave-8C/9O TP>=1 PLE overlap (B70_DF2_PLE_URING=1 default): the anchor's PLE rows (cur_tok at pos0)
        // do not depend on the draft, so their io_uring reads are submitted here and run during the draft.
        // Rank 0 submits rows 1..nd as soon as the walk returns. All ranks synchronize
        // and upload before the first PLE layer. The rows and dequantisation bits are unchanged.
        static const bool df2_ple_uring_on = env_flag("B70_DF2_PLE_URING", true);
        const bool defer_ple_to_l0 = can_defer_ple_to_l0();
        const bool use_uring_df2 = df2_ple_uring_on && defer_ple_to_l0 && ple_uring.enabled && !ple_vram_on;
        // Wave-8G prompt lookup, on the host before any GPU work. slot_token_history[0] holds positions
        // 0 .. pos0 - 1 here and cur_tok sits at pos0, so the query n-gram is hist[pos0 - (n - 1) .. pos0 - 1] +
        // cur_tok and the proposal is the history that followed its latest earlier occurrence.
        int32_t lk_toks[MV_MAX]{};   // [cur_tok, lookup drafts...]
        lk_toks[0] = cur_tok;
        int lk_nd = 0;
        double lk_ms = 0.0;
        // Neither selection nor shadow scoring can use fewer than kLookupMinLen guesses.
        // If a later step has room, propose() catches up from the same committed history.
        if (n_req_full >= qdf2::kLookupMinLen && lookup.enabled() &&
            slot_token_history[0].size() == static_cast<size_t>(pos0)) {
            const double lt0 = prof_on ? now_s() : 0.0;
            lk_nd = lookup.propose(slot_token_history[0].data(), pos0, cur_tok, n_req_full, lk_toks + 1);
            if (prof_on) lk_ms = (now_s() - lt0) * 1e3;
        }
        const bool use_lookup = qdf2::lookup_wins(lk_nd, lk_yield, df2_slots[0].yield);
        if (!use_lookup && lk_nd >= qdf2::kLookupMinLen && !lk_shadow.active()) lk_shadow.start(lk_toks + 1, lk_nd);
        // Wave-8H: decide the draft head on the host before the rank threads start (the prompt rows reach
        // slot_token_history[0] through forward_chunk, so the first scan covers the whole prefill).
        // Wave-8I: the MTP draft shortlist widens the same way (membership table).
        if (!use_lookup) df2_shortlist_scan(cur_tok);
        // Wave-8I DDTree: the walk builds a best-first draft tree within the adaptive n_req budget (up to n_req
        // drafted nodes, depth <= n_req) so low-acceptance prose keeps its lean M = 1 + n_req verify cost while
        // high-acceptance code/maths/CJK scale up to full 7-node trees. Needs the full committed history for PLE.
        // Image sequences use chain verification. DDTree has its own depth-indexed block pool.
        const bool tree_walk = tree_elig && !use_lookup;
        if (tree_walk) {
            wp.use_tree = true;
            wp.tree_temp = ddtree_temp;
            wp.tree_cut = ddtree_cut;
            wp.tree_nodes = n_req;
        }

        PleUringGuard uring_guard{ple_uring, false};
        if (use_uring_df2) {
            uring_guard.armed = true;
            if (use_lookup) {
                // The whole verify block is known now: submit all 1 + lk_nd rows once (anchor included).
                compute_ple_rows_window(pos0, lk_toks, 1 + lk_nd, ple_rows_buf.data());
                ple_uring.submit_range(this, ple_rows_buf.data(), 0, (1 + lk_nd) * cfg.ple_n_heads);
            } else {
                const int32_t anchor_tok = cur_tok;
                compute_ple_rows_window(pos0, &anchor_tok, 1, ple_rows_buf.data());
                ple_uring.submit_range(this, ple_rows_buf.data(), 0, cfg.ple_n_heads);
            }
        }

        int32_t final_ver[MV_MAX]{};
        int32_t final_emit[MV_MAX]{};
        int32_t final_path[MV_MAX]{};
        int final_k = 1;
        int final_nd = 0;
        int final_relaxed = 0;
        int final_depth = 0;
        bool final_tree = false;
        const bool use_sampler = logits_selection_active();
        const float delta = (use_sampler || prompt_had_picture_) ? 0.0f : speed_delta;
        std::optional<JsonVerifyPlan> json_plan;

        allreduce.run_parallel([&](int r) {
            auto& q = devs[r].q;
            auto& rk = ranks[r];
            ProfAccum* pr = prof_for_rank(r);

            // 1. Draft (never under VerifyScope). DrafterScope: only the drafter may take the
            //    B70_DF2_ESIMD_M8 M=5..8 ESIMD GEMV path.
            const double draft_t0 = pr ? now_s() : 0.0;
            int32_t ver_toks[MV_MAX]{};
            ver_toks[0] = cur_tok;
            int nd = 0;
            qdf2::DdTreeMeta tmeta{};   // is_tree == false: the chain path (unchanged)
            if (use_lookup) {
                // Wave-8G: host lookup tokens, identical on every rank (no drafter pass, no merge barriers).
                nd = lk_nd;
                for (int s = 0; s < nd; ++s) ver_toks[s + 1] = lk_toks[s + 1];
            } else {
                const auto wr = df2_propose_rank(r, 0, pos0, cur_tok, wp, ph);
                nd = wr.n_out;
                std::copy_n(wr.draft, nd, ver_toks + 1);
                tmeta = wr;
            }
            // Wave-8I: a branching tree verifies its nodes in DFS pre-order (row i = node i); a chain-shaped walk
            // result (is_tree == false) takes the unchanged chain path.
            const bool is_tree = tree_walk && tmeta.is_tree && nd > 0;
            if (nd < 0 || nd > (use_lookup ? n_req_full : n_req))
                throw std::logic_error("Qwen4 DFlash-2: invalid draft count");
            if (json_active())
                nd = prepare_json_verify_rank(r, json_plan, ver_toks, nd, is_tree ? &tmeta : nullptr);
            DdTreePlan tplan{};
            int tdepth = nd;
            if (is_tree) {
                tplan = ddtree_pack(tmeta.parent, tmeta.depth, tmeta.anc_mask, tmeta.gdn_save_slot,
                                    tmeta.gdn_restore_slot, 1 + nd, qdf2::ddtree_first_leaf(tmeta, 1 + nd));
                tdepth = 0;
                for (int i = 1; i <= nd; ++i) tdepth = std::max(tdepth, static_cast<int>(tmeta.depth[i]));
                if (tdepth > n_req) throw std::logic_error("Qwen4 DFlash-2: DDTree deeper than the drafter lattice");
            }
            if (pr) {
                if (use_lookup) pr->add_host("lk_draft", (now_s() - draft_t0) * 1e3 + (r == 0 ? lk_ms : 0.0));
                else pr->add_host("df2_draft", (now_s() - draft_t0) * 1e3);
            }

            // 2. Verify M = 1 + nd rows in one trunk pass under the batch-invariance guard.
            const int M = 1 + nd;
            const double ver_t0 = pr ? now_s() : 0.0;
            int32_t local_ple_stack[MAX_LOGIT_BATCH * 64];
            std::vector<int32_t> local_ple_vec;
            int32_t* ple_ptr = nullptr;
            if (has_ple && !use_uring_df2) {
                const int n_ple = M * cfg.ple_n_heads;
                if (n_ple <= static_cast<int>(sizeof(local_ple_stack) / sizeof(local_ple_stack[0]))) {
                    ple_ptr = local_ple_stack;
                } else {
                    local_ple_vec.resize(static_cast<size_t>(n_ple));
                    ple_ptr = local_ple_vec.data();
                }
                if (is_tree) compute_ple_rows_tree(pos0, ver_toks, tmeta, M, ple_ptr);
                else compute_ple_rows_window(pos0, ver_toks, M, ple_ptr);
            }
            static const bool defer_ple_submit = env_flag("B70_DF2_DEFER_PLE_SUBMIT", true);
            const bool submit_suffix = use_uring_df2 && r == 0 && nd > 0 && !use_lookup;
            auto submit_draft_ple = [&]() {
                if (is_tree) compute_ple_rows_tree(pos0, ver_toks, tmeta, M, ple_rows_buf.data());
                else compute_ple_rows_window(pos0, ver_toks, M, ple_rows_buf.data());
                ple_uring.submit_range(this, ple_rows_buf.data(), cfg.ple_n_heads, M * cfg.ple_n_heads);
            };
            if (submit_suffix && !defer_ple_submit) submit_draft_ple();
            int32_t pred[MV_MAX]{};
            float best_vals[MV_MAX]{};
            float draft_vals[MV_MAX]{};
            {
                ::b70::VerifyScope vs;
                // Wave-8I: the trunk's tree kernels read rk.tree while tree_active is set (cleared on every exit).
                struct TreeVerifyGuard {
                    RankState& rs;
                    TreeVerifyGuard(RankState& x, bool on, const DdTreePlan& t) noexcept : rs(x) {
                        rs.tree_active = on;
                        rs.tree = on ? t : DdTreePlan{};
                    }
                    ~TreeVerifyGuard() noexcept {
                        rs.tree_active = false;
                        rs.tree = DdTreePlan{};
                    }
                    TreeVerifyGuard(const TreeVerifyGuard&) = delete;
                    TreeVerifyGuard& operator=(const TreeVerifyGuard&) = delete;
                } tree_guard(rk, is_tree, tplan);
                if (use_uring_df2) {
                    const size_t ple_bytes = static_cast<size_t>(M) * ple_emb_dim * sizeof(float);
                    auto finish_ple_uring_l0 = [&]() {
                        if (tp > 1) ple_uring.finish_pending(this);
                        else finish_tp1_uring_ple_l0(ple_bytes, true);
                    };
                    // A drafted suffix implies save_snaps, so verify stays flat. Rank 0
                    // submits before its PLE finish hook; peers upload after the gather barrier.
                    run_trunk_layers_rank_impl(r, ver_toks, M, pos0, /*save_snaps=*/(nd > 0),
                                               nullptr, /*ple_already_prefetched=*/true,
                                               /*async_ple_inflight=*/false, finish_ple_uring_l0,
                                               nullptr, nullptr, false, 0, false, /*retain_ple_upload=*/false,
                                               [&] { if (defer_ple_submit && submit_suffix) submit_draft_ple(); });
                } else {
                    run_trunk_layers_rank(r, ver_toks, M, pos0, /*save_snaps=*/(nd > 0), ple_ptr,
                                          /*ple_already_prefetched=*/false, /*async_ple_inflight=*/false);
                }
                if (delta > 0.0f && nd > 0) {
                    run_lm_head_argmax_rank(r, /*use_mtp_res=*/false, 0, M, pred, /*wide=*/false,
                                            ver_toks + 1, nd, best_vals, draft_vals, is_tree ? &tplan : nullptr);
                } else if (use_sampler) {
                    TargetSampleReq sreq;
                    fill_verify_sample_req(sreq, r, pos0, ver_toks, M, json_plan, is_tree ? &tplan : nullptr);
                    run_lm_head_argmax_rank(r, /*use_mtp_res=*/false, 0, M, pred, /*wide=*/false,
                                            nullptr, 0, nullptr, nullptr, nullptr, &sreq);
                } else {
                    run_lm_head_argmax_rank(r, /*use_mtp_res=*/false, 0, M, pred);
                }
            }
            if (has_ple && devs[r].q.is_in_order()) ple_ev_valid[r] = 0;  // queue synced at the argmax read-back
            if (pr) pr->add_host("df2_verify", (now_s() - ver_t0) * 1e3);

            // 3. Acceptance (identical inputs on every rank -> identical k). delta == 0: exact greedy, emit == pred.
            int32_t emit[MV_MAX]{};
            int32_t path[MV_MAX]{};
            int n_relaxed = 0;
            int k = 1;
            if (is_tree) {
                // Detach invalid and post-stop edges only from the host walk.
                // Keep tplan and physical row numbers intact for KV/GDN rollback.
                if (json_plan) {
                    for (int i = 1; i < M; ++i)
                        if (!json_plan->valid[i]) tmeta.parent[i] = -1;
                }
                // Wave-8I tree walk: from the root, follow the child whose token is the target argmax of its parent
                // (speed mode: the relaxed child with the best draft logit); path = the accepted nodes.
                k = qdf2::tree_accept(ver_toks, pred, tmeta, M, max_new, delta,
                                      (delta > 0.0f) ? best_vals : nullptr, (delta > 0.0f) ? draft_vals : nullptr,
                                      is_stop_tok, emit, path, &n_relaxed);
            } else {
                k = spec_accept(ver_toks, pred, nd, max_new, delta,
                                (delta > 0.0f && nd > 0) ? best_vals : nullptr,
                                (delta > 0.0f && nd > 0) ? draft_vals : nullptr,
                                is_stop_tok, emit, &n_relaxed);
                for (int j = 0; j < k; ++j) path[j] = j;
            }
            if (json_active()) {
                for (int j = 0; j < k; ++j) {
                    if (emit[j] < 0) {
                        if (tp > 1) allreduce.barrier.abort();
                        throw sampler::JsonDeadEnd();
                    }
                }
            }

            // 4. Commit / roll back, then inject the k committed rows into the drafter context.
            if (is_tree) {
                const uint32_t path4 = ddtree_pack_path(path, k);
                commit_tree_rank(r, M, k, path4, pos0, tplan.final_row);
                if (!ddtree_path_identity(path4, k)) {
                    // Drafter taps of the accepted nodes -> rows 0 .. k - 1 (the inject reads rows in position order).
                    ScopedProfSink _(pr, "ddtree_commit", 0.0);
                    launch_ddtree_compact_rows<float>(q, df2->rb[r].fcat, nullptr, static_cast<size_t>(qdf2::FCAT),
                                                      0, 0, path4, k);
                }
            } else if (nd > 0) {
                commit_or_rollback_recurrent_states_rank(r, M, k);
            }
            df2->inject_rows_rank(r, q, pos0, 0, k, pr, 0);

            if (r == 0) {
                for (int j = 0; j < M; ++j) final_ver[j] = ver_toks[j];
                for (int j = 0; j < k; ++j) final_emit[j] = emit[j];
                for (int j = 0; j < k; ++j) final_path[j] = path[j];
                final_k = k;
                final_nd = nd;
                final_relaxed = n_relaxed;
                final_tree = is_tree;
                final_depth = tdepth;
            }
        });
        uring_guard.disarm();

        // Emitted tokens: accepted drafts (their state is committed) + the exact target argmax of row k - 1.
        // ver_toks[0..k-1] = [cur_tok, emit[0], ..., emit[k-2]] is what the history records below.
        out_tokens.assign(final_emit, final_emit + final_k);
        spec_relaxed_tot += final_relaxed;
        df2_relaxed += final_relaxed;
        if (out_drafted) *out_drafted = final_nd;
        if (out_accepted) *out_accepted = final_k - 1;
        df2_count_step(final_nd, final_k, final_tree ? final_depth : -1);
        if (final_tree) {
            ++df2_tree_steps;
            df2_tree_nodes += final_nd;
            for (int j = 0; j < final_k; ++j) {
                if (final_path[j] != j) {
                    ++df2_tree_branch_wins;
                    break;
                }
            }
        }
        // Wave-8G yields: a pending shadow proposal is scored on the committed tokens of every step; a verified
        // lookup step scores itself; only DFlash-2 steps move the DFlash-2 yield and the adaptive depth EWMA.
        const int shadow_score = lk_shadow.feed(final_emit, final_k);
        if (shadow_score >= 0) lk_yield = qdf2::lookup_ewma(lk_yield, static_cast<float>(shadow_score));
        if (use_lookup) {
            ++lk_steps;
            lk_drafted += final_nd;
            lk_accepted += final_k - 1;
            lk_yield = qdf2::lookup_ewma(lk_yield, static_cast<float>(final_k - 1));
        } else {
            df2_slots[0].observe(final_k - 1);
        }

        if (wide_spec_layout()) slot_active_slab[0] = ranks[0].active_conv_slab;
        if (wide_dcgdn_on) slot_ssm_slab[0] = ranks[0].active_ssm_slab;
        if (prompt_had_picture_) mrope_.plan_text(pos0);
        cur_pos = pos0 + final_k;
        mtp_pos = cur_pos;
        slot_token_history[0].resize(static_cast<size_t>(cur_pos));
        // Committed position pos0 + i holds the token of accepted node path[i] (path[i] == i on a chain).
        for (int i = 0; i < final_k; ++i)
            slot_token_history[0][static_cast<size_t>(pos0 + i)] = final_ver[final_path[i]];

        if (own_prof) {
            for (int r = 0; r < tp; ++r) devs[r].q.wait();
            active_prof->collect((now_s() - step_t0) * 1e3, static_cast<int>(out_tokens.size()));
            active_prof = nullptr;
        }
    }
};

} // namespace b70
#endif // !B70_SHARED_HOST_ONLY
#endif // !B70_QWEN4_MIXED_GU_IQ_ONLY
