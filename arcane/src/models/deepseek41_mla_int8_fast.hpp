#pragma once
// Wave-28G: FP16 MLA DPAS of DeepSeek-V4.1 for wide launches. Both kernels keep the per-query arithmetic of H32_SPLIT_SLM
// and change only which work-group runs which query. A B70 holds 64 work-groups of 32 threads at a time.
//
// Prefill, any M >= 17: xe2_dsv41_mla_qtile.hpp fixes M to 256 or 512 and gives each work-group 8 queries. Here a
// work-group runs Dsv41MlaQTilePrefillKernel::run_query over up to 16 consecutive queries, with the rows cut into 32
// blocks (64 per started 512 rows) of two 32-head work-groups, so a launch fills whole waves. Bits equal H32_SPLIT_SLM.
//
// Wide decode step, M >= kWideWholeMinM slots: xe2_dsv41_wide_attn.hpp runs slices of 16 slots one after the other, and
// a whole-token slice fills only half the card. One launch over all slots needs neither the slices nor split-K, whose
// partials are 8 x 128 KiB per slot. Bits equal the M = 1 whole-token kernel, not split-K (relL2 about 1e-5).
//
// There is no INT8 here despite the file name. INT8 keys fail the accuracy gate (cos 0.977 at |Q| = 1e3), and INT8
// values cannot reach 1.15x: the kernel without any P * V work is only 1.12x faster than QM8_BLOCK.
//
// B70_DSV41_MLA_FAST=0 restores QM8_BLOCK at M = 256 / 512, H32_SPLIT_SLM elsewhere, and split-K in every wide step.
#include "xe2_dsv41_mla_qtile.hpp"
#include "xe2_dsv41_wide_attn.hpp"

#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <utility>

namespace b70::dsv41_mla_fast {

namespace at = ::b70::dsv41_attn;
inline constexpr int kMinRows = 17, kMaxQm = 16, kWaveBlocks = 32;

constexpr int blocks_for(int M) {
    const int64_t span = int64_t(kWaveBlocks) * kMaxQm;
    const int64_t b = ((int64_t(M) + span - 1) / span) * kWaveBlocks;
    return int(b < M ? b : M);
}
constexpr int block_begin(int M, int blocks, int b) { return int(int64_t(M) * b / blocks); }
static_assert(blocks_for(17) == 17 && blocks_for(275) == 32 && blocks_for(512) == 32 && blocks_for(513) == 64);
static_assert(block_begin(513, 64, 64) == 513 && block_begin(275, 32, 1) == 8);

struct RaggedPrefillKernel {
    using Base = at::qtile_detail::Dsv41MlaQTilePrefillKernel<kMaxQm, false>;
    Base b;
    int M, blocks;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = at::es;
        es::slm_init<Base::SLM_TOTAL_BYTES>();
        const int group = int(it.get_group(0)), tid = int(it.get_local_id(1));
        const int block = group >> 1, qg = tid >> 3, ds = tid & 7;
        const int h0 = (group & 1) * Base::H_PER_WG + qg * Base::RC;
        const int m0 = block_begin(M, blocks, block), nq = block_begin(M, blocks, block + 1) - m0;

        // Inverse-RoPE table: thread tid owns pair tid of every query, with the operation order of the H32 epilogue.
        for (int q = 0; q < nq; ++q) {
            float theta = float(b.pos0 + m0 + q);
            for (int j = 0; j < tid; ++j) theta *= b.rope.theta_step;
            float a = theta;
            if (b.rope.yarn) {
                const float y = (float(tid) - b.rope.low) / (b.rope.high - b.rope.low);
                const float ramp = 1.0f - (y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y));
                a = (theta * (1.0f / 16.0f)) * (1.0f - ramp) + theta * ramp;
            }
            const uint32_t off = Base::SLM_ROPE_OFF + uint32_t((q * 32 + tid) * 4);
            es::slm_scalar_store<float>(off, sycl::cos(a) * b.rope.magnitude);
            es::slm_scalar_store<float>(off + kMaxQm * 128u, -sycl::sin(a) * b.rope.magnitude);
        }
        es::barrier();
        for (int q = 0; q < nq; ++q) b.run_query(m0 + q, q, tid, qg, ds, h0);
    }
};

// Whole call like attend_and_update_window_qtile: stage the window, attend, update the ring. Any M >= 17; false below.
// blocks is for benchmarks: 0 picks blocks_for(M), otherwise every block must get 1 .. 16 rows.
inline bool try_attend_and_update_window(
    sycl::queue& q, at::RawWindowCache& raw_cache, const float* q_rot, const float* kv_rot, const float* sinks,
    const sycl::half* comp_rows, const int32_t* topk_sorted, int k_sel, int pos0, int M, int ratio,
    sycl::half* scratch_win, sycl::half* out_hf, float* out_sx, int blocks = 0) {
    using namespace at::qtile_detail;
    if (M < kMinRows) return false;
    if (!blocks) blocks = blocks_for(M);
    at::detail::require(blocks >= 1 && blocks <= M && (int64_t(M) + blocks - 1) / blocks <= kMaxQm,
                        "DSV41 MLA fast invalid block count");
    const int selected = ratio ? k_sel : 0;
    const auto mis64 = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 64 != 0; };
    if (mis64(q_rot) || (selected && mis64(topk_sorted)) || mis64(out_hf) || mis64(out_sx)) return false;
    auto* ring = raw_cache.ring_f16;
    // M = 256 stands in for the row count, whose range is checked here; everything else is the qtile contract.
    if (const char* why = pos0 > INT32_MAX - M ? "DSV41 MLA fast invalid token range"
            : qtile_invalid_reason(256, 8, std::min(pos0, INT32_MAX - 256), ratio, k_sel, q.is_in_order(), q_rot, kv_rot,
                                   sinks, selected ? comp_rows : nullptr, selected ? topk_sorted : nullptr, ring,
                                   scratch_win, out_hf, out_sx))
        throw std::invalid_argument(why);
    const int n_comp = selected ? at::detail::end_pos(pos0, M) / ratio : 0;
    const size_t n = size_t(M) * at::kHeads * at::kHeadDim;
    at::detail::check_buffers({{ring, at::kSwa * at::kHeadDim}, {scratch_win, (size_t(M) + at::kSwa) * at::kHeadDim},
                               {out_hf, n}, {out_sx, n / 32}},
                              {{q_rot, n}, {kv_rot, size_t(M) * at::kHeadDim}, {sinks, at::kHeads},
                               {comp_rows, size_t(n_comp) * at::kCompRowHalfs}, {topk_sorted, size_t(M) * selected}});
    const int prev = std::min(pos0, at::kSwa - 1), retained = std::min(M, at::kSwa);
    const auto rows = [&](int n_rows, const auto& kernel) {
        q.parallel_for(sycl::nd_range<1>{(size_t(n_rows) * 8 + 31) / 32 * 32, 32}, kernel);
    };
    rows(prev + M, at::dpas_detail::StageWindowEsimdKernel{ring, kv_rot, scratch_win, pos0, prev, prev + M});
    using K = RaggedPrefillKernel;
    q.parallel_for(sycl::nd_range<2>{{size_t(blocks) * 2, K::Base::WG_THREADS}, {1, K::Base::WG_THREADS}},
                   K{{q_rot, sinks, scratch_win, selected ? comp_rows : nullptr, selected ? topk_sorted : nullptr, pos0,
                      prev, ratio, selected, 1.0f / std::sqrt(float(at::kHeadDim)), at::detail::resolve_rope(ratio),
                      out_hf, out_sx}, M, blocks});
    rows(retained, at::dpas_detail::UpdateRingEsimdKernel{scratch_win, ring, pos0, prev, M, retained});
    return true;
}

// One work-group per (slot, 32 heads). Base::run sees the slot as token 0, as in GroupedMlaDpasWideKernel.
struct WideWholeKernel {
    using Base = at::dpas_detail::GroupedMlaDpasKernel<4, false, true, true, true>;
    static constexpr int kSlots = at::kMaxWideSlots;
    const float *queries, *sinks;
    const int32_t* topk;
    const sycl::half* scratch;
    sycl::half* out_hf;
    float* out_sx;
    int ratio;
    float scale;
    at::detail::Rope rope;
    uintptr_t comp_base;             // address of minimum slot allocation; slot m starts at comp_base + 64 * comp_off[m]
    uint32_t comp_off[kSlots]{};
    uint32_t pos_sel[kSlots]{};      // pos << 10 | k_sel
    static_assert(at::kTopK < 1024);

    // a[m] with one vector compare. A 31-way wide_detail::select_arg needs a per-thread memory buffer.
    template <size_t... I>
    static ESIMD_INLINE uint32_t pick(const uint32_t* a, int m, std::index_sequence<I...>) {
        at::es::simd<uint32_t, kSlots> v;
        ((v.template select<1, 1>(I) = a[I]), ...);
        v.merge(0u, at::es::simd<int32_t, kSlots>(0, 1) != m);
        return at::es::reduce<uint32_t>(v, std::plus<>{});
    }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        at::es::slm_init<Base::SLM_TOTAL_BYTES>();
        namespace w = at::wide_detail;
        constexpr auto all = std::make_index_sequence<kSlots>{};
        const int m = int(it.get_group(1)), ps = int(pick(pos_sel, m, all)), p = ps >> 10, sel = ps & 1023;
        const size_t ms = size_t(m);
        const auto* comp =
            sel ? reinterpret_cast<const sycl::half*>(comp_base + uintptr_t(pick(comp_off, m, all)) * 64) : nullptr;
        const Base b{queries + ms * w::width, sinks, scratch + ms * w::window, comp,
                     sel ? topk + ms * at::kTopK : nullptr, nullptr, p, std::min(p, at::kSwa - 1), ratio, sel, scale,
                     rope, out_hf + ms * w::width, out_sx + ms * (w::width / 32)};
        b.template run<false>(it, 1, nullptr, nullptr);
    }
};

// Card-4 crossover against split-K S = 8; see the Wave-28G report.
inline constexpr int kWideWholeMinM = 13;

// attend_and_update_window_dpas_wide(H32_SPLIT_SLM, fused pack, no split-K) in one attention launch.
inline bool try_attend_wide(sycl::queue& q, const at::WideAttnSlots& slots, const float* queries, const float* kv,
                            const float* sinks, const int32_t* topk, int M, int ratio, sycl::half* scratch,
                            sycl::half* out_hf, float* out_sx, int min_m = kWideWholeMinM) {
    namespace w = at::wide_detail;
    if (M < min_m || !out_hf) return false;
    w::check_shape(q, M, ratio);
    uintptr_t lo = UINTPTR_MAX, hi = 0;
    for (int m = 0; m < M; ++m) {
        if (slots.pos[m] < 0 || slots.pos[m] >= (1 << 21) || slots.k_sel[m] < 0) return false;
        if (slots.k_sel[m]) {
            const auto p = reinterpret_cast<uintptr_t>(slots.comp_rows_f16[m]);
            if (p % 64) return false;
            lo = std::min(lo, p);
            hi = std::max(hi, p);
        }
    }
    if (hi > lo && (hi - lo) / 64 > UINT32_MAX) return false;
    w::check_wide_batch(slots, queries, kv, sinks, topk, M, ratio, scratch, nullptr, out_hf, out_sx, nullptr, 0);
    WideWholeKernel k{queries, sinks, topk, scratch, out_hf, out_sx, ratio, 1.0f / std::sqrt(float(at::kHeadDim)),
                      at::detail::resolve_rope(ratio), hi ? lo : 0};
    for (int m = 0; m < M; ++m) {
        if (slots.k_sel[m]) k.comp_off[m] = uint32_t((reinterpret_cast<uintptr_t>(slots.comp_rows_f16[m]) - lo) / 64);
        k.pos_sel[m] = uint32_t(slots.pos[m]) << 10 | uint32_t(slots.k_sel[m]);
    }
    const auto each_slice = [&](const auto& f) {
        for (int i = 0; i < at::wide_slice_count(M); ++i) {
            const at::WideSlice x = at::wide_slice(M, i);
            f(x, at::slice_wide_slots(slots, x), scratch + size_t(x.first) * w::window);
        }
    };
    each_slice([&](at::WideSlice x, const at::KernelWideAttnSlots& s, sycl::half* win) {
        const int rows = *std::max_element(s.prev, s.prev + x.count) + 1;
        q.parallel_for(sycl::nd_range<2>{{size_t(x.count), size_t((rows + 3) / 4) * 32}, {1, 32}},
                       w::StageWindowWideEsimdKernel{s, kv + size_t(x.first) * at::kHeadDim, win});
    });
    using B = WideWholeKernel::Base;
    q.parallel_for(sycl::nd_range<2>{{B::WGs_PER_TOKEN, size_t(M) * B::WG_THREADS}, {1, B::WG_THREADS}}, k);
    each_slice([&](at::WideSlice x, const at::KernelWideAttnSlots& s, sycl::half* win) {
        q.parallel_for(sycl::nd_range<1>{size_t(x.count) * 8, 8}, w::UpdateRingWideEsimdKernel{s, win});
    });
    return true;
}

} // namespace b70::dsv41_mla_fast
#endif
