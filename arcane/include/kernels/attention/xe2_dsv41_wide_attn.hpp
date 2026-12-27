#pragma once
// Wave-25E. Independent one-token sequences, in graph row order. All descriptors
// travel as kernel arguments. No USM descriptor, memcpy or host wait is needed.
#include "xe2_dsv41_attn.hpp"
#include <algorithm>
#include <type_traits>
#include <utility>
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#include "xe2_dsv41_mla_dpas.hpp"
#endif

namespace b70::dsv41_attn {

// Wave-25H / 32 / 35: the scheduler holds up to 128 live sequences. That is a bound
// of the host descriptors only. A device kernel sees at most kKernelMaxSlots, or
// kWide32Slots for the Wave-28W top-k stages, so every argument block and its
// select_arg are unchanged. Launchers run the rest as in-order slices.
inline constexpr int kMaxWideSlots = 128;
inline constexpr int kWide32Slots = 32;
inline constexpr int kKernelMaxSlots = 16;
static_assert(kMaxWideSlots % kWide32Slots == 0 && kWide32Slots % kKernelMaxSlots == 0 && kKernelMaxSlots * 4 <= 64,
              "split-K packs four bits per kernel slot into uint64_t");

// Count and allocation passes use the same maximum. Wide rows have independent windows.
inline constexpr size_t wide_window_elements(int swa, int rows, int slots, int head_dim) {
    return std::max(size_t(swa) + size_t(rows), size_t(slots) * size_t(swa)) * size_t(head_dim);
}

inline constexpr int wide_min_chunk(int base, int slots) {
    return std::max(base, slots);
}

// Slice i of an M-row wide batch: rows [first, first + count).
struct WideSlice { int first, count; };
inline constexpr int wide_slice_count(int M) {
    return M <= 0 ? 0 : (M + kKernelMaxSlots - 1) / kKernelMaxSlots;
}
inline constexpr WideSlice wide_slice(int M, int i) {
    const int first = i * kKernelMaxSlots;
    return {first, std::min(kKernelMaxSlots, M - first)};
}

// Wave-32: slices of at most kWide32Slots rows for the 32-slot kernels: [0,32), [32,64), .. up to M.
inline constexpr int wide32_slice_count(int M) {
    return M <= 0 ? 0 : (M + kWide32Slots - 1) / kWide32Slots;
}
inline constexpr WideSlice wide32_slice(int M, int i) {
    const int first = i * kWide32Slots;
    return {first, std::min(kWide32Slots, M - first)};
}
// The same count of slices with even lengths, the longer ones first: 17..32 rows each for every M >= 34 (65 = 22 + 22 + 21).
// The INT8 consumers of the wide attention output need at least 17 rows, so the attention and wo_a must both cut here.
inline constexpr WideSlice wide32_even_slice(int M, int i) {
    if (M <= kWide32Slots) return {0, M};
    const int k = wide32_slice_count(M), n = M / k, longer = M % k;
    return {i * n + std::min(i, longer), n + (i < longer ? 1 : 0)};
}
static_assert(wide32_slice_count(32) == 1 && wide32_slice_count(33) == 2 && wide32_slice_count(65) == 3 &&
              wide32_slice_count(kMaxWideSlots) == 4 && wide32_even_slice(33, 0).count == 17 && wide32_even_slice(33, 1).count == 16);
static_assert([] {
    for (int M = 34; M <= kMaxWideSlots; ++M) {
        int next = 0;
        for (int i = 0; i < wide32_slice_count(M); ++i) {
            const WideSlice s = wide32_even_slice(M, i);
            if (s.first != next || s.count < 17 || s.count > kWide32Slots) return false;
            next += s.count;
        }
        if (next != M) return false;
    }
    return true;
}(), "every even slice of 34 or more rows has 17..32 of them, and together they are the batch");

// Host-only descriptors never dereference these pointers. Declaring a
// sycl::half class would conflict with the SYCL implementation's alias.
#ifdef B70_SHARED_HOST_ONLY
using WideHalf = void;
#else
using WideHalf = sycl::half;
#endif

// Wave-31 (--kv fp4): the compressed rows of slot m are the FP4 slab slab[m] of `rows` rows, the same for every slot, and
// comp_rows_f16 stays null. The host descriptors carry this; a kernel gets it only in its FP4 form, so the argument blocks
// of the FP16 kernels are what they were.
template<int N>
struct WideFp4Slabs {
    const uint8_t* slab[N]{};
    int32_t rows = 0;
    bool on() const { return rows > 0; }
};
struct NoFp4Slabs {};

template<int N, class Fp4 = NoFp4Slabs>
struct WideAttnSlotsN {
    WideHalf* ring_f16[N]{};
    const WideHalf* comp_rows_f16[N]{};
    int32_t pos[N]{}, prev[N]{};
    int32_t k_sel[N]{}, n_comp[N]{};
    // Windows icx only honors this on the device. Kernel argument layouts must match.
#ifndef _WIN32
    [[no_unique_address]]
#endif
    Fp4 fp4{};
};

template<int N, class Fp4 = NoFp4Slabs>
struct WideTopkSlotsN {
    const WideHalf* comp_rows_f16[N]{};
    const int32_t* cand_in[N]{};
    int32_t* cand_out[N]{};
    int32_t* topk_out[N]{};
    int32_t pos[N]{}, n_comp[N]{};
    int32_t k_blk_in[N]{}, k_blk_out[N]{}, k_sel_out[N]{};
#ifndef _WIN32
    [[no_unique_address]]
#endif
    Fp4 fp4{};
};

using WideAttnSlots = WideAttnSlotsN<kMaxWideSlots, WideFp4Slabs<kMaxWideSlots>>;
using WideTopkSlots = WideTopkSlotsN<kMaxWideSlots, WideFp4Slabs<kMaxWideSlots>>;
using KernelWideAttnSlots = WideAttnSlotsN<kKernelMaxSlots>;
using KernelWideTopkSlots = WideTopkSlotsN<kKernelMaxSlots>;

// Rows x of a host descriptor as a host descriptor of its own, rows 0..x.count (Wave-32, 32-row slices).
inline WideAttnSlots shift_wide_slots(const WideAttnSlots& s, WideSlice x) {
    WideAttnSlots k{};
    for (int i = 0; i < x.count; ++i) {
        const int m = x.first + i;
        k.ring_f16[i] = s.ring_f16[m];
        k.comp_rows_f16[i] = s.comp_rows_f16[m];
        k.pos[i] = s.pos[m];
        k.prev[i] = s.prev[m];
        k.k_sel[i] = s.k_sel[m];
        k.n_comp[i] = s.n_comp[m];
        k.fp4.slab[i] = s.fp4.slab[m];
    }
    k.fp4.rows = s.fp4.rows;
    return k;
}

inline WideTopkSlots shift_wide_slots(const WideTopkSlots& s, WideSlice x) {
    WideTopkSlots k{};
    for (int i = 0; i < x.count; ++i) {
        const int m = x.first + i;
        k.comp_rows_f16[i] = s.comp_rows_f16[m];
        k.cand_in[i] = s.cand_in[m];
        k.cand_out[i] = s.cand_out[m];
        k.topk_out[i] = s.topk_out[m];
        k.pos[i] = s.pos[m];
        k.n_comp[i] = s.n_comp[m];
        k.k_blk_in[i] = s.k_blk_in[m];
        k.k_blk_out[i] = s.k_blk_out[m];
        k.k_sel_out[i] = s.k_sel_out[m];
        k.fp4.slab[i] = s.fp4.slab[m];
    }
    k.fp4.rows = s.fp4.rows;
    return k;
}

inline KernelWideAttnSlots slice_wide_slots(const WideAttnSlots& s, WideSlice x) {
    KernelWideAttnSlots k{};
    for (int i = 0; i < x.count; ++i) {
        const int m = x.first + i;
        k.ring_f16[i] = s.ring_f16[m];
        k.comp_rows_f16[i] = s.comp_rows_f16[m];
        k.pos[i] = s.pos[m];
        k.prev[i] = s.prev[m];
        k.k_sel[i] = s.k_sel[m];
        k.n_comp[i] = s.n_comp[m];
    }
    return k;
}

inline KernelWideTopkSlots slice_wide_slots(const WideTopkSlots& s, WideSlice x) {
    KernelWideTopkSlots k{};
    for (int i = 0; i < x.count; ++i) {
        const int m = x.first + i;
        k.comp_rows_f16[i] = s.comp_rows_f16[m];
        k.cand_in[i] = s.cand_in[m];
        k.cand_out[i] = s.cand_out[m];
        k.topk_out[i] = s.topk_out[m];
        k.pos[i] = s.pos[m];
        k.n_comp[i] = s.n_comp[m];
        k.k_blk_in[i] = s.k_blk_in[m];
        k.k_blk_out[i] = s.k_blk_out[m];
        k.k_sel_out[i] = s.k_sel_out[m];
    }
    return k;
}

inline WideFp4Slabs<kKernelMaxSlots> slice_wide_slabs(const WideFp4Slabs<kMaxWideSlots>& s, WideSlice x) {
    WideFp4Slabs<kKernelMaxSlots> k{};
    for (int i = 0; i < x.count; ++i) k.slab[i] = s.slab[x.first + i];
    k.rows = s.rows;
    return k;
}

// Host outputs of a top-k slice (k_blk_in is cleared for empty slots).
inline void unslice_wide_outputs(WideTopkSlots& s, const KernelWideTopkSlots& k, WideSlice x) {
    for (int i = 0; i < x.count; ++i) {
        const int m = x.first + i;
        s.k_blk_in[m] = k.k_blk_in[i];
        s.k_blk_out[m] = k.k_blk_out[i];
        s.k_sel_out[m] = k.k_sel_out[i];
    }
}

namespace wide_detail {
// Like detail::check_buffers, but also compare writes against all other slots.
// Read-only spans may be shared. Span checks null, natural alignment and wrap.
// add() collects, check() compares: call it after the last add() and before any submission.
struct Buffers {
    struct Entry { uintptr_t begin, end; bool write; };
    Entry spans[4 * kMaxWideSlots + 10];
    int count = 0;

    void add(detail::Span s, bool write, size_t alignment = 1) {
        if (s.begin == s.end) return;
        detail::require(s.begin % alignment == 0, "Misaligned wide buffer");
        spans[count++] = {s.begin, s.end, write};
    }

    // Wave-36: a sweep in begin order instead of every pair. All spans are non-empty and half-open, so an earlier one
    // overlaps this one exactly when it ends after this begin. The furthest end so far answers that for all of them;
    // two reads may overlap, so a read is compared with the writes alone.
    void check() {
        const auto before = [](const Entry& a, const Entry& b) { return a.begin < b.begin; };
        if (!std::is_sorted(spans, spans + count, before)) std::sort(spans, spans + count, before);
        uintptr_t write_end = 0, any_end = 0;
        for (int i = 0; i < count; ++i) {
            const Entry& s = spans[i];
            detail::require((s.write ? any_end : write_end) <= s.begin, "Overlapping wide buffers");
            any_end = std::max(any_end, s.end);
            if (s.write) write_end = std::max(write_end, s.end);
        }
    }
};
} // namespace wide_detail

#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
template<class... A> inline bool attend_and_update_window_dpas_wide(A&&...) { return false; }
template<class... A> inline bool attend_and_update_window_tiled_wide(A&&...) { return false; }
template<class... A> inline bool select_lightning_topk_wide(A&&...) { return false; }
#else
namespace wide_detail {
using detail::require;
inline constexpr int window = kSwa * kHeadDim, width = kHeads * kHeadDim;

// Constant argument offsets avoid materializing an indirectly indexed array
// in per-thread memory (including arrays of 64-bit USM addresses).
template<class T, size_t... I>
[[gnu::always_inline]] inline T select_arg(const T* a, int m, std::index_sequence<I...>) {
    T v = a[0];
    ((v = m == I + 1 ? a[I + 1] : v), ...);
    return v;
}

template<class T, size_t N>
[[gnu::always_inline]] inline T at(const T (&a)[N], int m) {
    return select_arg(a, m, std::make_index_sequence<N - 1>{});
}

using KernelFp4Slabs = WideFp4Slabs<kKernelMaxSlots>;

// The compressed rows of slot m, FP16 or FP4 but never both.
template<class S, int N>
CompRows slot_rows(const S& slots, const WideFp4Slabs<N>& fp4, int m) {
    if (!fp4.on()) return slots.comp_rows_f16[m];
    require(!slots.comp_rows_f16[m], "Wide slot mixes FP4 and FP16 compressed rows");
    return {fp4.slab[m], fp4.rows};
}

inline void check_shape(sycl::queue& q, int M, int ratio) {
    detail::ordered(q);
    require(M >= 1 && M <= kMaxWideSlots && ratio >= 0 && ratio <= 2, "Invalid wide attention shape");
}

inline void check_count(int pos, int n, int ratio) {
    const int end = detail::end_pos(pos, 1);
    require(n == (ratio ? end / ratio : 0), "Inconsistent wide compressed row count");
}

struct StageWindowWideEsimdKernel {
    KernelWideAttnSlots slots;
    const float* kv;
    sycl::half* scratch;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return dpas_detail::tree_dpas_props(); }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr auto a4 = es::properties{es::alignment<4>};
        const int m = it.get_group(0), row = it.get_global_id(1) / 8, d = it.get_local_id(1) % 8 * 64;
        const int prev = at(slots.prev, m);
        if (row > prev) return;
        es::simd<sycl::half, 64> v;
        if (row < prev) {
            const int src = (at(slots.pos, m) - prev + row) % kSwa;
            v = es::block_load<sycl::half, 64>(at(slots.ring_f16, m) + src * kHeadDim + d, a4);
        } else {
            v = es::simd<sycl::half, 64>(es::block_load<float, 64>(kv + m * kHeadDim + d, a4));
        }
        es::block_store<sycl::half, 64>(scratch + m * window + row * kHeadDim + d, v, a4);
    }
};

struct UpdateRingWideEsimdKernel {
    KernelWideAttnSlots slots;
    const sycl::half* scratch;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return dpas_detail::tree_dpas_props(); }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto a4 = es::properties{es::alignment<4>};
        const int m = it.get_group(0), d = it.get_local_id(0) * 64;
        const auto v = es::block_load<sycl::half, 64>(scratch + m * window + at(slots.prev, m) * kHeadDim + d, a4);
        es::block_store<sycl::half, 64>(at(slots.ring_f16, m) + at(slots.pos, m) % kSwa * kHeadDim + d, v, a4);
    }
};

template<bool FP4 = false>
struct MlaArgsT {
    struct None {};
    std::conditional_t<FP4, const uint8_t*, const sycl::half*> comp[kKernelMaxSlots]{};
    int32_t pos[kKernelMaxSlots]{}, k_sel[kKernelMaxSlots]{};
#ifndef _WIN32
    [[no_unique_address]]
#endif
    std::conditional_t<FP4, size_t, None> scale_off{};   // of comp_scale in every slab
    MlaArgsT() = default;
    MlaArgsT(const KernelWideAttnSlots& s, const KernelFp4Slabs& slabs) {
        for (int i = 0; i < kKernelMaxSlots; ++i) {
            if constexpr (FP4) comp[i] = slabs.slab[i];
            else comp[i] = s.comp_rows_f16[i];
            pos[i] = s.pos[i];
            k_sel[i] = s.k_sel[i];
        }
        if constexpr (FP4) scale_off = dsv41_kv_fp4::Fp4SlabLayout(size_t(slabs.rows)).comp_scale_offset;
    }
    [[gnu::always_inline]] detail::CompSrc<FP4> comp_at(int m) const {
        const auto* p = at(comp, m);
        if constexpr (FP4) return p ? detail::CompSrc<true>{p, p + scale_off} : detail::CompSrc<true>{nullptr, nullptr};
        else return p;
    }
};

template<bool FP4 = false>
struct AttentionT {
    const float *queries, *sinks;
    MlaArgsT<FP4> slots;
    const int32_t* topk;
    sycl::half* scratch;
    float* out;
    int ratio;
    detail::Rope rope;
    sycl::half* hf = nullptr;
    float* sx = nullptr;
    float scale = 1.0f / std::sqrt(float(kHeadDim));
    uint64_t splits = 0; // four bits per slot, 0 = whole token

    // Host validation only. Also run over the whole batch (S = WideAttnSlots)
    // so writes of one slice are checked against every other slice.
    template<class S, int N>
    int validate(int M, const float* kv, Buffers& buffers, const S& slots, const WideFp4Slabs<N>& fp4) const {
        const size_t n = size_t(M) * width;
        require(bool(hf) == bool(sx) && bool(out) != bool(hf), "Expected FP32 or both packed outputs");
        buffers.add({scratch, size_t(M) * window}, true, 4);
        buffers.add({out, out ? n : 0}, true);
        buffers.add({hf, hf ? n : 0}, true, 64);
        buffers.add({sx, sx ? n / 32 : 0}, true, 64);
        buffers.add({queries, n}, false);
        buffers.add({kv, size_t(M) * kHeadDim}, false);
        buffers.add({sinks, kHeads}, false);
        int rows = 0, extent = 0;
        for (int m = 0; m < M; ++m) {
            const int pos = slots.pos[m], sel = slots.k_sel[m], nc = slots.n_comp[m];
            check_count(pos, nc, ratio);
            require(slots.prev[m] == std::min(pos, kSwa - 1) && sel >= 0 && sel <= std::min(nc, kTopK),
                    "Invalid wide window or selection length");
            rows = std::max(rows, slots.prev[m] + 1);
            buffers.add({slots.ring_f16[m], window}, true, 4);
            if (sel) {
                buffers.add(detail::comp_span(slot_rows(slots, fp4, m), size_t(nc)), false, 4);
                extent = m * kTopK + sel;
            }
        }
        buffers.add({topk, size_t(extent)}, false);
        buffers.check();
        return rows;
    }
    void stage(sycl::queue& q, int M, const float* kv, Buffers& buffers, const KernelWideAttnSlots& slots,
               const KernelFp4Slabs& fp4) const {
        const int rows = validate(M, kv, buffers, slots, fp4);
        q.parallel_for(sycl::nd_range<2>{{size_t(M), size_t((rows + 3) / 4) * 32}, {1, 32}},
                       StageWindowWideEsimdKernel{slots, kv, scratch});
    }
    void update(sycl::queue& q, int M, const KernelWideAttnSlots& slots) const {
        q.parallel_for(sycl::nd_range<1>{size_t(M) * 8, 8}, UpdateRingWideEsimdKernel{slots, scratch});
    }
    int ns(int m) const { return int((splits >> (4 * m)) & 15); }
};
using Attention = AttentionT<>;

// group(1) selects the sequence. group(0) is exactly the original M=1
// (split,head group) coordinate, so Base::run sees m=0 and needs no biased
// pointers, synthetic positions or changes to its arithmetic.
template<class Base, bool Partial = false>
struct GroupedMlaDpasWideKernel {
    AttentionT<Base::kFp4> a;
    int first = 0, pitch = 0;
    float *po = nullptr, *ml = nullptr;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return dpas_detail::tree_dpas_props(); }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<Base::SLM_TOTAL_BYTES>();
        const int local = it.get_group(1), m = first + local, ns = a.ns(m);
        if constexpr (Partial) {
            if (it.get_group(0) / Base::WGs_PER_TOKEN >= size_t(ns)) return;
        } else if (ns) return;
        const int sel = at(a.slots.k_sel, m);
        const Base b{a.queries + m * width, a.sinks, a.scratch + m * window, a.slots.comp_at(m),
                     sel ? a.topk + m * kTopK : nullptr, a.out ? a.out + m * width : nullptr,
                     at(a.slots.pos, m), std::min(at(a.slots.pos, m), kSwa - 1), a.ratio, sel, a.scale,
                     a.rope, a.hf ? a.hf + m * width : nullptr, a.sx ? a.sx + m * (width / 32) : nullptr};
        if constexpr (Partial)
            b.template run<true>(it, ns, po + local * pitch * width, ml + local * pitch * kHeads * 2);
        else
            b.template run<false>(it, 1, nullptr, nullptr);
    }
};

template<bool Pack, bool FP4 = false>
struct MlaSplitKMergeWideKernel {
    AttentionT<FP4> a;
    int first, pitch;
    const float *po, *ml;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return dpas_detail::tree_dpas_props(); }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using Base = dpas_detail::MlaSplitKMergeKernel<Pack>;
        const int local = it.get_global_linear_id() / (kHeads * Base::D_SLICES);
        const int m = first + local, ns = a.ns(m);
        if (!ns) return;
        // Base adds local * ns to the partial index and local to pos0.
        const int pad = local * (pitch - ns);
        const Base b{po + pad * width, ml + pad * kHeads * 2,
                     Pack ? nullptr : a.out + first * width, Pack ? a.hf + first * width : nullptr,
                     Pack ? a.sx + first * (width / 32) : nullptr, at(a.slots.pos, m) - local, ns, a.rope};
        b.template run<false>(it, 0u);
    }
};
// Exact per-sequence split count (0 = whole token). splits, when given,
// receives four bits per slot and therefore needs M <= kKernelMaxSlots.
template<class S>
int splitk_plan(const S& slots, int M, MlaDpasVariant variant, bool enable_splitk, MlaSplitKScratch* ws,
                uint64_t* splits) {
    if (!enable_splitk) return 0;
    require(ws && ws->d_partial_o && ws->d_partial_ml, "Missing wide split-K workspace");
    if (!dpas_detail::is_exact_q2p2(variant)) return 0;
    require(!splits || M <= kKernelMaxSlots, "Wide split-K plan exceeds one kernel slice");
    int pitch = 0;
    for (int m = 0; m < M; ++m) {
        detail::end_pos(slots.pos[m], 1);
        require(slots.k_sel[m] >= 0 && slots.k_sel[m] <= kTopK, "Invalid wide split-K selection");
        const int tiles = dpas_detail::mla_total_tiles(slots.pos[m], slots.k_sel[m]);
        const int ns = dpas_detail::splitk_splits(1, tiles);
        pitch = std::max(pitch, ns);
        if (splits) *splits |= uint64_t(ns) << (4 * m);
    }
    return pitch;
}

inline void add_splitk(Buffers& buffers, const MlaSplitKScratch* ws, int M, int pitch) {
    if (!pitch) return;
    const size_t used = std::min(M, MlaSplitKScratch::kMaxSplitSlots / pitch) * pitch;
    buffers.add({ws->d_partial_o, used * width}, true);
    buffers.add({ws->d_partial_ml, used * kHeads * 2}, true);
}

// Whole-batch host check for M > kKernelMaxSlots: every write span of every
// slice (rings, scratch, outputs, split-K workspace) against all other spans.
// Each slice repeats its own check; this adds the cross-slice pairs.
inline void check_wide_batch(const WideAttnSlots& slots, const float* queries, const float* kv,
                             const float* sinks, const int32_t* topk, int M, int ratio, sycl::half* scratch,
                             float* out, sycl::half* hf, float* sx, const MlaSplitKScratch* ws, int pitch) {
    const Attention a{queries, sinks, {}, topk, scratch, out, ratio,
                      detail::resolve_rope(ratio), hf, sx};
    Buffers buffers;
    add_splitk(buffers, ws, std::min(M, kKernelMaxSlots), pitch);
    a.validate(M, kv, buffers, slots, slots.fp4);
}

// One kernel slice: M <= kKernelMaxSlots and every pointer already biased to
// the slice's first row. This is exactly the Wave-25E launcher body. FP4 (slabs.on()) runs H32_SPLIT_SLM only.
template<bool FP4 = false>
inline void attend_dpas_wide_slice(
    sycl::queue& q, const KernelWideAttnSlots& slots, const KernelFp4Slabs& slabs, const float* queries, const float* kv, const float* sinks,
    const int32_t* topk, int M, int ratio, sycl::half* scratch, float* out, MlaDpasVariant variant,
    sycl::half* attn_out_hf_dev, float* attn_out_sx_dev, MlaSplitKScratch* ws, bool enable_splitk) {
    require(M >= 1 && M <= kKernelMaxSlots, "Invalid wide attention slice");
    const bool pack = attn_out_hf_dev != nullptr;
    require(slabs.on() == FP4 && (!FP4 || variant == MlaDpasVariant::H32_SPLIT_SLM), "Invalid wide FP4 attention slice");
    AttentionT<FP4> a{queries, sinks, {slots, slabs}, topk, scratch, out, ratio, detail::resolve_rope(ratio),
                      attn_out_hf_dev, attn_out_sx_dev};
    Buffers buffers;
    const int pitch = splitk_plan(slots, M, variant, enable_splitk, ws, &a.splits);
    int whole = M;
    for (int m = 0; m < M; ++m)
        if (a.ns(m)) --whole;
    add_splitk(buffers, ws, M, pitch);
    a.stage(q, M, kv, buffers, slots, slabs);
    // Keep the exact per-sequence split count even when 16 x 8 exceeds
    // the existing 64 partial slots. Reuse them after each in-order merge.
    if (pitch) {
        using B = typename dpas_detail::MlaSplitKPartialKernelT<FP4>::Base;
        const int batch = MlaSplitKScratch::kMaxSplitSlots / pitch;
        for (int first = 0; first < M; first += batch) {
            const size_t rows = std::min(batch, M - first);
            q.parallel_for(sycl::nd_range<2>{{size_t(pitch) * B::WGs_PER_TOKEN, rows * B::WG_THREADS},
                                             {1, B::WG_THREADS}},
                           GroupedMlaDpasWideKernel<B, true>{a, first, pitch, ws->d_partial_o, ws->d_partial_ml});
            const sycl::nd_range<1> range{rows * kHeads * (kHeadDim / 64), 64};
            if (pack) q.parallel_for(range, MlaSplitKMergeWideKernel<true, FP4>{a, first, pitch, ws->d_partial_o, ws->d_partial_ml});
            else q.parallel_for(range, MlaSplitKMergeWideKernel<false, FP4>{a, first, pitch, ws->d_partial_o, ws->d_partial_ml});
        }
    }
    auto launch = [&]<int H, bool Shared, bool Q2, bool P2, bool Pack = false>() {
        using B = dpas_detail::GroupedMlaDpasKernel<H, Shared, Q2, P2, Pack, FP4>;
        q.parallel_for(sycl::nd_range<2>{{B::WGs_PER_TOKEN, size_t(M) * B::WG_THREADS}, {1, B::WG_THREADS}},
                       GroupedMlaDpasWideKernel<B>{a});
    };
    using V = MlaDpasVariant;
    if constexpr (FP4) {
        if (whole && pack) launch.template operator()<4, false, true, true, true>();
        else if (whole) launch.template operator()<4, false, true, true>();
    } else if (whole) switch (variant) {
    case V::H16_SHARED_SLM: launch.template operator()<2, true, true, true>(); break;
    case V::H16_Q2P1_OPT:   launch.template operator()<2, true, true, false>(); break;
    case V::H32_SHARED_SLM: launch.template operator()<4, true, true, true>(); break;
    case V::H32_SPLIT_SLM:
        if (pack) launch.template operator()<4, false, true, true, true>();
        else launch.template operator()<4, false, true, true>();
        break;
    case V::H64_SHARED_SLM: launch.template operator()<8, true, true, true>(); break;
    case V::H32_Q2P1:       launch.template operator()<4, true, true, false>(); break;
    case V::H64_Q2P1:       launch.template operator()<8, true, true, false>(); break;
    case V::H32_SPLIT_Q2P1:
        if (pack) launch.template operator()<4, false, true, false, true>();
        else launch.template operator()<4, false, true, false>();
        break;
    case V::H32_SPLIT_Q1P1:
        if (pack) launch.template operator()<4, false, false, false, true>();
        else launch.template operator()<4, false, false, false>();
        break;
    case V::H64_SHARED_Q1P1:
        if (pack) launch.template operator()<8, true, false, false, true>();
        else launch.template operator()<8, true, false, false>();
        break;
    case V::H64_SPLIT_SLM:
        if (pack) launch.template operator()<8, false, true, true, true>();
        else launch.template operator()<8, false, true, true>();
        break;
    case V::AUTO_FAST:
    case V::AUTO_FAST_V2:   throw std::logic_error("unresolved MLA DPAS variant");
    }
    a.update(q, M, slots);
}
} // namespace wide_detail

// topk is [M,kTopK], including when the selected lengths differ. The caller
// supplies [M,kSwa,kHeadDim] scratch and one distinct ring per live sequence.
// M > kKernelMaxSlots runs in-order slices of kKernelMaxSlots rows. Each row's
// arithmetic depends only on its own slot, so slicing is bit-exact.
inline bool attend_and_update_window_dpas_wide(
    sycl::queue& q, const WideAttnSlots& slots, const float* queries, const float* kv, const float* sinks,
    const int32_t* topk, int M, int ratio, sycl::half* scratch, float* out,
    MlaDpasVariant variant = MlaDpasVariant::H32_SPLIT_SLM,
    sycl::half* attn_out_hf_dev = nullptr, float* attn_out_sx_dev = nullptr,
    MlaSplitKScratch* ws = nullptr, bool enable_splitk = false) {
    using namespace wide_detail;
    check_shape(q, M, ratio);
    variant = dpas_detail::resolve_variant(variant, 1);
    const bool fp4 = slots.fp4.on();
    if (fp4) variant = MlaDpasVariant::H32_SPLIT_SLM;   // as in attend_and_update_window_dpas
    const bool pack = attn_out_hf_dev != nullptr;
    require(!pack || dpas_detail::supports_fused_pack(variant), "Unsupported wide packed MLA variant");
    if (M > kKernelMaxSlots)
        check_wide_batch(slots, queries, kv, sinks, topk, M, ratio, scratch, out, attn_out_hf_dev, attn_out_sx_dev,
                         ws, splitk_plan(slots, M, variant, enable_splitk, ws, nullptr));
    for (int i = 0; i < wide_slice_count(M); ++i) {
        const WideSlice x = wide_slice(M, i);
        const size_t f = size_t(x.first);
        const auto run = [&]<bool FP4>() {
            attend_dpas_wide_slice<FP4>(q, slice_wide_slots(slots, x), slice_wide_slabs(slots.fp4, x), queries + f * width,
                                        kv + f * kHeadDim, sinks, topk ? topk + f * kTopK : nullptr, x.count, ratio,
                                        scratch + f * window, out ? out + f * width : nullptr, variant,
                                        attn_out_hf_dev ? attn_out_hf_dev + f * width : nullptr,
                                        attn_out_sx_dev ? attn_out_sx_dev + f * (width / 32) : nullptr, ws, enable_splitk);
        };
        if (fp4) run.template operator()<true>();
        else run.template operator()<false>();
    }
    return true;
}

namespace wide_detail {
inline auto simt_props() {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<128>,
        sycl::ext::oneapi::experimental::sub_group_size<16>};
}

// At M=1 neither the H-group dispatch (>=16) nor fast RoPE (>=128)
// activates. Preserve the scalar reference's dot, sum256 and sequential PV.
// Both inverse rotations fit in this launch. The unfused variant exchanges
// normalized pairs through the output before calling the reference rotate.
template<bool Fused, bool FP4 = false>
struct TiledMlaWideKernel {
    AttentionT<FP4> a;
    detail::LocalFloats logits, partial;
    sycl::local_accessor<int32_t, 1> rows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return simt_props(); }
    void operator()(sycl::nd_item<1> it) const {
        const size_t head = it.get_group(0);
        const int m = head / kHeads, lane = it.get_local_linear_id();
        const auto sg = it.get_sub_group();
        const int pos = at(a.slots.pos, m), visible = a.ratio ? (pos + 1) / a.ratio : 0;
        const int len = std::min(pos + 1, kSwa), selected = at(a.slots.k_sel, m), count = len + selected;
        const auto* raw = a.scratch + m * window;
        const auto comp = a.slots.comp_at(m);
        const float* query = a.queries + head * kHeadDim;
        const float sink = a.sinks[head % kHeads], scale = a.scale;
        const auto rope = a.rope;
        auto* attn_derope_out_dev = a.out;
        for (int j = lane; j < selected; j += 256) {
            const int id = a.topk[m * kTopK + j];
            rows[j] = id >= 0 && id < visible ? id : -1;
        }
        it.barrier(sycl::access::fence_space::local_space);
        const auto value = [&](int j) -> detail::ValueRow<FP4> {
            if (j < len) return raw + j * kHeadDim;
            const int id = rows[j - len];
            if (id < 0) return nullptr;
            return detail::comp_row(comp, size_t(id));
        };
        // One subgroup computes each dot. Do not touch a masked cache row.
        float mx = sink;
        for (int j = sg.get_group_linear_id(); j < count; j += 16) {
            const auto v = value(j);
            float score = detail::neg_inf;
            if (v) {
                float dot = 0;
#pragma unroll 4
                for (int d = sg.get_local_linear_id(); d < kHeadDim; d += 16)
                    dot += query[d] * float(v[d]);
                score = detail::sum16(sg, dot) * scale;
            }
            if (sg.get_local_linear_id() == 0) logits[j] = score;
            mx = sycl::fmax(mx, score);
        }
        mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
        it.barrier(sycl::access::fence_space::local_space);
        float sum = 0;
        for (int j = lane; j < count; j += 256) {
            const float weight = sycl::exp(logits[j] - mx);
            logits[j] = weight;
            sum += weight;
        }
        const float inv = 1.0f / (detail::sum256(it, partial, sum) + sycl::exp(sink - mx));
        float lo = 0, hi = 0;
        for (int j = 0; j < count; ++j) {
            const auto v = value(j);
            if (v) {
                lo += logits[j] * float(v[lane]);
                hi += logits[j] * float(v[lane + 256]);
            }
        }
        const float lo_norm = lo * inv;
        const float hi_norm = hi * inv;
        attn_derope_out_dev[head * kHeadDim + lane] = lo_norm;
        float high = hi_norm;
        if constexpr (Fused) {
            // Converged collective: every lane in every subgroup participates,
            // including lanes whose high half is outside the rotated suffix.
            const float mate_hi_norm = sycl::permute_group_by_xor(sg, hi_norm, 1u);
            if (lane >= 192) {
                const int pair = (lane - 192) / 2;
                const float theta = rope.angle(pos, pair);
                const float c = sycl::cos(theta) * rope.magnitude;
                const float s = -sycl::sin(theta) * rope.magnitude;
                high = (lane & 1) ? mate_hi_norm * s + hi_norm * c
                                  : hi_norm * c - mate_hi_norm * s;
            }
            attn_derope_out_dev[head * kHeadDim + lane + 256] = high;
        } else {
            attn_derope_out_dev[head * kHeadDim + lane + 256] = hi_norm;
            it.barrier(sycl::access::fence_space::global_space);
            if (lane < 32) {
                const float theta = rope.angle(pos, lane);
                const float c = sycl::cos(theta) * rope.magnitude, s = sycl::sin(theta) * rope.magnitude;
                detail::rotate(a.out + head * kHeadDim + kHeadDim - kRopeDim + 2 * lane, c, -s);
            }
        }
    }
};
} // namespace wide_detail

inline bool attend_and_update_window_tiled_wide(
    sycl::queue& q, const WideAttnSlots& slots, const float* queries, const float* kv, const float* sinks,
    const int32_t* topk, int M, int ratio, sycl::half* scratch, float* out,
    bool /*hgroup*/, bool /*fast_rope*/, bool fuse_derope) {
    using namespace wide_detail;
    check_shape(q, M, ratio);
    if (M > kKernelMaxSlots)
        check_wide_batch(slots, queries, kv, sinks, topk, M, ratio, scratch, out, nullptr, nullptr, nullptr, 0);
    for (int i = 0; i < wide_slice_count(M); ++i) {
        const WideSlice x = wide_slice(M, i);
        const size_t f = size_t(x.first);
        const int n = x.count;
        const KernelWideAttnSlots ks = slice_wide_slots(slots, x);
        const auto run = [&]<bool FP4>() {
            const KernelFp4Slabs slabs = slice_wide_slabs(slots.fp4, x);
            AttentionT<FP4> a{queries + f * width, sinks, {ks, slabs}, topk ? topk + f * kTopK : nullptr, scratch + f * window,
                              out ? out + f * width : nullptr, ratio, detail::resolve_rope(ratio)};
            Buffers buffers;
            a.stage(q, n, kv + f * kHeadDim, buffers, ks, slabs);
            const int k = *std::max_element(ks.k_sel, ks.k_sel + n);
            q.submit([&](sycl::handler& h) {
                detail::LocalFloats logits(kSwa + k, h), partial(16, h);
                sycl::local_accessor<int32_t, 1> rows(std::max(1, k), h);
                const sycl::nd_range<1> range{size_t(n) * kHeads * 256, 256};
                if (fuse_derope) h.parallel_for(range, TiledMlaWideKernel<true, FP4>{a, logits, partial, rows});
                else h.parallel_for(range, TiledMlaWideKernel<false, FP4>{a, logits, partial, rows});
            });
            a.update(q, n, ks);
        };
        if (slots.fp4.on()) run.template operator()<true>();
        else run.template operator()<false>();
    }
    return true;
}

namespace wide_detail {
// Each slot carries its own tile length and last-tile test. A zero length
// retires the entire workgroup before any pointer arithmetic or barrier.
struct Selection {
    const float *iq, *iw;
    KernelWideTopkSlots slots;
    float* scores;
    int32_t* ids;
    detail::Layout layout;
    int bs, tile, base;
    int total(int m) const {
        const int kb = at(slots.k_blk_in, m);
        return kb ? kb * bs : at(slots.n_comp, m);
    }
    int count(int m) const { return std::min(tile, total(m) - base); }
    [[gnu::always_inline]] const sycl::half* keys(int m) const { return at(slots.comp_rows_f16, m); }
};
// The same with the index planes of FP4 slabs, which only the scorers read.
struct SelectionFp4 : Selection {
    const uint8_t* slab[kKernelMaxSlots]{};
    size_t data_off = 0, scale_off = 0;
    void set(const KernelFp4Slabs& s) {
        std::copy_n(s.slab, kKernelMaxSlots, slab);
        const dsv41_kv_fp4::Fp4SlabLayout l(size_t(s.rows));
        data_off = l.idx_data_offset;
        scale_off = l.idx_scale_offset;
    }
    [[gnu::always_inline]] detail::Fp4Idx keys(int m) const {
        const uint8_t* p = at(slab, m);
        return p ? detail::Fp4Idx{p + data_off, reinterpret_cast<const uint32_t*>(p + scale_off)}
                 : detail::Fp4Idx{nullptr, nullptr};
    }
};
template<bool FP4> using SelectionT = std::conditional_t<FP4, SelectionFp4, Selection>;

struct TopkDedupWideKernel {
    Selection a;
    sycl::local_accessor<uint32_t, 1> tmp;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return simt_props(); }
    void operator()(sycl::nd_item<1> it) const {
        const int m = it.get_group(0), nc = at(a.slots.n_comp, m), kb = at(a.slots.k_blk_in, m);
        if (!nc || !kb) return;
        detail::unique_blocks(at(a.slots.cand_in, m), a.ids + m * a.layout.stride() + a.layout.block_offset(),
                              kb, detail::ceil_div(nc, a.bs), tmp, it.get_local_linear_id(), 256,
                              [&] { it.barrier(sycl::access::fence_space::local_space); });
    }
};

template<bool FP4>
struct TopkDpasWideKernelT {
    SelectionT<FP4> a;
    int wgs;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return dpas_detail::tree_dpas_props(); }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using Scorer = detail::TopkDpasScorer<true, FP4>;
        const int m = it.get_group(0) / wgs, count = a.count(m);
        if (int(it.get_group(0) % wgs) * Scorer::kThreads * Scorer::kRows >= count) return;
        const int nc = at(a.slots.n_comp, m);
        // Scorer computes visible = (pos0 + m + 1) / ratio. All nc rows
        // are visible for a single query, including restricted lists.
        Scorer{a.keys(m), a.iq, a.iw, a.scores, a.ids,
               nc - 1 - m, 0, 1, nc, a.base, count, a.bs, a.layout.stride(), a.layout.block_offset(),
               wgs, 1, at(a.slots.k_blk_in, m) != 0}(it);
    }
};

using TopkDpasWideKernel = TopkDpasWideKernelT<false>;

template<bool FP4>
struct TopkScalarWideKernelT {
    SelectionT<FP4> a;
    int groups;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return simt_props(); }
    void operator()(sycl::nd_item<1> it) const {
        const int m = it.get_group(0) / groups, i = it.get_group(0) % groups;
        if (i >= a.count(m)) return;
        const int lane = it.get_local_linear_id(), off = m * a.layout.stride();
        const int nc = at(a.slots.n_comp, m);
        const auto* list = at(a.slots.k_blk_in, m) ? a.ids + off + a.layout.block_offset() : nullptr;
        const int row = detail::candidate_row(list, a.base + i, a.bs, nc);
        float score = detail::neg_inf;
        if (row < nc) {
            const auto key = detail::idx_row(a.keys(m), size_t(row));
            const auto* iq = a.iq + m * kIdxHeads * kIdxDim;
            score = 0;
#pragma unroll 1
            for (int h = 0; h < kIdxHeads; ++h) {
                float dot = 0;
#pragma unroll
                for (int d = 0; d < kIdxDim; d += 16)
                    dot += iq[h * kIdxDim + d + lane] * float(key[d + lane]);
                dot = detail::sum16(it.get_sub_group(), dot);
                score += sycl::fmax(dot, 0.0f) * a.iw[m * kIdxHeads + h];
            }
        }
        if (!lane) {
            a.scores[off + i] = score;
            a.ids[off + i] = row;
        }
    }
};

using TopkScalarWideKernel = TopkScalarWideKernelT<false>;

template<bool FP4>
struct TopkFastWideKernelT {
    static constexpr int per_sg = 4, tile_rows = 16 * per_sg, query_size = kIdxHeads * kIdxDim;
    SelectionT<FP4> a;
    int tiles;
    detail::LocalFloats iq_slm;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return simt_props(); }
    void operator()(sycl::nd_item<1> it) const {
        const int m = it.get_group(0) / tiles, off = m * a.layout.stride(), count = a.count(m);
        if (int(it.get_group(0) % tiles) * tile_rows >= count) return;
        const auto* iq_rot_dev = a.iq;
        const auto* iw_scaled_dev = a.iw;
        auto* scratch_scores_dev = a.scores;
        auto* scratch_idx_dev = a.ids;
        const auto layout = a.layout;
        const bool restricted = at(a.slots.k_blk_in, m) != 0;
        const int base = a.base, bs = a.bs, n_comp = at(a.slots.n_comp, m);
        const auto keys = a.keys(m);
        const int lid = it.get_local_linear_id();
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int i0 = (it.get_group(0) % tiles) * tile_rows + sg.get_group_linear_id();
        const auto* iq = iq_rot_dev + size_t(m) * query_size;
        for (int j = lid; j < query_size; j += 256) iq_slm[j] = iq[j];
        if (lid < kIdxHeads) iq_slm[query_size + lid] = iw_scaled_dev[size_t(m) * kIdxHeads + lid];
        it.barrier(sycl::access::fence_space::local_space);

        const auto* list = restricted ? scratch_idx_dev + off + layout.block_offset() : nullptr;
        int row[per_sg];
        bool live[per_sg];
        float score[per_sg], kv[per_sg][8] = {};
#pragma unroll
        for (int k = 0; k < per_sg; ++k) {
            const int i = i0 + k * 16;
            row[k] = i < count ? detail::candidate_row(list, base + i, bs, n_comp) : 0;
            live[k] = i < count && row[k] < n_comp;
            score[k] = live[k] ? 0.0f : detail::neg_inf;
            if (live[k]) {
                const auto key = detail::idx_row(keys, size_t(row[k]));
#pragma unroll
                for (int j = 0; j < 8; ++j) kv[k][j] = float(key[j * 16 + lane]);
            }
        }
#pragma unroll 1
        for (int head = 0; head < kIdxHeads; ++head) {
            float qv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) qv[j] = iq_slm[head * kIdxDim + j * 16 + lane];
            const float iw = iq_slm[query_size + head];
#pragma unroll
            for (int k = 0; k < per_sg; ++k) {
                float dot = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) dot += qv[j] * kv[k][j];
                dot = detail::sum16(sg, dot);
                if (live[k]) score[k] += sycl::fmax(dot, 0.0f) * iw;
            }
        }
        if (!lane) {
#pragma unroll
            for (int k = 0; k < per_sg; ++k) {
                const int i = i0 + k * 16;
                if (i < count) {
                    scratch_scores_dev[off + i] = score[k];
                    scratch_idx_dev[off + i] = row[k];
                }
            }
        }
    }
};

using TopkFastWideKernel = TopkFastWideKernelT<false>;

struct TopkMergeWideKernel {
    Selection a;
    int M;
    sycl::local_accessor<uint64_t, 1> keys;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return simt_props(); }
    void operator()(sycl::nd_item<1> it) const {
        const int group = it.get_group(0), m = group % M, count = a.count(m);
        if (count <= 0) return;
        const bool pool = group >= M;
        const int nc = at(a.slots.n_comp, m), off = m * a.layout.stride();
        const detail::Merge op{pool ? a.layout.block_offset() : detail::kTile,
                               pool ? detail::ceil_div(count, a.bs) : count,
                               pool ? at(a.slots.k_blk_out, m) : at(a.slots.k_sel_out, m),
                               pool ? detail::ceil_div(nc, a.bs) : nc, a.base, a.bs, nc, pool, count};
        int32_t* dst = nullptr;
        if (count == a.total(m) - a.base)
            dst = pool ? at(a.slots.cand_out, m) : at(a.slots.topk_out, m);
        op.run(a.scores + off, a.ids + off, dst, keys, it.get_local_linear_id(), it.get_local_range(0),
               [&](bool global = false) {
                   it.barrier(global ? sycl::access::fence_space::global_and_local
                                     : sycl::access::fence_space::local_space);
               });
    }
};

// Wave-28W: 17..32 slots in one launch per stage instead of two in-order slices of kKernelMaxSlots. Every slot
// is still its own work-group(s) running the same code on the same scratch row, so all bits, scratch included,
// match the slices. A stage carries only the per-slot fields it reads, to keep the argument blocks small
// (536 / 576 / 1064 bytes; a WideTopkSlotsN<32> is 1792).
struct TopkTile {
    int stride, block_offset, bs, tile, base;
    static int total(int nc, int kb, int bs) { return kb ? kb * bs : nc; }
    int count(int nc, int kb) const { return std::min(tile, total(nc, kb, bs) - base); }
};

struct TopkDedupWide32Args {
    const int32_t* cand_in[kWide32Slots];
    int32_t n_comp[kWide32Slots], k_blk_in[kWide32Slots];
    int32_t* ids;
    int stride, block_offset, bs;
};

struct TopkDpasWide32Base {
    int32_t n_comp[kWide32Slots], k_blk_in[kWide32Slots];
    const float *iq, *iw;
    float* scores;
    int32_t* ids;
    TopkTile t;
    int wgs, iters;
};
struct TopkDpasWide32Args : TopkDpasWide32Base {
    const sycl::half* comp_rows_f16[kWide32Slots];
    void set_rows(const WideTopkSlots& s, int M) { std::copy_n(s.comp_rows_f16, M, comp_rows_f16); }
    [[gnu::always_inline]] const sycl::half* keys(int m) const { return at(comp_rows_f16, m); }
};
struct TopkDpasWide32Fp4Args : TopkDpasWide32Base {   // 16 bytes more
    const uint8_t* slab[kWide32Slots];
    size_t data_off, scale_off;
    void set_rows(const WideTopkSlots& s, int M) {
        std::copy_n(s.fp4.slab, M, slab);
        const dsv41_kv_fp4::Fp4SlabLayout l(size_t(s.fp4.rows));
        data_off = l.idx_data_offset;
        scale_off = l.idx_scale_offset;
    }
    [[gnu::always_inline]] detail::Fp4Idx keys(int m) const {
        const uint8_t* p = at(slab, m);
        return p ? detail::Fp4Idx{p + data_off, reinterpret_cast<const uint32_t*>(p + scale_off)}
                 : detail::Fp4Idx{nullptr, nullptr};
    }
};

struct TopkMergeWide32Args {
    int32_t *cand_out[kWide32Slots], *topk_out[kWide32Slots];
    int32_t n_comp[kWide32Slots], k_blk_in[kWide32Slots], k_blk_out[kWide32Slots], k_sel_out[kWide32Slots];
    float* scores;
    int32_t* ids;
    TopkTile t;
    int M;
};
static_assert(sizeof(TopkDedupWide32Args) <= 536 && sizeof(TopkDpasWide32Args) <= 576 &&
              sizeof(TopkDpasWide32Fp4Args) <= 592 && sizeof(TopkMergeWide32Args) <= 1072);

struct TopkDedupWide32Kernel {
    TopkDedupWide32Args a;
    sycl::local_accessor<uint32_t, 1> tmp;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return simt_props(); }
    void operator()(sycl::nd_item<1> it) const {
        const int m = it.get_group(0), nc = at(a.n_comp, m), kb = at(a.k_blk_in, m);
        if (!nc || !kb) return;
        detail::unique_blocks(at(a.cand_in, m), a.ids + m * a.stride + a.block_offset, kb,
                              detail::ceil_div(nc, a.bs), tmp, it.get_local_linear_id(), it.get_local_range(0),
                              [&] { it.barrier(sycl::access::fence_space::local_space); });
    }
};

template<bool FP4>
struct TopkDpasWide32KernelT {
    using Scorer = detail::TopkDpasScorer<true, FP4>;
    static constexpr int rows = Scorer::kThreads * Scorer::kRows;   // per work-group and iteration
    using Args = std::conditional_t<FP4, TopkDpasWide32Fp4Args, TopkDpasWide32Args>;
    Args a;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return dpas_detail::tree_dpas_props(); }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int m = it.get_group(0) / a.wgs, nc = at(a.n_comp, m), kb = at(a.k_blk_in, m);
        const int count = a.t.count(nc, kb);
        if (int(it.get_group(0) % a.wgs) * a.iters * rows >= count) return;
        // As in TopkDpasWideKernel: visible = (pos0 + m + 1) / 1 = nc.
        Scorer{a.keys(m), a.iq, a.iw, a.scores, a.ids, nc - 1 - m, 0, 1, nc, a.t.base, count,
               a.t.bs, a.t.stride, a.t.block_offset, a.wgs, a.iters, kb != 0}(it);
    }
};

using TopkDpasWide32Kernel = TopkDpasWide32KernelT<false>;

struct TopkMergeWide32Kernel {
    TopkMergeWide32Args a;
    sycl::local_accessor<uint64_t, 1> keys;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return simt_props(); }
    void operator()(sycl::nd_item<1> it) const {
        const int group = it.get_group(0), m = group % a.M, nc = at(a.n_comp, m), kb = at(a.k_blk_in, m);
        const int count = a.t.count(nc, kb), bs = a.t.bs;
        if (count <= 0) return;
        const bool pool = group >= a.M;
        const int off = m * a.t.stride;
        const detail::Merge op{pool ? a.t.block_offset : detail::kTile,
                               pool ? detail::ceil_div(count, bs) : count,
                               pool ? at(a.k_blk_out, m) : at(a.k_sel_out, m),
                               pool ? detail::ceil_div(nc, bs) : nc, a.t.base, bs, nc, pool, count};
        int32_t* dst = nullptr;
        if (count == TopkTile::total(nc, kb, bs) - a.t.base) dst = pool ? at(a.cand_out, m) : at(a.topk_out, m);
        op.run(a.scores + off, a.ids + off, dst, keys, it.get_local_linear_id(), it.get_local_range(0),
               [&](bool global = false) {
                   it.barrier(global ? sycl::access::fence_space::global_and_local
                                     : sycl::access::fence_space::local_space);
               });
    }
};
} // namespace wide_detail

namespace wide_detail {
struct TopkPlan { int total = 0, max_in = 0, max_kr = 0, max_kb = 0; };

// Validates s[0..M) and assigns its host outputs in place (k_sel_out,
// k_blk_out; k_blk_in = 0 for an empty slot). Run per slice, and over the
// whole batch for M > kKernelMaxSlots so writes are checked across slices.
template<class S, int N>
TopkPlan plan_topk(S& s, const WideFp4Slabs<N>& fp4, int M, int ratio, bool pick_cand_blocks, int top_k_rows, int bs, int cand_topk_blocks,
                   const detail::Layout& layout, const float* scores, size_t scores_cap, const int32_t* idx,
                   size_t idx_cap, const float* iq, const float* iw, bool dpas_scorer, Buffers& buffers) {
    TopkPlan p;
    for (int m = 0; m < M; ++m) {
        const int nc = s.n_comp[m], kb = s.k_blk_in[m];
        check_count(s.pos[m], nc, ratio);
        const int kr = std::min(nc, top_k_rows);
        const int keep = pick_cand_blocks ? std::min(detail::ceil_div(nc, bs), cand_topk_blocks) : 0;
        s.k_sel_out[m] = kr;
        s.k_blk_out[m] = keep;
        if (!nc) {
            s.k_blk_in[m] = 0;
            continue;
        }
        require(s.cand_in[m] ? !pick_cand_blocks && kb > 0 && kb <= cand_topk_blocks : kb == 0,
                "Invalid wide restricted list");
        buffers.add(detail::comp_span(slot_rows(s, fp4, m), size_t(nc)), false, dpas_scorer ? 16 : 2);
        buffers.add({s.cand_in[m], size_t(kb)}, false);
        buffers.add({s.topk_out[m], size_t(kr)}, true);
        buffers.add({s.cand_out[m], size_t(keep)}, true);
        p.max_in = std::max(p.max_in, kb);
        p.max_kr = std::max(p.max_kr, kr);
        p.max_kb = std::max(p.max_kb, keep);
        p.total = std::max(p.total, kb ? kb * bs : nc);
    }
    const size_t need = p.total ? size_t(M) * layout.stride() : 0;
    require(scores_cap >= need && idx_cap >= need, "Insufficient wide selection scratch");
    buffers.add({scores, need}, true);
    buffers.add({idx, need}, true);
    buffers.add({iq, p.total ? size_t(M) * kIdxHeads * kIdxDim : 0}, false, dpas_scorer ? 16 : 4);
    buffers.add({iw, p.total ? size_t(M) * kIdxHeads : 0}, false);
    buffers.check();
    return p;
}

// One kernel slice (M <= kKernelMaxSlots), pointers biased to its first row.
template<bool FP4 = false>
inline void select_topk_wide_slice(
    sycl::queue& q, KernelWideTopkSlots& slots, const KernelFp4Slabs& slabs, const float* iq, const float* iw, int M, int ratio,
    bool pick_cand_blocks, float* scores, size_t scores_cap, int32_t* idx, size_t idx_cap,
    int top_k_rows, int bs, int cand_topk_blocks, bool fast_topk, bool dpas_scorer, bool merge_wide) {
    require(M >= 1 && M <= kKernelMaxSlots && slabs.on() == FP4, "Invalid wide selection slice");
    const auto layout = detail::layout(top_k_rows, cand_topk_blocks);
    const int tile = detail::kTile / bs * bs;
    SelectionT<FP4> a;
    static_cast<Selection&>(a) = Selection{iq, iw, slots, scores, idx, layout, bs, tile, 0};
    if constexpr (FP4) a.set(slabs);
    Buffers buffers;
    const TopkPlan plan = plan_topk(a.slots, slabs, M, ratio, pick_cand_blocks, top_k_rows, bs, cand_topk_blocks, layout,
                                    scores, scores_cap, idx, idx_cap, iq, iw, dpas_scorer, buffers);
    const int total = plan.total, max_in = plan.max_in, max_kr = plan.max_kr, max_kb = plan.max_kb;
    slots = a.slots;
    const size_t merge_wg = merge_wide && total
                                ? q.get_device().get_info<sycl::info::device::max_work_group_size>() : 0;
    if (max_in) q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> tmp(detail::sort_size(max_in), h);
        h.parallel_for(sycl::nd_range<1>{size_t(M) * 256, 256}, TopkDedupWideKernel{a, tmp});
    });
    while (a.base < total) {
        const int count = std::min(total - a.base, tile);
        if (dpas_scorer) {
            using Scorer = detail::TopkDpasScorer<true, FP4>;
            const int wgs = detail::ceil_div(count, Scorer::kThreads * Scorer::kRows);
            q.parallel_for(sycl::nd_range<1>{size_t(M) * wgs * Scorer::kThreads, Scorer::kThreads},
                           TopkDpasWideKernelT<FP4>{a, wgs});
        } else if (fast_topk) {
            q.submit([&](sycl::handler& h) {
                using K = TopkFastWideKernelT<FP4>;
                const int tiles = detail::ceil_div(count, K::tile_rows);
                detail::LocalFloats tmp(K::query_size + kIdxHeads, h);
                h.parallel_for(sycl::nd_range<1>{size_t(M) * tiles * 256, 256}, K{a, tiles, tmp});
            });
        } else {
            q.parallel_for(sycl::nd_range<1>{size_t(M) * count * 16, 16}, TopkScalarWideKernelT<FP4>{a, count});
        }
        const int cap = detail::sort_size(std::max(count + max_kr, max_kb ? detail::ceil_div(count, bs) + max_kb : 0));
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint64_t, 1> keys(cap, h);
            const size_t groups = size_t(M) * (max_kb ? 2 : 1);
            const size_t lanes = groups <= detail::kTopkMergeWideGroups && merge_wg >= 512
                                     ? detail::topk_merge_lanes(cap, merge_wg) : 256;
            h.parallel_for(sycl::nd_range<1>{groups * lanes, lanes}, TopkMergeWideKernel{a, M, keys});
        });
        a.base += count;
    }
}

// Wave-28W scorer geometry. A work-group splits the query into SLM once and then scores 128 rows per iteration, so
// more iterations share that set-up over more rows. Card-4 sweep: the fewest iterations that keep the live groups
// below one full wave (32 cores x 4 groups of 16 threads) win or tie; a second, part-filled wave costs 10-20 us.
inline int topk_wide32_iters(const TopkTile& t, const int32_t* n_comp, const int32_t* k_blk_in, int M) {
    constexpr int rows = TopkDpasWide32Kernel::rows, wave = 120;
    for (int iters = 1; iters < detail::kTile / rows; ++iters) {
        int groups = 0;
        for (int m = 0; m < M; ++m)
            groups += detail::ceil_div(std::max(0, t.count(n_comp[m], k_blk_in[m])), rows * iters);
        if (groups <= wave) return iters;
    }
    return detail::kTile / rows;
}

// Wave-28W merge width: at most 32..64 groups run here (see detail::topk_merge_lanes).
inline constexpr size_t topk_wide32_merge_lanes(int keys, size_t max_wg = 1024) {
    return detail::topk_merge_lanes(keys, max_wg);
}

// The dpas_scorer stages of select_topk_wide_slice over a whole 17..32 slot batch that plan_topk has validated.
template<bool FP4 = false>
inline void select_topk_wide32(sycl::queue& q, const WideTopkSlots& s, const TopkPlan& p, const float* iq,
                               const float* iw, int M, float* scores, int32_t* idx, const detail::Layout& layout,
                               int bs) {
    require(M > kKernelMaxSlots && M <= kWide32Slots, "Invalid 32-slot wide selection");
    TopkDedupWide32Args d{};
    typename TopkDpasWide32KernelT<FP4>::Args c{};
    c.set_rows(s, M);
    TopkMergeWide32Args g{};
    for (int m = 0; m < M; ++m) {
        d.cand_in[m] = s.cand_in[m];
        g.cand_out[m] = s.cand_out[m];
        g.topk_out[m] = s.topk_out[m];
        d.n_comp[m] = c.n_comp[m] = g.n_comp[m] = s.n_comp[m];
        d.k_blk_in[m] = c.k_blk_in[m] = g.k_blk_in[m] = s.k_blk_in[m];
        g.k_blk_out[m] = s.k_blk_out[m];
        g.k_sel_out[m] = s.k_sel_out[m];
    }
    c.iq = iq;
    c.iw = iw;
    c.scores = g.scores = scores;
    d.ids = c.ids = g.ids = idx;
    d.stride = layout.stride();
    d.block_offset = layout.block_offset();
    d.bs = bs;
    g.M = M;
    const size_t max_wg = q.get_device().get_info<sycl::info::device::max_work_group_size>();
    TopkTile t{layout.stride(), layout.block_offset(), bs, detail::kTile / bs * bs, 0};
    if (p.max_in) q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> tmp(detail::sort_size(p.max_in), h);
        h.parallel_for(sycl::nd_range<1>{size_t(M) * 256, 256}, TopkDedupWide32Kernel{d, tmp});
    });
    while (t.base < p.total) {
        using K = TopkDpasWide32KernelT<FP4>;
        const int count = std::min(p.total - t.base, t.tile);
        c.t = g.t = t;
        c.iters = topk_wide32_iters(t, c.n_comp, c.k_blk_in, M);
        c.wgs = detail::ceil_div(count, K::rows * c.iters);
        q.parallel_for(sycl::nd_range<1>{size_t(M) * c.wgs * K::Scorer::kThreads, K::Scorer::kThreads}, K{c});
        const int cap = detail::sort_size(
            std::max(count + p.max_kr, p.max_kb ? detail::ceil_div(count, bs) + p.max_kb : 0));
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint64_t, 1> keys(cap, h);
            const size_t groups = size_t(M) * (p.max_kb ? 2 : 1);
            const size_t lanes = topk_wide32_merge_lanes(cap, max_wg);
            h.parallel_for(sycl::nd_range<1>{groups * lanes, lanes}, TopkMergeWide32Kernel{g, keys});
        });
        t.base += count;
    }
}
} // namespace wide_detail

// cand_in[m] selects restricted scoring for that slot only. The lengths are
// host outputs, assigned before return. Device outputs follow queue order.
// Slice i uses scratch rows [16 i, 16 i + n) exactly as one M-row launch would.
// wide32 (needs dpas_scorer): 17..32 slots take that one launch per stage, with equal bits; more slots run
// as [0,32), [32,64), .., a tail of 1..16 slots through the 16-slot kernels.
// merge_wide (Wave-28Y): slices of 1..16 slots merge with 512 or 1024 lanes instead of 256, with equal bits.
inline bool select_lightning_topk_wide(
    sycl::queue& q, WideTopkSlots& slots, const float* iq, const float* iw, int M, int ratio,
    bool pick_cand_blocks, float* scores, size_t scores_cap, int32_t* idx, size_t idx_cap,
    int top_k_rows = kTopK, int bs = kCandBlockSize, int cand_topk_blocks = kCandTopKBlocks,
    bool fast_topk = false, bool dpas_scorer = false, bool wide32 = false, bool merge_wide = true) {
    using namespace wide_detail;
    check_shape(q, M, ratio);
    const auto layout = detail::layout(top_k_rows, cand_topk_blocks);
    require(bs > 0 && bs <= detail::kTile, "Invalid wide candidate block size");
    bool any = true;
    if (M > kKernelMaxSlots) {
        WideTopkSlots all = slots;
        Buffers buffers;
        const TopkPlan plan = plan_topk(all, all.fp4, M, ratio, pick_cand_blocks, top_k_rows, bs, cand_topk_blocks, layout,
                                        scores, scores_cap, idx, idx_cap, iq, iw, dpas_scorer, buffers);
        const size_t max_wg = q.get_device().get_info<sycl::info::device::max_work_group_size>();
        const bool dpas_al16 = ((uintptr_t(scores) | uintptr_t(idx)) & 15u) == 0 && (layout.stride() & 3) == 0;
        if (wide32 && dpas_scorer && dpas_al16 && max_wg >= 256) {
            slots = all;
            if (M <= kWide32Slots) {
                if (slots.fp4.on()) select_topk_wide32<true>(q, slots, plan, iq, iw, M, scores, idx, layout, bs);
                else select_topk_wide32(q, slots, plan, iq, iw, M, scores, idx, layout, bs);
                return true;
            }
            // Wave-32: the whole batch is validated above. Each slice then runs what a batch of its own length would.
            for (int i = 0; i < wide32_slice_count(M); ++i) {
                const WideSlice x = wide32_slice(M, i);
                const size_t off = plan.total ? size_t(x.first) * size_t(layout.stride()) : 0;
                const float* siq = iq ? iq + size_t(x.first) * kIdxHeads * kIdxDim : nullptr;
                const float* siw = iw ? iw + size_t(x.first) * kIdxHeads : nullptr;
                float* ss = scores ? scores + off : nullptr;
                int32_t* si = idx ? idx + off : nullptr;
                const size_t sc = scores_cap - std::min(scores_cap, off), ic = idx_cap - std::min(idx_cap, off);
                const auto run = [&]<bool FP4>() {
                    if (x.count <= kKernelMaxSlots) {
                        KernelWideTopkSlots ks = slice_wide_slots(slots, x);
                        select_topk_wide_slice<FP4>(q, ks, slice_wide_slabs(slots.fp4, x), siq, siw, x.count, ratio,
                                                    pick_cand_blocks, ss, sc, si, ic, top_k_rows, bs, cand_topk_blocks,
                                                    fast_topk, dpas_scorer, merge_wide);
                        return;
                    }
                    WideTopkSlots part = shift_wide_slots(slots, x);
                    Buffers own;
                    const TopkPlan p = plan_topk(part, part.fp4, x.count, ratio, pick_cand_blocks, top_k_rows, bs,
                                                 cand_topk_blocks, layout, ss, sc, si, ic, siq, siw, dpas_scorer, own);
                    select_topk_wide32<FP4>(q, part, p, siq, siw, x.count, ss, si, layout, bs);
                };
                if (slots.fp4.on()) run.template operator()<true>();
                else run.template operator()<false>();
            }
            return true;
        }
        any = plan.total > 0;
    }
    const size_t stride = layout.stride();
    for (int i = 0; i < wide_slice_count(M); ++i) {
        const WideSlice x = wide_slice(M, i);
        // With no work anywhere the scratch is never touched; keep it unbiased.
        const size_t off = any ? size_t(x.first) * stride : 0;
        KernelWideTopkSlots ks = slice_wide_slots(slots, x);
        const auto run = [&]<bool FP4>() {
        select_topk_wide_slice<FP4>(q, ks, slice_wide_slabs(slots.fp4, x), iq ? iq + size_t(x.first) * kIdxHeads * kIdxDim : nullptr,
                               iw ? iw + size_t(x.first) * kIdxHeads : nullptr, x.count, ratio, pick_cand_blocks,
                               scores ? scores + off : nullptr, scores_cap - std::min(scores_cap, off),
                               idx ? idx + off : nullptr, idx_cap - std::min(idx_cap, off), top_k_rows, bs,
                               cand_topk_blocks, fast_topk, dpas_scorer, merge_wide);
        };
        if (slots.fp4.on()) run.template operator()<true>();
        else run.template operator()<false>();
        unslice_wide_outputs(slots, ks, x);
    }
    return true;
}

#endif
} // namespace b70::dsv41_attn
