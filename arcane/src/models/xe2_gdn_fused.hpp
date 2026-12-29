#pragma once
// shared/xe2_gdn_fused.hpp — Wave-8X single-launch Qwen4 Gated DeltaNet decode / verify step (b70::gdn_fused).
//
// One launch per GDN layer replaces the two-kernel decode chain
//     Conv1dSiluL2NormSplitKernel  (conv1d + SiLU + conv-window shift + per-head L2 norm of Q/K, Q/K/V split)
//   + GdnStepNormSigQwen4Kernel    (delta-rule recurrence + gated RMSNorm + sigmoid(z) [+ XeBit4 signed FWHT])
// for M = 1..15 rows (decode M = 1, MTP / DFlash-2 chain verify M = 2..8, DDTree verify, prompt tails < 16) and
// keeps Q/K/V in shared local memory instead of a global round trip. Clean-room Xe2 SYCL; the idea of a single
// fused GDN step kernel is credited to tolewis/TensorFold #6769 (concept only, no code taken).
//
// Exactness: every floating-point expression is the unfused chain's own, in the same order (conv taps
// ((s0*w0 + s1*w1) + s2*w2) + cur*w3, SiLU y / (1 + exp(-y)), the conv kernel's two-level sub-group L2 reduction,
// the recurrence's per-lane p-order dot products and sub-group reductions, the gated norm and FWHT). Output, SSM
// state, conv state and DC-GDN replay rows are bit-identical to the chain (0 ULP). The device gate that proves it
// lives next to this header: shared/test_gdn_fused_gpu.cpp (fused vs unfused over successive launches).
//
// Work split: one work-group per local V head (exactly the recurrence kernel's geometry: S/2 sub-groups of 16, two
// state rows per sub-group). Before the recurrence the work-group runs the conv for the three heads it reads: its
// K head's Q and K channels and its own V channels. A K head is read by `readers_per_k` V heads (2 for Qwen4), so
// its Q/K conv is computed redundantly (bit-identical) by each of them, and its Q/K conv state must be written by
// exactly one of them, after all of them have read the old state. The work-groups of one K head count their
// arrivals on a device atomic (qk_arrive[h_k], zero between launches) once they have consumed the old state; the
// last to arrive writes the Q/K conv state (and the DC-GDN Q/K replay rows) and resets the counter. Nobody waits
// on anybody, so there is no inter-work-group spin and no co-residency assumption. V channels belong to one
// work-group and are written in place exactly as the chain does.
//
// Memory ordering of the hand-off: every reader work-item's global reads of the old Q/K taps -> work-group barrier
// with a global + local fence -> tid 0's device-scope acq_rel fetch_add (release) ... the last reader's tid 0
// fetch_add (acquire) -> s_last in SLM -> work-group barrier with a global + local fence -> the elected writer
// work-items' global stores. The barriers are converged (every work-item reaches them). The launchers require an
// in-order queue: kernel completion orders one launch's state writes and counter reset before the next launch.
//
// Host-only (-DB70_SHARED_HOST_ONLY): the plan, the argument checks and the tree-plan check for test_shared_cpu.

#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "platform.hpp"
#include "xe2_ops.hpp"   // DdTreePlan and its accessors (host-safe part)

namespace b70 {
namespace gdn_fused {

// Largest M the fused kernel takes (its norm sub-groups [0, M) must stay clear of the Q/K writer sub-groups).
inline constexpr int kMaxRows = 16;
inline constexpr int kMaxWideRows = 64;   // Qwen4Graph::MAX_WIDE_SLOTS

// Local K head read by local V head h_v (the recurrence kernels' mapping). Preconditions (checked by Plan::make):
// H_k > 0, h_v >= 0, hv_offset >= 0, hf_v_per_k >= 0. The global V head hv_offset + h_v is formed in unsigned 32-bit
// arithmetic: two non-negative ints sum to at most 2^32 - 2, so the sum is exact (no signed overflow, no wrap) and
// so are the division and modulo; the result is in [0, H_k) and equals the 64-bit expression (test_shared_cpu checks
// INT_MAX offsets). Not int64: the GPU emulates 64-bit division, which cost ~0.3 us per fused launch (Wave-8X fix
// round, card 5 microbench). Host census and both kernels use this one function.
inline int k_head_of(int h_v, int H_k, int hv_offset, int hf_v_per_k) noexcept {
    const uint32_t hv = static_cast<uint32_t>(hv_offset) + static_cast<uint32_t>(h_v);
    return static_cast<int>((hf_v_per_k > 0) ? ((hv / static_cast<uint32_t>(hf_v_per_k)) % static_cast<uint32_t>(H_k))
                                             : (hv % static_cast<uint32_t>(H_k)));
}

// Number of local V heads reading each local K head when that number is the same (>= 1) for every K head, else 0.
// 0 means the fused step cannot own every Q/K conv channel exactly once (e.g. TP without Q/K sharding, where a rank
// holds K heads none of its V heads read): the caller keeps the unfused chain. Init-time census (allocates); a
// launch never calls it (the Plan carries the result).
inline int uniform_readers_per_k(int H_k, int H_v, int hv_offset, int hf_v_per_k) {
    if (H_k <= 0 || H_v <= 0 || hv_offset < 0 || hf_v_per_k < 0) return 0;
    if (H_v % H_k != 0) return 0;   // a uniform count c needs c * H_k == H_v
    std::vector<int> cnt(static_cast<size_t>(H_k), 0);
    for (int h_v = 0; h_v < H_v; ++h_v) ++cnt[static_cast<size_t>(k_head_of(h_v, H_k, hv_offset, hf_v_per_k))];
    const int want = H_v / H_k;
    for (int c : cnt)
        if (c != want) return 0;
    return want;
}

// A rank's validated fused-GDN head plan. Built once (graph init) and passed to every launch, so a launch does no
// head census and no heap allocation. A default-constructed or rejected plan is not fusable (the caller keeps the
// unfused chain). make() rejects: S other than 64 / 128, non-positive head counts, negative offsets, channel widths
// (2 * H_k * S + H_v * S) or wide counter indices (kMaxWideRows * H_k) that do not fit in int, and K heads that are
// not read by a uniform number of local V heads.
class Plan {
public:
    Plan() = default;
    static Plan make(int S, int H_k, int H_v, int hv_offset, int hf_v_per_k) {
        Plan p;
        if ((S != 64 && S != 128) || H_k <= 0 || H_v <= 0 || hv_offset < 0 || hf_v_per_k < 0) return p;
        const int64_t qk = static_cast<int64_t>(H_k) * S;
        const int64_t v = static_cast<int64_t>(H_v) * S;
        if (2 * qk + v > static_cast<int64_t>(INT_MAX)) return p;
        if (static_cast<int64_t>(kMaxWideRows) * H_k > static_cast<int64_t>(INT_MAX)) return p;
        const int rpk = uniform_readers_per_k(H_k, H_v, hv_offset, hf_v_per_k);
        if (rpk < 1) return p;
        p.S_ = S;
        p.H_k_ = H_k;
        p.H_v_ = H_v;
        p.hv_offset_ = hv_offset;
        p.hf_ = hf_v_per_k;
        p.rpk_ = rpk;
        return p;
    }
    bool fusable() const noexcept { return rpk_ >= 1; }
    int readers_per_k() const noexcept { return rpk_; }
    int S() const noexcept { return S_; }
    int H_k() const noexcept { return H_k_; }
    int H_v() const noexcept { return H_v_; }
    int hv_offset() const noexcept { return hv_offset_; }
    int hf_v_per_k() const noexcept { return hf_; }
    int qk_dim() const noexcept { return H_k_ * S_; }                 // fits: checked by make()
    int v_dim() const noexcept { return H_v_ * S_; }
    int conv_dim() const noexcept { return 2 * H_k_ * S_ + H_v_ * S_; }
    // Arrival counters a launch needs: one per local K head and row (chain launches use one row).
    size_t counters_needed(int rows) const noexcept {
        return (rpk_ > 1 && rows > 0) ? static_cast<size_t>(rows) * static_cast<size_t>(H_k_) : 0u;
    }

private:
    int S_ = 0, H_k_ = 0, H_v_ = 0, hv_offset_ = 0, hf_ = 0, rpk_ = 0;
};

// SLM floats of one fused work-group: Q, K, V rows (activated, then normalized), recurrence outputs, output-gate
// sigmoids, raw Q/K conv inputs (for the Q/K conv-state write), norm weights, FWHT signs, per-row decay and beta,
// L2 partial sums. S = 128, M = 16: 14,880 floats = 58.1 KiB.
inline size_t slm_floats(int S, int M) noexcept {
    const size_t m = static_cast<size_t>(M), s = static_cast<size_t>(S);
    return 7 * m * s + 2 * s + 2 * m + 2 * m * (s / 16);
}

struct StepArgs {
    // conv1d input rows and weights
    const float* qkvz_in = nullptr;
    int in_row_stride = 0;                  // >= conv_dim
    const float* conv_w = nullptr;          // [conv_dim, 4]
    // conv state: ring mode (conv_ring_n > 1) -> slab 0 of the ring (reads slab conv_ring_active, row m's post-state
    // goes to slab (active + m) % n); otherwise the active slab, updated in place. Same contract as
    // launch_conv1d_silu_l2norm_split_strided. conv_snap_stride: 0 = conv_dim * 3, else >= conv_dim * 3.
    float* conv_state = nullptr;
    size_t conv_snap_stride = 0;
    int conv_ring_n = 0;
    int conv_ring_active = 0;
    // gates from the beta/alpha kernel
    const float* g = nullptr;               // [M, H_v]
    const float* beta = nullptr;            // [M, H_v]
    // output gate + norm: z of row m, V head h, column i at z_base[m * z_row_stride + z_col_offset + h * S + i]
    const float* z_base = nullptr;
    int z_row_stride = 0;                   // >= z_col_offset + H_v * S
    int z_col_offset = 0;                   // >= 0
    const float* ssm_norm = nullptr;        // [S]
    // SSM state: same contract as launch_gdn_step_norm_sig_qwen4_impl. ssm_snap_stride: 0 = H_v * S * S, else >= it.
    float* ssm_state = nullptr;
    size_t ssm_snap_stride = 0;
    int ssm_ring_n = 0;
    int ssm_ring_active = 0;
    float* final_only_dst = nullptr;
    // outputs
    float* norm_out = nullptr;              // [M, H_v * S]
    const int8_t* xebit4_signs = nullptr;   // S == 128 only: fused Block-128 signed FWHT of norm_out
    int xebit4_sign_off = 0;                // >= 0; signs read at [off, off + H_v * S)
    float* q_store = nullptr;               // optional (DC-GDN replay): normalized Q rows [M, H_k * S]
    float* k_store = nullptr;               // optional: normalized K rows [M, H_k * S]
    float* v_store = nullptr;               // optional: V rows [M, H_v * S]
    int M = 0;
    float eps = 0.0f;
    // Q/K conv-state ownership (plan.readers_per_k() > 1): zero-initialised arrival counters, >= H_k of them.
    uint32_t* qk_arrive = nullptr;
    size_t qk_arrive_count = 0;
    // The legacy float* fields carry device addresses. In half mode ssm_state
    // and final_only_dst point to half storage. Strides always count elements.
    bool state_f16 = false;
};

// Wide (continuous batching) step arguments: B sequences, one row each, every row on its own state slot d_slots[b];
// a slot whose d_pos[b] == 0 starts from zero history. d_slots / d_pos are device data the caller has validated
// (distinct slots inside both slot strides' allocations).
struct WideArgs {
    const float* qkvz_in = nullptr;
    int in_row_stride = 0;                  // >= conv_dim
    const float* conv_w = nullptr;
    float* conv_state = nullptr;            // slot 0's [conv_dim, 3] for this layer
    size_t conv_slot_stride = 0;            // >= conv_dim * 3
    const float* g = nullptr;               // [B, H_v]
    const float* beta = nullptr;            // [B, H_v]
    const float* z_base = nullptr;
    int z_row_stride = 0;                   // >= z_col_offset + H_v * S
    int z_col_offset = 0;                   // >= 0
    const float* ssm_norm = nullptr;
    float* ssm_state = nullptr;             // slot 0's [H_v, S, S] for this layer
    size_t ssm_slot_stride = 0;             // >= H_v * S * S
    float* norm_out = nullptr;              // [B, H_v * S]
    const int32_t* d_slots = nullptr;
    const int32_t* d_pos = nullptr;
    int B = 0;
    float eps = 0.0f;
    uint32_t* qk_arrive = nullptr;          // [B * H_k] zero-initialised (plan.readers_per_k() > 1)
    size_t qk_arrive_count = 0;
    // As in StepArgs, a packed ssm_state uses a stride in half elements.
    bool state_f16 = false;
};

namespace detail {
inline void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(what);
}
// Row geometry shared by the chain and wide launches.
inline void check_rows(const Plan& p, int in_row_stride, int z_row_stride, int z_col_offset) {
    require(in_row_stride >= p.conv_dim(), "gdn_fused: input row stride below the conv width");
    require(z_col_offset >= 0, "gdn_fused: negative z column offset");
    require(static_cast<int64_t>(z_row_stride) >= static_cast<int64_t>(z_col_offset) + p.v_dim(),
            "gdn_fused: z row stride below z column offset + H_v * S");
}
} // namespace detail

// Validates a chain / tree launch against its plan (throws std::invalid_argument). No allocation.
inline void check_step_args(const Plan& p, const StepArgs& a, int S) {
    using detail::require;
    require(p.fusable() && p.S() == S, "gdn_fused: launch needs a fusable plan built for this S");
    require(a.M >= 1 && a.M <= kMaxRows, "gdn_fused: bad row count");
    require(a.qkvz_in && a.conv_w && a.conv_state && a.g && a.beta && a.z_base && a.ssm_norm && a.ssm_state &&
            a.norm_out, "gdn_fused: missing buffer");
    require(p.readers_per_k() <= 1 || (a.qk_arrive != nullptr && a.qk_arrive_count >= p.counters_needed(1)),
            "gdn_fused: missing arrival counters");
    detail::check_rows(p, a.in_row_stride, a.z_row_stride, a.z_col_offset);
    const size_t conv_min = static_cast<size_t>(p.conv_dim()) * 3u;
    const size_t ssm_min = static_cast<size_t>(p.H_v()) * static_cast<size_t>(S) * static_cast<size_t>(S);
    require(a.conv_snap_stride == 0 || a.conv_snap_stride >= conv_min, "gdn_fused: conv slab stride too small");
    require(a.ssm_snap_stride == 0 || a.ssm_snap_stride >= ssm_min, "gdn_fused: SSM slab stride too small");
    require(a.conv_ring_n >= 0 && a.ssm_ring_n >= 0, "gdn_fused: negative ring size");
    require(a.conv_ring_n <= 1 || (a.conv_ring_active >= 0 && a.conv_ring_active < a.conv_ring_n),
            "gdn_fused: bad conv ring");
    require(!(a.ssm_ring_n > 1 && a.final_only_dst == nullptr) ||
            (a.ssm_ring_active >= 0 && a.ssm_ring_active < a.ssm_ring_n), "gdn_fused: bad SSM ring");
    if (a.xebit4_signs != nullptr) {
        require(S == 128, "gdn_fused: FWHT needs S = 128");
        require(a.xebit4_sign_off >= 0 &&
                static_cast<int64_t>(a.xebit4_sign_off) + p.v_dim() <= static_cast<int64_t>(INT_MAX),
                "gdn_fused: bad FWHT sign offset");
    }
}

// Validates a DDTree plan for an M-row verify the way qdf2::finalize_ddtree_meta builds it (throws
// std::invalid_argument). Every index a kernel derives from it is in range: parent < row, DFS pre-order, depth =
// parent depth + 1, ancestor mask = parent mask + own bit (so ddt_anc_at_depth(anc, x) is a row <= the current one
// for every x < depth), save / restore slots < kDdTreeSlots, a restore only at a later child and only from its
// parent's live save slot, no save into a live slot, every slot freed by its last child, final row in range.
inline void check_tree_plan(const DdTreePlan& t, int M) {
    using detail::require;
    require(t.n == M && M >= 2 && M <= kDdTreeRows, "gdn_fused: tree rows != M or outside 2..8");
    require(t.final_row >= 0 && t.final_row < t.n, "gdn_fused: tree final row out of range");
    int last_child[kDdTreeRows];
    for (int i = 0; i < kDdTreeRows; ++i) last_child[i] = -1;
    for (int r = 0; r < t.n; ++r) {
        const int praw = ddt_nib(t.parent4, r);
        const int p = ddt_parent(t, r);
        if (r == 0) {
            require(praw == 0xF && ddt_depth(t, 0) == 0 && ddt_anc(t, 0) == 1u, "gdn_fused: bad tree root");
            continue;
        }
        require(p >= 0 && p < r, "gdn_fused: tree parent must precede its child");
        require(((ddt_anc(t, r - 1) >> p) & 1u) != 0u, "gdn_fused: tree rows are not in DFS pre-order");
        require(ddt_depth(t, r) == ddt_depth(t, p) + 1, "gdn_fused: tree depth != parent depth + 1");
        require(ddt_anc(t, r) == (ddt_anc(t, p) | (1u << r)), "gdn_fused: tree ancestor mask != parent mask + row");
        last_child[p] = r;
    }
    unsigned live = 0u;
    for (int r = 0; r < t.n; ++r) {
        const int sraw = ddt_nib(t.save4, r), rraw = ddt_nib(t.restore4, r);
        require(sraw == 0xF || sraw < kDdTreeSlots, "gdn_fused: tree save slot out of range");
        require(rraw == 0xF || rraw < kDdTreeSlots, "gdn_fused: tree restore slot out of range");
        const int p = ddt_parent(t, r);
        const int rs = ddt_restore(t, r);
        if (r > 0 && p != r - 1) {
            const int ps = ddt_save(t, p);
            require(rs >= 0 && rs == ps && ((live >> rs) & 1u) != 0u,
                    "gdn_fused: a later child must restore its parent's live save slot");
            if (last_child[p] == r) live &= ~(1u << rs);
        } else {
            require(rs < 0, "gdn_fused: restore on the root or a first child");
        }
        const int ss = ddt_save(t, r);
        if (ss >= 0) {
            require(((live >> ss) & 1u) == 0u, "gdn_fused: tree save into a live slot");
            live |= 1u << ss;
        }
    }
    // A slot saved by a row whose later children never restore it stays live: harmless (nothing reads it).
}

// Validates a wide launch against its plan (throws std::invalid_argument). No allocation.
inline void check_wide_args(const Plan& p, const WideArgs& a, int S) {
    using detail::require;
    require(p.fusable() && p.S() == S, "gdn_fused: launch needs a fusable plan built for this S");
    require(a.B >= 1 && a.B <= kMaxWideRows, "gdn_fused: bad wide batch");
    require(a.d_slots && a.d_pos && a.qkvz_in && a.conv_w && a.conv_state && a.g && a.beta && a.z_base &&
            a.ssm_norm && a.ssm_state && a.norm_out, "gdn_fused: missing wide buffer");
    require(p.readers_per_k() <= 1 || (a.qk_arrive != nullptr && a.qk_arrive_count >= p.counters_needed(a.B)),
            "gdn_fused: missing or too few wide arrival counters");
    detail::check_rows(p, a.in_row_stride, a.z_row_stride, a.z_col_offset);
    require(a.conv_slot_stride >= static_cast<size_t>(p.conv_dim()) * 3u, "gdn_fused: conv slot stride too small");
    require(a.ssm_slot_stride >= static_cast<size_t>(p.H_v()) * static_cast<size_t>(S) * static_cast<size_t>(S),
            "gdn_fused: SSM slot stride too small");
}

} // namespace gdn_fused
} // namespace b70

#ifndef B70_SHARED_HOST_ONLY
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace b70 {
namespace gdn_fused {

// The XMX prefill, replay and unfused recurrence kernels have an FP32 ABI.
// Stage just one layer in the unused tail of the allocation. Only the active
// ring entry is read, only written entries are packed, and sparse wide rows
// use the same device slot map as the recurrence.
template<bool Pack>
struct StateTransfer {
    sycl::half* packed;
    float* scratch;
    size_t packed_stride, layer;
    const int32_t* slots;
    int active, ring;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<2> it) const {
        const int row = int(it.get_global_id(0));
        const int slot = slots ? slots[row] : (active + row) % ring;
        const size_t i = it.get_global_id(1);
        auto& h = packed[slot * packed_stride + i];
        auto& f = scratch[slot * layer + i];
        if constexpr (Pack) h = sycl::half(f);
        else f = float(h);
    }
};

template<bool Pack>
inline void transfer_state(sycl::queue& q, float* storage, float* scratch, size_t stride, size_t layer,
                           int count = 1, int active = 0, int ring = 1, const int32_t* slots = nullptr) {
    // S=64/128, so every layer contains a whole number of work-groups.
    prof_emit(q.parallel_for(sycl::nd_range<2>({size_t(count), layer}, {1, 256}),
        StateTransfer<Pack>{reinterpret_cast<sycl::half*>(storage), scratch, stride, layer, slots, active, ring}));
}

// FP32-only operators see the original layout when scratch is null. Otherwise
// load the live state into compact FP32 scratch and commit only written slots.
// A speculative final-only write uses a second layer so rejection preserves S0.
struct StateWork {
    float* state;
    float* final;
    size_t stride;
    float* packed;
    size_t packed_stride;
    int active, ring;
    const int32_t* slots;

    static StateWork load(sycl::queue& q, float* input, float* dst, size_t stride, size_t layer,
                          float* scratch, int active = 0, int ring = 1,
                          const int32_t* slots = nullptr, int rows = 1) {
        if (!scratch) return {input, dst, stride, nullptr, 0, 0, 1, nullptr};
        transfer_state<false>(q, input, scratch, stride, layer, rows, active, ring, slots);
        return {scratch, dst ? scratch + layer : nullptr, layer, dst ? dst : input, stride, active, ring, slots};
    }

    void store(sycl::queue& q, int rows) const {
        if (!packed) return;
        const int count = slots ? rows : (rows < ring ? rows : ring);
        transfer_state<true>(q, packed, final ? final : state, packed_stride, stride, count, active, ring, slots);
    }
};

template <int S_CONST, bool TREE = false, class State = float>
struct GdnFusedStepKernel {
    static_assert(S_CONST == 64 || S_CONST == 128, "the fused GDN step covers S = 64 and S = 128 only");
    static constexpr int SG    = 16;
    static constexpr int WG_SG = S_CONST / 2;    // recurrence geometry: 64 SGs (S=128) / 32 SGs (S=64), 2 rows per SG
    static constexpr int WG    = WG_SG * SG;     // 1024 / 512 work-items
    static constexpr int N_P   = S_CONST / SG;   // state columns per lane: 8 / 4
    static constexpr int NSG_H = S_CONST / SG;   // sub-groups per head in the conv phase: 8 / 4
    static constexpr int CONV_T = 3 * S_CONST;   // conv work-items: Q head, K head, V head channels
    static constexpr int QK_T   = 2 * S_CONST;   // Q/K conv-state writer work-items (the last 2*S work-items)
    static constexpr int PF_T   = WG - CONV_T;   // work-items idle in the conv phase: prefetch the step's inputs
    static_assert(CONV_T < WG, "conv phase needs 3*S work-items and some prefetch work-items");
    static_assert((WG - QK_T) / SG >= kMaxRows, "Q/K writer sub-groups must not overlap the norm sub-groups");

    const float* qkvz_in;
    int in_row_stride;
    const float* conv_w;
    float* conv_state;
    size_t conv_snap_stride;
    int conv_ring_n;
    int conv_ring_active;
    const float* g;
    const float* beta;
    const float* z_base;
    int z_row_stride;
    int z_col_offset;
    const float* ssm_norm;
    State* ssm_state;
    size_t ssm_snap_stride;
    int ssm_ring_n;
    int ssm_ring_active;
    State* final_only_dst;
    float* norm_out;
    const int8_t* xebit4_signs;
    int xebit4_sign_off;
    float* q_store;
    float* k_store;
    float* v_store;
    int M, H_k, H_v, hv_offset, hf_v_per_k, qk_dim, v_dim;
    float eps, q_scale;
    uint32_t* qk_arrive;
    int readers_per_k;
    sycl::local_accessor<float, 1> slm;      // slm_floats(S_CONST, M)
    sycl::local_accessor<int, 1> s_last;     // [1]: this WG is the last reader of its K head
    float* tree_S = nullptr;                 // TREE only: [kDdTreeSlots][H_v * S * S]
    DdTreePlan tree{};

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    // TREE: input at logical offset x on row m's ancestor path (x < 0: committed taps i0, i1, i2).
    float tree_tap(uint32_t anc, int x, int c, float i0, float i1, float i2) const {
        if (x >= 0) return qkvz_in[static_cast<size_t>(ddt_anc_at_depth(anc, x)) * in_row_stride + c];
        return x == -3 ? i0 : (x == -2 ? i1 : i2);
    }
    // Same, reading the input rows from the SLM copy (raw: [M][S] for this channel's head, t = channel in head).
    static float tree_tap_slm(const float* raw, uint32_t anc, int x, int t, float i0, float i1, float i2) {
        if (x >= 0) return raw[ddt_anc_at_depth(anc, x) * S_CONST + t];
        return x == -3 ? i0 : (x == -2 ? i1 : i2);
    }

    void operator()(sycl::nd_item<1> it) const {
        run_head(it, static_cast<int>(it.get_group(0)));
    }

    void run_head(sycl::nd_item<1> it, int h_v) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int tid   = sg_id * SG + lane;
        const int h_k   = k_head_of(h_v, H_k, hv_offset, hf_v_per_k);   // overflow-free hv_offset + h_v

        const size_t MS = static_cast<size_t>(M) * S_CONST;
        float* s_q    = &slm[0];
        float* s_k    = s_q + MS;
        float* s_v    = s_k + MS;
        float* s_o    = s_v + MS;
        float* s_sig  = s_o + MS;           // [M][S] sigmoid(z) of the output gate
        float* s_raw  = s_sig + MS;         // [2][M][S] raw conv inputs of the Q and K channels
        float* s_nw   = s_raw + 2 * MS;     // [S] ssm_norm weights
        float* s_sign = s_nw + S_CONST;     // [S] XeBit4 FWHT signs (as float)
        float* s_dec  = s_sign + S_CONST;   // [M] exp(g)
        float* s_beta = s_dec + M;          // [M] beta
        float* ssum   = s_beta + M;         // [2][M][NSG_H] L2 partial sums (Q, K)

        // ---- Phase 0: issue the SSM state loads first (they overlap the conv phase). ----
        const int j0 = sg_id;
        const int j1 = sg_id + WG_SG;
        const int row0 = h_v * S_CONST + j0;
        const int row1 = h_v * S_CONST + j1;
        const bool ring_mode = (final_only_dst == nullptr) && (ssm_ring_n > 1);
        const size_t base_off = ring_mode ? (static_cast<size_t>(ssm_ring_active) * ssm_snap_stride) : 0u;
        State* mptr0 = ssm_state + base_off + static_cast<size_t>(row0) * S_CONST;
        State* mptr1 = ssm_state + base_off + static_cast<size_t>(row1) * S_CONST;
        float m0[N_P], m1[N_P];
        #pragma unroll
        for (int p = 0; p < N_P; ++p) {
            m0[p] = mptr0[lane + p * SG];
            m1[p] = mptr1[lane + p * SG];
        }

        // Q/K conv-state writer work-items: fetch the old taps of their channel now. Only the last reader of this
        // K head uses them, and nobody else writes those channels, so they are the old values in every case.
        const bool conv_ring = (conv_ring_n > 1);
        const bool qk_writer = (tid >= WG - QK_T);
        const int wu = tid - (WG - QK_T);
        const int w_which = qk_writer ? (wu / S_CONST) : 0;
        const int w_t = qk_writer ? (wu - w_which * S_CONST) : 0;
        const int w_c = w_which * qk_dim + h_k * S_CONST + w_t;
        float* w_st = conv_state + (conv_ring ? (static_cast<size_t>(conv_ring_active) * conv_snap_stride) : 0u)
                                 + static_cast<size_t>(w_c) * 3;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
        if (qk_writer) { o0 = w_st[0]; o1 = w_st[1]; o2 = w_st[2]; }

        // ---- Phase 1: conv1d + SiLU for the Q head, K head and V head this WG reads. ----
        if (tid < CONV_T) {
            const int which = tid / S_CONST;              // 0 = Q, 1 = K, 2 = V (uniform per sub-group)
            const int t = tid - which * S_CONST;
            const int c = (which == 0) ? (h_k * S_CONST + t)
                        : ((which == 1) ? (qk_dim + h_k * S_CONST + t) : (2 * qk_dim + h_v * S_CONST + t));
            const float* cw = conv_w + static_cast<size_t>(c) * 4;
            const float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
            float* st = conv_state + (conv_ring ? (static_cast<size_t>(conv_ring_active) * conv_snap_stride) : 0u)
                                   + static_cast<size_t>(c) * 3;
            float s0 = st[0], s1 = st[1], s2 = st[2];
            [[maybe_unused]] const float i0 = s0, i1 = s1, i2 = s2;
            float* xs = (which == 0) ? s_q : ((which == 1) ? s_k : s_v);
            for (int m = 0; m < M; ++m) {
                const float cur = qkvz_in[static_cast<size_t>(m) * in_row_stride + c];
                if constexpr (TREE) {
                    const uint32_t anc = ddt_anc(tree, m);
                    const int d = ddt_depth(tree, m);
                    s0 = tree_tap(anc, d - 3, c, i0, i1, i2);
                    s1 = tree_tap(anc, d - 2, c, i0, i1, i2);
                    s2 = tree_tap(anc, d - 1, c, i0, i1, i2);
                }
                const float y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
                s0 = s1; s1 = s2; s2 = cur;
                const float act = y / (1.0f + sycl::exp(-y));
                xs[m * S_CONST + t] = act;
                if (which < 2) {
                    s_raw[(which * M + m) * S_CONST + t] = cur;
                    const float sg_s = sycl::reduce_over_group(sg, act * act, sycl::plus<float>());
                    if (lane == 0) ssum[(which * M + m) * NSG_H + (sg_id - which * NSG_H)] = sg_s;
                } else {
                    // V channel: this WG is its only reader -> replay copy and conv state written here, as the chain.
                    if (v_store) v_store[static_cast<size_t>(m) * v_dim + static_cast<size_t>(h_v) * S_CONST + t] = act;
                    if (conv_ring) {
                        const int dst_slot = (conv_ring_active + m) % conv_ring_n;
                        float* sp = conv_state + static_cast<size_t>(dst_slot) * conv_snap_stride + static_cast<size_t>(c) * 3;
                        sp[0] = s0; sp[1] = s1; sp[2] = s2;
                    }
                }
            }
            if (which == 2 && !conv_ring) {
                st[0] = s0; st[1] = s1; st[2] = s2;
            }
        } else {
            // Work-items with no conv channel fetch what the recurrence and the norm need after the barriers, so those
            // global round trips overlap the conv phase. Same expressions as the chain (exp(g), 1 / (1 + exp(-z))).
            const int u = tid - CONV_T;
            for (int m = u; m < M; m += PF_T) {
                s_dec[m]  = sycl::exp(g[static_cast<size_t>(m) * H_v + h_v]);
                s_beta[m] = beta[static_cast<size_t>(m) * H_v + h_v];
            }
            for (int i = u; i < S_CONST; i += PF_T) {
                s_nw[i] = ssm_norm[i];
                s_sign[i] = (xebit4_signs != nullptr) ? static_cast<float>(xebit4_signs[xebit4_sign_off + h_v * S_CONST + i]) : 1.0f;
            }
            for (int idx = u; idx < M * S_CONST; idx += PF_T) {
                const int m = idx / S_CONST;
                const int i = idx - m * S_CONST;
                const float zv = z_base[static_cast<size_t>(m) * z_row_stride + z_col_offset + static_cast<size_t>(h_v) * S_CONST + i];
                s_sig[idx] = 1.0f / (1.0f + sycl::exp(-zv));
            }
        }

        // Every work-item of this WG has consumed the old Q/K conv state: count this WG's arrival. The barrier fences
        // global memory as well as SLM, so every reader's global reads of the old taps are ordered before tid 0's
        // device-scope release (P0, Codex Wave-8X audit). The returned count is only needed after the recurrence.
        it.barrier(sycl::access::fence_space::global_and_local);
        uint32_t arrived_before = 0u;
        if (tid == 0 && readers_per_k > 1) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                             sycl::access::address_space::global_space> ctr(qk_arrive[h_k]);
            arrived_before = ctr.fetch_add(1u);
        }

        // ---- Phase 2: per-head L2 norm of Q and K (the conv kernel's two-level reduction). ----
        if (tid < QK_T) {
            const int which = tid / S_CONST;
            const int t = tid - which * S_CONST;
            float* xs = (which == 0) ? s_q : s_k;
            for (int m = 0; m < M; ++m) {
                const float v = (lane < NSG_H) ? ssum[(which * M + m) * NSG_H + lane] : 0.0f;
                const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                float act = xs[m * S_CONST + t];
                act *= sycl::rsqrt(tot + eps);
                xs[m * S_CONST + t] = act;
            }
        }

        it.barrier(sycl::access::fence_space::local_space);

        // ---- Phase 3: delta-rule recurrence over the M rows (GdnStepNormSigQwen4Kernel, Q/K/V from SLM). ----
        [[maybe_unused]] const size_t tree_slot_stride = static_cast<size_t>(H_v) * S_CONST * S_CONST;
        for (int m = 0; m < M; ++m) {
            if constexpr (TREE) {
                const int rs = ddt_restore(tree, m);
                if (rs >= 0) {
                    const float* rp0 = tree_S + static_cast<size_t>(rs) * tree_slot_stride + static_cast<size_t>(row0) * S_CONST;
                    const float* rp1 = tree_S + static_cast<size_t>(rs) * tree_slot_stride + static_cast<size_t>(row1) * S_CONST;
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) {
                        m0[p] = rp0[lane + p * SG];
                        m1[p] = rp1[lane + p * SG];
                    }
                }
            }
            const float decay = s_dec[m];
            const float bv    = s_beta[m];
            const float vv0 = s_v[m * S_CONST + j0];
            const float vv1 = s_v[m * S_CONST + j1];
            const float* kp = s_k + m * S_CONST;
            const float* qp = s_q + m * S_CONST;

            float k_reg[N_P];
            float dot_mk0 = 0.0f, dot_mk1 = 0.0f;
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                const int d = lane + p * SG;
                const float kv = kp[d];
                k_reg[p] = kv;
                m0[p] *= decay;
                m1[p] *= decay;
                dot_mk0 += m0[p] * kv;
                dot_mk1 += m1[p] * kv;
            }
            const float pred0 = sycl::reduce_over_group(sg, dot_mk0, sycl::plus<float>());
            const float pred1 = sycl::reduce_over_group(sg, dot_mk1, sycl::plus<float>());
            const float delta0 = (vv0 - pred0) * bv;
            const float delta1 = (vv1 - pred1) * bv;

            float dot_mq0 = 0.0f, dot_mq1 = 0.0f;
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                const int d = lane + p * SG;
                const float qv = qp[d];
                m0[p] += delta0 * k_reg[p];
                m1[p] += delta1 * k_reg[p];
                dot_mq0 += m0[p] * qv;
                dot_mq1 += m1[p] * qv;
            }
            const float o0 = sycl::reduce_over_group(sg, dot_mq0, sycl::plus<float>()) * q_scale;
            const float o1 = sycl::reduce_over_group(sg, dot_mq1, sycl::plus<float>()) * q_scale;
            if (lane == 0) {
                s_o[m * S_CONST + j0] = o0;
                s_o[m * S_CONST + j1] = o1;
            }

            if constexpr (TREE) {
                const int ss = ddt_save(tree, m);
                if (ss >= 0) {
                    float* wp0 = tree_S + static_cast<size_t>(ss) * tree_slot_stride + static_cast<size_t>(row0) * S_CONST;
                    float* wp1 = tree_S + static_cast<size_t>(ss) * tree_slot_stride + static_cast<size_t>(row1) * S_CONST;
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) {
                        wp0[lane + p * SG] = m0[p];
                        wp1[lane + p * SG] = m1[p];
                    }
                }
                if (m == tree.final_row) {
                    State* wp0 = final_only_dst + static_cast<size_t>(row0) * S_CONST;
                    State* wp1 = final_only_dst + static_cast<size_t>(row1) * S_CONST;
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) {
                        wp0[lane + p * SG] = m0[p];
                        wp1[lane + p * SG] = m1[p];
                    }
                }
            } else if (ring_mode) {
                const int dst_slot = (ssm_ring_active + m) % ssm_ring_n;
                const size_t dst_off = static_cast<size_t>(dst_slot) * ssm_snap_stride;
                State* sptr0 = ssm_state + dst_off + static_cast<size_t>(row0) * S_CONST;
                State* sptr1 = ssm_state + dst_off + static_cast<size_t>(row1) * S_CONST;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    sptr0[lane + p * SG] = m0[p];
                    sptr1[lane + p * SG] = m1[p];
                }
            }
        }

        if (!TREE && !ring_mode) {
            State* wptr0 = final_only_dst ? (final_only_dst + static_cast<size_t>(row0) * S_CONST) : mptr0;
            State* wptr1 = final_only_dst ? (final_only_dst + static_cast<size_t>(row1) * S_CONST) : mptr1;
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                wptr0[lane + p * SG] = m0[p];
                wptr1[lane + p * SG] = m1[p];
            }
        }
        if (tid == 0) {
            s_last[0] = (readers_per_k <= 1 || arrived_before + 1u == static_cast<uint32_t>(readers_per_k)) ? 1 : 0;
        }

        // Publish s_last; the global fence orders tid 0's acquire (the last arrival) before the elected writers'
        // global stores of the Q/K conv state in Phase 5.
        it.barrier(sycl::access::fence_space::global_and_local);

        // ---- Phase 4: gated RMSNorm + sigmoid(z) [+ XeBit4 signed FWHT], one sub-group per row. ----
        if (sg_id < M) {
            const int m = sg_id;
            float ov[N_P];
            float sq = 0.0f;
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                const float v = s_o[m * S_CONST + lane + p * SG];
                ov[p] = v;
                sq += v * v;
            }
            const float tot = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
            const float inv = sycl::rsqrt(tot / static_cast<float>(S_CONST) + eps);
            const float* sgm = s_sig + m * S_CONST;
            float* op        = norm_out + (static_cast<size_t>(m) * H_v + h_v) * S_CONST;
            if constexpr (S_CONST == 128) {
                if (xebit4_signs != nullptr) {
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const int i = lane + p * SG;
                        ov[p] = ov[p] * inv * s_nw[i] * sgm[i] * s_sign[i];
                    }
                    fwht_128_sg16_inplace(sg, lane, ov);
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        op[lane + p * SG] = ov[p];
                    }
                    return;
                }
            }
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                const int i = lane + p * SG;
                op[i] = ov[p] * inv * s_nw[i] * sgm[i];
            }
            return;
        }

        // ---- Phase 5: the last reader of K head h_k writes its Q/K conv state and Q/K replay rows. ----
        if (qk_writer && s_last[0] != 0) {
            if (readers_per_k > 1 && wu == 0) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space> ctr(qk_arrive[h_k]);
                ctr.store(0u);   // every reader of this launch has arrived; the next launch starts after this one
            }
            const float* xs = (w_which == 0) ? s_q : s_k;
            const float* raw = s_raw + static_cast<size_t>(w_which) * MS;
            float* store = (w_which == 0) ? q_store : k_store;
            if (store) {
                for (int m = 0; m < M; ++m)
                    store[static_cast<size_t>(m) * qk_dim + static_cast<size_t>(h_k) * S_CONST + w_t] = xs[m * S_CONST + w_t];
            }
            float s0 = o0, s1 = o1, s2 = o2;
            for (int m = 0; m < M; ++m) {
                const float cur = raw[m * S_CONST + w_t];
                if constexpr (TREE) {
                    const uint32_t anc = ddt_anc(tree, m);
                    const int d = ddt_depth(tree, m);
                    s1 = tree_tap_slm(raw, anc, d - 2, w_t, o0, o1, o2);
                    s2 = tree_tap_slm(raw, anc, d - 1, w_t, o0, o1, o2);
                }
                s0 = s1; s1 = s2; s2 = cur;
                if (conv_ring) {
                    const int dst_slot = (conv_ring_active + m) % conv_ring_n;
                    float* sp = conv_state + static_cast<size_t>(dst_slot) * conv_snap_stride + static_cast<size_t>(w_c) * 3;
                    sp[0] = s0; sp[1] = s1; sp[2] = s2;
                }
            }
            if (!conv_ring) {
                w_st[0] = s0; w_st[1] = s1; w_st[2] = s2;
            }
        }
    }
};

// ------------------------------------------------------------------------------------------------------------
// Wide (continuous batching) step: B sequences, one row each, every row on its own state slot d_slots[b]; a slot
// whose d_pos[b] == 0 starts from zero history. One launch replaces the wide chain
//   launch_conv1d_silu_split_strided_wide + 2 x launch_head_l2_norm + launch_gdn_step_qwen4_wide
//   + launch_gated_rmsnorm_sigmoid_strided
// with the wide chain's own arithmetic: the single-sub-group L2 reduction of launch_head_l2_norm (not the decode
// chain's two-level one), the wide recurrence's zero-state branch, the plain gated norm (no FWHT: the wide ssm_out
// GEMM takes unrotated rows). One work-group per (row b, local V head); Q/K conv state of (slot, K head) is written
// by the last of its readers_per_k readers (qk_arrive[b * H_k + h_k]).
template <int S_CONST, class State = float>
struct GdnFusedWideKernel {
    static_assert(S_CONST == 64 || S_CONST == 128, "the fused GDN wide step covers S = 64 and S = 128 only");
    static constexpr int SG     = 16;
    static constexpr int WG_SG  = S_CONST / 2;
    static constexpr int WG     = WG_SG * SG;
    static constexpr int N_P    = S_CONST / SG;
    static constexpr int CONV_T = 3 * S_CONST;
    static constexpr int QK_T   = 2 * S_CONST;
    static_assert(CONV_T < WG && WG - QK_T >= SG, "conv + prefetch work-items, Q/K writers clear of the norm sub-group");

    const float* qkvz_in;
    int in_row_stride;
    const float* conv_w;
    float* conv_state;
    size_t conv_slot_stride;
    const float* g;
    const float* beta;
    const float* z_base;
    int z_row_stride;
    int z_col_offset;
    const float* ssm_norm;
    State* ssm_state;
    size_t ssm_slot_stride;
    float* norm_out;
    const int32_t* d_slots;
    const int32_t* d_pos;
    int H_k, H_v, hv_offset, hf_v_per_k, qk_dim;
    float eps, q_scale;
    uint32_t* qk_arrive;
    int readers_per_k;
    sycl::local_accessor<float, 1> slm;      // 9 * S + 2
    sycl::local_accessor<int, 1> s_last;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int wg    = static_cast<int>(it.get_group(0));
        const int b     = wg / H_v;
        const int h_v   = wg - b * H_v;
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int tid   = sg_id * SG + lane;
        const int h_k   = k_head_of(h_v, H_k, hv_offset, hf_v_per_k);   // overflow-free hv_offset + h_v
        const int slot  = d_slots[b];
        const bool hist = d_pos[b] > 0;

        float* s_q   = &slm[0];                 // [S]
        float* s_k   = s_q + S_CONST;           // [S]
        float* s_v   = s_k + S_CONST;           // [S]
        float* s_o   = s_v + S_CONST;           // [S]
        float* s_sig = s_o + S_CONST;           // [S]
        float* s_nw  = s_sig + S_CONST;         // [S]
        float* s_raw = s_nw + S_CONST;          // [2][S] raw Q/K conv inputs
        float* s_db  = s_raw + 2 * S_CONST;     // [2] exp(g), beta

        // Phase 0: state rows of this slot (zero for a fresh slot, as the wide recurrence).
        const int j0 = sg_id;
        const int j1 = sg_id + WG_SG;
        State* state_h = ssm_state + static_cast<size_t>(slot) * ssm_slot_stride + static_cast<size_t>(h_v) * S_CONST * S_CONST;
        State* mptr0 = state_h + static_cast<size_t>(j0) * S_CONST;
        State* mptr1 = state_h + static_cast<size_t>(j1) * S_CONST;
        float m0[N_P], m1[N_P];
        if (hist) {
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                m0[p] = mptr0[lane + p * SG];
                m1[p] = mptr1[lane + p * SG];
            }
        } else {
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                m0[p] = 0.0f;
                m1[p] = 0.0f;
            }
        }

        float* slot_conv = conv_state + static_cast<size_t>(slot) * conv_slot_stride;
        const bool qk_writer = (tid >= WG - QK_T);
        const int wu = tid - (WG - QK_T);
        const int w_which = qk_writer ? (wu / S_CONST) : 0;
        const int w_t = qk_writer ? (wu - w_which * S_CONST) : 0;
        float* w_st = slot_conv + static_cast<size_t>(w_which * qk_dim + h_k * S_CONST + w_t) * 3;
        float o1 = 0.0f, o2 = 0.0f;
        if (qk_writer && hist) { o1 = w_st[1]; o2 = w_st[2]; }

        // Phase 1: conv1d + SiLU (wide chain: zero history for a fresh slot), prefetch of the step / norm inputs.
        if (tid < CONV_T) {
            const int which = tid / S_CONST;
            const int t = tid - which * S_CONST;
            const int c = (which == 0) ? (h_k * S_CONST + t)
                        : ((which == 1) ? (qk_dim + h_k * S_CONST + t) : (2 * qk_dim + h_v * S_CONST + t));
            const float* cw = conv_w + static_cast<size_t>(c) * 4;
            const float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
            float* st = slot_conv + static_cast<size_t>(c) * 3;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            if (hist) {
                s0 = st[0]; s1 = st[1]; s2 = st[2];
            }
            const float cur = qkvz_in[static_cast<size_t>(b) * in_row_stride + c];
            const float y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
            const float act = y / (1.0f + sycl::exp(-y));
            float* xs = (which == 0) ? s_q : ((which == 1) ? s_k : s_v);
            xs[t] = act;
            if (which < 2) {
                s_raw[which * S_CONST + t] = cur;
            } else {
                st[0] = s1; st[1] = s2; st[2] = cur;
            }
        } else {
            const int u = tid - CONV_T;
            if (u == 0) {
                s_db[0] = sycl::exp(g[static_cast<size_t>(b) * H_v + h_v]);
                s_db[1] = beta[static_cast<size_t>(b) * H_v + h_v];
            }
            for (int i = u; i < S_CONST; i += WG - CONV_T) {
                s_nw[i] = ssm_norm[i];
                const float zv = z_base[static_cast<size_t>(b) * z_row_stride + z_col_offset + static_cast<size_t>(h_v) * S_CONST + i];
                s_sig[i] = 1.0f / (1.0f + sycl::exp(-zv));
            }
        }

        // Global + local fence: every reader's global reads of the old Q/K taps before tid 0's device-scope release.
        it.barrier(sycl::access::fence_space::global_and_local);
        uint32_t arrived_before = 0u;
        if (tid == 0 && readers_per_k > 1) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                             sycl::access::address_space::global_space> ctr(qk_arrive[b * H_k + h_k]);
            arrived_before = ctr.fetch_add(1u);
        }

        // Phase 2: L2 norm of Q (sub-group 0) and K (sub-group 1), launch_head_l2_norm's single-sub-group order.
        if (sg_id < 2) {
            float* xs = (sg_id == 0) ? s_q : s_k;
            float v[N_P];
            float ss = 0.0f;
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                v[p] = xs[lane + p * SG];
                ss += v[p] * v[p];
            }
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            const float inv = sycl::rsqrt(ss + eps);
            #pragma unroll
            for (int p = 0; p < N_P; ++p) xs[lane + p * SG] = v[p] * inv;
        }

        it.barrier(sycl::access::fence_space::local_space);

        // Phase 3: one-row recurrence (launch_gdn_step_qwen4_wide_impl's arithmetic), state back to the slot.
        {
            const float decay = s_db[0];
            const float bv    = s_db[1];
            float k_reg[N_P];
            float dot_mk0 = 0.0f, dot_mk1 = 0.0f;
            if (hist) {
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    const float kv = s_k[lane + p * SG];
                    k_reg[p] = kv;
                    m0[p] = m0[p] * decay;
                    m1[p] = m1[p] * decay;
                    dot_mk0 += m0[p] * kv;
                    dot_mk1 += m1[p] * kv;
                }
            } else {
                #pragma unroll
                for (int p = 0; p < N_P; ++p) k_reg[p] = s_k[lane + p * SG];
            }
            const float pred0 = sycl::reduce_over_group(sg, dot_mk0, sycl::plus<float>());
            const float pred1 = sycl::reduce_over_group(sg, dot_mk1, sycl::plus<float>());
            const float delta0 = (s_v[j0] - pred0) * bv;
            const float delta1 = (s_v[j1] - pred1) * bv;
            float dot_mq0 = 0.0f, dot_mq1 = 0.0f;
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                const float qv = s_q[lane + p * SG];
                m0[p] += delta0 * k_reg[p];
                m1[p] += delta1 * k_reg[p];
                dot_mq0 += m0[p] * qv;
                dot_mq1 += m1[p] * qv;
            }
            const float o0v = sycl::reduce_over_group(sg, dot_mq0, sycl::plus<float>()) * q_scale;
            const float o1v = sycl::reduce_over_group(sg, dot_mq1, sycl::plus<float>()) * q_scale;
            if (lane == 0) {
                s_o[j0] = o0v;
                s_o[j1] = o1v;
            }
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                mptr0[lane + p * SG] = m0[p];
                mptr1[lane + p * SG] = m1[p];
            }
        }
        if (tid == 0) {
            s_last[0] = (readers_per_k <= 1 || arrived_before + 1u == static_cast<uint32_t>(readers_per_k)) ? 1 : 0;
        }

        // Publish s_last; global + local fence before the elected writers' Q/K conv-state stores.
        it.barrier(sycl::access::fence_space::global_and_local);

        // Phase 4: gated RMSNorm + sigmoid(z) (launch_gated_rmsnorm_sigmoid_strided), sub-group 0.
        if (sg_id == 0) {
            float ov[N_P];
            float sq = 0.0f;
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                const float v = s_o[lane + p * SG];
                ov[p] = v;
                sq += v * v;
            }
            sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
            const float inv = sycl::rsqrt(sq / static_cast<float>(S_CONST) + eps);
            float* op = norm_out + (static_cast<size_t>(b) * H_v + h_v) * S_CONST;
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                const int i = lane + p * SG;
                op[i] = ov[p] * inv * s_nw[i] * s_sig[i];
            }
            return;
        }

        // Phase 5: the last reader of (slot, K head) writes its Q/K conv state: (old[1], old[2], cur).
        if (qk_writer && s_last[0] != 0) {
            if (readers_per_k > 1 && wu == 0) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space> ctr(qk_arrive[b * H_k + h_k]);
                ctr.store(0u);
            }
            w_st[0] = o1;
            w_st[1] = o2;
            w_st[2] = s_raw[w_which * S_CONST + w_t];
        }
    }
};

#ifndef B70_XE_LPG
// Wave-25K: Qwen4 layouts with 16 K and 32 V heads. A group owns one key and
// its two values, so the old Q/K taps have no other readers. No atomic
// election or global fence is needed. Only the two SLM handoffs remain.
// Grouped: HF order, K head h feeds V heads 2h and 2h + 1 (hf_v_per_k == 2).
// Otherwise GGUF order (Wave-26C), V heads h and h + 16 (hf_v_per_k == 0).
namespace paired128 {
namespace ex = sycl::ext::oneapi::experimental;
inline constexpr int S = 128, K = 16, Temp = 4 * S + 4, Out = 2 * S;
template <bool Grouped> constexpr int v_head(int h, int side) { return Grouped ? 2 * h + side : h + side * K; }

// Layout: Q, K, V0, V1, two decay factors and two betas. Subgroups 0..3 compute
// 8 channels per lane, so Q/K normalization needs no shared reduction.
template <bool Grouped = true> inline void prepare(WideArgs a, int pair, sycl::sub_group sg, float* buf) {
    const int b = pair / K, h = pair % K, id = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
    if (id == 4) {
        if (lane < 2) {
            const int v = b * 2 * K + v_head<Grouped>(h, lane);
            buf[4 * S + lane] = sycl::exp(a.g[v]);
            buf[4 * S + 2 + lane] = a.beta[v];
        }
        return;
    }
    if (id >= 4) return;
    const int base = (id < 2 ? id * K + h : 2 * K + v_head<Grouped>(h, id - 2)) * S;
    const bool hist = a.d_pos[b] > 0;
    float x[8], sum = 0;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int c = base + lane + 16 * p;
        float* st = a.conv_state + a.d_slots[b] * a.conv_slot_stride + 3 * c;
        const float* w = a.conv_w + 4 * c;
        const float u = hist ? st[0] : 0, v = hist ? st[1] : 0, t = hist ? st[2] : 0;
        const float cur = a.qkvz_in[size_t(b) * a.in_row_stride + c];
        const float y = u * w[0] + v * w[1] + t * w[2] + cur * w[3];
        st[0] = v;
        st[1] = t;
        st[2] = cur;
        x[p] = y / (1.0f + sycl::exp(-y));
        sum += x[p] * x[p];
    }
    const float inv = id < 2 ? sycl::rsqrt(sycl::reduce_over_group(sg, sum, sycl::plus<float>()) + a.eps) : 1.f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) buf[id * S + lane + 16 * p] = x[p] * inv;
}

template <bool Grouped = true> inline void finish(WideArgs a, int pair, sycl::sub_group sg, const float* out) {
    const int id = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
    if (id >= 2) return;
    const int b = pair / K, head = v_head<Grouped>(pair % K, id);
    float x[8], sum = 0;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        x[p] = out[id * S + lane + 16 * p];
        sum += x[p] * x[p];
    }
    const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, sum, sycl::plus<float>()) / S + a.eps);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int i = lane + 16 * p;
        const float z =
            a.z_base[size_t(b) * a.z_row_stride + a.z_col_offset + head * S + i];
        a.norm_out[(b * 2 * K + head) * S + i] = x[p] * inv * a.ssm_norm[i] * (1.f / (1.f + sycl::exp(-z)));
    }
}

// Each lane owns the same eight columns, in the same order, as GdnFusedWideKernel.
template <class T> struct Striped {
    static void load(sycl::sub_group sg, const T* row, float* m) {
        #pragma unroll
        for (int p = 0; p < 8; ++p) m[p] = float(row[sg.get_local_linear_id() + 16 * p]);
    }
    static void store(sycl::sub_group sg, T* row, const float* m) {
        #pragma unroll
        for (int p = 0; p < 8; ++p) row[sg.get_local_linear_id() + 16 * p] = T(m[p]);
    }
};

template <int Groups, class T = float, class IO = Striped<T>, bool Grouped = true> struct Paired {
    static_assert(Groups >= 8 && Groups <= 64 && 64 % Groups == 0);
    WideArgs a;
    float scale;
    sycl::local_accessor<float, 1> tmp;
    auto get(ex::properties_tag) const {
        return ex::properties{sycl::ext::intel::experimental::grf_size<128>, ex::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const int pair = it.get_group(0), b = pair / K;
        auto sg = it.get_sub_group();
        const int id = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
        float* buf = &tmp[0];
        float* out = buf + Temp;
        prepare<Grouped>(a, pair, sg, buf);
        T* head = reinterpret_cast<T*>(a.ssm_state) + a.d_slots[b] * a.ssm_slot_stride;
        const bool hist = a.d_pos[b] > 0;
        it.barrier(sycl::access::fence_space::local_space);
        // Four rows in flight. Each four-row tile lies entirely within one V head.
        #pragma unroll 1
        for (int first = id * 4; first < 2 * S; first += 4 * Groups) {
            const int hv = first / S;
            T* tile = head + (v_head<Grouped>(pair % K, hv) * S + first % S) * S;
            const float decay = buf[4 * S + hv], beta = buf[4 * S + 2 + hv];
            float m[4][8];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                T* row = tile + r * S;
                if (hist) IO::load(sg, row, m[r]);
                #pragma unroll
                for (int p = 0; p < 8; ++p) m[r][p] = hist ? m[r][p] * decay : 0.f;
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float dot = 0;
                #pragma unroll
                for (int p = 0; p < 8; ++p) dot += m[r][p] * buf[S + lane + 16 * p];
                const float delta =
                    (buf[2 * S + first + r] - sycl::reduce_over_group(sg, dot, sycl::plus<float>())) * beta;
                float y = 0;
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    m[r][p] += delta * buf[S + lane + 16 * p];
                    y += m[r][p] * buf[lane + 16 * p];
                }
                const float val = sycl::reduce_over_group(sg, y, sycl::plus<float>()) * scale;
                if (lane == 0) out[first + r] = val;
                T* row = tile + r * S;
                IO::store(sg, row, m[r]);
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
        finish<Grouped>(a, pair, sg, out);
    }
};

template <int Groups, class T = float, class IO = Striped<T>, bool Grouped = true>
inline void submit(sycl::queue& q, const WideArgs& a) {
    const float scale = 1.f / std::sqrt(float(S));
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> tmp(Temp + Out, h);
        h.parallel_for(sycl::nd_range<1>(a.B * K * Groups * 16, Groups * 16), Paired<Groups, T, IO, Grouped>{a, scale, tmp});
    }));
}
} // namespace paired128
#endif

// The arrival counters and the in-place state need launches on one queue to run in submission order: a second
// launch's arrivals must not interleave with the first's, and its reads must see the first's writes.
inline void require_in_order(const sycl::queue& q) {
    if (!q.is_in_order()) throw std::invalid_argument("gdn_fused: launches need an in-order queue");
}

template <int S_CONST, class State = float>
inline void submit_wide_original(sycl::queue& q, const Plan& plan, const WideArgs& a) {
    static_assert(S_CONST == 64 || S_CONST == 128, "the fused GDN wide step covers S = 64 and S = 128 only");
    using KT = GdnFusedWideKernel<S_CONST, State>;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(S_CONST));
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(static_cast<size_t>(9) * S_CONST + 2, h);
        sycl::local_accessor<int, 1> s_last(1, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(a.B) * static_cast<size_t>(plan.H_v()) * KT::WG, KT::WG),
            KT{a.qkvz_in, a.in_row_stride, a.conv_w, a.conv_state, a.conv_slot_stride, a.g, a.beta,
               a.z_base, a.z_row_stride, a.z_col_offset, a.ssm_norm, reinterpret_cast<State*>(a.ssm_state), a.ssm_slot_stride, a.norm_out,
               a.d_slots, a.d_pos, plan.H_k(), plan.H_v(), plan.hv_offset(), plan.hf_v_per_k(), plan.qk_dim(),
               a.eps, q_scale, a.qk_arrive, plan.readers_per_k(), slm, s_last});
    }));
}

template <int S_CONST>
inline void launch_wide(sycl::queue& q, const Plan& plan, const WideArgs& a) {
    check_wide_args(plan, a, S_CONST);
    require_in_order(q);
#ifndef B70_XE_LPG
    if constexpr (S_CONST == 128) {
        static const bool opt = env_flag("B70_GDN_WIDE_OPT", true);
        // Wave-26C: both head orders, B = 4..32 (1 and 2 rows are faster in the original kernel).
        if (opt && a.B >= 4 && a.B <= 32 && plan.H_k() == 16 && plan.H_v() == 32 &&
            plan.hv_offset() == 0 && (plan.hf_v_per_k() == 2 || plan.hf_v_per_k() == 0)) {
            auto run = [&]<class T>() {
                if (plan.hf_v_per_k() == 2) paired128::submit<16, T>(q, a);
                else paired128::submit<16, T, paired128::Striped<T>, false>(q, a);
            };
            if (a.state_f16) run.template operator()<sycl::half>();
            else run.template operator()<float>();
            return;
        }
    }
#endif
    if (a.state_f16) submit_wide_original<S_CONST, sycl::half>(q, plan, a);
    else submit_wide_original<S_CONST>(q, plan, a);
}

template <int S_CONST, bool TREE, class State = float>
inline void submit_step(sycl::queue& q, const Plan& plan, const StepArgs& a, float* tree_S, const DdTreePlan& tree) {
    using KT = GdnFusedStepKernel<S_CONST, TREE, State>;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(S_CONST));
    const int qk_dim = plan.qk_dim();
    const int v_dim  = plan.v_dim();
    const size_t conv_stride = a.conv_snap_stride ? a.conv_snap_stride : (static_cast<size_t>(plan.conv_dim()) * 3);
    const size_t ssm_stride  = a.ssm_snap_stride ? a.ssm_snap_stride
                                                 : (static_cast<size_t>(plan.H_v()) * S_CONST * S_CONST);
    const size_t n_slm = slm_floats(S_CONST, a.M);
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(n_slm, h);
        sycl::local_accessor<int, 1> s_last(1, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(plan.H_v()) * KT::WG, KT::WG),
            KT{a.qkvz_in, a.in_row_stride, a.conv_w, a.conv_state, conv_stride, a.conv_ring_n, a.conv_ring_active,
               a.g, a.beta, a.z_base, a.z_row_stride, a.z_col_offset, a.ssm_norm,
               reinterpret_cast<State*>(a.ssm_state), ssm_stride, a.ssm_ring_n, a.ssm_ring_active,
               reinterpret_cast<State*>(a.final_only_dst),
               a.norm_out, a.xebit4_signs, a.xebit4_sign_off, a.q_store, a.k_store, a.v_store,
               a.M, plan.H_k(), plan.H_v(), plan.hv_offset(), plan.hf_v_per_k(), qk_dim, v_dim, a.eps, q_scale,
               a.qk_arrive, plan.readers_per_k(), slm, s_last, tree_S, tree});
    }));
}

// Chain launch (decode, MTP ring verify, DC-GDN chain verify, prompt tails): replaces
// launch_conv1d_silu_l2norm_split_strided<S> (M < 16 sequential form) + launch_gdn_step_norm_sig_qwen4_impl<S>
// (or launch_gdn_step_qwen4_impl<S> + launch_gated_rmsnorm_sigmoid_strided for 9 <= M < 16).
template <int S_CONST>
inline void launch_step(sycl::queue& q, const Plan& plan, const StepArgs& a) {
    static_assert(S_CONST == 64 || S_CONST == 128, "the fused GDN step covers S = 64 and S = 128 only");
    check_step_args(plan, a, S_CONST);
    require_in_order(q);
    if (a.state_f16) submit_step<S_CONST, false, sycl::half>(q, plan, a, nullptr, DdTreePlan{});
    else submit_step<S_CONST, false>(q, plan, a, nullptr, DdTreePlan{});
}

// DDTree verify launch: replaces launch_conv1d_silu_l2norm_split_tree<S> + launch_gdn_step_norm_sig_qwen4_tree<S>.
// tree_S: kDdTreeSlots slots of H_v * S * S floats.
template <int S_CONST>
inline void launch_step_tree(sycl::queue& q, const Plan& plan, const StepArgs& a, float* tree_S, const DdTreePlan& tree) {
    static_assert(S_CONST == 64 || S_CONST == 128, "the fused GDN step covers S = 64 and S = 128 only");
    check_step_args(plan, a, S_CONST);
    if (a.conv_ring_n < a.M || a.final_only_dst == nullptr || tree_S == nullptr)
        throw std::invalid_argument("gdn_fused: tree verify needs a conv ring of >= M slabs, a final-state slab and tree slots");
    check_tree_plan(tree, a.M);
    require_in_order(q);
    if (a.state_f16) submit_step<S_CONST, true, sycl::half>(q, plan, a, tree_S, tree);
    else submit_step<S_CONST, true>(q, plan, a, tree_S, tree);
}

} // namespace gdn_fused
} // namespace b70
#endif // B70_SHARED_HOST_ONLY
