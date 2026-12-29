#pragma once
// M7 / K02, Wave-41A. One launch steps the Qwen4 GDN recurrence of several slots (B70_WIDE_GDN_BATCH). The arithmetic
// and the last-reader protocol remain GdnFusedStepKernel's: a work-group runs run_head() on its slot's own arguments.
//
// State layouts, for FP32 and FP16 recurrent state:
//   deferred, dc_mode (B70_WIDE_DCGDN): two SSM slabs per slot. A span of >= 2 rows reads the active slab, writes only its last
//     state to the spare one and keeps its normalized Q/K/V rows, so a full accept flips the pair and a partial accept
//     replays the kept rows in place (launch_replay, one launch for every slot). A one-row span is always committed:
//     it updates the active slab in place, with no stored rows, no flip and no replay.
//   ring: one SSM slab per conv slab. Row m's state goes to slab (active + m) % n.
// The conv taps use the ring in both layouts.
#include "xe2_gdn_fused.hpp"
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace b70::m7::gdn {
namespace gf = ::b70::gdn_fused;

struct Span {
    int first = 0, rows = 0, slot = 0, conv_active = 0, ssm_active = 0;
};

// Spans travel to the device as packed words. Kernels select one by constant indices: a run-time index into an array
// of kernel arguments would put that array in private memory.
struct Batch {
    static constexpr int kMaxSpans = 8, kMaxTotalRows = 64;
    uint32_t words[kMaxSpans]{};
    int count = 0, longest = 0;

    static constexpr uint32_t encode(const Span& d) noexcept {
        return uint32_t(d.first) | uint32_t(d.rows) << 8 | uint32_t(d.slot) << 16 |
               uint32_t(d.conv_active) << 20 | uint32_t(d.ssm_active) << 24;
    }
    static constexpr Span decode(uint32_t w) noexcept {
        return {int(w & 0xFFu), int((w >> 8) & 0xFFu), int((w >> 16) & 0xFu), int((w >> 20) & 0xFu), int((w >> 24) & 0xFu)};
    }
    void push(const Span& d) noexcept {
        words[count++] = encode(d);
        if (d.rows > longest) longest = d.rows;
    }
    Span span(int b) const noexcept {
        return [&]<int... I>(std::integer_sequence<int, I...>) {
            return decode(((I == b ? words[I] : 0u) | ...));
        }(std::make_integer_sequence<int, kMaxSpans>{});
    }
};

// The slab that holds a slot's state after a deferred verify of `rows` rows that kept the first `kept` of them.
inline int next_ssm_slab(int active, int rows, int kept) noexcept {
    return (rows >= 2 && kept == rows) ? (active ^ 1) : active;
}

// Do every check before enqueuing even a clear. The graph already owns position and slot validation. Recheck the
// indexing assumptions here so a rejected batch can use the per-span launcher. slabs / ssm_slabs: conv and SSM slabs per
// slot; ssm_active == nullptr: the SSM ring follows the conv ring.
inline bool pack(Batch& out, const int32_t* slots, const int32_t* pos, int M, const int* conv_active,
                 const int* ssm_active, int capacity, int slabs, int ssm_slabs) {
    if (!slots || !pos || !conv_active || M < 1 || M > Batch::kMaxTotalRows || capacity < 1 ||
        capacity > Batch::kMaxSpans || slabs < 2 || slabs > 8 || ssm_slabs < 2 || ssm_slabs > 8) return false;
    if (!ssm_active) ssm_active = conv_active;
    Batch next{};
    unsigned used = 0;
    for (int first = 0; first < M;) {
        const int s = slots[first];
        if (s < 0 || s >= capacity || (used & (1u << s)) || pos[first] < 0 ||
            conv_active[s] < 0 || conv_active[s] >= slabs || ssm_active[s] < 0 || ssm_active[s] >= ssm_slabs) return false;
        used |= 1u << s;
        int end = first + 1;
        while (end < M && slots[end] == s) {
            if (pos[end] < 0 || int64_t(pos[end]) - pos[first] != end - first) return false;
            ++end;
        }
        if (end - first > slabs) return false;   // <= 8 rows: far below the 64 KiB SLM limit
        next.push({first, end - first, s, conv_active[s], ssm_active[s]});
        first = end;
    }
    out = next;
    return true;
}

// Partially accepted spans of a deferred verify: row block b is [offsets[b], offsets[b + 1]) of one slot and keeps its
// first 1 + accepted[b] rows. The result's spans carry the kept row counts.
inline Batch replay_spans(const int32_t* slots, const int* offsets, const int* accepted, int B, const int* ssm_active,
                          int capacity = Batch::kMaxSpans) {
    if (B < 0 || B > Batch::kMaxSpans || capacity < 1 || capacity > Batch::kMaxSpans)
        throw std::logic_error("gdn: replay batch size or capacity out of range");
    if (B > 0 && (!slots || !offsets || !accepted || !ssm_active))
        throw std::logic_error("gdn: null replay span input");
    Batch out{};
    unsigned used = 0;
    for (int b = 0; b < B; ++b) {
        const int first = offsets[b], end = offsets[b + 1];
        if (first < 0 || end < first || end > Batch::kMaxTotalRows)
            throw std::logic_error("gdn: replay span offset out of range");
        const int rows = end - first, acc = accepted[b];
        if (acc < 0) throw std::logic_error("gdn: negative replay accept count");
        const int kept = 1 + acc;
        if (rows < 2 || kept >= rows) continue;
        if (out.count == Batch::kMaxSpans)
            throw std::logic_error("gdn: replay span count overflow");
        const int slot = slots[first];
        if (slot < 0 || slot >= capacity || (used & (1u << slot)))
            throw std::logic_error("gdn: replay slot invalid or duplicated");
        for (int r = first + 1; r < end; ++r) {
            if (slots[r] != slot) throw std::logic_error("gdn: replay span mixes slots");
        }
        const int active = ssm_active[slot];
        if (active < 0 || active >= 2)
            throw std::logic_error("gdn: replay active SSM slab out of range");
        used |= 1u << slot;
        out.push({first, kept, slot, 0, active});
    }
    return out;
}

// a is the unshifted base (slot 0, slab 0, row 0) with actual layer strides. Its q/k/v_store are the bases of the kept
// rows (deferred only). State offsets count elements of State, whatever the pointer type of the argument struct.
template <class State>
inline float* state_at(float* base, size_t elems) { return reinterpret_cast<float*>(reinterpret_cast<State*>(base) + elems); }

template <class State>
inline gf::StepArgs slice(gf::StepArgs a, const Span& d, int ordinal, int hk, int hv, int width, bool dc_mode) {
    const size_t first = size_t(d.first);
    a.qkvz_in += first * a.in_row_stride;
    a.g += first * hv;
    a.beta += first * hv;
    a.z_base += first * a.z_row_stride;
    a.norm_out += first * hv * width;
    a.conv_state += size_t(d.slot) * a.conv_ring_n * a.conv_snap_stride;
    a.conv_ring_active = d.conv_active;
    if (dc_mode) {
        const bool keep = d.rows >= 2;
        float* const slot_state = state_at<State>(a.ssm_state, size_t(d.slot) * 2 * a.ssm_snap_stride);
        a.ssm_state = state_at<State>(slot_state, size_t(d.ssm_active) * a.ssm_snap_stride);
        a.final_only_dst = keep ? state_at<State>(slot_state, size_t(d.ssm_active ^ 1) * a.ssm_snap_stride) : nullptr;
        a.q_store = keep ? a.q_store + first * hk * width : nullptr;
        a.k_store = keep ? a.k_store + first * hk * width : nullptr;
        a.v_store = keep ? a.v_store + first * hv * width : nullptr;
        a.ssm_ring_n = a.ssm_ring_active = 0;
    } else {
        a.ssm_state = state_at<State>(a.ssm_state, size_t(d.slot) * a.ssm_ring_n * a.ssm_snap_stride);
        a.ssm_ring_active = d.ssm_active;
    }
    if (a.qk_arrive) {
        a.qk_arrive += size_t(ordinal) * hk;
        a.qk_arrive_count = size_t(hk);
    }
    a.M = d.rows;
    return a;
}

// A deferred verify's kept rows. State pointers as in slice(): slot 0's first slab of this layer.
struct ReplayArgs {
    const float* k = nullptr;      // [rows, H_k * S] normalized keys
    const float* v = nullptr;      // [rows, H_v * S]
    const float* g = nullptr;      // [rows, H_v]
    const float* beta = nullptr;   // [rows, H_v]
    float* ssm_state = nullptr;
    size_t ssm_snap_stride = 0;
    int H_k = 0, H_v = 0, hv_offset = 0, hf_v_per_k = 0;
    bool state_f16 = false;
};

#ifndef B70_SHARED_HOST_ONLY
template <int S, class State>
struct Grid {
    gf::StepArgs base;
    Batch batch;
    int hk, hv, offset, ratio, readers;
    float scale;
    bool dc_mode;
    sycl::local_accessor<float, 1> slm;
    sycl::local_accessor<int, 1> last;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const int group = int(it.get_group(0));
        const int b = group / hv;
        const auto a = slice<State>(base, batch.span(b), b, hk, hv, S, dc_mode);
        // The functor consumes the real span length, never padded rows.
        gf::GdnFusedStepKernel<S, false, State> step{
            a.qkvz_in, a.in_row_stride, a.conv_w, a.conv_state, a.conv_snap_stride,
            a.conv_ring_n, a.conv_ring_active, a.g, a.beta, a.z_base, a.z_row_stride,
            a.z_col_offset, a.ssm_norm, reinterpret_cast<State*>(a.ssm_state), a.ssm_snap_stride, a.ssm_ring_n,
            a.ssm_ring_active, reinterpret_cast<State*>(a.final_only_dst), a.norm_out, a.xebit4_signs, a.xebit4_sign_off,
            a.q_store, a.k_store, a.v_store, a.M, hk, hv, offset, ratio, hk * S, hv * S,
            a.eps, scale, a.qk_arrive, readers, slm, last, nullptr, DdTreePlan{}};
        step.run_head(it, group - b * hv);
    }
};

// Clears the active slabs of fresh slots (position 0) and steps every span in one launch. base: slot 0, slab 0, row 0
// of the layer. ssm_active != nullptr selects the deferred layout. False: nothing was enqueued.
template <int S>
inline bool try_launch(sycl::queue& q, const gf::Plan& p, gf::StepArgs base, const int32_t* slots, const int32_t* pos,
                       int M, const int* conv_active, const int* ssm_active, int capacity) {
    const bool dc_mode = ssm_active != nullptr;
    Batch batch;
    if (!q.is_in_order() || !p.fusable() || p.S() != S || !base.conv_snap_stride || !base.ssm_snap_stride ||
        base.final_only_dst || (dc_mode ? (!base.q_store || !base.k_store || !base.v_store)
                                         : (base.q_store || base.k_store || base.v_store)) ||
        !pack(batch, slots, pos, M, conv_active, ssm_active, capacity, base.conv_ring_n, dc_mode ? 2 : base.conv_ring_n) ||
        base.qk_arrive_count < p.counters_needed(batch.count)) return false;
    base.M = batch.longest;
    base.ssm_ring_n = dc_mode ? 0 : base.conv_ring_n;
    base.conv_ring_active = base.ssm_ring_active = 0;
    if (p.readers_per_k() == 1) base.qk_arrive = nullptr;
    gf::check_step_args(p, base, S);
    const int ssm_slabs = dc_mode ? 2 : base.conv_ring_n;
    const size_t width = base.state_f16 ? sizeof(sycl::half) : sizeof(float);
    const size_t cbytes = size_t(p.conv_dim()) * 3 * sizeof(float);
    const size_t sbytes = size_t(p.v_dim()) * S * width;
    for (int b = 0; b < batch.count; ++b) {
        const Span d = batch.span(b);
        if (pos[d.first] != 0) continue;
        q.memset(base.conv_state + size_t(d.slot * base.conv_ring_n + d.conv_active) * base.conv_snap_stride, 0, cbytes);
        q.memset(reinterpret_cast<uint8_t*>(base.ssm_state) +
                     size_t(d.slot * ssm_slabs + d.ssm_active) * base.ssm_snap_stride * width, 0, sbytes);
    }
    constexpr size_t wg = gf::GdnFusedStepKernel<S>::WG;
    const size_t groups = size_t(batch.count) * p.H_v();
    auto submit = [&]<class State>() {
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(gf::slm_floats(S, batch.longest), h);
            sycl::local_accessor<int, 1> last(1, h);
            h.parallel_for(sycl::nd_range<1>(groups * wg, wg),
                Grid<S, State>{base, batch, p.H_k(), p.H_v(), p.hv_offset(), p.hf_v_per_k(),
                               p.readers_per_k(), 1.0f / std::sqrt(float(S)), dc_mode, slm, last});
        }));
    };
    if (base.state_f16) submit.template operator()<sycl::half>();
    else submit.template operator()<float>();
    return true;
}

// S_k from S_0 and the first k kept rows of every span, in place. The state arithmetic is Phase 3 of
// GdnFusedStepKernel: the same eight columns per lane in the same order, the same sub-group reduction, registers in FP32
// across rows and one State rounding at the end. The outputs already exist, so the queries are not needed.
// One sub-group owns R rows of a head: no shared memory and no barrier.
template <int S, class State>
struct ReplayKernel {
    static constexpr int SG = 16, N_P = S / SG, R = 4;
    static constexpr int WG_SG = S / R;          // one V head
    const float* k;
    const float* v;
    const float* g;
    const float* beta;
    State* ssm;
    size_t stride;
    Batch batch;
    int hk, hv, offset, ratio;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<2> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int h_v = int(it.get_group(1));
        const int j0 = int(sg.get_group_linear_id()) * R;
        const int h_k = gf::k_head_of(h_v, hk, offset, ratio);
        const Span d = batch.span(int(it.get_group(0)));
        State* const tile = ssm + size_t(d.slot * 2 + d.ssm_active) * stride + size_t(h_v * S + j0) * S;
        float m[R][N_P];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int p = 0; p < N_P; ++p) m[r][p] = float(tile[r * S + lane + p * SG]);

        for (int row = d.first; row < d.first + d.rows; ++row) {
            const float decay = sycl::exp(g[row * hv + h_v]);
            const float bv = beta[row * hv + h_v];
            const float* kp = k + (size_t(row) * hk + h_k) * S;
            const float* vp = v + (size_t(row) * hv + h_v) * S + j0;
            float kr[N_P];
            #pragma unroll
            for (int p = 0; p < N_P; ++p) kr[p] = kp[lane + p * SG];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    m[r][p] *= decay;
                    dot += m[r][p] * kr[p];
                }
                const float delta = (vp[r] - sycl::reduce_over_group(sg, dot, sycl::plus<float>())) * bv;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) m[r][p] += delta * kr[p];
            }
        }

        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int p = 0; p < N_P; ++p) tile[r * S + lane + p * SG] = State(m[r][p]);
    }
};

template <int S>
inline void launch_replay(sycl::queue& q, const ReplayArgs& a, const Batch& batch) {
    if (batch.count == 0) return;
    if (!a.k || !a.v || !a.g || !a.beta || !a.ssm_state || a.H_k <= 0 || a.H_v <= 0 ||
        a.ssm_snap_stride < size_t(a.H_v) * S * S || a.hv_offset < 0 || a.hf_v_per_k < 0)
        throw std::invalid_argument("gdn: bad replay arguments");
    gf::require_in_order(q);
    auto submit = [&]<class State>() {
        using KT = ReplayKernel<S, State>;
        constexpr size_t wg = size_t(KT::WG_SG) * KT::SG;
        prof_emit(q.parallel_for(sycl::nd_range<2>({size_t(batch.count), size_t(a.H_v) * wg}, {1, wg}),
            KT{a.k, a.v, a.g, a.beta, reinterpret_cast<State*>(a.ssm_state), a.ssm_snap_stride, batch,
               a.H_k, a.H_v, a.hv_offset, a.hf_v_per_k}));
    };
    if (a.state_f16) submit.template operator()<sycl::half>();
    else submit.template operator()<float>();
}
#endif
} // namespace b70::m7::gdn
