#pragma once
// shared/tp_p2p_ink.hpp — Inkling-2-Mini expert-sharded tensor parallelism over 2 or 4 cards (Wave-8V).
//
// Each rank of TP = n holds 128 / n experts of every MoE layer (64 per card at TP = 2, 32 at TP = 4): by default at
// TP = 2 a trained balanced placement per layer, otherwise contiguous ranges [r * 128 / n, (r + 1) * 128 / n);
// INK_TP_PLACE picks another (Placement below, optionally with experts every rank holds). A rank evaluates only the
// routed slots assigned to it, with the one-card per-slot arithmetic:
//   - one-token NVFP4 steps: ShardGate / ShardDownSlots below (compact_decode::Gate / Down's per-slot arithmetic with
//     other ranks' slots skipped);
//   - checks (2..8 rows), prompt steps and the tail layers: the shared launchers with local expert ids (assign_step():
//     -1 marks another rank's slot, and every grouping, product and combine kernel skips negative ids before
//     reading anything of that expert).
// Sums, default (exact, INK_TP_EXACT=1): the ranks exchange the per-slot rows and every rank adds the eight slots of
// each token in the one-card slot order (ExactSlotTail / ExactCombine), so every rank holds the one-card bits: TP = 2
// and 4 give the same outputs as one card, bit for bit, on every path.
// INK_TP_EXACT=0 (partial sums, less exchanged data): each rank sums its own slots in slot order, the first term taken
// as is (acc = v0; acc = acc + vk; +0 when it holds none of the token's experts; SlotSum / the shared combine over
// local ids), and the partials are added in one fixed tree, TP=2 p0 + p1, TP=4 (p0 + p1) + (p2 + p3) (Win #62's
// order). All ranks still agree bit for bit and plain steps, checks and prompt steps agree, but the result differs
// from one card by FP32 association (as Win #62 TP=2/4 does), which can flip near-tied expert choices and tokens.
//
// Exchange: each rank's double-buffered rows live in its own context. PeerMap imports every peer's buffer by
// Level Zero IPC handle (zeMemGetIpcHandle / zeMemOpenIpcHandle) and the sum kernels read it straight from the
// peer's memory. A self-test at init (selftest::plan: distinct power-of-two tags per rank and phase, every ordered
// reader / source pair and the full tree, through the production reduce kernel) must reproduce the expected values on
// every rank, or nothing stays mapped and the caller stages through host memory instead (4 KiB-aligned pageable
// buffers; the same sum kernels then read local copies, so both modes give the same bits).
// Exported buffers belong to the process (ExchangePool: one context per card, at most ExchangeBook::max_per_device
// buffers per card, reused by later graphs, each exported once): Intel NEO caches imported mappings by dma-buf FD
// number, so a handle put back lets the next export reuse the FD and alias a stale buffer (shared/tp_allreduce.hpp),
// and an export holds host pages 1:1 while its FD lives. Imports are closed in release(), after every queue has drained.
//
// QueueFence: host wait for an in-order queue through a barrier appended to its immediate command list and a
// host-visible event polled from this thread (falls back to queue::wait_and_throw). Small advancing peer exchanges
// can instead queue the Wave-9L mailbox rendezvous between producer and consumer on the same in-order queue.
//
// Kernels: grf_size<128>, sub-group 16, scalar registers only (no private arrays, no SLM beyond the copied expert
// kernels' partial sums), adds and multiplies only (build with -ffp-contract=off as the rest of the engine). The row
// exchange kernels also have ESIMD 128-byte-burst twins with the same per-lane arithmetic (burst::, Wave-16X;
// B70_INK_TP_ESIMD=0 keeps the SIMT forms).

#include "tp_allreduce.hpp"   // Wave-9L mailbox protocol (TpP2pGpuBarrier)
#include "tp_p2p_ink_host.hpp"
#include "ze_dyn_loader.hpp"
#include "../../src/models/xe2_inkling_ops.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace b70::ink_p2p {

// B70_TP_P2P (default 1): direct peer reads; 0 = host staging. Read once by the caller at construction.
inline bool p2p_requested() { return env_flag("B70_TP_P2P", true); }

using Props = inkling_ops::dense_detail::KernelProperties;

// Expert placement, the sum mode, the fixed tree, the self-test plan and the exchange-buffer book: tp_p2p_ink_host.hpp.

// One token's eight slots: the rank evaluating each (2 bits per slot). A held expert's slot is its holder's; shared
// experts' slots go in slot order to the rank with the fewest slots so far (ties: the lower rank).
inline uint32_t slot_ranks(const int32_t *ids, const int32_t *table, int tp) {
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    uint32_t ranks = 0, open = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int o = entry_owner(table[ids[k]]);
        if (o < 0) { open |= 1u << k; continue; }
        ranks |= uint32_t(o) << (2 * k);
        c0 += o == 0; c1 += o == 1; c2 += o == 2; c3 += o == 3;
    }
    if (open) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (!((open >> k) & 1u)) continue;
            int r = 0, best = c0;
            if (c1 < best) { r = 1; best = c1; }
            if (tp == 4) {
                if (c2 < best) { r = 2; best = c2; }
                if (c3 < best) { r = 3; best = c3; }
            }
            ranks |= uint32_t(r) << (2 * k);
            c0 += r == 0; c1 += r == 1; c2 += r == 2; c3 += r == 3;
        }
    }
    return ranks;
}
inline int slot_rank(uint32_t ranks, int k) { return int(ranks >> (2 * k)) & 3; }

// A layer's placement as the one-token kernels see it. mode 0: contiguous ranges, rank r holds [r << shift,
// (r + 1) << shift) (no table reads: the routed id alone decides, as before placement existed); 1: the table, nothing
// shared (one table read per slot); 2: the table with shared experts (slot_ranks over the token's eight slots). The
// table reads sit between the routed ids and the first weight read of every work-group, so modes 0 and 1 keep that
// chain as short as the placement allows (the full slot_ranks there cost ~4 % of a plain TP = 2 step); the kernels keep
// the routed id in a register across their barrier (re-reading it after the barrier, or loading the scale before it
// in every lane, each cost ~0.6-1.3 us per launch).
struct SlotPlace {
    const int32_t *table;   // this rank's entries of the layer
    int tp, self, mode, shift;   // mode 0: rank r holds [r << shift, (r + 1) << shift)
    // This rank's local index of slot `slot`'s expert (global id e, already read) when this rank evaluates the slot,
    // else -1.
    // Mode: the kernels' compile-time copy of `mode` (each mode is its own kernel, so a contiguous layout runs the
    // code it ran before placement existed; one runtime-mode form measured ~1.3 us slower per launch).
    template<int Mode> int local(const int32_t *ids, int slot, int e) const {
        if constexpr (Mode == 0) {
            (void)ids; (void)slot;
            return (e >> shift) == self ? e - (self << shift) : -1;
        } else if constexpr (Mode == 1) {
            (void)ids; (void)slot;
            const int32_t v = table[e];
            return entry_owner(v) == self ? entry_local(v) : -1;
        } else {
            return slot_rank(slot_ranks(ids, table, tp), slot) == self ? entry_local(table[e]) : -1;
        }
    }
    // The rank evaluating each of one token's eight slots (2 bits per slot).
    template<int Mode> uint32_t ranks(const int32_t *ids) const {
        if constexpr (Mode == 0) {
            uint32_t r = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) r |= uint32_t(ids[k] >> shift) << (2 * k);
            return r;
        } else if constexpr (Mode == 1) {
            uint32_t r = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) r |= uint32_t(entry_owner(table[ids[k]])) << (2 * k);
            return r;
        } else {
            return slot_ranks(ids, table, tp);
        }
    }
};
// Calls f.template operator()<Mode>() for the place's runtime mode.
template<class F> inline void with_mode(int mode, F &&f) {
    if (mode == 0) f.template operator()<0>();
    else if (mode == 1) f.template operator()<1>();
    else f.template operator()<2>();
}

// Steps through the shared launchers (2+ rows, and the one-token tail layers): one work-group of 128 decides the rank
// of every expert for the step (emap[128]: the holder; a shared expert present goes, in expert order, to the rank with
// the least work so far, work = distinct experts for up to 8 rows, routed rows for prompt steps) and writes this rank's
// local id of every slot (local[slots], -1 for another rank's slot). The exact sums read emap.
struct AssignStep : Props {
    const int32_t *ids, *table;
    int32_t *emap, *local;
    int n, self, tp, rows_cost, shared;
    sycl::local_accessor<int, 1> slm;   // [0, 128): routed rows per expert, [128, 256): rank per expert, [256, 260): work
    void operator()(sycl::nd_item<1> it) const {
        using Count = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                       sycl::access::address_space::local_space>;
        const int i = int(it.get_local_linear_id());
        if (!shared) {   // every expert has one holder: no counting, no barrier
            emap[i] = entry_owner(table[i]);
            for (int s = i; s < n; s += experts) {
                const int32_t v = table[ids[s]];
                local[s] = entry_owner(v) == self ? entry_local(v) : -1;
            }
            return;
        }
        slm[i] = 0;
        if (i < 4) slm[256 + i] = 0;
        it.barrier(sycl::access::fence_space::local_space);
        for (int s = i; s < n; s += experts) Count(slm[ids[s]]).fetch_add(1);
        it.barrier(sycl::access::fence_space::local_space);
        const int owner = entry_owner(table[i]), rows = slm[i];
        const int cost = rows_cost ? rows : int(rows > 0);
        if (owner >= 0 && cost) Count(slm[256 + owner]).fetch_add(cost);
        slm[experts + i] = owner;
        it.barrier(sycl::access::fence_space::local_space);
        if (i == 0) {
            int w0 = slm[256], w1 = slm[257], w2 = slm[258], w3 = slm[259];
            for (int e = 0; e < experts; ++e) {
                if (slm[experts + e] >= 0) continue;
                const int c = rows_cost ? slm[e] : int(slm[e] > 0);
                int r = 0, best = w0;
                if (w1 < best) { r = 1; best = w1; }
                if (tp == 4) {
                    if (w2 < best) { r = 2; best = w2; }
                    if (w3 < best) { r = 3; best = w3; }
                }
                slm[experts + e] = r;
                w0 += r == 0 ? c : 0; w1 += r == 1 ? c : 0; w2 += r == 2 ? c : 0; w3 += r == 3 ? c : 0;
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
        emap[i] = slm[experts + i];
        for (int s = i; s < n; s += experts) {
            const int e = ids[s];
            local[s] = slm[experts + e] == self ? entry_local(table[e]) : -1;
        }
    }
};
// table: this rank's [128] entries of the step's layer; slots = rows * 8; rows_cost for prompt steps.
inline void assign_step(sycl::queue &q, const int32_t *ids, const int32_t *table, int32_t *emap, int32_t *local,
                        int slots, int self, int tp, bool rows_cost, bool shared) {
    if (!ids || !table || !emap || !local || slots < 1 || self < 0 || self >= tp || (tp != 2 && tp != 4))
        throw std::invalid_argument("Inkling step expert assignment");
    ScopedProfSink sink(prof_sub_sink().acc, "tp local ids");
    prof_emit(q.submit([&](sycl::handler &ch) {
        sycl::local_accessor<int, 1> slm(2 * experts + 4, ch);
        ch.parallel_for(sycl::nd_range<1>(experts, experts),
                        AssignStep{{}, ids, table, emap, local, slots, self, tp, int(rows_cost), int(shared), slm});
    }));
}

// The one-token NVFP4 experts of this rank, from the global routed ids: slot s is this rank's when slot_ranks assigns
// it here (local index from the table); other slots' work-groups leave at once (before any barrier). The expert scale
// vectors are the whole layer's (indexed by the global id).
// ShardGate: inkling_ops::compact_decode::Gate's work-group (one 16-row block of gate and up rows of one slot).
template<bool Raw, int Mode> struct ShardGate : Props {
    const uint32_t *w, *raw;
    const uint16_t *x;
    uint16_t *h;
    const int32_t *ids;
    SlotPlace place;
    const float *scales;
    sycl::local_accessor<float, 1> partial;
    void operator()(sycl::nd_item<2> it) const {
        namespace cd = inkling_ops::compact_decode;
        const int slot = int(it.get_group(0)), feature = int(it.get_group(1)), ge = ids[slot];
        const int e = place.template local<Mode>(ids, slot, ge);
        if (e < 0) return;
        const auto sg = it.get_sub_group();
        const int sid = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
        const uint32_t *we = w + size_t(e) * 2304 * 2304 / 64 * 9;
        const int seg = sid % 9;
        if constexpr (Raw) {
            const uint32_t *ce = raw + size_t(e) * 2304 * 2304 / 64;
            partial[sid * 16 + lane] = cd::segment<144, true, true>(we, feature, seg, lane, x, ce);
            partial[(sid + 9) * 16 + lane] = cd::segment<144, true, true>(we, feature + 72, seg, lane, x, ce);
        } else {
            partial[sid * 16 + lane] = cd::segment<144, true, false>(we, feature + (sid / 9) * 72, seg, lane, x, nullptr);
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (sid) return;
        float g = 0, u = 0;
#pragma unroll
        for (int i = 0; i < 9; ++i) { g += partial[i * 16 + lane]; u += partial[(9 + i) * 16 + lane]; }
        const float act = nvfp4::detail::act_eval(int(nvfp4::Act::SITU), g, u, scales[ge], true, 4.0f, 25.0f);
        uint16_t *dst = h + (slot * 72 + feature) * 48 + lane;
        nvfp4::detail::split3(act, dst[0], dst[16], dst[32]);
    }
};
// ShardDownSlots: one work-group per (slot, 16-row output block) with one sub-group per K segment (five); the first
// sub-group adds the segments in compact_decode::Down's order (0 + s0 + .. + s4) and stores the slot's weighted value
// total * scale * weight in vals[slot][2304]. Only this rank's slots are written; SlotSum reads exactly those.
// (A first form kept Down's work-group of eight slot sub-groups and summed the slots in place: 24.7 us per layer at
// TP = 2 with half the slots idle; a 40-sub-group variant of it was slower still from occupancy.)
template<bool Raw, int Mode> struct ShardDownSlots : Props {
    const uint32_t *w, *raw;
    const uint16_t *h;
    const int32_t *ids;
    SlotPlace place;
    const float *scales, *weights;
    float *vals;
    sycl::local_accessor<float, 1> partial;   // [5 segments][16]
    void operator()(sycl::nd_item<2> it) const {
        namespace cd = inkling_ops::compact_decode;
        const int slot = int(it.get_group(0)), feature = int(it.get_group(1)), ge = ids[slot];
        const int e = place.template local<Mode>(ids, slot, ge);
        if (e < 0) return;
        const auto sg = it.get_sub_group();
        const int s = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
        const uint32_t *we = w + size_t(e) * 2304 * 1152 / 64 * 9;
        const uint32_t *ce = nullptr;
        if constexpr (Raw) ce = raw + size_t(e) * 2304 * 1152 / 64;
        partial[s * 16 + lane] = cd::segment<72, false, Raw>(we, feature, s, lane, h + slot * 72 * 48, ce);
        it.barrier(sycl::access::fence_space::local_space);
        if (s) return;
        float total = 0;
#pragma unroll
        for (int k = 0; k < 5; ++k) total += partial[k * 16 + lane];
        vals[size_t(slot) * width + feature * 16 + lane] = total * scales[ge] * weights[slot];
    }
};
// One-token NVFP4 experts of this rank (compact layout): vals[8][2304] = the weighted value of each of its slots.
// ids are the global routed ids; place = this rank's view of the layer's placement (w and raw hold its experts in
// local order); gs / ds are the layer's whole scale vectors.
inline void check_place(const SlotPlace &p, const char *what) {
    if ((p.tp != 2 && p.tp != 4) || p.self < 0 || p.self >= p.tp || p.mode < 0 || p.mode > 2 || (p.mode && !p.table) ||
        (p.mode == 0 && (1 << p.shift) != experts / p.tp))
        throw std::invalid_argument(what);
}
inline void shard_decode(sycl::queue &q, nvfp4::Workspace &ws, const uint8_t *gu, const uint8_t *dn, const float *gs,
                         const float *ds, const uint16_t *x, const int32_t *ids, const SlotPlace &place,
                         const float *wt, float *vals, const uint32_t *raw_gu = nullptr,
                         const uint32_t *raw_dn = nullptr) {
    check_place(place, "Inkling sharded expert decode");
    if (!gu || !dn || !gs || !ds || !x || !ids || !wt || !vals || !ws.hparts)
        throw std::invalid_argument("Inkling sharded expert decode");
    auto run = [&]<bool Raw, int Mode>() {
        constexpr int wg = Raw ? 144 : 288;
        {
            ScopedProfSink sink(prof_sub_sink().acc, "nvfp4 experts: shard gate");
            prof_emit(q.submit([&](sycl::handler &ch) {
                sycl::local_accessor<float, 1> partial(288, ch);
                ch.parallel_for(sycl::nd_range<2>({8, 72 * wg}, {1, wg}),
                    ShardGate<Raw, Mode>{{}, reinterpret_cast<const uint32_t*>(gu), raw_gu, x, ws.hparts, ids, place, gs,
                                   partial});
            }));
        }
        ScopedProfSink sink(prof_sub_sink().acc, "nvfp4 experts: shard down");
        prof_emit(q.submit([&](sycl::handler &ch) {
            sycl::local_accessor<float, 1> partial(80, ch);
            ch.parallel_for(sycl::nd_range<2>({8, 144 * 80}, {1, 80}),
                ShardDownSlots<Raw, Mode>{{}, reinterpret_cast<const uint32_t*>(dn), raw_dn, ws.hparts, ids, place, ds, wt,
                                    vals, partial});
        }));
    };
    with_mode(place.mode, [&]<int Mode>() {
        if (raw_gu && raw_dn) run.template operator()<true, Mode>();
        else run.template operator()<false, Mode>();
    });
}

// ---- Reduce (the fixed tree) ------------------------------------------------------------------------------------
// dst[i] = tree(s_0[i], .., s_{TP-1}[i]); s_k is rank k's partial as seen from the launching rank.
template<int TP> struct ReduceRows : Props {
    const float *s0, *s1, *s2, *s3;
    float *dst;
    size_t n;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= n) return;
        if constexpr (TP == 2) dst[i] = tree_sum<2>(s0[i], s1[i], 0.0f, 0.0f);
        else dst[i] = tree_sum<4>(s0[i], s1[i], s2[i], s3[i]);
    }
};

// ---- ESIMD 128-byte peer bursts (Wave-16X) ------------------------------------------------------------------------
// The row exchange kernels (ReduceRows, ExactCombine, GatherRows, WoFold and WoReduce without the one-token tail) each
// have an ESIMD twin in which one work-item (one hardware thread) moves a 32-float, 128-byte chunk of a 2304-float row
// with block loads and stores, instead of 4-byte (ReduceRows) or 16-byte (load4) reads per SIMT work-item: fewer and
// larger PCIe peer read requests. The arithmetic is the SIMT kernel's lane for lane: every SIMD lane does the same
// IEEE-754 adds and multiplies on the same operands in the same order (the same first term, the same slot order, the
// same fixed tree), so both forms give the same bits on every path and TP = 1 / 2 / 4 stay bit-identical.
// B70_INK_TP_ESIMD=0 (or INK_TP_ESIMD=0) keeps the SIMT kernels; a pointer not 16-byte aligned (or, for ReduceRows,
// a length not a whole number of bursts) does too.
namespace burst {
namespace es = sycl::ext::intel::esimd;
constexpr int lanes = 32;                // floats per burst (128 bytes)
constexpr int chunks = width / lanes;    // 72 bursts per 2304-float row
constexpr size_t wg = 8;                 // work-items (hardware threads) per work-group
static_assert(width % lanes == 0, "Inkling exchange rows are whole 128-byte bursts");
using V = es::simd<float, lanes>;
struct Props {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        // ESIMD: one work-item per hardware thread (SYCL sub-group size 1), so no SG16 requirement.
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};
inline bool enabled() {
    static const bool on = env_flag("B70_INK_TP_ESIMD", true) && env_flag("INK_TP_ESIMD", true);
    return on;
}
// Exact 8-slot / 12-segment Lossless folds (ExactCombine, GatherRows, WoFold): 36-SG SIMT load4 hides 8-12 non-posted
// PCIe peer reads across all 32 XeCores better than 9-WG ESIMD on 4x B70 (293.75 vs 284.32 tok/s), whereas 2-4-peer
// partial reduces (ReduceRowsEsimdK / WoReduceEsimdK) win with 128-byte ESIMD bursts (347.46 vs 342.48 tok/s on 4x).
inline bool enabled_exact() {
    static const bool on = enabled() && env_flag("B70_INK_TP_ESIMD_EXACT", false);
    return on;
}
inline bool aligned(const void *p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }
// Every source of the TP ranks and the destination 16-byte aligned (the bursts then share the row base's alignment:
// a row is 9216 bytes and a burst 128).
inline bool usable(int tp, const float *const *src, const void *dst) {
    if (!enabled() || !aligned(dst)) return false;
    for (int r = 0; r < tp; ++r)
        if (!aligned(src[r])) return false;
    return true;
}
inline bool usable_exact(int tp, const float *const *src, const void *dst) {
    return enabled_exact() && usable(tp, src, dst);
}
inline sycl::nd_range<1> range(size_t bursts) { return sycl::nd_range<1>((bursts + wg - 1) / wg * wg, wg); }
SYCL_ESIMD_FUNCTION inline V load(const float *p) {
    return es::block_load<float, lanes>(p, es::properties{es::alignment<16>});
}
SYCL_ESIMD_FUNCTION inline void store(float *p, const V &v) {
    es::block_store<float, lanes>(p, v, es::properties{es::alignment<16>});
}
// VC (the ESIMD back end) contracts a product followed by an add into one mad (a single rounding) even under
// -ffp-contract=off (seen in the .asm of a first ExactCombineEsimdK: acc + v * w as mad). XOR-ing the product's bits
// with a zero the compiler cannot see (a kernel argument the launcher sets to 0, as WideWOESIMDK's zmask) keeps the
// product rounded on its own before the add, as in the SIMT kernels' separate multiply and add.
SYCL_ESIMD_FUNCTION inline V rounded(V v, uint32_t zero) {
    es::simd<uint32_t, lanes> bits = es::simd<uint32_t, lanes>(v.template bit_cast_view<uint32_t>()) ^ zero;
    return V(bits.template bit_cast_view<float>());
}
// tree_sum<TP> per lane: TP = 2 a + b; TP = 4 (a + b) + (c + d).
template<int TP> SYCL_ESIMD_FUNCTION inline V tree(const float *s0, const float *s1, const float *s2, const float *s3,
                                                   size_t at) {
    static_assert(TP == 2 || TP == 4, "Inkling TP is 2 or 4");
    const V a = load(s0 + at), b = load(s1 + at);
    if constexpr (TP == 2) {
        (void)s2; (void)s3;
        return a + b;
    } else {
        const V c = load(s2 + at), d = load(s3 + at);
        const V ab = a + b;
        const V cd = c + d;
        return ab + cd;
    }
}
} // namespace burst
// ReduceRows over n = bursts * 32 floats.
template<int TP> struct ReduceRowsEsimdK : burst::Props {
    const float *s0, *s1, *s2, *s3;
    float *dst;
    size_t bursts;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t i = it.get_global_id(0);
        if (i >= bursts) return;
        const size_t at = i * burst::lanes;
        burst::store(dst + at, burst::tree<TP>(s0, s1, s2, s3, at));
    }
};
// One-token rows: the sum goes straight into the FFN post-convolution tail (Convolution::store, the fused tail of
// compact_decode::launch and of compact_decode::store_tail).
template<int TP> struct ReduceTail : Props {
    const float *s0, *s1, *s2, *s3;
    inkling_ops::compact_decode::Convolution conv;
    void operator()(sycl::nd_item<1> it) const {
        const int c = int(it.get_global_linear_id());
        if constexpr (TP == 2) conv.store(c, tree_sum<2>(s0[c], s1[c], 0.0f, 0.0f));
        else conv.store(c, tree_sum<4>(s0[c], s1[c], s2[c], s3[c]));
    }
};
// This rank's partial for a one-token step: its slots' values added in slot order, the first as is (+0 when it holds
// none of the token's experts), the per-card sum of the file comment. Then one row per rank is exchanged.
// (Summing the slot rows inside the reduce instead, reading the peers' slot rows, was slower: ~9 us per reduce.)
struct SlotSum : Props {
    const float *vals;
    const int32_t *ids;
    SlotPlace place;
    float *out;
    void operator()(sycl::nd_item<1> it) const {
        const int c = int(it.get_global_linear_id()), self = place.self;
        const uint32_t ranks = place.template ranks<0>(ids);   // partial sums: contiguous ranges only
        float p = 0.0f;
        bool a = false;
#pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            if (slot_rank(ranks, slot) != self) continue;
            const float v = vals[size_t(slot) * width + size_t(c)];
            p = a ? p + v : v;
            a = true;
        }
        out[c] = p;
    }
};
inline void slot_sum(sycl::queue &q, const float *vals, const int32_t *ids, const SlotPlace &place, float *out) {
    check_place(place, "Inkling slot sum");
    if (!vals || !ids || !out || place.mode != 0) throw std::invalid_argument("Inkling slot sum");
    ScopedProfSink sink(prof_sub_sink().acc, "nvfp4 experts: slot sum");
    prof_emit(q.parallel_for(sycl::nd_range<1>(width, 128), SlotSum{{}, vals, ids, place, out}));
}
inline void reduce_rows(sycl::queue &q, int tp, const float *const *src, float *dst, size_t n) {
    if ((tp != 2 && tp != 4) || !src || !dst || !n || !src[0] || !src[1] || (tp == 4 && (!src[2] || !src[3])))
        throw std::invalid_argument("Inkling TP reduce");
    const size_t items = (n + 255) / 256 * 256;
    ScopedProfSink sink(prof_sub_sink().acc, "tp reduce");
    if (n % burst::lanes == 0 && burst::usable(tp, src, dst)) {
        const size_t bursts = n / burst::lanes;
        if (tp == 2)
            prof_emit(q.parallel_for(burst::range(bursts),
                                     ReduceRowsEsimdK<2>{{}, src[0], src[1], nullptr, nullptr, dst, bursts}));
        else
            prof_emit(q.parallel_for(burst::range(bursts),
                                     ReduceRowsEsimdK<4>{{}, src[0], src[1], src[2], src[3], dst, bursts}));
        return;
    }
    if (tp == 2)
        prof_emit(q.parallel_for(sycl::nd_range<1>(items, 256), ReduceRows<2>{{}, src[0], src[1], nullptr, nullptr, dst, n}));
    else
        prof_emit(q.parallel_for(sycl::nd_range<1>(items, 256), ReduceRows<4>{{}, src[0], src[1], src[2], src[3], dst, n}));
}
inline void reduce_tail(sycl::queue &q, int tp, const float *const *src, inkling_ops::compact_decode::Convolution conv) {
    if ((tp != 2 && tp != 4) || !src || !src[0] || !src[1] || (tp == 4 && (!src[2] || !src[3])) || !conv.weight ||
        !conv.previous || !conv.residual || !conv.state || !conv.out)
        throw std::invalid_argument("Inkling TP reduce tail");
    ScopedProfSink sink(prof_sub_sink().acc, "tp reduce");
    if (tp == 2)
        prof_emit(q.parallel_for(sycl::nd_range<1>(width, 128), ReduceTail<2>{{}, src[0], src[1], nullptr, nullptr, conv}));
    else
        prof_emit(q.parallel_for(sycl::nd_range<1>(width, 128), ReduceTail<4>{{}, src[0], src[1], src[2], src[3], conv}));
}

// ---- Exact sums (default): the one-card slot order across the ranks -----------------------------------------------
// Every rank leaves its own slots' rows where the one-card kernels leave them (slot s of the step at row s of the
// expert workspace's y), and the eight slots of each token are then added in slot order by a rank that reads each
// slot's row from the rank that evaluated it (slot_ranks for one-token NVFP4 steps, the step's emap otherwise). The
// arithmetic is the one-card kernels', bit for bit:
//   - ExactSlotTail (one-token NVFP4 steps): compact_decode::Down's sum of the weighted slot values, v0 + v1 + .. + v7,
//     then Convolution::store (rows from ShardDownSlots: compact_decode::Down's per-slot arithmetic);
//   - ExactCombine (checks, prompt steps, tail layers): nvfp4 CombineK over the full expert range with top_k 8,
//     acc = v0; acc = acc + vk with vk = y[s] * escale[e] * w[s] (escale skipped when the layer has none).
// One-token steps and checks: every rank sums every token. Prompt steps (split): each token is summed by one rank
// only, token_rank() (the rank that evaluated most of its slots, so the fewest peer rows; ties rotate with the token),
// into its exchanged rows, and every rank then copies each finished row from its rank (GatherRows): about half the
// peer reads of summing every token everywhere, at the cost of a second exchange.
// Four channels per work-item: 16-byte reads, so fewer and larger peer requests (a 4-byte form took 31 us per
// eight-token check against 17 us); per channel the same arithmetic. The eight reads of a work-item are independent
// (rank from the routed id, then one scalar select of the base; no private arrays).
template<int TP>
inline const float *pick(const float *s0, const float *s1, const float *s2, const float *s3, int r) {
    if constexpr (TP == 2) {
        (void)s2; (void)s3;
        return r == 0 ? s0 : s1;
    } else {
        return r < 2 ? (r == 0 ? s0 : s1) : (r == 2 ? s2 : s3);
    }
}
template<int TP> inline int token_rank(const int32_t *ids, const int32_t *emap, int t) {
    if constexpr (TP == 2) {
        int k0 = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) k0 += emap[ids[t * 8 + k]] == 0;
        return k0 > 4 ? 0 : k0 < 4 ? 1 : (t & 1);
    } else {
        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int o = emap[ids[t * 8 + k]];
            c0 += o == 0; c1 += o == 1; c2 += o == 2; c3 += o == 3;
        }
        int best = -1, pick_r = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = (t + j) & 3, c = r < 2 ? (r == 0 ? c0 : c1) : (r == 2 ? c2 : c3);
            if (c > best) { best = c; pick_r = r; }
        }
        return pick_r;
    }
}
using f4 = sycl::vec<float, 4>;
inline const f4 &load4(const float *p) { return *reinterpret_cast<const f4 *>(p); }
template<int TP, int Mode> struct ExactSlotTail : Props {
    const float *s0, *s1, *s2, *s3;
    const int32_t *ids;
    SlotPlace place;
    inkling_ops::compact_decode::Convolution conv;
    void operator()(sycl::nd_item<1> it) const {
        const int c = int(it.get_global_linear_id()) * 4;
        const uint32_t ranks = place.template ranks<Mode>(ids);
        f4 sum{0.0f};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const f4 v = load4(pick<TP>(s0, s1, s2, s3, slot_rank(ranks, k)) + size_t(k) * width + size_t(c));
            sum = k ? sum + v : v;
        }
        conv.store(c, sum[0]);
        conv.store(c + 1, sum[1]);
        conv.store(c + 2, sum[2]);
        conv.store(c + 3, sum[3]);
    }
};
// Split = false: every token into out. Split = true: only the tokens of rank `self` (token_rank) into out.
template<int TP, bool Split> struct ExactCombine : Props {
    const float *s0, *s1, *s2, *s3;
    const int32_t *ids, *emap;
    const float *wts, *escale;
    float *out;
    int m, self;
    void operator()(sycl::nd_item<2> it) const {
        const int t = int(it.get_global_id(0)), c = int(it.get_global_id(1)) * 4;
        if (t >= m || c >= width) return;
        if constexpr (Split) {
            if (token_rank<TP>(ids, emap, t) != self) return;
        }
        f4 acc{0.0f};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int s = t * 8 + k, e = ids[s];
            f4 v = load4(pick<TP>(s0, s1, s2, s3, emap[e]) + size_t(s) * width + size_t(c));
            if (escale) v = v * escale[e];
            v = v * wts[s];
            acc = k ? acc + v : v;
        }
        *reinterpret_cast<f4 *>(out + size_t(t) * width + size_t(c)) = acc;
    }
};
// out row t = row t of rank token_rank(t)'s finished rows (a byte copy).
template<int TP> struct GatherRows : Props {
    const float *s0, *s1, *s2, *s3;
    const int32_t *ids, *emap;
    float *out;
    int m;
    void operator()(sycl::nd_item<2> it) const {
        const int t = int(it.get_global_id(0)), c = int(it.get_global_id(1)) * 4;
        if (t >= m || c >= width) return;
        const size_t o = size_t(t) * width + size_t(c);
        *reinterpret_cast<f4 *>(out + o) = load4(pick<TP>(s0, s1, s2, s3, token_rank<TP>(ids, emap, t)) + o);
    }
};
// ESIMD twins (burst:: above): work-item i = burst i % 72 of token i / 72. ExactCombine's per-lane order exactly:
// v = y[s]; v = v * escale[e] (when present); v = v * w[s]; acc = v (k = 0), acc = acc + v (k = 1..7). The two scales
// are applied one after the other, never pre-multiplied, and each product is rounded before the add (burst::rounded).
template<int TP, bool Split> struct ExactCombineEsimdK : burst::Props {
    const float *s0, *s1, *s2, *s3;
    const int32_t *ids, *emap;
    const float *wts, *escale;
    float *out;
    int m, self;
    uint32_t zero;   // always 0 (burst::rounded)
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using burst::V;
        const int i = int(it.get_global_id(0)), t = i / burst::chunks, c = i % burst::chunks * burst::lanes;
        if (t >= m) return;
        if constexpr (Split) {
            if (token_rank<TP>(ids, emap, t) != self) return;
        }
        V acc(0.0f);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int s = t * 8 + k, e = ids[s];
            V v = burst::load(pick<TP>(s0, s1, s2, s3, emap[e]) + size_t(s) * width + size_t(c));
            if (escale) v = v * escale[e];
            v = burst::rounded(v * wts[s], zero);   // every product, the first (acc's start) too
            acc = k ? V(acc + v) : v;
        }
        burst::store(out + size_t(t) * width + size_t(c), acc);
    }
};
template<int TP> struct GatherRowsEsimdK : burst::Props {
    const float *s0, *s1, *s2, *s3;
    const int32_t *ids, *emap;
    float *out;
    int m;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int i = int(it.get_global_id(0)), t = i / burst::chunks, c = i % burst::chunks * burst::lanes;
        if (t >= m) return;
        const size_t o = size_t(t) * width + size_t(c);
        burst::store(out + o, burst::load(pick<TP>(s0, s1, s2, s3, token_rank<TP>(ids, emap, t)) + o));
    }
};
inline void check_src(int tp, const float *const *src, const char *what) {
    if ((tp != 2 && tp != 4) || !src || !src[0] || !src[1] || (tp == 4 && (!src[2] || !src[3])))
        throw std::invalid_argument(what);
}
inline void check_verify_sources(sycl::queue &q, int tp, const float *const *src, int m,
                                 const inkling_ops::VerifyConvTail &tail) {
    tail.check(q, m);
    check_src(tp, src, "Inkling TP verify inputs");
    for (int r = 0; r < tp; ++r)
        if (tail.out == src[r] || tail.y == src[r])
            throw std::invalid_argument("Inkling TP verify in-place convolution");
}

template<int TP> struct ExactCombineConv : Props {
    const float *s0, *s1, *s2, *s3;
    const int32_t *ids, *emap;
    const float *wts, *escale;
    int m;
    inkling_ops::VerifyConvTail tail;
    void operator()(sycl::nd_item<1> it) const {
        const int c = int(it.get_global_linear_id());
        tail.run(c, m, [&](int t) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int s = t * 8 + k, e = ids[s];
                float v = pick<TP>(s0, s1, s2, s3, emap[e])[size_t(s) * width + c];
                if (escale) v = v * escale[e];
                v = v * wts[s];
                acc = k ? acc + v : v;
            }
            return acc;
        });
    }
};

inline void exact_combine_conv(sycl::queue &q, int tp, const float *const *src, const int32_t *ids,
                               const int32_t *emap, const float *wts, const float *escale, int m,
                               const inkling_ops::VerifyConvTail &tail) {
    check_verify_sources(q, tp, src, m, tail);
    if (!ids || !emap || !wts) throw std::invalid_argument("Inkling TP verify combine");
    ScopedProfSink sink(prof_sub_sink().acc, "tp exact sum + conv");
    auto go = [&]<int TP>() {
        prof_emit(q.parallel_for(sycl::nd_range<1>(width, 64),
            ExactCombineConv<TP>{{}, src[0], src[1], TP == 4 ? src[2] : nullptr, TP == 4 ? src[3] : nullptr,
                                 ids, emap, wts, escale, m, tail}));
    };
    if (tp == 2) go.template operator()<2>();
    else go.template operator()<4>();
}

// One-token NVFP4 step: src[k] = rank k's weighted slot values [8][2304]; ids = the step's global routed ids; place =
// shard_decode's.
inline void exact_slot_tail(sycl::queue &q, int tp, const float *const *src, const int32_t *ids, const SlotPlace &place,
                            inkling_ops::compact_decode::Convolution conv) {
    check_src(tp, src, "Inkling TP exact slot sum");
    check_place(place, "Inkling TP exact slot sum");
    if (!ids || place.tp != tp || !conv.weight || !conv.previous || !conv.residual || !conv.state || !conv.out)
        throw std::invalid_argument("Inkling TP exact slot sum");
    ScopedProfSink sink(prof_sub_sink().acc, "tp exact sum");
    const sycl::nd_range<1> range(width / 4, 64);
    with_mode(place.mode, [&]<int Mode>() {
        if (tp == 2)
            prof_emit(q.parallel_for(range, ExactSlotTail<2, Mode>{{}, src[0], src[1], nullptr, nullptr, ids, place, conv}));
        else
            prof_emit(q.parallel_for(range, ExactSlotTail<4, Mode>{{}, src[0], src[1], src[2], src[3], ids, place, conv}));
    });
}
// m rows: src[k] = rank k's expert rows [m * 8][2304] (only the slots it evaluated, emap, are read from it). self < 0:
// every token into out; otherwise only rank self's tokens (token_rank), into its exchanged rows for gather_rows.
inline void exact_combine(sycl::queue &q, int tp, const float *const *src, const int32_t *ids, const int32_t *emap,
                          const float *wts, const float *escale, float *out, int m, int self = -1) {
    check_src(tp, src, "Inkling TP exact combine");
    if (!ids || !emap || !wts || !out || m < 1 || self >= tp) throw std::invalid_argument("Inkling TP exact combine");
    ScopedProfSink sink(prof_sub_sink().acc, "tp exact sum");
    const sycl::nd_range<2> range({size_t(m), size_t(width / 4)}, {1, 192});
    const bool esimd = burst::usable_exact(tp, src, out);
    auto go = [&]<int TP, bool Split>() {
        if (esimd)
            prof_emit(q.parallel_for(burst::range(size_t(m) * burst::chunks),
                                     ExactCombineEsimdK<TP, Split>{{}, src[0], src[1], TP == 4 ? src[2] : nullptr,
                                                                   TP == 4 ? src[3] : nullptr, ids, emap, wts, escale,
                                                                   out, m, self, 0u}));
        else
            prof_emit(q.parallel_for(range, ExactCombine<TP, Split>{{}, src[0], src[1], TP == 4 ? src[2] : nullptr,
                                                                    TP == 4 ? src[3] : nullptr, ids, emap, wts, escale,
                                                                    out, m, self}));
    };
    if (tp == 2) { if (self < 0) go.template operator()<2, false>(); else go.template operator()<2, true>(); }
    else { if (self < 0) go.template operator()<4, false>(); else go.template operator()<4, true>(); }
}
// Prompt steps, after exact_combine(.., self) on every rank: src[k] = rank k's finished rows [m][2304].
inline void gather_rows(sycl::queue &q, int tp, const float *const *src, const int32_t *ids, const int32_t *emap,
                        float *out, int m) {
    check_src(tp, src, "Inkling TP row gather");
    if (!ids || !emap || !out || m < 1) throw std::invalid_argument("Inkling TP row gather");
    ScopedProfSink sink(prof_sub_sink().acc, "tp exact sum");
    if (burst::usable_exact(tp, src, out)) {
        const auto br = burst::range(size_t(m) * burst::chunks);
        if (tp == 2)
            prof_emit(q.parallel_for(br, GatherRowsEsimdK<2>{{}, src[0], src[1], nullptr, nullptr, ids, emap, out, m}));
        else
            prof_emit(q.parallel_for(br, GatherRowsEsimdK<4>{{}, src[0], src[1], src[2], src[3], ids, emap, out, m}));
        return;
    }
    const sycl::nd_range<2> range({size_t(m), size_t(width / 4)}, {1, 192});
    if (tp == 2) prof_emit(q.parallel_for(range, GatherRows<2>{{}, src[0], src[1], nullptr, nullptr, ids, emap, out, m}));
    else prof_emit(q.parallel_for(range, GatherRows<4>{{}, src[0], src[1], src[2], src[3], ids, emap, out, m}));
}

// ---- Head-split attention output (Wave-8W) ----------------------------------------------------------------------
// With the attention heads split (Inkling2Rank::heads_split), rank r holds query heads [r 24 / TP, (r + 1) 24 / TP), so
// columns [r 3072 / TP, (r + 1) 3072 / TP) of the output projection wo's input: wo_segs = 12 / TP of its 256-column
// segments (segment g = heads 2g and 2g + 1, so no segment is shared). Every one-card wo kernel (CompactProjectionDecode
// one-token, CompactProjectionRows 2..8 rows, CompactProjectionWide 9..32, ProjectionWide / ProjectionTile /
// ProjectionPrefill prompt steps, AttentionProjection) computes a row as: per segment g, s_g = an FMA chain from 0 over
// its eight 32-column blocks (three split3 BF16 DPAS per 16 columns into a chain, then s = fma(block scale, chain, s)),
// then v = 0; v += s_g for g = 0..11 in order. WoSegs computes s_g of this rank's segments with that arithmetic
// (CompactProjectionRows::segment, Q8_0 compact operand of the rank's columns) and stores them unfolded; after the
// exchange WoFold adds all twelve from 0 in ascending g, each read from its rank, so every rank holds the one-card bits
// (one-token steps then apply the one-card fused post-convolution tail, ProjectionTail::store).
// Rows: RC per DPAS (1, 2, 4, 8), NG token tiles per sub-group (prompt steps: RC = 8, NG = 4, and checks of 2..8 rows:
// RC = 8, NG = 1, pre-split parts as CompactProjectionWide reads them; one-token steps, or INK_TP_WO_SPLIT=0 for checks:
// x split in registers as CompactProjectionRows without parts).
constexpr int wo_tiles = width / 16;      // 144 row tiles of the 2304 output rows
constexpr int wo_group_words = 1088;      // one (row tile, segment) group of the Q8_0 compact operand
#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpsabi"
#endif
template<int RC, int NG, bool Parts> struct WoSegs : Props {
    const uint32_t *w;    // [wo_tiles][segs][wo_group_words] (pack_projection_decode of the rank's columns)
    const float *x;       // [m][cols] the rank's attention rows (cols = segs * 256); Parts: unused
    const uint16_t *parts;   // Parts: split_projection_input(x, m, cols)
    float *out;           // [segs][m][2304]
    int m, segs;
    void operator()(sycl::nd_item<1> it) const {
        namespace nv = nvfp4::detail;
        namespace dd = inkling_ops::dense_detail;
        using A = typename nv::DV<RC>::A;
        using C = typename nv::DV<RC>::C;
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id()), g = int(sg.get_group_linear_id());
        const int grp = int(it.get_group_linear_id()), tile = grp % wo_tiles, t0 = grp / wo_tiles * (RC * NG);
        const int cols = segs * 256;
        const uint32_t *wp = w + (size_t(tile) * size_t(segs) + size_t(g)) * wo_group_words;
        const dd::DenseWords4 sc = dd::weight_block<dd::DenseWords4>(wp + 1024, lane);
        C sum[NG];
#pragma unroll
        for (int n = 0; n < NG; ++n) sum[n] = nv::c_zero<RC>();
#pragma unroll 1
        for (int blk = 0; blk < 8; ++blk) {
            const b70nv_uint8 codes = dd::weight_block<b70nv_uint8>(wp + blk * 128, lane);
            C c[NG];
#pragma unroll
            for (int n = 0; n < NG; ++n) c[n] = nv::c_zero<RC>();
            auto step = [&]<int H>() {
                const b70nv_int8 b = dd::decode_b<false, H>(codes, dd::DenseWords4{});
#pragma unroll
                for (int n = 0; n < NG; ++n) {
                    const int tn = t0 + n * RC;
                    if (tn >= m) continue;
                    A a0{}, a1{}, a2{};
                    if constexpr (Parts) {
                        static_assert(RC == 8, "WoSegs parts: eight-row tiles");
                        const uint16_t *pt = parts + (size_t(tn / 8) * size_t(cols / 16) + size_t(g * 16 + blk * 2 + H)) * 384;
                        a0 = sycl::bit_cast<b70nv_short8>(nv::block_read8(pt, lane));
                        a1 = sycl::bit_cast<b70nv_short8>(nv::block_read8(pt + 128, lane));
                        a2 = sycl::bit_cast<b70nv_short8>(nv::block_read8(pt + 256, lane));
                    } else {
                        const int k = g * 256 + blk * 32 + H * 16 + lane;
#pragma unroll
                        for (int r = 0; r < RC; ++r) {
                            uint16_t x0 = 0, x1 = 0, x2 = 0;
                            if (tn + r < m) nv::split3(x[size_t(tn + r) * size_t(cols) + size_t(k)], x0, x1, x2);
                            nv::a_set<RC>(a0, r, short(x0));
                            nv::a_set<RC>(a1, r, short(x1));
                            nv::a_set<RC>(a2, r, short(x2));
                        }
                    }
                    c[n] = nv::dpas<RC>(a0, b, c[n]);
                    c[n] = nv::dpas<RC>(a1, b, c[n]);
                    c[n] = nv::dpas<RC>(a2, b, c[n]);
                }
            };
            step.template operator()<0>();
            step.template operator()<1>();
            const uint16_t bits = uint16_t(sc[blk / 2] >> (16 * (blk % 2)));
            const float d = float(sycl::bit_cast<sycl::half>(bits));
#pragma unroll
            for (int n = 0; n < NG; ++n) {
                if constexpr (RC == 1) sum[n] = sycl::fma(d, c[n], sum[n]);
                else {
#pragma unroll
                    for (int r = 0; r < RC; ++r) sum[n][r] = sycl::fma(d, c[n][r], sum[n][r]);
                }
            }
        }
        const size_t row = size_t(tile) * 16 + size_t(lane);
#pragma unroll
        for (int n = 0; n < NG; ++n)
#pragma unroll
            for (int r = 0; r < RC; ++r) {
                const int t = t0 + n * RC + r;
                if (t < m) out[(size_t(g) * size_t(m) + size_t(t)) * width + row] = nv::c_get<RC>(sum[n], r);
            }
    }
};
#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic pop
#endif
// out[k][t][2304] = s_g (g = this rank's k-th segment) of row t, k < segs. w: the rank's compact Q8_0 columns;
// x: [m][segs 256]; parts: the projection parts buffer (prompt steps split x into it first).
inline void wo_segments(sycl::queue &q, const uint32_t *w, const float *x, uint16_t *parts, float *out, int m, int segs) {
    if (!w || !x || !out || m < 1 || segs < 1 || segs > 12 || 12 % segs || (m > 8 && !parts))
        throw std::invalid_argument("Inkling TP head-split output projection");
    ScopedProfSink sink(prof_sub_sink().acc, "tp head wo");
    const int cols = segs * 256;
    auto run = [&]<int RC, int NG, bool P>() {
        const size_t groups = size_t(wo_tiles) * size_t((m + RC * NG - 1) / (RC * NG));
        prof_emit(q.parallel_for(sycl::nd_range<1>(groups * size_t(segs) * 16, size_t(segs) * 16),
                                 WoSegs<RC, NG, P>{{}, w, x, parts, out, m, segs}));
    };
    // Checks of 2..8 rows: x split once into the parts buffer (one small launch, padding rows zero) and block-read by
    // every row tile, instead of each of the 144 row tiles reloading and splitting the rows itself (the one-card
    // checks' split_checks). The same parts, so the same DPAS operands and sums. INK_TP_WO_SPLIT=0: split inside.
    static const bool split_checks = [] {
        const char *v = std::getenv("INK_TP_WO_SPLIT");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    if (m == 1) run.template operator()<1, 1, false>();
    else if (m <= 8 && parts && split_checks) {
        inkling_ops::split_projection_input(q, x, parts, m, cols);
        run.template operator()<8, 1, true>();
    } else if (m == 2) run.template operator()<2, 1, false>();
    else if (m <= 4) run.template operator()<4, 1, false>();
    else if (m <= 8) run.template operator()<8, 1, false>();
    else {
        inkling_ops::split_projection_input(q, x, parts, m, cols);
        run.template operator()<8, 4, true>();
    }
}
// v = 0; v += s_g for g = 0..11, s_g from rank g / segs (its row k = g % segs). Tail: one-token steps, the one-card
// fused post-convolution tail (ProjectionTail::store per row); otherwise out[t][2304].
template<int TP, bool Tail> struct WoFold : Props {
    const float *s0, *s1, *s2, *s3;
    float *out;
    inkling_ops::ProjectionTail tail;
    int m;
    bool r0_prefolded;
    void operator()(sycl::nd_item<1> it) const {
        constexpr int segs = 12 / TP;
        const int i = int(it.get_global_linear_id()), t = i / (width / 4), c = i % (width / 4) * 4;
        if (t >= m) return;
        f4 v{0.0f};
        const size_t at = size_t(t) * width + size_t(c);
        const size_t stride = size_t(m) * width;
        if (r0_prefolded) {
            v = load4(s0 + at);
        } else {
#pragma unroll
            for (int g = 0; g < segs; ++g) v += load4(s0 + size_t(g) * stride + at);
        }
#pragma unroll
        for (int g = segs; g < 12; ++g)
            v += load4(pick<TP>(s0, s1, s2, s3, g / segs) + size_t(g % segs) * stride + at);
        if constexpr (Tail) {
            tail.store(c, v[0]);
            tail.store(c + 1, v[1]);
            tail.store(c + 2, v[2]);
            tail.store(c + 3, v[3]);
        } else {
            *reinterpret_cast<f4 *>(out + at) = v;
        }
    }
};
// Scalar fold sharing the rank-zero prefix and ascending segment order.
template<int TP> struct WoFoldConv : Props {
    const float *s0, *s1, *s2, *s3;
    int m;
    bool r0_prefolded;
    inkling_ops::VerifyConvTail tail;
    void operator()(sycl::nd_item<1> it) const {
        constexpr int segs = 12 / TP;
        const int c = int(it.get_global_linear_id());
        auto load = [&](int g, int t) {
            const float *p = pick<TP>(s0, s1, s2, s3, g / segs) +
                             (size_t(g % segs) * m + t) * width + c;
            return *p;
        };
        auto fold = [&](int t) {
            float v = 0.0f;
            if (r0_prefolded) v = load(0, t);
            else {
#pragma unroll
                for (int g = 0; g < segs; ++g) v += load(g, t);
            }
#pragma unroll
            for (int g = segs; g < 12; ++g) v += load(g, t);
            return v;
        };
        tail.run(c, m, fold);
    }
};

inline void wo_fold_conv(sycl::queue &q, int tp, const float *const *src, int m,
                         const inkling_ops::VerifyConvTail &tail, bool r0_prefolded = false) {
    check_verify_sources(q, tp, src, m, tail);
    ScopedProfSink sink(prof_sub_sink().acc, "tp head fold + conv");
    auto go = [&]<int TP>() {
        prof_emit(q.parallel_for(sycl::nd_range<1>(width, 64),
            WoFoldConv<TP>{{}, src[0], src[1], TP == 4 ? src[2] : nullptr, TP == 4 ? src[3] : nullptr,
                           m, r0_prefolded, tail}));
    };
    if (tp == 2) go.template operator()<2>();
    else go.template operator()<4>();
}

// ESIMD twin of WoFold<TP, false> (burst:: above): per lane the same chain. Not prefolded: v = +0, then v = v + s_g for
// g = 0..11 in ascending order (so a -0 first segment becomes +0, as in WoFold). Prefolded: v = rank 0's prefix as
// stored (a plain copy, no 0 + prefix, so a -0 prefix stays -0, as in WoFold), then g = 12 / TP..11.
template<int TP> struct WoFoldEsimdK : burst::Props {
    const float *s0, *s1, *s2, *s3;
    float *out;
    int m;
    bool r0_prefolded;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using burst::V;
        constexpr int segs = 12 / TP;
        const int i = int(it.get_global_id(0)), t = i / burst::chunks, c = i % burst::chunks * burst::lanes;
        if (t >= m) return;
        const size_t at = size_t(t) * width + size_t(c);
        const size_t stride = size_t(m) * width;
        V v(0.0f);
        if (r0_prefolded) {
            v = burst::load(s0 + at);
        } else {
#pragma unroll
            for (int g = 0; g < segs; ++g) v += burst::load(s0 + size_t(g) * stride + at);
        }
#pragma unroll
        for (int g = segs; g < 12; ++g)
            v += burst::load(pick<TP>(s0, s1, s2, s3, g / segs) + size_t(g % segs) * stride + at);
        burst::store(out + at, v);
    }
};
// src[k]: rank k's WoSegs rows [12 / TP][m][2304]. With r0_prefolded, src[0] holds WoSegsLocal's exact
// left-to-right prefix in [m][2304]. tail (one-token steps): the ProjectionTail of the one-card M = 1
// path (out unused); otherwise out[m][2304] (the caller then runs the post-convolution as one card does).
inline void wo_fold(sycl::queue &q, int tp, const float *const *src, int m, float *out,
                    const inkling_ops::ProjectionTail *tail, bool r0_prefolded = false) {
    check_src(tp, src, "Inkling TP head-split fold");
    if (m < 1 || (tail && (m != 1 || !tail->w || !tail->in || !tail->state)) || (!tail && !out))
        throw std::invalid_argument("Inkling TP head-split fold");
    ScopedProfSink sink(prof_sub_sink().acc, "tp head fold");
    if (!tail && burst::usable_exact(tp, src, out)) {
        const auto br = burst::range(size_t(m) * burst::chunks);
        if (tp == 2)
            prof_emit(q.parallel_for(br, WoFoldEsimdK<2>{{}, src[0], src[1], nullptr, nullptr, out, m, r0_prefolded}));
        else
            prof_emit(q.parallel_for(br, WoFoldEsimdK<4>{{}, src[0], src[1], src[2], src[3], out, m, r0_prefolded}));
        return;
    }
    const size_t n = size_t(m) * (width / 4);
    const sycl::nd_range<1> range((n + 63) / 64 * 64, 64);
    const inkling_ops::ProjectionTail t = tail ? *tail : inkling_ops::ProjectionTail{};
    auto go = [&]<int TP, bool T>() {
        prof_emit(q.parallel_for(range, WoFold<TP, T>{{}, src[0], src[1], TP == 4 ? src[2] : nullptr,
                                                    TP == 4 ? src[3] : nullptr, out, t, m, r0_prefolded}));
    };
    if (tp == 2) { if (tail) go.template operator()<2, true>(); else go.template operator()<2, false>(); }
    else { if (tail) go.template operator()<4, true>(); else go.template operator()<4, false>(); }
}

// Each rank folds only self, self + TP, ... into full-pitch rows. Keep the original
// segment stride and WoFold's +0 start (or a verbatim prefix, including -0).
// The fallback may have only float alignment, even for a four-float transfer.
inline f4 wo_load4(const float *p) {
    f4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}
inline void wo_store4(float *p, f4 v) {
    __builtin_memcpy(p, &v, sizeof(v));
}
template<int TP> struct WoFoldSplit : Props {
    const float *s0, *s1, *s2, *s3;
    float *done;
    int m;
    bool r0_prefolded;
    int self;
    void operator()(sycl::nd_item<1> it) const {
        constexpr int segs = 12 / TP;
        const size_t i = it.get_global_linear_id(), t = i / (width / 4) * TP + size_t(self);
        if (t >= size_t(m)) return;
        const size_t at = t * width + (i % (width / 4)) * 4, stride = size_t(m) * width;
        f4 v{0.0f};
        if (r0_prefolded) {
            v = wo_load4(s0 + at);
        } else {
#pragma unroll
            for (int g = 0; g < segs; ++g) v += wo_load4(s0 + size_t(g) * stride + at);
        }
#pragma unroll
        for (int g = segs; g < 12; ++g)
            v += wo_load4(pick<TP>(s0, s1, s2, s3, g / segs) + size_t(g % segs) * stride + at);
        wo_store4(done + at, v);
    }
};
template<int TP> struct WoFoldSplitEsimdK : burst::Props {
    const float *s0, *s1, *s2, *s3;
    float *done;
    int m;
    bool r0_prefolded;
    int self;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int segs = 12 / TP;
        const size_t i = it.get_global_id(0), t = i / burst::chunks * TP + size_t(self);
        if (t >= size_t(m)) return;
        const size_t at = t * width + (i % burst::chunks) * burst::lanes, stride = size_t(m) * width;
        burst::V v(0.0f);
        if (r0_prefolded) {
            v = burst::load(s0 + at);
        } else {
#pragma unroll
            for (int g = 0; g < segs; ++g) v += burst::load(s0 + size_t(g) * stride + at);
        }
#pragma unroll
        for (int g = segs; g < 12; ++g)
            v += burst::load(pick<TP>(s0, s1, s2, s3, g / segs) + size_t(g % segs) * stride + at);
        burst::store(done + at, v);
    }
};
inline void wo_fold_split(sycl::queue &q, int tp, const float *const *src, int m, float *done,
                          bool r0_prefolded, int self) {
    check_src(tp, src, "Inkling TP split Wo fold");
    if (m < 1 || !done || self < 0 || self >= tp) throw std::invalid_argument("Inkling TP split Wo fold");
    const size_t d_bytes = size_t(m) * width * sizeof(float);
    const uintptr_t d0 = reinterpret_cast<uintptr_t>(done);
    for (int k = 0; k < tp; ++k) {
        const size_t segs_k = (k == 0 && r0_prefolded) ? 1 : size_t(12 / tp);
        const size_t s_bytes = segs_k * d_bytes;
        const uintptr_t s0 = reinterpret_cast<uintptr_t>(src[k]);
        if (d0 >= s0 ? d0 - s0 < s_bytes : s0 - d0 < d_bytes)
            throw std::invalid_argument("Inkling TP split Wo fold: overlapping buffers");
    }
    ScopedProfSink sink(prof_sub_sink().acc, "tp split head fold");
    const size_t rows = (size_t(m) + tp - 1) / tp;
    auto go = [&]<int TP>() {
        const float *s2 = TP == 4 ? src[2] : nullptr, *s3 = TP == 4 ? src[3] : nullptr;
        if (burst::usable_exact(tp, src, done)) {
            prof_emit(q.parallel_for(burst::range(rows * burst::chunks),
                WoFoldSplitEsimdK<TP>{{}, src[0], src[1], s2, s3, done, m, r0_prefolded, self}));
        } else {
            prof_emit(q.parallel_for(sycl::nd_range<1>(rows * (width / 4), 64),
                WoFoldSplit<TP>{{}, src[0], src[1], s2, s3, done, m, r0_prefolded, self}));
        }
    };
    if (tp == 2) go.template operator()<2>();
    else go.template operator()<4>();
}

template<int TP> struct GatherWoRows : Props {
    const float *s0, *s1, *s2, *s3;
    float *out;
    int m;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id(), t = i / (width / 4);
        if (t >= size_t(m)) return;
        const size_t at = i * 4;
        wo_store4(out + at, wo_load4(pick<TP>(s0, s1, s2, s3, int(t % TP)) + at));
    }
};
template<int TP> struct GatherWoRowsEsimdK : burst::Props {
    const float *s0, *s1, *s2, *s3;
    float *out;
    int m;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t i = it.get_global_id(0), t = i / burst::chunks;
        if (t >= size_t(m)) return;
        const size_t at = i * burst::lanes;
        burst::store(out + at, burst::load(pick<TP>(s0, s1, s2, s3, int(t % TP)) + at));
    }
};
inline void gather_wo_rows(sycl::queue &q, int tp, const float *const *src_done, int m, float *out) {
    check_src(tp, src_done, "Inkling TP gather Wo rows");
    if (m < 1 || !out) throw std::invalid_argument("Inkling TP gather Wo rows");
    const size_t bytes = size_t(m) * width * sizeof(float);
    const uintptr_t dst = reinterpret_cast<uintptr_t>(out);
    for (int k = 0; k < tp; ++k) {
        const uintptr_t src = reinterpret_cast<uintptr_t>(src_done[k]);
        if ((dst >= src ? dst - src : src - dst) < bytes)
            throw std::invalid_argument("Inkling TP gather Wo rows: overlapping buffers");
    }
    ScopedProfSink sink(prof_sub_sink().acc, "tp gather head rows");
    auto go = [&]<int TP>() {
        const float *s2 = TP == 4 ? src_done[2] : nullptr, *s3 = TP == 4 ? src_done[3] : nullptr;
        if (burst::usable_exact(tp, src_done, out)) {
            prof_emit(q.parallel_for(burst::range(size_t(m) * burst::chunks),
                GatherWoRowsEsimdK<TP>{{}, src_done[0], src_done[1], s2, s3, out, m}));
        } else {
            prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(m) * (width / 4), 64),
                GatherWoRows<TP>{{}, src_done[0], src_done[1], s2, s3, out, m}));
        }
    };
    if (tp == 2) go.template operator()<2>();
    else go.template operator()<4>();
}

// Each rank folds its columns of every token in WoFold order. Only the finished
// rows are compact [m][width / TP]. The segment stride stays m * width.
static_assert(width % (4 * burst::lanes) == 0 && burst::lanes % 4 == 0);
template<int TP> struct WoFoldColSplit : Props {
    const float *s0, *s1, *s2, *s3;
    float *done;
    int m;
    bool r0_prefolded;
    int self;
    void operator()(sycl::nd_item<1> it) const {
        constexpr int segs = 12 / TP, col_slice = width / TP;
        const size_t i = it.get_global_linear_id(), t = i / (col_slice / 4);
        if (t >= size_t(m)) return;
        const size_t local_c = i % (col_slice / 4) * 4;
        const size_t at = t * width + size_t(self) * col_slice + local_c, stride = size_t(m) * width;
        f4 v{0.0f};
        if (r0_prefolded) {
            v = wo_load4(s0 + at);  // Copy a signed-zero prefix verbatim.
        } else {
#pragma unroll
            for (int g = 0; g < segs; ++g) v += wo_load4(s0 + size_t(g) * stride + at);
        }
#pragma unroll
        for (int g = segs; g < 12; ++g)
            v += wo_load4(pick<TP>(s0, s1, s2, s3, g / segs) + size_t(g % segs) * stride + at);
        wo_store4(done + t * col_slice + local_c, v);
    }
};
template<int TP> struct WoFoldColSplitEsimdK : burst::Props {
    const float *s0, *s1, *s2, *s3;
    float *done;
    int m;
    bool r0_prefolded;
    int self;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int segs = 12 / TP, col_slice = width / TP;
        constexpr int slice_chunks = col_slice / burst::lanes;
        const size_t i = it.get_global_id(0), t = i / slice_chunks;
        if (t >= size_t(m)) return;
        const size_t local_c = i % slice_chunks * burst::lanes;
        const size_t at = t * width + size_t(self) * col_slice + local_c, stride = size_t(m) * width;
        burst::V v(0.0f);
        if (r0_prefolded) {
            v = burst::load(s0 + at);
        } else {
#pragma unroll
            for (int g = 0; g < segs; ++g) v += burst::load(s0 + size_t(g) * stride + at);
        }
#pragma unroll
        for (int g = segs; g < 12; ++g)
            v += burst::load(pick<TP>(s0, s1, s2, s3, g / segs) + size_t(g % segs) * stride + at);
        burst::store(done + t * col_slice + local_c, v);
    }
};

// Counts are in floats. Reject wrapping ranges before forming either exclusive end.
inline bool wo_col_ranges_overlap(const float *a, size_t na, const float *b, size_t nb) {
    const auto pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
    if (na > (UINTPTR_MAX - pa) / sizeof(float) || nb > (UINTPTR_MAX - pb) / sizeof(float)) return true;
    return pa < pb + nb * sizeof(float) && pb < pa + na * sizeof(float);
}
inline void wo_fold_col_split(sycl::queue &q, int tp, const float *const *src, int m, float *done,
                              bool r0_prefolded, int self) {
    check_src(tp, src, "Inkling TP column split Wo fold");
    if (m < 1 || !done || self < 0 || self >= tp) throw std::invalid_argument("Inkling TP column split Wo fold");
    const size_t done_count = size_t(m) * (width / tp);
    for (int k = 0; k < tp; ++k) {
        const size_t segs = (k == 0 && r0_prefolded) ? 1 : 12 / tp;
        if (wo_col_ranges_overlap(src[k], segs * size_t(m) * width, done, done_count))
            throw std::invalid_argument("Inkling TP column split Wo fold: overlapping buffers");
    }
    ScopedProfSink sink(prof_sub_sink().acc, "tp split head fold");
    auto go = [&]<int TP>() {
        constexpr int col_slice = width / TP;
        const float *s2 = TP == 4 ? src[2] : nullptr, *s3 = TP == 4 ? src[3] : nullptr;
        if (burst::usable_exact(tp, src, done)) {
            prof_emit(q.parallel_for(burst::range(size_t(m) * (col_slice / burst::lanes)),
                WoFoldColSplitEsimdK<TP>{{}, src[0], src[1], s2, s3, done, m, r0_prefolded, self}));
        } else {
            const size_t n = size_t(m) * (col_slice / 4);
            prof_emit(q.parallel_for(sycl::nd_range<1>((n + 63) / 64 * 64, 64),
                WoFoldColSplit<TP>{{}, src[0], src[1], s2, s3, done, m, r0_prefolded, self}));
        }
    };
    if (tp == 2) go.template operator()<2>();
    else go.template operator()<4>();
}

template<int TP, bool Tail> struct GatherWoCols : Props {
    const float *s0, *s1, *s2, *s3;
    float *out;
    int m;
    inkling_ops::ProjectionTail tail;
    void operator()(sycl::nd_item<1> it) const {
        constexpr int col_slice = width / TP;
        const size_t i = it.get_global_linear_id(), t = i / (width / 4), c = i % (width / 4) * 4;
        if (t >= size_t(m)) return;
        const int owner = int(c / col_slice);
        const size_t local_c = c % col_slice;
        const f4 v = wo_load4(pick<TP>(s0, s1, s2, s3, owner) + t * col_slice + local_c);
        if constexpr (Tail) {
            tail.store(int(c), v[0]);
            tail.store(int(c + 1), v[1]);
            tail.store(int(c + 2), v[2]);
            tail.store(int(c + 3), v[3]);
        } else {
            wo_store4(out + t * width + c, v);
        }
    }
};
template<int TP> struct GatherWoColsEsimdK : burst::Props {
    const float *s0, *s1, *s2, *s3;
    float *out;
    int m;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int col_slice = width / TP, slice_chunks = col_slice / burst::lanes;
        const size_t i = it.get_global_id(0), t = i / burst::chunks, chunk = i % burst::chunks;
        if (t >= size_t(m)) return;
        const int owner = int(chunk / slice_chunks);
        const size_t local_chunk = chunk % slice_chunks;
        const float *src = pick<TP>(s0, s1, s2, s3, owner) + t * col_slice + local_chunk * burst::lanes;
        burst::store(out + i * burst::lanes, burst::load(src));
    }
};
inline void gather_wo_cols(sycl::queue &q, int tp, const float *const *src_done, int m, float *out,
                           const inkling_ops::ProjectionTail *tail = nullptr) {
    check_src(tp, src_done, "Inkling TP gather Wo cols");
    if (m < 1 || (tail && (m != 1 || !tail->w || !tail->in || !tail->state || (tail->out && !tail->residual))) ||
        (!tail && !out))
        throw std::invalid_argument("Inkling TP gather Wo cols");
    const size_t done_count = size_t(m) * (width / tp);
    for (int k = 0; k < tp; ++k) {
        auto overlaps = [&](const float *dst, size_t count) {
            return dst && wo_col_ranges_overlap(src_done[k], done_count, dst, count);
        };
        if (tail ? (overlaps(tail->y, width) || overlaps(tail->out, width) || overlaps(tail->state, 3 * width))
                 : overlaps(out, size_t(m) * width))
            throw std::invalid_argument("Inkling TP gather Wo cols: overlapping buffers");
    }
    ScopedProfSink sink(prof_sub_sink().acc, "tp gather head rows");
    auto go = [&]<int TP>() {
        const float *s2 = TP == 4 ? src_done[2] : nullptr, *s3 = TP == 4 ? src_done[3] : nullptr;
        if (!tail && burst::usable_exact(tp, src_done, out)) {
            prof_emit(q.parallel_for(burst::range(size_t(m) * burst::chunks),
                GatherWoColsEsimdK<TP>{{}, src_done[0], src_done[1], s2, s3, out, m}));
            return;
        }
        const size_t n = size_t(m) * (width / 4);
        const sycl::nd_range<1> range((n + 63) / 64 * 64, 64);
        if (tail)
            prof_emit(q.parallel_for(range, GatherWoCols<TP, true>{{}, src_done[0], src_done[1], s2, s3, out, m, *tail}));
        else
            prof_emit(q.parallel_for(range, GatherWoCols<TP, false>{{}, src_done[0], src_done[1], s2, s3, out, m, {}}));
    };
    if (tp == 2) go.template operator()<2>();
    else go.template operator()<4>();
}

// ---- Head-split output projection with local segment sums ----------------------------------------------------------
// In partial-sum mode (INK_TP_EXACT=0, lossy FP32 association), each rank adds its own segments' sums locally,
// v_r = 0 + s_g0 + s_g0+1 + .. (ascending g, rank r's segments; rank 0's partial is the one-card prefix), and exchanges
// ONE row per token instead of 12 / TP; the ranks' partials are then joined in the fixed tree of reduce_rows
// (TP=2 p0 + p1, TP=4 (p0 + p1) + (p2 + p3)), so every rank holds the same bits. Peer bytes of the fold: (TP - 1) rows
// per token instead of 12 (TP - 1) / TP (TP=4: 3 instead of 9, TP=2: 1 instead of 6). In exact mode only rank 0
// can supply its local sum to WoFold, since that prefix starts at zero in the one-card fold.
// WoSegsLocal: WoSegs's per-segment arithmetic (CompactProjectionRows::segment, the same DPAS chains and block-scale
// FMAs, the same dispatch per row count), then the segments of a (row tile, token tile) group, one per sub-group, are
// added through local memory: [segs][RC NG][16] floats (TP=2 prompt steps: 6 x 32 x 16 x 4 B = 12 KiB).
#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpsabi"
#endif
template<int RC, int NG, bool Parts> struct WoSegsLocal : Props {
    const uint32_t *w;    // [wo_tiles][segs][wo_group_words] (pack_projection_decode of the rank's columns)
    const float *x;       // [m][cols] the rank's attention rows (cols = segs * 256); Parts: unused
    const uint16_t *parts;   // Parts: split_projection_input(x, m, cols)
    float *out;           // [m][2304]: this rank's partial
    sycl::local_accessor<float, 1> slm;   // [segs][RC * NG][16]
    int m, segs;
    void operator()(sycl::nd_item<1> it) const {
        namespace nv = nvfp4::detail;
        namespace dd = inkling_ops::dense_detail;
        using A = typename nv::DV<RC>::A;
        using C = typename nv::DV<RC>::C;
        constexpr int per = RC * NG;
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id()), g = int(sg.get_group_linear_id());
        const int grp = int(it.get_group_linear_id()), tile = grp % wo_tiles, t0 = grp / wo_tiles * per;
        const int cols = segs * 256;
        const uint32_t *wp = w + (size_t(tile) * size_t(segs) + size_t(g)) * wo_group_words;
        const dd::DenseWords4 sc = dd::weight_block<dd::DenseWords4>(wp + 1024, lane);
        C sum[NG];
#pragma unroll
        for (int n = 0; n < NG; ++n) sum[n] = nv::c_zero<RC>();
#pragma unroll 1
        for (int blk = 0; blk < 8; ++blk) {
            const b70nv_uint8 codes = dd::weight_block<b70nv_uint8>(wp + blk * 128, lane);
            C c[NG];
#pragma unroll
            for (int n = 0; n < NG; ++n) c[n] = nv::c_zero<RC>();
            auto step = [&]<int H>() {
                const b70nv_int8 b = dd::decode_b<false, H>(codes, dd::DenseWords4{});
#pragma unroll
                for (int n = 0; n < NG; ++n) {
                    const int tn = t0 + n * RC;
                    if (tn >= m) continue;
                    A a0{}, a1{}, a2{};
                    if constexpr (Parts) {
                        static_assert(RC == 8, "WoSegsLocal parts: eight-row tiles");
                        const uint16_t *pt = parts + (size_t(tn / 8) * size_t(cols / 16) + size_t(g * 16 + blk * 2 + H)) * 384;
                        a0 = sycl::bit_cast<b70nv_short8>(nv::block_read8(pt, lane));
                        a1 = sycl::bit_cast<b70nv_short8>(nv::block_read8(pt + 128, lane));
                        a2 = sycl::bit_cast<b70nv_short8>(nv::block_read8(pt + 256, lane));
                    } else {
                        const int k = g * 256 + blk * 32 + H * 16 + lane;
#pragma unroll
                        for (int r = 0; r < RC; ++r) {
                            uint16_t x0 = 0, x1 = 0, x2 = 0;
                            if (tn + r < m) nv::split3(x[size_t(tn + r) * size_t(cols) + size_t(k)], x0, x1, x2);
                            nv::a_set<RC>(a0, r, short(x0));
                            nv::a_set<RC>(a1, r, short(x1));
                            nv::a_set<RC>(a2, r, short(x2));
                        }
                    }
                    c[n] = nv::dpas<RC>(a0, b, c[n]);
                    c[n] = nv::dpas<RC>(a1, b, c[n]);
                    c[n] = nv::dpas<RC>(a2, b, c[n]);
                }
            };
            step.template operator()<0>();
            step.template operator()<1>();
            const uint16_t bits = uint16_t(sc[blk / 2] >> (16 * (blk % 2)));
            const float d = float(sycl::bit_cast<sycl::half>(bits));
#pragma unroll
            for (int n = 0; n < NG; ++n) {
                if constexpr (RC == 1) sum[n] = sycl::fma(d, c[n], sum[n]);
                else {
#pragma unroll
                    for (int r = 0; r < RC; ++r) sum[n][r] = sycl::fma(d, c[n][r], sum[n][r]);
                }
            }
        }
        // Every sub-group (segment) leaves its sums in local memory; the group's rows are then shared out over the
        // sub-groups (row j by sub-group j % segs), each adding the segments in ascending order from 0.
#pragma unroll
        for (int n = 0; n < NG; ++n)
#pragma unroll
            for (int r = 0; r < RC; ++r) slm[(size_t(g) * per + size_t(n * RC + r)) * 16 + size_t(lane)] = nv::c_get<RC>(sum[n], r);
        sycl::group_barrier(it.get_group());
        const size_t row = size_t(tile) * 16 + size_t(lane);
#pragma unroll 1
        for (int j = g; j < per; j += segs) {
            const int t = t0 + j;
            if (t >= m) break;
            float v = 0.0f;
#pragma unroll 1
            for (int k = 0; k < segs; ++k) v += slm[(size_t(k) * per + size_t(j)) * 16 + size_t(lane)];
            out[size_t(t) * width + row] = v;
        }
    }
};
#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic pop
#endif
// out[t][2304] = this rank's partial of row t (its segments added in ascending order). Same arguments and the same
// per-row-count dispatch as wo_segments.
inline void wo_partial(sycl::queue &q, const uint32_t *w, const float *x, uint16_t *parts, float *out, int m, int segs) {
    if (!w || !x || !out || m < 1 || segs < 1 || segs > 12 || 12 % segs || (m > 8 && !parts))
        throw std::invalid_argument("Inkling TP head-split output projection (partial)");
    ScopedProfSink sink(prof_sub_sink().acc, "tp head wo");
    const int cols = segs * 256;
    auto run = [&]<int RC, int NG, bool P>() {
        const size_t groups = size_t(wo_tiles) * size_t((m + RC * NG - 1) / (RC * NG));
        prof_emit(q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(size_t(segs) * RC * NG * 16), h);
            h.parallel_for(sycl::nd_range<1>(groups * size_t(segs) * 16, size_t(segs) * 16),
                           WoSegsLocal<RC, NG, P>{{}, w, x, parts, out, slm, m, segs});
        }));
    };
    static const bool split_checks = [] {
        const char *v = std::getenv("INK_TP_WO_SPLIT");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    if (m == 1) run.template operator()<1, 1, false>();
    else if (m <= 8 && parts && split_checks) {
        inkling_ops::split_projection_input(q, x, parts, m, cols);
        run.template operator()<8, 1, true>();
    } else if (m == 2) run.template operator()<2, 1, false>();
    else if (m <= 4) run.template operator()<4, 1, false>();
    else if (m <= 8) run.template operator()<8, 1, false>();
    else {
        inkling_ops::split_projection_input(q, x, parts, m, cols);
        run.template operator()<8, 4, true>();
    }
}
// The fixed tree over the ranks' partial rows (reduce_rows' tree); Tail: one-token steps through the one-card fused
// post-convolution tail (ProjectionTail::store), otherwise out[t][2304].
template<int TP, bool Tail> struct WoReduce : Props {
    const float *s0, *s1, *s2, *s3;
    float *out;
    inkling_ops::ProjectionTail tail;
    int m;
    void operator()(sycl::nd_item<1> it) const {
        const int i = int(it.get_global_linear_id()), t = i / (width / 4), c = i % (width / 4) * 4;
        if (t >= m) return;
        const size_t at = size_t(t) * width + size_t(c);
        f4 v;
        if constexpr (TP == 2) {
            const f4 a = load4(s0 + at), b = load4(s1 + at);
#pragma unroll
            for (int k = 0; k < 4; ++k) v[k] = tree_sum<2>(a[k], b[k], 0.0f, 0.0f);
        } else {
            const f4 a = load4(s0 + at), b = load4(s1 + at), cc = load4(s2 + at), d = load4(s3 + at);
#pragma unroll
            for (int k = 0; k < 4; ++k) v[k] = tree_sum<4>(a[k], b[k], cc[k], d[k]);
        }
        if constexpr (Tail) {
            tail.store(c, v[0]);
            tail.store(c + 1, v[1]);
            tail.store(c + 2, v[2]);
            tail.store(c + 3, v[3]);
        } else {
            *reinterpret_cast<f4 *>(out + at) = v;
        }
    }
};
// ESIMD twin of WoReduce<TP, false> (burst:: above): per lane tree_sum<TP> of the ranks' partials.
template<int TP> struct WoReduceEsimdK : burst::Props {
    const float *s0, *s1, *s2, *s3;
    float *out;
    int m;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int i = int(it.get_global_id(0)), t = i / burst::chunks, c = i % burst::chunks * burst::lanes;
        if (t >= m) return;
        const size_t at = size_t(t) * width + size_t(c);
        burst::store(out + at, burst::tree<TP>(s0, s1, s2, s3, at));
    }
};
// src[k]: rank k's partial rows [m][2304] (wo_partial). tail / out as wo_fold.
inline void wo_reduce(sycl::queue &q, int tp, const float *const *src, int m, float *out,
                      const inkling_ops::ProjectionTail *tail) {
    check_src(tp, src, "Inkling TP head-split reduce");
    if (m < 1 || (tail && (m != 1 || !tail->w || !tail->in || !tail->state)) || (!tail && !out))
        throw std::invalid_argument("Inkling TP head-split reduce");
    ScopedProfSink sink(prof_sub_sink().acc, "tp head fold");
    if (!tail && burst::usable(tp, src, out)) {
        const auto br = burst::range(size_t(m) * burst::chunks);
        if (tp == 2) prof_emit(q.parallel_for(br, WoReduceEsimdK<2>{{}, src[0], src[1], nullptr, nullptr, out, m}));
        else prof_emit(q.parallel_for(br, WoReduceEsimdK<4>{{}, src[0], src[1], src[2], src[3], out, m}));
        return;
    }
    const size_t n = size_t(m) * (width / 4);
    const sycl::nd_range<1> range((n + 63) / 64 * 64, 64);
    const inkling_ops::ProjectionTail t = tail ? *tail : inkling_ops::ProjectionTail{};
    auto go = [&]<int TP, bool T>() {
        prof_emit(q.parallel_for(range, WoReduce<TP, T>{{}, src[0], src[1], TP == 4 ? src[2] : nullptr,
                                                      TP == 4 ? src[3] : nullptr, out, t, m}));
    };
    if (tp == 2) { if (tail) go.template operator()<2, true>(); else go.template operator()<2, false>(); }
    else { if (tail) go.template operator()<4, true>(); else go.template operator()<4, false>(); }
}

inline void cpu_relax() noexcept {
#if defined(__x86_64__) && !defined(__SYCL_DEVICE_ONLY__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

// ---- Host wait for one in-order queue ----------------------------------------------------------------------------
// wait(): returns once everything submitted so far has completed: a barrier signalling a host-visible event is
// appended to the queue's immediate command list and the event is polled from this thread (otherwise
// queue::wait_and_throw). On a host-barrier exchange this also drains any preceding GPU barriers and consumers.
class QueueFence {
public:
    QueueFence() = default;
    QueueFence(const QueueFence &) = delete;
    QueueFence &operator=(const QueueFence &) = delete;
    ~QueueFence() { release(); }

    // Raw path when the queue exposes its Level Zero immediate command list; otherwise wait() uses the queue.
    bool init(DeviceContext &dc) noexcept {
        release();
#if defined(B70_HAS_L0_BCS_INTEROP)
        const auto &api = L0FastApi::get();
        if (!api.ok) return false;
        try {
            list = extract_l0_imm_cl(dc.q);
            if (!list) return false;
            auto ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dc.dev);
            auto ze_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dc.ctx);
            ze_event_pool_desc_t pd{};
            pd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
            pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
            pd.count = 1;
            if (api.pool_create(ze_ctx, &pd, 1, &ze_dev, &pool) != ZE_RESULT_SUCCESS) { release(); return false; }
            ze_event_desc_t ed{};
            ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
            ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
            ed.wait = ZE_EVENT_SCOPE_FLAG_HOST;
            if (api.ev_create(pool, &ed, &event) != ZE_RESULT_SUCCESS) { release(); return false; }
            return true;
        } catch (...) {
            release();
            return false;
        }
#else
        (void)dc;
        return false;
#endif
    }
    bool raw() const noexcept {
#if defined(B70_HAS_L0_BCS_INTEROP)
        return event != nullptr;
#else
        return false;
#endif
    }
    // Returns once everything submitted to q so far has completed. check() runs every 64 polls (peer aborts).
    template<class Check> void wait(sycl::queue &q, Check &&check) {
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (event && extract_l0_imm_cl(q) == list) {
            const auto &api = L0FastApi::get();
            if (pending) settle();
            LZ(api.append_bar(list, event, 0, nullptr), "queue fence barrier");
            pending = true;
            for (uint32_t spins = 0;; ++spins) {
                const auto rc = api.ev_query(event);
                if (rc == ZE_RESULT_SUCCESS) break;
                if (rc != ZE_RESULT_NOT_READY) LZ(rc, "queue fence wait");
                if ((spins & 63u) == 0) check();
                if (spins > (1u << 20)) {
                    const auto s = api.ev_sync(event, 1'000'000);
                    if (s == ZE_RESULT_SUCCESS) break;
                    if (s != ZE_RESULT_NOT_READY) LZ(s, "queue fence wait");
                } else {
                    cpu_relax();
                }
            }
            LZ(api.ev_reset(event), "queue fence reset");
            pending = false;
            return;
        }
#endif
        check();
        q.wait_and_throw();
    }
    // INK_TP_TRACE=1: mean host time per peer exchange (this rank's producers, the rendezvous of every rank, the
    // consumer's submission), printed by release(). The consumer's submission is what the withdrawn INK_TP_STAGED hid.
    static bool trace_on() { static const bool on = env_flag("INK_TP_TRACE", false); return on; }
    void note(double producers, double meet, double submit) noexcept {
        trace[0] += producers; trace[1] += meet; trace[2] += submit;
        ++trace_n;
    }
    // After a failure (the queue has drained): settle the event.
    void resync() noexcept {
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (pending) settle();
#endif
    }
    void release() noexcept {
        if (trace_n)
            std::fprintf(stderr, "[ink_p2p] peer exchanges %ld: own producers %.2f us, rendezvous %.2f us, "
                         "consumer submit %.2f us\n", trace_n, trace[0] / double(trace_n) * 1e6,
                         trace[1] / double(trace_n) * 1e6, trace[2] / double(trace_n) * 1e6);
        trace_n = 0;
        trace[0] = trace[1] = trace[2] = 0.0;
#if defined(B70_HAS_L0_BCS_INTEROP)
        const auto &api = L0FastApi::get();
        if (pending) settle();
        if (event) (void)api.ev_destroy(event);
        if (pool) (void)api.pool_destroy(pool);
        event = nullptr;
        pool = nullptr;
        list = nullptr;
#endif
    }

private:
    double trace[3] = {0.0, 0.0, 0.0};
    long trace_n = 0;
#if defined(B70_HAS_L0_BCS_INTEROP)
    ze_command_list_handle_t list = nullptr;
    ze_event_pool_handle_t pool = nullptr;
    ze_event_handle_t event = nullptr;
    bool pending = false;
    static void LZ(ze_result_t rc, const char *what) {
        if (rc != ZE_RESULT_SUCCESS)
            throw std::runtime_error(std::string("Inkling TP ") + what + " (Level Zero " + std::to_string(int(rc)) + ")");
    }
    void settle() noexcept {
        const auto &api = L0FastApi::get();
        if (event) {
            (void)api.ev_sync(event, 1'000'000'000ULL);
            (void)api.ev_reset(event);
        }
        pending = false;
    }
#endif
};

// ---- Process-owned exchange buffers -------------------------------------------------------------------------------
// One SYCL context per card for the life of the process (every card of a graph that reads its peers directly runs
// in it, so a later graph on that card can lease the buffer an earlier one exported) and the ExchangeBook of the
// exchange buffers allocated in those contexts (tp_p2p_ink_host.hpp: bounded per card, reused, exported once, never
// freed after export nor put back). Never destroyed: the exported buffers, their FDs and their contexts last as long as
// the process, which also keeps the teardown out of the SYCL runtime's exit order.
class ExchangePool {
public:
    static ExchangePool &get() {
        static ExchangePool *pool = new ExchangePool();
        return *pool;
    }
    // The process context of card d (created on first use).
    sycl::context context(const sycl::device &d) {
        std::lock_guard<std::mutex> lock(mu);
        return slot(d).ctx;
    }
    // A buffer of at least `bytes` on card d in context(d), or none (the card is at its bound). room(bytes) is asked
    // before a fresh allocation, which then counts against the caller's card budget (Lease::fresh).
    template<class Room> ExchangeBook::Lease lease(const sycl::device &d, size_t bytes, Room &&room) {
        int index = -1;
        std::optional<sycl::context> ctx;
        {
            std::lock_guard<std::mutex> lock(mu);
            auto &s = slot(d);
            index = s.index;
            ctx = s.ctx;
        }
        return book.lease(index, bytes,
            [&](size_t b) -> void* {
                if (!room(b)) return nullptr;
                return sycl::malloc_device(b, d, *ctx);
            },
            [&](void *p) { sycl::free(p, *ctx); });
    }
    // The lease ends: every queue that used the buffer has drained and every import of it is closed.
    void give_back(void *p) noexcept { book.give_back(p); }
    bool owns(const void *p) const { return book.owns(p); }
#if defined(B70_HAS_L0_BCS_INTEROP)
    // The export handle of the Level Zero allocation `base` holding a pooled buffer: exported on first use in the
    // context it was allocated in and cached for the process (never put back).
    bool export_handle(ze_context_handle_t zctx, void *base, void *buffer, ze_ipc_mem_handle_t &out) {
        std::lock_guard<std::mutex> lock(mu);
        for (const auto &h : handles)
            if (h.first == base) {
                out = h.second;
                book.mark_exported(buffer);
                return true;
            }
        const auto &api = L0FastApi::get();
        ze_ipc_mem_handle_t handle{};
        if (!api.get_ipc || api.get_ipc(zctx, base, &handle) != ZE_RESULT_SUCCESS) return false;
        handles.emplace_back(base, handle);
        book.mark_exported(buffer);
        out = handle;
        return true;
    }
#endif

private:
    struct Slot {
        sycl::device dev;
        sycl::context ctx;
        int index;
    };
    std::mutex mu;
    std::vector<Slot> slots;
    ExchangeBook book;
#if defined(B70_HAS_L0_BCS_INTEROP)
    std::vector<std::pair<void*, ze_ipc_mem_handle_t>> handles;
#endif
    ExchangePool() = default;
    Slot &slot(const sycl::device &d) {
        for (auto &s : slots)
            if (s.dev == d) return s;
        slots.push_back(Slot{d, sycl::context(d), int(slots.size())});
        return slots.back();
    }
};

// One work-group with one publisher/poller. Use the shared protocol verbatim and Inkling's SG16/128-GRF properties.
struct MailboxBarrier : Props {
    TpP2pGpuBarrier barrier;
    void operator()(sycl::nd_item<1> it) const {
        if (it.get_local_linear_id() == 0) barrier();
    }
};
static_assert(TP_MAX_RANKS == max_ranks);

// ---- Peer mappings of the ranks' partial buffers ------------------------------------------------------------------
class PeerMap {
public:
    PeerMap() = default;
    PeerMap(const PeerMap &) = delete;
    PeerMap &operator=(const PeerMap &) = delete;
    ~PeerMap() { release(); }

    bool ready() const noexcept { return ok; }
    bool gpu_barrier_ready() const noexcept { return inbox_ready; }
    // This rank's sequence advances only for a submitted mailbox exchange; zero is reserved for an unset latch.
    void gpu_barrier(sycl::queue &q, int rank, uint32_t &seq) const {
        if (++seq == 0) ++seq;
        q.parallel_for(sycl::nd_range<1>(16, 16), MailboxBarrier{{}, {inbox[rank], inbox[rank][rank], rank, world, seq}});
    }
    void copy_timeout(sycl::queue &q, int rank, uint32_t *dst) const {
        q.memcpy(dst, inbox[rank][rank] + TpP2pGpuBarrier::timeout_slot, sizeof(*dst));
    }
    // At init or after all workers and queues drain. Never rewind a sequence with old signals still in the slots.
    void clear_inboxes() {
        for (size_t k = 0; k < inbox_queues.size(); ++k) {
            inbox_queues[k].memset(inbox[k][k], 0, TpP2pGpuBarrier::inbox_bytes);
            inbox_queues[k].wait_and_throw();
        }
    }
    size_t capacity() const noexcept { return cap; }
    // Bytes of the Level Zero allocation exported per rank (informational: the dma-buf export pins host pages 1:1).
    size_t exported_bytes(int k) const noexcept { return k >= 0 && k < max_ranks ? export_bytes[size_t(k)] : 0; }
    // Rank k's phase buffer as seen from rank r's context.
    const float *src(int r, int k, int phase) const noexcept {
        return srcs[size_t(r)][size_t(k)] + (phase ? cap : 0);
    }

    // own[r]: 2 * cap floats in rank r's context (phase 1 at own[r] + cap), 16-byte aligned, leased from the
    // ExchangePool in its context for that card (every export is the pool's: bounded, reused, never put back). On
    // failure nothing stays mapped, every queue has drained, ready() is false and why names the reason.
    bool init(std::vector<DeviceContext> &devs, const std::array<float*, max_ranks> &own, size_t floats, std::string &why) {
        release();
        auto fail = [&](const std::string &msg) {
            release();
            why = msg;
            return false;
        };
        world = int(devs.size());
        if (world != 2 && world != 4) return fail("TP must be 2 or 4");
        if (floats < selftest::min_cap) return fail("partial buffers too small");
#if defined(B70_HAS_L0_BCS_INTEROP)
        const auto &api = L0FastApi::get();
        if (!api.ipc_ok) return fail("Level Zero peer and IPC entry points not found");
        auto &pool = ExchangePool::get();
        try {
            std::array<ze_device_handle_t, max_ranks> zdev{};
            for (int r = 0; r < world; ++r) {
                auto &dc = devs[size_t(r)];
                if (dc.dev.get_backend() != sycl::backend::ext_oneapi_level_zero) return fail("not Level Zero");
                if (!own[size_t(r)] || (reinterpret_cast<uintptr_t>(own[size_t(r)]) & 15u))
                    return fail("rank " + std::to_string(r) + " partial buffer missing or unaligned");
                if (!pool.owns(own[size_t(r)]) || dc.ctx != pool.context(dc.dev))
                    return fail("rank " + std::to_string(r) + " exchange buffer is not a process-owned one");
                zctx[size_t(r)] = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dc.ctx);
                zdev[size_t(r)] = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dc.dev);
            }
            for (int r = 0; r < world; ++r)
                for (int k = 0; k < world; ++k) {
                    if (r == k) continue;
                    ze_bool_t can = 0;
                    if (api.can_peer(zdev[size_t(r)], zdev[size_t(k)], &can) != ZE_RESULT_SUCCESS || !can)
                        return fail("rank " + std::to_string(r) + " cannot access rank " + std::to_string(k));
                }
            cap = floats;
            const size_t need = 2 * cap * sizeof(float);
            for (int k = 0; k < world; ++k) {
                void *base = nullptr;
                size_t size = 0;
                if (api.addr_range(zctx[size_t(k)], own[size_t(k)], &base, &size) != ZE_RESULT_SUCCESS || !base)
                    return fail("zeMemGetAddressRange failed on rank " + std::to_string(k));
                const auto b = reinterpret_cast<uintptr_t>(base), p = reinterpret_cast<uintptr_t>(own[size_t(k)]);
                if (p < b || p - b > size || size - (p - b) < need)
                    return fail("partial buffer outside its allocation on rank " + std::to_string(k));
                const size_t off = size_t(p - b);
                ze_ipc_mem_handle_t handle{};
                if (!pool.export_handle(zctx[size_t(k)], base, own[size_t(k)], handle))
                    return fail("zeMemGetIpcHandle failed on rank " + std::to_string(k));
                export_bytes[size_t(k)] = size;
                srcs[size_t(k)][size_t(k)] = own[size_t(k)];
                for (int r = 0; r < world; ++r) {
                    if (r == k) continue;
                    void *mapped = nullptr;
                    if (api.open_ipc(zctx[size_t(r)], zdev[size_t(r)], handle, 0, &mapped) != ZE_RESULT_SUCCESS || !mapped)
                        return fail("zeMemOpenIpcHandle failed: rank " + std::to_string(r) + " <- rank " + std::to_string(k));
                    imported[size_t(r)][size_t(k)] = mapped;
                    const auto *peer = reinterpret_cast<const float*>(static_cast<const uint8_t*>(mapped) + off);
                    if (peer == own[size_t(r)]) return fail("IPC mapping aliased a local buffer on rank " + std::to_string(r));
                    if (reinterpret_cast<uintptr_t>(peer) & 15u) return fail("unaligned peer mapping");
                    srcs[size_t(r)][size_t(k)] = peer;
                }
            }
            if (!self_test(devs, own, why)) {
                release();
                return false;
            }
            const char *mode = std::getenv("B70_TP_P2P_GPU_BARRIER");
            const bool enabled = !mode || !*mode || std::string_view(mode) == "auto" || std::string_view(mode) == "1";
            if (enabled && !QueueFence::trace_on()) {
                try {
                    init_inboxes(devs, zdev);
                } catch (const std::exception &e) {
                    release_inboxes();
                    std::fprintf(stderr, "[inkling2] TP=%d P2P mailbox unavailable (%s)\n", world, e.what());
                }
            }
            std::fprintf(stderr, "[inkling2] TP=%d P2P %s\n", world, inbox_ready ? "gpu-barrier" : "host-barrier");
        } catch (const std::exception &e) {
            return fail(std::string("exception: ") + e.what());
        }
        ok = true;
        return true;
#else
        (void)devs; (void)own;
        return fail("built without Level Zero interop");
#endif
    }

    // The graph drains readers before release. Only the partial-buffer exports belong to the ExchangePool.
    void release() noexcept {
#if defined(B70_HAS_L0_BCS_INTEROP)
        release_inboxes();
        const auto &api = L0FastApi::get();
        for (int r = 0; r < max_ranks; ++r)
            for (int k = 0; k < max_ranks; ++k) {
                void *&p = imported[size_t(r)][size_t(k)];
                if (p && api.close_ipc && zctx[size_t(r)]) (void)api.close_ipc(zctx[size_t(r)], p);
                p = nullptr;
            }
        zctx = {};
#endif
        for (auto &row : srcs) row = {};
        export_bytes = {};
        ok = false;
        cap = 0;
    }

private:
    int world = 0;
    size_t cap = 0;
    bool ok = false;
    bool inbox_ready = false;
    std::array<TpP2pGpuBarrier::View, max_ranks> inbox{};   // [sender][owner]; diagonal owns the allocation
    std::vector<sycl::queue> inbox_queues;
    std::array<std::array<const float*, max_ranks>, max_ranks> srcs{};
    std::array<size_t, max_ranks> export_bytes{};
#if defined(B70_HAS_L0_BCS_INTEROP)
    std::array<std::array<void*, max_ranks>, max_ranks> imported{};
    std::array<ze_context_handle_t, max_ranks> zctx{};
    std::array<ze_ipc_mem_handle_t, max_ranks> inbox_exports{};
    std::array<bool, max_ranks> inbox_exported{};
    decltype(&zeMemFree) free_inbox = nullptr;

    void release_inboxes() noexcept {
        for (auto &q : inbox_queues) { try { q.wait(); } catch (...) {} }
        const auto &api = L0FastApi::get();
        for (int r = 0; r < max_ranks; ++r)
            for (int k = 0; k < max_ranks; ++k)
                if (r != k && inbox[r][k]) (void)api.close_ipc(zctx[r], inbox[r][k]);
        for (int k = 0; k < max_ranks; ++k) {
            if (inbox_exported[k]) (void)api.put_ipc(zctx[k], inbox_exports[k]);
            if (inbox[k][k]) (void)free_inbox(zctx[k], inbox[k][k]);
        }
        inbox = {};
        inbox_exported = {};
        inbox_queues.clear();
        inbox_ready = false;
    }

    void init_inboxes(const std::vector<DeviceContext> &devs, const std::array<ze_device_handle_t, max_ranks> &zdev) {
        const auto &api = L0FastApi::get();
        // Dedicated BOs avoid exporting a whole SYCL allocation pool for a single 4 KiB inbox.
        // Keep zeMemFree callable until the last inbox is released.
        static const ZeDynLoader lib;
        if (!lib) throw std::runtime_error("Level Zero loader unavailable");
        auto alloc = lib.symbol<decltype(&zeMemAllocDevice)>("zeMemAllocDevice");
        free_inbox = lib.symbol<decltype(&zeMemFree)>("zeMemFree");
        if (!alloc || !free_inbox || !api.put_ipc) throw std::runtime_error("incomplete Level Zero mailbox API");

        const auto system_scope = [](const auto &scopes) {
            return std::find(scopes.begin(), scopes.end(), sycl::memory_scope::system) != scopes.end();
        };
        for (const auto &dc : devs) {
            if (!dc.q.is_in_order() ||
                !system_scope(dc.dev.get_info<sycl::info::device::atomic_memory_scope_capabilities>()) ||
                !system_scope(dc.dev.get_info<sycl::info::device::atomic_fence_scope_capabilities>()))
                throw std::runtime_error("mailbox needs in-order queues and system-scope atomics and fences on every rank");
            inbox_queues.push_back(dc.q);
        }
        for (int k = 0; k < world; ++k) {
            ze_device_mem_alloc_desc_t desc{};
            desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
            void *own = nullptr;
            api.check(alloc(zctx[k], &desc, TpP2pGpuBarrier::inbox_bytes, 4096, zdev[k], &own), "allocate Inkling inbox");
            inbox[k][k] = static_cast<uint32_t*>(own);
            api.check(api.get_ipc(zctx[k], own, &inbox_exports[k]), "export Inkling inbox");
            inbox_exported[k] = true;
            for (int r = 0; r < world; ++r) {
                if (r == k) continue;
                void *mapped = nullptr;
                api.check(api.open_ipc(zctx[r], zdev[r], inbox_exports[k], 0, &mapped), "import Inkling inbox");
                inbox[r][k] = static_cast<uint32_t*>(mapped);
            }
        }

        // NEO may cache imports by dma-buf FD. Challenge each owner through every mapping before any peer can write.
        static std::atomic<uint32_t> next_tag{1};
        const uint32_t first = next_tag.fetch_add(max_ranks, std::memory_order_relaxed);
        constexpr size_t tag_slot = TpP2pGpuBarrier::timeout_slot + 1;
        for (int k = 0; k < world; ++k) {
            const uint32_t tag = first + k;
            inbox_queues[k].memcpy(inbox[k][k] + tag_slot, &tag, sizeof(tag));
            inbox_queues[k].wait_and_throw();
        }
        for (int r = 0; r < world; ++r)
            for (int k = 0; k < world; ++k) {
                if (r == k) continue;
                uint32_t observed = 0;
                inbox_queues[r].memcpy(&observed, inbox[r][k] + tag_slot, sizeof(observed));
                inbox_queues[r].wait_and_throw();
                if (observed != first + k) throw std::runtime_error("Inkling mailbox import tag mismatch");
            }
        clear_inboxes();
        inbox_ready = true;
    }
#endif

    // The ordered self-test of selftest::plan (tp_p2p_ink_host.hpp) through the production reduce kernel over the
    // imported mappings. Every queue drains before this returns or throws (the guard below runs before the host
    // scratch unwinds, and init() closes imports only after that); a device failure on any rank is raised after
    // every queue has drained.
    bool self_test(std::vector<DeviceContext> &devs, const std::array<float*, max_ranks> &own, std::string &why) {
        using namespace selftest;
        PageAlignedBuffer<float> host;
        host.resize(region);
        struct Drain {
            std::vector<DeviceContext> &devs;
            int n;
            ~Drain() {
                for (int r = 0; r < n; ++r) {
                    try { devs[size_t(r)].q.wait(); } catch (...) {}
                }
            }
        } drain{devs, world};
        auto wait_every = [&] {
            std::exception_ptr first;
            for (int r = 0; r < world; ++r) {
                try {
                    devs[size_t(r)].q.wait_and_throw();
                } catch (...) {
                    if (!first) first = std::current_exception();
                }
            }
            if (first) std::rethrow_exception(first);
        };
        // Pageable host copies, each waited for before the next (no deferred or chained pageable copies).
        const size_t bytes = region * sizeof(float);
        for (int r = 0; r < world; ++r)
            for (int ph = 0; ph < 2; ++ph) {
                const auto init = initial_region(r, ph);
                std::copy(init.begin(), init.end(), host.data());
                devs[size_t(r)].q.memcpy(own[size_t(r)] + (ph ? cap : 0), host.data(), bytes);
                wait_every();
            }
        const auto stages = plan(world);
        for (const auto &stage : stages) {
            for (const auto &job : stage) {
                const float *s[max_ranks]{};
                for (int i = 0; i < world; ++i)
                    s[i] = src(job.reader, job.src[size_t(i)].rank, job.src[size_t(i)].phase) + job.src[size_t(i)].offset;
                float *dst = own[size_t(job.reader)] + (job.dst.phase ? cap : 0) + job.dst.offset;
                reduce_rows(devs[size_t(job.reader)].q, world, s, dst, rows);
            }
            wait_every();
        }
        std::vector<std::vector<float>> got(size_t(world), std::vector<float>(2 * region));
        for (int r = 0; r < world; ++r)
            for (int ph = 0; ph < 2; ++ph) {
                devs[size_t(r)].q.memcpy(host.data(), own[size_t(r)] + (ph ? cap : 0), bytes);
                wait_every();
                std::copy(host.data(), host.data() + region, got[size_t(r)].begin() + std::ptrdiff_t(size_t(ph) * region));
            }
        for (const auto &stage : stages)
            for (const auto &job : stage) {
                const float *v = got[size_t(job.reader)].data() + size_t(job.dst.phase) * region + job.dst.offset;
                if (auto bad = check(job, v); !bad.empty()) {
                    why = bad;
                    return false;
                }
            }
        return true;
    }
};

} // namespace b70::ink_p2p
