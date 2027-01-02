#pragma once

#include "model_sampling.hpp"
#include "device.hpp"
#if defined(B70_HAS_L0_BCS_INTEROP)
#include "xe2_vmm_kv.hpp"
#endif
#include "xe2_depth_mix.hpp"
#include "xe2_inkling_ops.hpp"
#include "xe2_nvfp4_moe_dpas_m8.hpp"
#include "xe2_swa_relpe.hpp"
#include "tp_p2p_ink.hpp"
#include "inkling2_cache.hpp"
#include "inkling2_vision.hpp"
#include "inkling2_dflash2.hpp"
#include "inkling2_spec_cost.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstddef>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace b70 {

namespace inkling_ops {
// Rank-local compact verify steps. assign_step has already translated sharded route IDs
// into the same local order used by both the packed weights and their optional RAW8 scales.
inline void experts(sycl::queue &q, nvfp4::Workspace &ws, const uint8_t *gu, int gt, const uint8_t *dn, int dt,
                    const float *gs, const float *ds, const float *x, const int32_t *ids, const float *weights,
                    float *hidden, float *out, int m, int width, int ff, float beta, float lb,
                    nvfp4::WeightFormat format, int32_t *group_offsets, bool write_y, int local_experts,
                    const uint32_t *raw_gu = nullptr, const uint32_t *raw_dn = nullptr, bool skip_combine = false) {
    if (format != nvfp4::WeightFormat::COMPACT || gt != GGML_NVFP4 || dt != GGML_NVFP4 || m < 2 || m > 8) {
        experts(q, ws, gu, gt, dn, dt, gs, ds, x, ids, weights, hidden, out, m, width, ff, beta, lb,
                format, group_offsets, write_y, skip_combine);
        return;
    }
    if (!gu || !dn || !x || !ids || !weights || !hidden || !out || width != 2304 || ff != 1152 ||
        m > ws.max_tokens || width > ws.max_k || width > ws.max_n || ws.top_k != 8 ||
        local_experts < 1 || local_experts > ws.n_exp || !ws.y || !ws.xparts || !ws.hparts || !ws.lead ||
        !q.is_in_order())
        throw std::invalid_argument("Inkling compact expert inputs");
    // The shape checks above guarantee both K and FF fit max_k. These adjacent
    // calls share ids, M, top_k, FF and [0, local_experts), so from_gate_up
    // always consumes this list's hparts, including when slot rows go to TP.
    static const bool skip_dead_h = env_flag("B70_INK_SKIP_DEAD_H", true);
    nvfp4::launch_nvfp4_moe_gate_up_act(q, &ws, reinterpret_cast<const uint32_t*>(gu), x, ids, gs, hidden,
        m, 8, ff, width, {nvfp4::Act::SITU, beta, lb}, 0, local_experts, false, format, raw_gu, skip_dead_h, ::b70::prof_emit);
    nvfp4::launch_nvfp4_moe_down_reduce(q, &ws, reinterpret_cast<const uint32_t*>(dn), hidden, ids, weights, ds,
        out, m, 8, width, ff, false, 0, local_experts, true, format, write_y, raw_dn, skip_combine, ::b70::prof_emit);
}
} // namespace inkling_ops

// ---- Tensor parallelism (TP = 1, 2 or 4 cards) -----------------------------------------------------------------
// Every rank runs the whole graph on its own card and context. Default (Wave-8V): the experts are sharded.
//   - experts: each rank holds 128 / TP experts of all 24 MoE layers (64 per card at TP = 2, 32 at TP = 4) and
//     evaluates only the routed slots on those experts with the one-card per-slot arithmetic. Which experts: at TP = 2
//     with exact sums a trained balanced placement per layer (fewer slots on the busier card per step), otherwise
//     contiguous ranges [r * 128 / TP, (r + 1) * 128 / TP); INK_TP_PLACE=0 contiguous, 2 adds 16 shared experts
//     every rank holds, whose slots go to the less busy rank of each step (ink_p2p::Placement; values unchanged).
//     Default (INK_TP_EXACT=1): the ranks exchange those slot rows and every rank adds all eight slots of a token in
//     the one-card slot order, so TP = 2 / 4 reproduce one card bit for bit (shared/tp_p2p_ink.hpp, exact sums).
//     INK_TP_EXACT=0: each rank sums its own slots and the partials are added in a fixed tree, TP=2 p0 + p1,
//     TP=4 (p0 + p1) + (p2 + p3) (Win #62's TP arithmetic; less exchanged data, differs from one card by FP32
//     association). Either way every rank adds the same bits in the same order, so all ranks keep identical
//     activations. In non-lossless mode, 2..8-row compact NVFP4 calls can use FP16 DPAS, so a row's arithmetic
//     can differ between plain decode, checks and prompt steps.
//     The rows are read straight from the peers' memory (Level Zero IPC, B70_TP_P2P=1, default, self-tested at
//     construction) or, with B70_TP_P2P=0 or a failed self-test, gathered through host staging; the same sum
//     kernels run in both modes, so both give the same bits.
//   - the output head (M = 1..8 rows): each rank projects one vocabulary slice (ranks > 0 load only their slice);
//     the arg-max picks are merged on the host with the one-card rule (largest value, lowest index on ties).
//   - everything else (attention, depth mixes, router, prompt chunks, checks) is replicated.
// INK_TP_REPLICATED=1 keeps Wave-8T M5's layout instead: every expert on every card, results identical to one card,
// with the optional exact feature split of single-token NVFP4 experts (INK_TP_MOE=1, inkling_ops::compact_decode::
// split_gate / split_down joined by byte gathers).
// Host staging is ordinary page-aligned pageable memory (no USM host allocations, no mlock).
namespace ink2_tp {
constexpr int max_ranks = 4;

struct PeerAborted : std::runtime_error {
    PeerAborted() : std::runtime_error("Inkling TP: a peer rank failed") {}
};

inline void cpu_relax() noexcept {
#if defined(__x86_64__) && !defined(__SYCL_DEVICE_ONLY__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

// Sense-reversing spin barrier. abort() releases every waiter with PeerAborted; reset() rearms it between runs.
class Barrier {
    alignas(64) std::atomic<int> count{0};
    alignas(64) std::atomic<uint32_t> sense{0};
    alignas(64) std::atomic<bool> aborted{false};
    int ranks = 1;

public:
    void init(int n) { ranks = n; reset(); }
    void reset() noexcept {
        count.store(0, std::memory_order_relaxed);
        aborted.store(false, std::memory_order_release);
    }
    void abort() noexcept { aborted.store(true, std::memory_order_release); }
    void check() const {
        if (aborted.load(std::memory_order_acquire)) throw PeerAborted();
    }
    void arrive() {
        const uint32_t s = sense.load(std::memory_order_acquire);
        if (count.fetch_add(1, std::memory_order_acq_rel) + 1 == ranks) {
            count.store(0, std::memory_order_relaxed);
            sense.store(s + 1, std::memory_order_release);
            return;
        }
        for (uint32_t spins = 0; sense.load(std::memory_order_acquire) == s; ++spins) {
            if ((spins & 63u) == 0) check();
            cpu_relax();
        }
    }
};

// Persistent workers for ranks 1..n-1 (rank 0 runs on the calling thread). A worker spins for 20 ms after each run,
// then parks on a condition variable. Any rank's exception aborts the barrier so its peers leave their waits; run()
// rethrows the first failure that is not a peer abort.
class Pool {
    struct alignas(64) Slot {
        std::thread thread;
        std::atomic<uint64_t> done{0};
        std::exception_ptr error;
    };
    std::array<Slot, max_ranks> slots;
    alignas(64) std::atomic<uint64_t> epoch{0};
    std::atomic<bool> stopping{false};
    std::atomic<int> parked{0};
    std::mutex mutex;
    std::condition_variable wake;
    const std::function<void(int)>* job = nullptr;
    Barrier* barrier = nullptr;
    int workers = 0;

    void loop(int r, uint64_t initial_epoch) {
        uint64_t seen = initial_epoch;
        for (;;) {
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t spins = 0; epoch.load(std::memory_order_acquire) == seen &&
                                      !stopping.load(std::memory_order_acquire); ++spins) {
                if ((spins & 1023u) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(20)) {
                    std::unique_lock<std::mutex> lock(mutex);
                    parked.fetch_add(1, std::memory_order_seq_cst);
                    wake.wait(lock, [&] {
                        return epoch.load(std::memory_order_seq_cst) != seen || stopping.load(std::memory_order_seq_cst);
                    });
                    parked.fetch_sub(1, std::memory_order_seq_cst);
                    break;
                }
                cpu_relax();
            }
            if (stopping.load(std::memory_order_acquire)) return;
            const uint64_t e = epoch.load(std::memory_order_acquire);
            if (e == seen) continue;
            seen = e;
            auto& slot = slots[size_t(r)];
            try {
                (*job)(r);
            } catch (...) {
                slot.error = std::current_exception();
                barrier->abort();
            }
            slot.done.store(seen, std::memory_order_release);
        }
    }

public:
    void start(int ranks, Barrier* b) {
        barrier = b;
        stopping.store(false, std::memory_order_release);
        const uint64_t e0 = epoch.load(std::memory_order_acquire);
        for (int r = 1; r < ranks; ++r) {
            slots[size_t(r)].done.store(e0, std::memory_order_relaxed);
            slots[size_t(r)].thread = std::thread([this, r, e0] { loop(r, e0); });
            workers = r;
        }
    }
    void stop() noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping.store(true, std::memory_order_seq_cst);
        }
        wake.notify_all();
        for (int r = 1; r <= workers; ++r)
            if (slots[size_t(r)].thread.joinable()) slots[size_t(r)].thread.join();
        workers = 0;
    }
    ~Pool() { stop(); }

    void run(const std::function<void(int)>& fn) {
        barrier->reset();
        job = &fn;
        const uint64_t e = epoch.load(std::memory_order_relaxed) + 1;
        epoch.store(e, std::memory_order_seq_cst);
        if (parked.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lock(mutex);
            wake.notify_all();
        }
        std::array<std::exception_ptr, max_ranks> errors{};
        try {
            fn(0);
        } catch (...) {
            errors[0] = std::current_exception();
            barrier->abort();
        }
        for (int r = 1; r <= workers; ++r) {
            auto& slot = slots[size_t(r)];
            while (slot.done.load(std::memory_order_acquire) != e) cpu_relax();
            errors[size_t(r)] = std::exchange(slot.error, nullptr);
        }
        job = nullptr;
        auto peer = [](const std::exception_ptr& p) {
            try { std::rethrow_exception(p); } catch (const PeerAborted&) { return true; } catch (...) { return false; }
        };
        for (auto& p : errors) if (p && !peer(p)) std::rethrow_exception(p);
        for (auto& p : errors) if (p) std::rethrow_exception(p);
    }
};

// Byte gathers between the ranks' device buffers through two alternating pageable host buffers. A rank copies its own
// bytes out (a SYCL copy and wait), meets its peers at the barrier, then copies the peers' bytes in (copy and wait).
// Reuse of host buffer n % 2 at gather n + 2 is safe: every peer reaches barrier n + 1 only after its copy out of
// gather n + 1 finished, which comes after its copies in of gather n finished.
// (Deferring the copies behind events does not work with pageable memory on NEO 26.44: such copies can hold the host
// thread inside the driver until the event chain completes, which deadlocks; Wave-8T M5 notes. Wave-8W removed the
// copy out appended to the queue's Level Zero immediate list with a polled completion event: on NEO 26.44 that event
// can report a copy into pageable memory complete before the host buffer holds the bytes, so a peer then reads stale
// bytes. A two-card stress of 20,000 patterned gathers gave 71,248 wrong values that way and 0 with SYCL copies and
// waits (0 in 200,000 too, at the same 85-92 us per gather); in the model it surfaced as one host-staged TP=2 run of
// about 20 whose logits differed from token 4 on.)
class Collective {
public:
    int world = 1;
    Barrier barrier;
    Pool pool;

    void init(std::vector<DeviceContext>& devs, size_t max_bytes) {
        world = int(devs.size());
        if (world == 1) return;
        barrier.init(world);
        pool.start(world, &barrier);
        for (auto& h : host) h.resize(max_bytes);
        cap = max_bytes;
    }
    // Grow the host staging to `bytes` per buffer (at construction, before any gather).
    void reserve(size_t bytes) {
        if (world == 1 || bytes <= cap) return;
        for (auto& h : host) h.resize(bytes);
        cap = bytes;
    }
    // Every rank calls gather() at the same point with the same bounds: rank r contributes bytes
    // [bounds[r], bounds[r + 1]) of its device buffer, and every rank's buffer receives all [0, bounds[world]).
    void gather(int r, sycl::queue& q, void* buf, const size_t* bounds) {
        if (r < 0 || r >= world || !buf || !bounds) throw std::logic_error("Inkling gather bounds");
        const size_t lo = bounds[r], hi = bounds[r + 1], end = bounds[world];
        if (hi <= lo || hi > end || end > cap) throw std::logic_error("Inkling gather bounds");
        uint8_t* h = host[next[size_t(r)]++ & 1u].data();
        auto* d = static_cast<uint8_t*>(buf);
        // Drain the producer before submitting a pageable copy so NEO 26.44 never queues it behind a device event.
        q.wait_and_throw();
        q.memcpy(h + lo, d + lo, hi - lo);
        q.wait_and_throw();
        barrier.arrive();
        for (auto [a, b] : {std::pair{size_t(0), lo}, std::pair{hi, end}}) {
            if (b > a) {
                q.memcpy(d + a, h + a, b - a);
                q.wait_and_throw();
            }
        }
    }
    template<class F> void run(F&& f) {
        if (world == 1) { f(0); return; }
        const std::function<void(int)> fn(std::forward<F>(f));
        pool.run(fn);
    }
    // Once every queue has drained (reset, failure): restart buffer alternation and rearm the barrier.
    void resync() noexcept {
        next.fill(0);
        barrier.reset();
    }
    void release() noexcept { pool.stop(); }

private:
    std::array<uint32_t, max_ranks> next{};
    std::array<PageAlignedBuffer<uint8_t>, 2> host;
    size_t cap = 0;
};

// TP head: rank-local arg-max (vocabulary index made global) and its logit, as two 32-bit words per row.
struct HeadPick : inkling_ops::dense_detail::KernelProperties {
    const float* logits;
    const int32_t* ids;
    int32_t* out;
    int stride, vocab, base, first, count;
    void operator()(sycl::nd_item<1> it) const {
        const int i = int(it.get_global_linear_id());
        if (i >= count) return;
        const int row = first + i, k = ids[row];
        const float v = (k >= 0 && k < vocab) ? logits[size_t(row) * stride + k]
                                              : -std::numeric_limits<float>::infinity();
        const bool ok = (k >= 0 && k < vocab) && !sycl::isnan(v);
        out[2 * i] = ok ? base + k : -1;
        out[2 * i + 1] = sycl::bit_cast<int32_t>(ok ? v : -std::numeric_limits<float>::infinity());
    }
};
} // namespace ink2_tp

class Inkling2Graph;

// One card of an Inkling2Graph: the weights it reads, every activation buffer, the KV caches and the convolution
// histories. Single sequence. Weights belong to physical layers. KV and convolution histories belong to logical
// applications, including all three visits to the core.
class Inkling2Rank {
    friend class Inkling2Graph;
    friend struct Inkling2VmmTestAccess;   // Wave-17X: arcane/tests/test_inkling2_vmm_379_374_gpu.cpp
    static constexpr int width = 2304, expert_width = 1152, experts_per_layer = 128;
    static constexpr int top_k = 8, vocab = 200058, padded_vocab = 201024;
    GGUFFile& gg;
    DeviceContext& dc;
    const int rank, world;
    ink2_tp::Collective* coll;
    // The context drains its queue before this upload buffer is destroyed.
    PageAlignedBuffer<int32_t> staged_ids;
    // B70_PROF=1: decode steps, prompt steps, and the rows of check(). Inkling2Graph::step names the phase, never the
    // row count: a prompt can end in one row and a check has any number. The drafter and accept() have their own
    // accumulators in Inkling2Graph.
    enum class ProfPhase : uint8_t { Decode, Prefill, Verify };
    ProfAccum decode_prof, prefill_prof, verify_prof;
    ProfPhase cur_phase_ = ProfPhase::Decode;   // of the running run_step
    ProfAccum* profile(ProfPhase p) {
        return p == ProfPhase::Verify ? &verify_prof : p == ProfPhase::Prefill ? &prefill_prof : &decode_prof;
    }
    ProfAccum* profile(int /*m*/) { return profile(cur_phase_); }
    int capacity, batch;
    static constexpr size_t reserve_bytes = size_t(512) << 20;
    size_t memory_budget = 0;
    std::unordered_map<std::string, const uint8_t*> weights;
    std::unordered_map<const uint8_t*, const uint32_t*> expanded, compact_projections;
    std::unordered_map<const uint8_t*, bool> scalar_layout;
    nvfp4::Workspace nv_ws;
    const int min_dpas_m = std::clamp(env_int("B70_INK_DPAS_MIN_M", 2), 2, 8);
    bool nvfp4_dpas_on = false;
    const int dpas_down_2x5_mode = []() -> int {
        const char* raw = std::getenv("B70_INK_DPAS_DOWN_2X5");
        if (!raw || raw[0] == '\0') return -1;
        const std::string_view v(raw);
        if (v == "auto" || v == "AUTO") return -1;
        return env_flag("B70_INK_DPAS_DOWN_2X5", true) ? 1 : 0;
    }();
    bool use_dpas_down_2x5() const {
        return dpas_down_2x5_mode < 0 ? (expert_count == 128) : (dpas_down_2x5_mode != 0);
    }
    bool verify_dense_esimd = false;
    // One allocation on the first eligible step, owned and drained by DeviceContext. Down reuses nv_ws.y.
    struct DpasStorage {
        static constexpr int rows = nvfp4_dpas_m8::max_tokens, slots = rows * top_k;
        alignas(16) sycl::half packed_x[rows * width], hidden[slots * expert_width];
        int32_t groups, expert[slots], count[slots], token[slots * rows], slot[slots * rows];
        int32_t d_u_off[slots], d_slot_pos[slots];
    };
    DpasStorage* dpas_storage = nullptr;
    // NVT is retained as a diagnostic control. The compact path uses a single
    // weight copy for both decode and prefill.
    const bool compact_nv = [] {
        const char *v = std::getenv("B70_INKLING_NV_COMPACT");
        return !v || std::string_view(v) != "0";
    }();
    bool official_layout = false;
    bool bf16_embedding = false;
    uint32_t head_type = GGML_Q6_K;
    iquant_detail::DeviceLut* general_lut = nullptr;
    static const char* controller_stem(bool per_block, int j) {
        constexpr const char* legacy[] = {"loop_attn_", "loop_k_", "loop_v_", "loop_mlp_"};
        constexpr const char* local[] = {"loop_q_ctrl_", "loop_k_ctrl_", "loop_v_ctrl_", "loop_ffn_ctrl_"};
        return per_block ? local[j] : legacy[j];
    }
    // blk.<6..17>.<controller stem><down|gain|forget>.weight: the twelve controller tensors of a looped layer.
    bool deferred_controller(const std::string& name) const {
        const bool per_block = gg.meta_i.contains("inkling2_loop.embedding_length");
        for (int p = 6; p < 18; ++p) {
            const std::string prefix = "blk." + std::to_string(p) + ".";
            if (!name.starts_with(prefix)) continue;
            for (int j = 0; j < 4; ++j) {
                const std::string base = prefix + controller_stem(per_block, j);
                for (const char* suffix : {"down.weight", "gain.weight", "forget.weight"})
                    if (name == base + suffix) return true;
            }
            return false;
        }
        return false;
    }
    int32_t* group_offsets = nullptr;
    uint16_t *grouped_hidden = nullptr;
    struct RawScales { const uint32_t *gu = nullptr, *dn = nullptr; };
    std::array<RawScales,20> raw_scales{};
    // Keep COMPACT scales as default on M=2..8 (measured +1.26% faster than RAW8 due to 4x lower DRAM scale bytes).
    const bool m8_raw_scales = env_flag("B70_INK_M8_RAW_SCALES", false);
    float *embedding = nullptr, *router_logits = nullptr, *route_weights = nullptr;
    float *expert_hidden = nullptr, *logits_buf = nullptr;
    int32_t* head_part_ids = nullptr;
    int32_t *input_ids = nullptr, *route_ids = nullptr, *next_ids = nullptr;
    // TP: this rank's vocabulary slice [head_first, head_first + head_rows) of the padded head, its pick rows, the
    // expert sums buffer and the gather bounds (bytes) of the split experts.
    int head_first = 0, head_rows = padded_vocab;
    int32_t *pick_dev = nullptr;
    PageAlignedBuffer<int32_t> pick_host;
    float *split_sums = nullptr;
    std::array<size_t, ink2_tp::max_ranks + 1> hidden_bounds{}, sum_bounds{};
    const bool split_moe = [] {   // INK_TP_MOE=1 (replicated layout only): exact feature split of one-token experts
        const char *v = std::getenv("INK_TP_MOE");
        return v && std::string_view(v) == "1";
    }();
    // Expert-sharded TP (see ink2_tp): this rank holds expert_count experts of every MoE layer (ink_p2p::Placement:
    // contiguous ranges by default, INK_TP_PLACE for another), back to back in expert order at the one-card
    // per-expert stride; the expert scale vectors stay whole (128 floats) with gathered local copies for the shared
    // launchers (local_gs / local_ds).
    bool shard = false;
    bool exact_sums = false;                 // INK_TP_EXACT (default 1): one-card slot-order sums (exchanged slot rows)
    const bool wo_r0_prefold = env_flag("INK_TP_WO_R0_PREFOLD", true);
    int expert_count = experts_per_layer;
    ink_p2p::Placement place;
    int place_mode = 0;                      // ink_p2p::SlotPlace mode of place (0 contiguous, 1 table, 2 shared)
    std::vector<int32_t> place_host;         // this rank's placement entries [24][128] (ink_p2p::Placement::table)
    int32_t *place_table = nullptr;          // the same on the card
    int32_t *step_map = nullptr;             // [128]: the rank evaluating each expert in the current step (assign_step)
    std::array<const float*, ink_p2p::moe_layers> local_gs{}, local_ds{};
    bool head_sliced = false;                // only rows [head_first, head_first + head_rows) of output.weight here
    // Host embedding (INK_TP_HOST_EMBED, as Win #62 keeps its table in host memory): no token_embd table on this
    // card; each step's rows are expanded on the host from one host copy of the table (rank 0's embd_owned, shared by
    // the ranks; the device lookup's int8 x half products, exact in float) and copied in. Rank 0 uploads a card copy
    // only when the DFlash-2 drafter is attached (its anchor rows are read on the card).
    bool host_embed = false;
    const uint8_t* embd_table = nullptr;     // [vocab rows][2448] Q8_0 (host)
    PageAlignedBuffer<uint8_t> embd_owned;   // rank 0: the host copy
    PageAlignedBuffer<float> embd_host;      // [batch][width]
    // Picture rows (Inkling2Graph::add_picture): ids from picture_id0 up stand for rows of 2304 floats in host memory,
    // read in place of a token's embedding and without the token norm (the graph's map, shared by the ranks).
    static constexpr int32_t picture_id0 = int32_t(1) << 30;
    const std::unordered_map<int32_t, const float*>* pictures = nullptr;
    int32_t *local_route_ids = nullptr;      // [batch][top_k]: local expert index or -1 (another rank's expert)
    // Exchanged rows, peer reads: [2 phases][stride]; host staging: [world][stride] (stride = part_stride()). Exact
    // sums: the expert workspace's y (slot rows [batch * top_k][width]) then a prompt step's finished rows
    // [batch][width]; partial sums: one row per token.
    float *partials = nullptr;
    // Peer reads: partials is a buffer of ink_p2p::ExchangePool (process-owned, in the pool's context of this card, so
    // its IPC export is made once per process and reused by later graphs); given back when the rank goes.
    void *pooled_partials = nullptr;
    size_t pooled_bytes = 0;
    int phase = 0;                           // peer reads: the phase this rank writes next (all ranks in step)
    const ink_p2p::PeerMap *peers = nullptr; // set when direct peer reads passed their self-test
    uint32_t mailbox_seq = 0, mailbox_timeout = 0;
    ink_p2p::QueueFence fence;
    // Attention heads split across the ranks (Wave-8W, expert-sharded TP only; INK_TP_HEADS: 1 every layer (default),
    // full = the full-attention layers only, 0 = replicated). In a split layer this rank holds query heads
    // [head0, head0 + nh) and KV heads [kvh0, kvh0 + nkv): its rows of attn_q / attn_gate / attn_k / attn_v / attn_rel /
    // attn_sink_proj / attn_{k,v}_conv_proj, its KV caches, and wo_segs 256-column segments of attn_output's input (a
    // compact Q8_0 operand of its columns, ink_p2p::wo_segments). The ranks exchange segment sums and fold all twelve
    // in the one-card order, either on every rank or by row or column owner, for bit-identical outputs. Partial sums
    // (INK_TP_EXACT=0, lossy): each rank adds its own segments first and one row per token is exchanged
    // (ink_p2p::wo_partial + wo_reduce, the fixed tree); the exchanged buffer keeps its exact-sum size.
    bool heads_split = false;
    std::array<bool, 24> split_layer{};
    int nh = 24, nkv = 8, head0 = 0, kvh0 = 0, wo_segs = 12;
    struct HeadSlice { int first = 0, count = 0; bool columns = false; };
    static int layer_of(const std::string& name) {
        return name.starts_with("blk.") ? std::atoi(name.c_str() + 4) : -1;
    }
    // This rank's part of a split attention tensor: output rows [first, first + count), or (columns) input columns of
    // attn_output. count 0: the tensor is whole on every rank.
    HeadSlice head_slice(const std::string& name) const {
        const int p = layer_of(name);
        if (!heads_split || p < 0 || p >= 24 || !split_layer[size_t(p)]) return {};
        const std::string_view s = std::string_view(name).substr(name.find('.', 4) + 1);
        if (s == "attn_q.weight" || s == "attn_gate.weight") return {head0 * 128, nh * 128};
        if (s == "attn_k.weight" || s == "attn_v.weight") return {kvh0 * 128, nkv * 128};
        if (s == "attn_rel.weight") return {head0 * 16, nh * 16};
        if (s == "attn_sink_proj.weight") return {head0, nh};
        if (s == "attn_k_conv_proj.weight" || s == "attn_v_conv_proj.weight") return {kvh0 * 4, nkv * 4};
        if (s == "attn_output.weight") return {head0 * 128, nh * 128, true};
        return {};
    }
    static int physical_of(int il) { return il < 6 ? il : il < 42 ? 6 + (il - 6) % 12 : il - 24; }
    bool holds(int layer, int e) const { return local_index(layer, e) >= 0; }
    int local_index(int layer, int e) const {
        return ink_p2p::entry_local(place_host[size_t(layer) * experts_per_layer + size_t(e)]);
    }
    std::filesystem::path dump_dir;
    std::vector<std::string> dump_prefixes;
    std::ofstream dump_index;
    bool dump_requested = false;

    sycl::queue& queue() { return dc.q; }
    // Card memory outside DeviceContext::alloc_dev, which B70_VRAM_CAP_MIB must count too. Without a cap nobody reads it.
    size_t untracked_bytes() const { return dc.vram_cap_bytes ? pooled_bytes + vmm_physical_bytes() : 0; }
    template<class T> T* alloc(size_t count) {
        if (dc.total_vram_bytes > memory_budget || count > (memory_budget - dc.total_vram_bytes) / sizeof(T))
            throw std::runtime_error("Inkling2Graph allocation would exhaust the 512 MiB card reserve");
        const size_t free = dc.effective_free_mem(untracked_bytes());
        if (free < reserve_bytes || count > (free - reserve_bytes) / sizeof(T))
            throw std::runtime_error("Insufficient free memory for this Inkling allocation");
        return dc.alloc_dev<T>(count);
    }
    // Room for an optional operand of `bytes` on this card, keeping the reserve.
    bool room(size_t bytes) const {
        const size_t free = dc.effective_free_mem(untracked_bytes());
        if (free < reserve_bytes || dc.total_vram_bytes > memory_budget) return false;
        const size_t available = std::min(free - reserve_bytes, memory_budget - dc.total_vram_bytes);
        const size_t pending = nvfp4_dpas_on && !dpas_storage ? sizeof(DpasStorage) : 0;
        return pending <= available && bytes <= available - pending;
    }

    bool dumping() const { return dump_index.is_open(); }
    bool want_dump(const std::string& name) const {
        return dumping() && (dump_prefixes.empty() ||
            std::any_of(dump_prefixes.begin(), dump_prefixes.end(),
                        [&](const auto& prefix) { return name.starts_with(prefix); }));
    }

    // Dump rows directly to disk. For result_output, skip the padding between
    // rows of the Q6_K head. Keep host staging bounded even on the p300 gate.
    void dump_tensor(const std::string& name, const float* ptr, int n0, int n1 = 1,
                     int n2 = 1, int n3 = 1, int stride = 0) {
        if (!want_dump(name)) return;
        std::ofstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(dump_dir / (name + ".f32"), std::ios::binary | std::ios::trunc);
        const size_t rows = size_t(n1) * n2 * n3;
        if (!stride) stride = n0;
        const size_t tile = std::min(rows, std::max<size_t>(1, (1u << 19) / stride));
        PageAlignedBuffer<float> host;
        host.resize(tile * stride);
        for (size_t row = 0; row < rows; row += tile) {
            size_t count = std::min(tile, rows - row);
            dc.q.memcpy(host.data(), ptr + row * stride, count * stride * sizeof(float));
            dc.q.wait_and_throw();
            if (stride == n0)
                file.write(reinterpret_cast<const char*>(host.data()), count * n0 * sizeof(float));
            else
                for (size_t i = 0; i < count; ++i)
                    file.write(reinterpret_cast<const char*>(host.data() + i * stride), n0 * sizeof(float));
        }
        file.close();
        dump_index << name << "\tf32\t" << n0 << '\t' << n1 << '\t' << n2 << '\t' << n3 << std::endl;
    }

    const float* weight_f32(const std::string& name) const {
        return reinterpret_cast<const float*>(weights.at(name));
    }
    void dense(const std::string& key, const float* x, float* y, int m) {
        ScopedProfSink sink(profile(m), key.ends_with("ffn_gate_inp.weight") ? "router_proj" : "dense_proj");
        const auto& t = gg.require(key);
        const auto* addr = weights.at(key);
        if (auto it = scalar_layout.find(addr); it != scalar_layout.end())
            inkling_ops::packed_scalar(dc.q,addr,it->second,int(t.ne[1]),int(t.ne[0]),x,m,y,expert_hidden);
        else inkling_ops::dense(dc.q,t.type,addr,int(t.ne[1]),int(t.ne[0]),x,m,y,general_lut);
    }
    void dpas_experts(const uint8_t* gu, const uint8_t* dn, const float* gs, const float* ds,
                      const float* x, const int32_t* ids, float* out, int m) {
        static_assert(width == nvfp4_dpas_m8::width && expert_width == nvfp4_dpas_m8::expert_width &&
                      top_k == nvfp4_dpas_m8::top_k);
        if (!dpas_storage) dpas_storage = alloc<DpasStorage>(1);
        auto* s = dpas_storage;
        const nvfp4_dpas_m8::Workspace ws{&s->groups, s->expert, s->count, s->token, s->slot,
                                          s->d_u_off, s->d_slot_pos, s->packed_x, s->hidden};
        nvfp4_dpas_m8::launch(dc.q, ws, reinterpret_cast<const uint32_t*>(gu), reinterpret_cast<const uint32_t*>(dn),
                              gs, ds, x, ids, route_weights, nv_ws.y, out, m, expert_count, prof_emit, use_dpas_down_2x5());
    }

    // Offline calibration only. Record the global ids before any per-rank remapping.
    const std::string route_trace_path = [] {
        const char *path = std::getenv("B70_INK_ROUTE_TRACE");
        return std::string(path ? path : "");
    }();
    void trace_routes(int physical, int m) {
        if (rank != 0) return;
        if (m < 1 || m > batch || !route_ids) throw std::invalid_argument("Inkling route trace: invalid routes");
        PageAlignedBuffer<int32_t> ids;
        ids.resize(size_t(m) * top_k);
        dc.q.memcpy(ids.data(), route_ids, size_t(m) * top_k * sizeof(int32_t));
        dc.q.wait_and_throw();
        std::string line = std::to_string(physical) + " " + std::to_string(m);
        for (size_t k = 0; k < size_t(m) * top_k; ++k) line += " " + std::to_string(ids.data()[k]);
        line += '\n';
        static std::mutex trace_mu;
        std::lock_guard<std::mutex> lock(trace_mu);
        std::ofstream file(route_trace_path, std::ios::app);
        file << line;
        file.close();
        if (!file) throw std::runtime_error("Inkling route trace: cannot append to " + route_trace_path);
    }

    // Returns true only when the finalizer also wrote FFN output and convolution states.
    bool moe(int physical, const float* x, float* combined, int m,
             const inkling_ops::compact_decode::Convolution &tail,
             const inkling_ops::VerifyConvTail *conv_tail) {
        const auto prefix = "blk." + std::to_string(physical) + ".";
        const auto gu = prefix + "ffn_gate_up_exps", down = prefix + "ffn_down_exps";
        dense(prefix + "ffn_gate_inp.weight", x, router_logits, m);
        ScopedProfSink sink(profile(m), physical < 20 ? "nvfp4_experts" : "tail_experts");
        {
            ScopedProfSink route_sink(profile(m), "moe_route");
            inkling_ops::route(dc.q, router_logits, weight_f32(prefix + "exp_probs_b.bias"),
                               8.0f, route_ids, route_weights, m);
        }
        if (!route_trace_path.empty()) [[unlikely]] trace_routes(physical, m);
        const auto *g = weights.at(gu + ".weight"), *d = weights.at(down + ".weight");
        const auto *gs = weights.contains(gu + ".scale") ? weight_f32(gu + ".scale") : nullptr;
        const auto *ds = weights.contains(down + ".scale") ? weight_f32(down + ".scale") : nullptr;
        const auto gt = gg.require(gu + ".weight").type, dt = gg.require(down + ".weight").type;
        if (!official_layout) {
            inkling_ops::general_experts(dc.q, g, gt, d, dt, gs, ds, x, route_ids, route_weights,
                                         expert_hidden, combined, m, width, expert_width, 4.0f, 25.0f, general_lut);
            return false;
        }
        if (shard) return sharded_moe(physical, x, combined, m, tail, g, gt, d, dt, gs, ds, conv_tail);
        if (nvfp4_dpas_on && physical < 20 && m >= min_dpas_m && m <= 8) {
            dpas_experts(g, d, gs, ds, x, route_ids, combined, m);
            return false;
        }
        if (compact_nv && physical < 20 && m == 1) {
            const bool raw = raw_scales[physical].gu && raw_scales[physical].dn;
            if (world > 1 && split_moe) {
                namespace cd = inkling_ops::compact_decode;
                cd::split_gate(dc.q, world, rank, g, gs, bs.proj_parts, route_ids, nv_ws.hparts,
                               raw ? raw_scales[physical].gu : nullptr);
                coll->gather(rank, dc.q, nv_ws.hparts, hidden_bounds.data());
                cd::split_down(dc.q, world, rank, d, ds, nv_ws.hparts, route_ids, route_weights, split_sums,
                               raw ? raw_scales[physical].dn : nullptr);
                coll->gather(rank, dc.q, split_sums, sum_bounds.data());
                cd::store_tail(dc.q, split_sums, tail);
                return true;
            }
            inkling_ops::compact_decode::launch(dc.q,nv_ws,g,d,gs,ds,bs.proj_parts,route_ids,route_weights,tail,
                                                raw_scales[physical].gu,raw_scales[physical].dn);
            return true;
        }
        if (compact_nv && physical < 20 && m > 8) {
            inkling_ops::compact_prefill(dc.q, nv_ws, g, d, gs, ds, x, route_ids, route_weights,
                                         grouped_hidden, combined, m, raw_scales[physical].gu, raw_scales[physical].dn, group_offsets);
            return false;
        }
        const auto fmt = physical < 20 && compact_nv ? nvfp4::WeightFormat::COMPACT : nvfp4::WeightFormat::NVT;
        const RawScales raw = fmt == nvfp4::WeightFormat::COMPACT && m8_raw_scales ? raw_scales[physical] : RawScales{};
        inkling_ops::experts(dc.q, nv_ws, g, gt, d, dt, gs, ds, x, route_ids, route_weights, expert_hidden, combined, m,
                             width, expert_width, 4.0f, 25.0f, fmt, group_offsets, conv_tail != nullptr,
                             expert_count, raw.gu, raw.dn, conv_tail != nullptr);
        if (!conv_tail) return false;
        inkling_ops::combine_conv(dc.q, nv_ws.y, route_ids, route_weights, ds, expert_count, m, *conv_tail);
        return true;
    }

    // Expert-sharded MoE (ink2_tp): this rank's experts with local ids (the shared launchers skip -1). Exact sums
    // (default): every rank adds exchanged slots in one-card order. Fused decode and verify steps also apply
    // the post-convolution. Partial sums (INK_TP_EXACT=0) are joined in the ink_p2p tree.
    bool sharded_moe(int physical, const float* x, float* combined, int m,
                     const inkling_ops::compact_decode::Convolution &tail, const uint8_t* g, uint32_t gt,
                     const uint8_t* d, uint32_t dt, const float* gs, const float* ds,
                     const inkling_ops::VerifyConvTail *conv_tail) {
        const float *gsl = gs ? local_gs[size_t(physical)] : nullptr, *dsl = ds ? local_ds[size_t(physical)] : nullptr;
        const int32_t *table = place_table + size_t(physical) * experts_per_layer;
        const ink_p2p::SlotPlace slots{table, world, rank, place_mode, world == 2 ? 6 : 5};   // 64 / 32 per rank
        const bool nv = physical < 20;
        const RawScales raw = nv ? raw_scales[size_t(physical)] : RawScales{};
        const RawScales verify_raw = compact_nv && m8_raw_scales ? raw : RawScales{};
        const float* src[ink_p2p::max_ranks]{};
        if (exact_sums) {
            // This step's slot rows: the expert kernels write this rank's slots there, the peers read them after the
            // exchange (the other phase, or another host-staging region, takes the next step's rows).
            const int rows = m * top_k;
            nv_ws.y = partial_rows(rows);
            if (nv && compact_nv && m == 1) {
                ink_p2p::shard_decode(dc.q, nv_ws, g, d, gs, ds, bs.proj_parts, route_ids, slots, route_weights,
                                      nv_ws.y, raw.gu, raw.dn);
                exchange(m, rows, src, [&] { ink_p2p::exact_slot_tail(dc.q, world, src, route_ids, slots, tail); });
                return true;
            }
            ink_p2p::assign_step(dc.q, route_ids, table, step_map, local_route_ids, rows, rank, world, m > 8,
                                 place.shared > 0);
            // Exact TP consumes ws.y only. exact_combine (checks) or gather_rows (prefill) fills combined.
            static const bool skip_tp_local_combine = env_flag("B70_INK_TP_SKIP_LOCAL_COMBINE", true);
            if (nv && compact_nv && m > 8) {
                inkling_ops::compact_prefill(dc.q, nv_ws, g, d, gsl, dsl, x, local_route_ids, route_weights,
                                             grouped_hidden, combined, m, raw.gu, raw.dn, group_offsets, skip_tp_local_combine);
            } else {
                // write_y: the exact sums read this step's slot rows (the fused one-token NVT down kernel skips them
                // otherwise, B70_INKLING_NV_COMPACT=0).
                const auto fmt = nv && compact_nv ? nvfp4::WeightFormat::COMPACT : nvfp4::WeightFormat::NVT;
                // Packed tails always write slot rows. Keep the diagnostic NVFP4 NVT path unchanged.
                const bool skip_combine = skip_tp_local_combine && (!nv || compact_nv);
                inkling_ops::experts(dc.q, nv_ws, g, gt, d, dt, gsl, dsl, x, local_route_ids, route_weights,
                                     expert_hidden, combined, m, width, expert_width, 4.0f, 25.0f, fmt, group_offsets,
                                     true, expert_count, verify_raw.gu, verify_raw.dn, skip_combine);
            }
            // One-token steps and checks: every rank sums every token. (Splitting the checks too measured no gain:
            // the second exchange costs what the fewer peer reads save at 2..8 rows.)
            if (m <= 8) {
                exchange(m, rows, src, [&] {
                    if (conv_tail)
                        ink_p2p::exact_combine_conv(dc.q, world, src, route_ids, step_map, route_weights, ds, m, *conv_tail);
                    else
                        ink_p2p::exact_combine(dc.q, world, src, route_ids, step_map, route_weights, ds, combined, m);
                });
                return conv_tail != nullptr;
            }
            // Prompt steps: each token summed once, by token_rank, into this rank's finished rows (after the slot rows
            // of the phase, or after every rank's slot rows when staging through host memory); then the row gather.
            const size_t done_at = peers ? size_t(batch) * top_k * width : size_t(world) * rows * width;
            float* done = peers ? nv_ws.y + done_at : partials + done_at + size_t(rank) * m * width;
            exchange(m, rows, src, [&] {
                ink_p2p::exact_combine(dc.q, world, src, route_ids, step_map, route_weights, ds, done, m, rank);
            });
            exchange_at(m, m, done_at, false, src, [&] {
                ink_p2p::gather_rows(dc.q, world, src, route_ids, step_map, combined, m);
            });
            return false;
        }
        if (nv && compact_nv && m == 1) {
            // Slot values in the expert workspace (idle on this path), then this rank's slot-order sum as its partial.
            ink_p2p::shard_decode(dc.q, nv_ws, g, d, gs, ds, bs.proj_parts, route_ids, slots, route_weights,
                                  nv_ws.y, raw.gu, raw.dn);
            ink_p2p::slot_sum(dc.q, nv_ws.y, route_ids, slots, partial_rows(1));
            exchange(m, 1, src, [&] { ink_p2p::reduce_tail(dc.q, world, src, tail); });
            return true;
        }
        ink_p2p::assign_step(dc.q, route_ids, table, step_map, local_route_ids, m * top_k, rank, world, m > 8,
                             place.shared > 0);
        float* part = partial_rows(m);
        if (nvfp4_dpas_on && nv && m >= min_dpas_m && m <= 8) {
            // assign_step mapped the global router ids to this rank's packed weight/scale order (-1 for peers).
            // The exchange takes one weighted row per token, so reduce the local slots before publishing it.
            dpas_experts(g, d, gsl, dsl, x, local_route_ids, part, m);
        } else if (nv && compact_nv && m > 8) {
            inkling_ops::compact_prefill(dc.q, nv_ws, g, d, gsl, dsl, x, local_route_ids, route_weights, grouped_hidden,
                                         part, m, raw.gu, raw.dn, group_offsets);
        } else {
            const auto fmt = nv && compact_nv ? nvfp4::WeightFormat::COMPACT : nvfp4::WeightFormat::NVT;
            inkling_ops::experts(dc.q, nv_ws, g, gt, d, dt, gsl, dsl, x, local_route_ids, route_weights, expert_hidden,
                                 part, m, width, expert_width, 4.0f, 25.0f, fmt, group_offsets, false, expert_count,
                                 verify_raw.gu, verify_raw.dn);
        }
        exchange(m, m, src, [&] {
            if (m == 1) ink_p2p::reduce_tail(dc.q, world, src, tail);
            else ink_p2p::reduce_rows(dc.q, world, src, combined, size_t(m) * width);
        });
        return m == 1;
    }
    // Where this rank writes its partial of a step: `rows` rows (the step's rows, or top_k slot rows).
    float* partial_rows(int rows) {
        return peers ? partials + size_t(phase) * part_stride() : partials + size_t(rank) * size_t(rows) * width;
    }
    // Floats per phase (peer reads) or per rank (host staging) of the exchanged buffer.
    size_t part_stride() const {
        return size_t(batch) * width * size_t(std::max(exact_sums ? top_k + 1 : 1, heads_split ? wo_segs : 1));
    }
    bool col_wo_fold(int m) const {
        static const bool col_enabled = env_flag("B70_INK_TP_COL_WO_FOLD", false);
        static const bool tp2_enabled = env_flag("B70_INK_TP_COL_WO_TP2", false);
        static const int col_min_m = std::clamp(env_int("B70_INK_TP_COL_WO_MIN_M", 2), 1, verify_max);
        const size_t done_at = size_t(wo_segs) * size_t(batch) * width;
        return col_enabled && (world == 4 || (world == 2 && tp2_enabled)) && exact_sums &&
               m >= col_min_m && m <= verify_max && !(m >= 2 && fuse_verify_conv(m)) &&
               peers && peers->gpu_barrier_ready() && dc.q.is_in_order() && !ink_p2p::QueueFence::trace_on() &&
               done_at >= size_t(wo_segs) * size_t(m) * width &&
               done_at + size_t(m) * (width / size_t(world)) <= part_stride();
    }
    bool split_wo_fold(int m) const {
        static const bool enabled = env_flag("B70_INK_TP_SPLIT_WO_FOLD", true);
        if (!enabled || world != 4 || !exact_sums) return false;
        static const int min_m = std::clamp(env_int("B70_INK_TP_SPLIT_WO_MIN_M", 4), 2, verify_max);
        if (m < min_m || m > verify_max || fuse_verify_conv(m) || col_wo_fold(m) || !peers ||
            !peers->gpu_barrier_ready() || !dc.q.is_in_order() || ink_p2p::QueueFence::trace_on()) return false;
        const size_t done_at = size_t(wo_segs) * size_t(batch) * width;
        return done_at >= size_t(wo_segs) * size_t(m) * width && done_at + size_t(m) * width <= part_stride();
    }
    // Each advancing exchange consumes this phase and writes the opposite phase next. Before reusing this
    // phase, every rank must pass the intervening rendezvous: its arrival (GPU or host) follows the prior
    // consumer on dc.q. The non-advancing prompt gather reads disjoint finished rows in the previous phase.
    template<class Consume> void exchange(int m, int rows, const float* (&src)[ink_p2p::max_ranks], Consume&& consume) {
        exchange_at(m, rows, 0, true, src, std::forward<Consume>(consume));
    }
    // offset: floats into every rank's phase region (peer reads) or to the gathered region (host staging). A second
    // exchange of a step's rows (advance = false) reads the phase the first one used.
    template<class Consume> void exchange_at(int m, int rows, size_t offset, bool advance,
                                             const float* (&src)[ink_p2p::max_ranks], Consume&& consume) {
        ScopedProfSink sink(profile(m), "tp_exchange");
        if (peers) {
            const int ph = advance ? phase : phase ^ 1;
            for (int k = 0; k < world; ++k) src[k] = peers->src(rank, k, ph) + offset;
            if (advance) phase ^= 1;
            if (ink_p2p::QueueFence::trace_on()) {
                const double t0 = now_s();
                fence.wait(dc.q, [this] { coll->barrier.check(); });
                const double t1 = now_s();
                coll->barrier.arrive();
                const double t2 = now_s();
                consume();
                fence.note(t1 - t0, t2 - t1, now_s() - t2);
                return;
            }
            // Readiness includes the process setting and the in-order/scope checks for ALL ranks. Shape and
            // advance are shared by the rank workers, even when different experts are routed to each device.
            // Admits decode and DFlash-2 verify (m <= 8, up to 8*8*2304 = 147,456 floats exact combine);
            // prompt prefills (m > 8) stay on the host barrier.
            if (peers->gpu_barrier_ready() && advance && m <= 8 && size_t(rows) * size_t(width) <= 262144u && dc.q.is_in_order()) {
                peers->gpu_barrier(dc.q, rank, mailbox_seq);
                consume();
                return;
            }
            fence.wait(dc.q, [this] { coll->barrier.check(); });
            coll->barrier.arrive();
            consume();
            return;
        }
        std::array<size_t, ink2_tp::max_ranks + 1> bounds{};
        for (int k = 0; k <= world; ++k) bounds[size_t(k)] = size_t(k) * size_t(rows) * width * sizeof(float);
        coll->gather(rank, dc.q, partials + offset, bounds.data());
        for (int k = 0; k < world; ++k) src[k] = partials + offset + size_t(k) * size_t(rows) * width;
        consume();
    }

    static bool is_official_layout(const GGUFFile& gg) {
        if (gg.require("output.weight").type != GGML_Q6_K || gg.require("token_embd.weight").type != GGML_Q8_0) return false;
        for (int p = 0; p < 24; ++p) {
            const auto prefix = "blk." + std::to_string(p) + ".ffn_";
            const uint32_t gt = gg.require(prefix + "gate_up_exps.weight").type;
            const uint32_t dt = gg.require(prefix + "down_exps.weight").type;
            const uint32_t eg = p < 20 ? GGML_NVFP4 : p < 22 ? GGML_Q5_K : p == 22 ? GGML_Q4_K : GGML_IQ4_XS;
            const uint32_t ed = p < 20 ? GGML_NVFP4 : p < 23 ? GGML_Q5_0 : GGML_IQ4_NL;
            if (gt != eg || dt != ed) return false;
        }
        return true;
    }

    // Validate before launching kernels with fixed head, loop and expert geometry. Returns the tensors to upload.
    static std::vector<const TensorInfo*> validate_model(GGUFFile& gg) {
        std::vector<const TensorInfo*> model_weights;
        if (gg.cfg.arch != "inkling2" && gg.cfg.arch != "inkling2_loop")
            throw std::invalid_argument("Inkling2Graph requires an Inkling-2-Mini GGUF");
        const bool loop_alias = gg.meta_i.contains("inkling2_loop.embedding_length");
        const std::string meta_prefix = loop_alias ? "inkling2_loop." : "inkling2.";
        auto integer = [&](const char* key, int expected) {
            const auto full = meta_prefix + key;
            const auto it = gg.meta_i.find(full);
            if (it == gg.meta_i.end() || it->second != expected)
                throw std::invalid_argument(std::string("Unsupported Inkling geometry: ") + full);
        };
        integer("embedding_length", width); integer("block_count", loop_alias ? 24 : 48);
        if (loop_alias) {
            integer("loop.varying", 0); integer("loop.start", 6); integer("loop.end", 18); integer("loop.count", 3);
        } else {
            integer("loop.core_start", 6); integer("loop.core_end", 18); integer("num_loops", 3);
        }
        integer("loop.gate_rank", 64); integer("attn_res.block_size", 6);
        integer("shortconv.l_cache", 4); integer("expert_count", experts_per_layer);
        integer("expert_used_count", top_k); integer("expert_feed_forward_length", expert_width);
        integer("attention.sliding_window", 1024); integer("attention.relative_extent", 1024);
        integer("attention.relative_length", 16); integer("attention.key_length", 128);
        integer("attention.value_length", 128); integer("vocab_size", padded_vocab);
        integer("vocab_size_unpadded", vocab);
        auto param = [&](const char* key, float expected) {
            const auto full = meta_prefix + key;
            const auto it = gg.meta_f.find(full);
            if (it == gg.meta_f.end() || float(it->second) != expected)
                throw std::invalid_argument(std::string("Unsupported Inkling parameter: ") + full);
        };
        param("attention.layer_norm_rms_epsilon", 1e-6f); param("attention.qk_clip", std::sqrt(512.f));
        param("attention.relative_clip", 8); integer("attention.log_scale_floor", 8192);
        param("attention.log_scale_alpha", .1f); param("activation.situ_beta", 4);
        param("activation.situ_linear_beta", 25); param("expert_weights_scale", 8);
        param("final_logit_softcapping", 30);
        for (int i = 0; i < 48; ++i) {
            auto check = [&](const char* key, int value) {
                const auto full = meta_prefix + "attention." + key;
                const auto it = gg.meta_ia.find(full);
                const int ai = loop_alias ? physical_of(i) : i;
                if (it == gg.meta_ia.end() || it->second.size() != (loop_alias ? 24u : 48u) ||
                    ai >= int(it->second.size()) || it->second[ai] != value)
                    throw std::invalid_argument(std::string("Unsupported Inkling attention pattern: ") + full);
            };
            check("head_count", 24); check("head_count_kv", 8); check("sliding_window_pattern", i % 6 != 5);
        }
        auto shape = [&](const std::string& key, uint32_t type, int k, int n = 1, int e = 1) {
            const auto& t = gg.require(key);
            if (t.type != type || t.ne[0] != unsigned(k) || t.ne[1] != unsigned(n) ||
                t.ne[2] != unsigned(e) || t.ne[3] != 1 || unsigned(k) % ggml_block_elems(type) ||
                t.nbytes != ggml_row_bytes(type, k) * size_t(n) * size_t(e))
                throw std::invalid_argument("Unexpected Inkling weight type or shape: " + key);
            model_weights.push_back(&t);
        };
        const bool official = is_official_layout(gg);
        auto general_type = [](uint32_t t) {
            return t == GGML_Q8_0 || t == GGML_Q6_K || t == GGML_Q5_K || t == GGML_Q4_K ||
                   t == GGML_BF16 || t == GGML_F16 || t == GGML_F32 || t == GGML_IQ4_XS ||
                   t == GGML_IQ4_NL || t == GGML_IQ2_XXS || t == GGML_IQ2_XS || t == GGML_IQ2_S ||
                   t == GGML_IQ1_M || t == GGML_IQ1_S || t == GGML_Q2_0;
        };
        const auto emb_type = gg.require("token_embd.weight").type;
        if (emb_type != GGML_Q8_0 && emb_type != GGML_BF16)
            throw std::invalid_argument("Unsupported Inkling token_embd.weight type");
        shape("token_embd.weight", emb_type, width, padded_vocab);
        const auto& output = gg.require("output.weight");
        if (!general_type(output.type)) throw std::invalid_argument("Unsupported Inkling output.weight type");
        shape("output.weight", output.type, width, padded_vocab);
        for (auto key : {"token_embd_norm.weight", "output_norm.weight", "output_res_query.weight"})
            shape(key, GGML_F32, width);
        if (!loop_alias)
            for (auto key : {"loop_res_query.weight", "loop_kv_res_query.weight"}) shape(key, GGML_F32, width, 24);
        for (int p = 0; p < 24; ++p) {
            auto prefix = "blk." + std::to_string(p) + ".";
            auto f = [&](const std::string& name, int k, int n = 1) { shape(prefix + name, GGML_F32, k, n); };
            auto mat = [&](const char* name, int k, int n) {
                auto key = prefix + name;
                auto type = gg.require(key).type;
                if (!general_type(type) || (official && type != GGML_Q8_0 && type != GGML_Q6_K && type != GGML_Q5_K))
                    throw std::invalid_argument("Unsupported attention projection: " + key);
                shape(key, type, k, n);
            };
            for (auto key : {"attn_q.weight", "attn_gate.weight"}) mat(key, width, 3072);
            for (auto key : {"attn_k.weight", "attn_v.weight"}) mat(key, width, 1024);
            mat("attn_output.weight", 3072, width); mat("attn_rel.weight", width, 384);
            shape(prefix + "attn_sink_proj.weight", GGML_BF16, width, 24);
            f("attn_q_clip.weight", 128, 24); f("attn_rel_clip.weight", 16, 24);
            f("attn_rel_bias.weight", 16, 1024);
            for (auto key : {"attn_k_conv.weight","attn_v_conv.weight"}) f(key, 4, 1024);
            for (auto key : {"attn_post_conv.weight","ffn_post_conv.weight"}) f(key, 4, width);
            if (p % 6 == 5) {
                for (auto key : {"attn_k_conv_proj.weight","attn_v_conv_proj.weight"})
                    shape(prefix + key, GGML_BF16, width, 32);
                for (auto key : {"attn_q_inp_norm.weight","attn_k_inp_norm.weight","attn_v_inp_norm.weight"})
                    f(key, width);
            } else f("attn_norm.weight", width);
            if (p > 0) f("attn_res_query.weight", width, p % 6 == 5 ? 3 : 1);
            f("ffn_res_query.weight", width); f("ffn_norm.weight", width);
            f("ffn_gate_inp.weight", width, 128); f("exp_probs_b.bias", 128);
            const auto& gut = gg.require(prefix + "ffn_gate_up_exps.weight");
            const auto& dnt = gg.require(prefix + "ffn_down_exps.weight");
            if (!official && (!general_type(gut.type) || (dnt.type != GGML_Q5_0 && !general_type(dnt.type))))
                throw std::invalid_argument("Unsupported Inkling expert weight type at " + prefix);
            shape(prefix + "ffn_gate_up_exps.weight", gut.type, width, 2 * expert_width, 128);
            shape(prefix + "ffn_down_exps.weight", dnt.type, expert_width, width, 128);
            for (auto scale : {"ffn_gate_up_exps.scale", "ffn_down_exps.scale"})
                if (gg.find(prefix + scale) || (official && p < 20)) f(scale, 128);
            if (p >= 6 && p < 18) {
                if (loop_alias) f("loop_msg_query.weight", width, 4);
                for (int j = 0; j < 4; ++j) {
                    const std::string stem = controller_stem(loop_alias, j);
                    f(stem + "down.weight", width * 2, 64);
                    f(stem + "gain.weight", 64, width); f(stem + "forget.weight", 64, width);
                }
            }
        }
        std::sort(model_weights.begin(), model_weights.end(), [](auto a, auto b) { return a->offset < b->offset; });
        return model_weights;
    }

    // Drain every rank queue that received a submission before freeing local host staging; rethrow first error.
    static void wait_submitted(std::span<Inkling2Rank* const> rs, size_t n_submitted, std::exception_ptr first_err = {}) {
        for (size_t r = 0; r < n_submitted; ++r) {
            try {
                rs[r]->dc.q.wait_and_throw();
            } catch (...) {
                if (!first_err) first_err = std::current_exception();
            }
        }
        if (first_err) std::rethrow_exception(first_err);
    }

    // Drain every rank queue (after copies to any subset of the ranks); rethrow the first error.
    static void wait_ranks(const std::vector<Inkling2Rank*>& rs, std::exception_ptr first_err = {}) {
        wait_submitted(rs, rs.size(), first_err);
    }

    // Upload the tensors: each host layout is prepared once in 4 KiB-aligned pageable memory and copied to the ranks
    // that keep it (every rank, except an expert tensor's experts and the head rows of a sliced head).
    static void load_weights(const std::vector<Inkling2Rank*>& rs, const std::vector<const TensorInfo*>& ordered) {
        PageAlignedBuffer<uint8_t> stage;
        stage.resize(8u << 20);
        const bool compact_nv = rs[0]->compact_nv;
        std::vector<uint8_t*> dst(rs.size());
        auto copy_all = [&](size_t offset, const void* src, size_t bytes) {
            size_t submitted = 0;
            std::exception_ptr first_err;
            try {
                for (; submitted < rs.size(); ++submitted)
                    if (dst[submitted]) rs[submitted]->dc.q.memcpy(dst[submitted] + offset, src, bytes);
            } catch (...) {
                first_err = std::current_exception();
            }
            wait_submitted(rs, submitted, first_err);
        };
        // Expert e of a layer to every rank holding it, at its local slot.
        auto copy_expert = [&](int layer, int e, const void* src, size_t stride) {
            std::exception_ptr first_err;
            try {
                for (auto* rk : rs)
                    if (!rk->shard || rk->holds(layer, e))
                        rk->dc.q.memcpy(dst[size_t(rk->rank)] + size_t(rk->shard ? rk->local_index(layer, e) : e) * stride,
                                        src, stride);
            } catch (...) {
                first_err = std::current_exception();
            }
            wait_ranks(rs, first_err);
        };
        for (const auto* t : ordered) {
            if (rs[0]->head_slice(t->name).count) {   // split attention tensor: every rank its own part
                load_split(rs, *t);
                t->file_ptr->release_pages(t->host_ptr, t->nbytes);
                continue;
            }
            // F32 controller coefficients: pack_layer_controls allocates and uploads them once, as the packed
            // halfwords (half the bytes) when the whole layer certifies, else as the original F32 rows.
            if (t->type == GGML_F32 && rs[0]->deferred_controller(t->name)) {
                t->file_ptr->release_pages(t->host_ptr, t->nbytes);
                continue;
            }
            const int k = int(t->ne[0]), n = int(t->ne[1]);
            const bool packed = (t->name.starts_with("blk.") || t->name == "output.weight") && t->ne[2] == 1 &&
                                (t->type == GGML_Q8_0 || t->type == GGML_Q6_K || t->type == GGML_BF16);
            const bool is_head = t->name == "output.weight";
            const bool packed_head = is_head && t->type == GGML_Q6_K;
            auto head_bytes = [&](int rows) {
                return packed_head ? inkling_ops::head_bytes(rows, k) : inkling_ops::dense_bytes(t->type, rows, k);
            };
            const bool expert_tensor = t->ne[2] == experts_per_layer;
            const bool packed_expert = expert_tensor && rs[0]->official_layout;
            const bool tail = expert_tensor && packed_expert && t->type != GGML_NVFP4;
            const bool scalar = t->name.ends_with("ffn_gate_inp.weight") || (rs[0]->official_layout && t->type == GGML_Q5_K && !expert_tensor);
            const bool high16 = scalar && t->type == GGML_F32 && inkling_ops::exact_high16(t->host_ptr,size_t(n)*k);
            const size_t bytes = scalar ? size_t(n)*k*(high16 ? 2 : 4) : tail ? size_t(experts_per_layer) * inkling_ops::packed_tail_bytes(t->type, n, k) :
                                 packed_head ? inkling_ops::head_bytes(n, k) : packed ? inkling_ops::dense_bytes(t->type, n, k) : t->nbytes;
            const bool embd = t->name == "token_embd.weight";
            for (size_t r = 0; r < rs.size(); ++r) {
                if (embd && rs[r]->host_embed) {
                    dst[r] = nullptr;
                    if (rs[0]->embd_owned.count != t->nbytes) {
                        rs[0]->embd_owned.resize(t->nbytes);
                        std::memcpy(rs[0]->embd_owned.data(), t->host_ptr, t->nbytes);
                    }
                    rs[r]->embd_table = rs[0]->embd_owned.data();
                    continue;
                }
                size_t kept = bytes;
                if (expert_tensor) kept = bytes / experts_per_layer * size_t(rs[r]->expert_count);
                else if (is_head && rs[r]->head_sliced) kept = head_bytes(rs[r]->head_rows);
                dst[r] = rs[r]->alloc<uint8_t>(kept);
                rs[r]->weights.emplace(t->name, dst[r]);
            }
            if (packed_expert) {
                const int layer = std::stoi(t->name.substr(4));   // "blk.<physical>.ffn_..."
                if (layer < 0 || layer >= ink_p2p::moe_layers) throw std::runtime_error("Inkling expert tensor layer");
                const size_t raw_stride = t->nbytes / experts_per_layer;
                const size_t packed_stride = bytes / experts_per_layer;
                PageAlignedBuffer<uint32_t> tile;
                tile.resize(packed_stride / sizeof(uint32_t));
                for (int e = 0; e < experts_per_layer; ++e) {
                    const auto* raw = t->host_ptr + size_t(e) * raw_stride;
                    if (tail) inkling_ops::pack_tail_host(t->type, raw, n, k, tile.data());
                    else if (compact_nv) nvfp4::pack_tiles_compact_host(raw, n, k, tile.data());
                    else nvfp4::pack_tiles_host(raw, n, k, tile.data());
                    copy_expert(layer, e, tile.data(), packed_stride);
                }
            } else if (scalar) {
                PageAlignedBuffer<uint8_t> tile;
                tile.resize(bytes);
                inkling_ops::pack_scalar_rows(t->type,t->host_ptr,n,k,high16,tile.data());
                copy_all(0, tile.data(), bytes);
                for (size_t r = 0; r < rs.size(); ++r) rs[r]->scalar_layout.emplace(dst[r],high16);
            } else if (packed_head || (is_head && rs.size() > 1)) {
                constexpr int stripe = 2048;
                // Packed dense rows are independently sliceable on 16-row tile boundaries.
                static_assert(padded_vocab % (16 * ink2_tp::max_ranks) == 0);
                PageAlignedBuffer<uint32_t> tile;
                tile.resize(head_bytes(stripe) / sizeof(uint32_t));
                const size_t row_bytes = head_bytes(16) / 16;
                const size_t raw_stride = ggml_row_bytes(t->type, k);
                for (int first = 0; first < n; first += stripe) {
                    const int count = std::min(stripe, n - first);
                    const auto* raw = t->host_ptr + size_t(first) * raw_stride;
                    if (packed_head) inkling_ops::pack_head(count, k, raw, tile.data());
                    else inkling_ops::pack_dense(t->type, count, k, raw, reinterpret_cast<uint8_t*>(tile.data()));
                    std::exception_ptr first_err;
                    try {
                        for (auto* rk : rs) {
                            const int lo = rk->head_sliced ? std::max(first, rk->head_first) : first;
                            const int hi = rk->head_sliced ? std::min(first + count, rk->head_first + rk->head_rows)
                                                           : first + count;
                            if (hi <= lo) continue;
                            const size_t at = size_t(lo - (rk->head_sliced ? rk->head_first : 0)) * row_bytes;
                            rk->dc.q.memcpy(dst[size_t(rk->rank)] + at,
                                            reinterpret_cast<const uint8_t*>(tile.data()) + size_t(lo - first) * row_bytes,
                                            size_t(hi - lo) * row_bytes);
                        }
                    } catch (...) {
                        first_err = std::current_exception();
                    }
                    wait_ranks(rs, first_err);
                }
            } else if (packed) {
                PageAlignedBuffer<uint8_t> tile;
                tile.resize(bytes);
                inkling_ops::pack_dense(t->type, n, k, t->host_ptr, tile.data());
                copy_all(0, tile.data(), bytes);
            } else {
                for (size_t off = 0; off < bytes; off += stage.count) {
                    size_t amount = std::min(stage.count, bytes - off);
                    std::memcpy(stage.data(), t->host_ptr + off, amount);
                    copy_all(off, stage.data(), amount);
                }
            }
            t->file_ptr->release_pages(t->host_ptr, t->nbytes);
        }
    }

    // A split attention tensor (head_slice): each rank packs and uploads its own rows, or for attn_output its input
    // columns as a compact Q8_0 operand (pack_projection_decode of the column slice; ink_p2p::wo_segments reads it at
    // every row count). Q8_0 / Q6_K rows: only the operands project_attention reads, the compact one up to
    // compact_rows_max rows and (prompt steps above that) the expanded XMX one, both packed from the same bytes as the
    // one-card loaders pack them; the packed rows they come from stay on the host. weights[name] is then the compact
    // operand (the key of both maps). BF16 rows: pack_dense; Q5_K rows: pack_scalar_rows.
    static void load_split(const std::vector<Inkling2Rank*>& rs, const TensorInfo& t) {
        const int k = int(t.ne[0]), n = int(t.ne[1]);
        const size_t rb = ggml_row_bytes(t.type, k);
        auto upload = [](Inkling2Rank* rk, void* dst, const void* src, size_t bytes) {
            try {
                rk->dc.q.memcpy(dst, src, bytes);
                rk->dc.q.wait_and_throw();
            } catch (...) {
                try { rk->dc.q.wait(); } catch (...) {}
                throw;
            }
        };
        for (auto* rk : rs) {
            const auto s = rk->head_slice(t.name);
            if (s.count < 1 || s.first < 0) throw std::logic_error("Inkling head split: " + t.name);
            if (!s.columns && (t.type == GGML_Q8_0 || t.type == GGML_Q6_K)) {
                if (s.first + s.count > n) throw std::logic_error("Inkling head split: rows " + t.name);
                const uint8_t* raw = t.host_ptr + size_t(s.first) * rb;
                const size_t cb = inkling_ops::projection_decode_bytes(t.type, s.count, k);
                PageAlignedBuffer<uint32_t> operand;
                operand.resize(cb / 4);
                inkling_ops::pack_projection_decode(t.type, s.count, k, raw, operand.data());
                auto* compact = rk->alloc<uint32_t>(operand.count);
                auto* key = reinterpret_cast<uint8_t*>(compact);
                rk->weights.emplace(t.name, key);
                rk->compact_projections.emplace(key, compact);
                upload(rk, compact, operand.data(), cb);
                if (rk->batch > compact_rows_max) {
                    PageAlignedBuffer<uint8_t> packed;
                    packed.resize(inkling_ops::dense_bytes(t.type, s.count, k));
                    inkling_ops::pack_dense(t.type, s.count, k, raw, packed.data());
                    const size_t xb = inkling_ops::projection_xmx_bytes(s.count, k);
                    operand.resize(xb / 4);
                    inkling_ops::expand_projection_xmx(t.type, s.count, k, packed.data(), operand.data());
                    auto* wide = rk->alloc<uint32_t>(operand.count);
                    rk->expanded.emplace(key, wide);
                    upload(rk, wide, operand.data(), xb);
                }
                continue;
            }
            PageAlignedBuffer<uint8_t> tile;
            size_t bytes = 0;
            bool scalar = false;
            if (s.columns) {
                if (t.type != GGML_Q8_0 || s.first % 256 || s.count % 256 || s.first + s.count > k)
                    throw std::logic_error("Inkling head split: attn_output columns " + t.name);
                const size_t cb = size_t(s.count) / 32 * 34, at = size_t(s.first) / 32 * 34;   // the rank's bytes per row
                PageAlignedBuffer<uint8_t> raw;
                raw.resize(size_t(n) * cb);
                for (int r = 0; r < n; ++r) std::memcpy(raw.data() + size_t(r) * cb, t.host_ptr + size_t(r) * rb + at, cb);
                bytes = inkling_ops::projection_decode_bytes(GGML_Q8_0, n, s.count);
                tile.resize(bytes);
                inkling_ops::pack_projection_decode(GGML_Q8_0, n, s.count, raw.data(), reinterpret_cast<uint32_t*>(tile.data()));
            } else {
                if (s.first + s.count > n) throw std::logic_error("Inkling head split: rows " + t.name);
                const uint8_t* raw = t.host_ptr + size_t(s.first) * rb;
                if (t.type == GGML_Q5_K) {
                    scalar = true;
                    bytes = size_t(s.count) * size_t(k) * 4;
                    tile.resize(bytes);
                    inkling_ops::pack_scalar_rows(t.type, raw, s.count, k, false, tile.data());
                } else {
                    bytes = inkling_ops::dense_bytes(t.type, s.count, k);
                    tile.resize(bytes);
                    inkling_ops::pack_dense(t.type, s.count, k, raw, tile.data());
                }
            }
            uint8_t* dst = rk->alloc<uint8_t>(bytes);
            rk->weights.emplace(t.name, dst);
            if (scalar) rk->scalar_layout.emplace(dst, false);
            upload(rk, dst, tile.data(), bytes);
        }
    }
    // Rows of a projection on this rank (its slice of a split attention tensor, or the whole tensor).
    int local_rows(const std::string& name, const TensorInfo& t) const {
        const auto s = head_slice(name);
        return s.count && !s.columns ? s.count : int(t.ne[1]);
    }

    // Optional operands are admitted on every rank or on none, so all ranks run the same kernels.
    static bool room_all(const std::vector<Inkling2Rank*>& rs, size_t bytes) {
        return std::all_of(rs.begin(), rs.end(), [&](const Inkling2Rank* rk) {
            return rk->room(bytes + rk->optional_kv_headroom);
        });
    }

    // Allocate optional BF16 weight operands only from memory left after the
    // complete graph fits. Preserve compact operands for small/decoding steps.
    static void load_prefill_operands(const std::vector<Inkling2Rank*>& rs, const std::vector<const TensorInfo*>& model_weights) {
        if (rs[0]->batch < 8) return;
        // B70_INK_DEVICE_SIDECAR=0 restores the host build (D2H, CPU expand, H2D per rank). The device kernel reads
        // each rank's own resident copy (non-expert, non-head-split weights are uploaded byte-identical to every rank).
        const char *dev_env = std::getenv("B70_INK_DEVICE_SIDECAR");
        const bool on_device = !(dev_env && std::string_view(dev_env) == "0");
        for (const auto* t : model_weights) {
            if (!t->name.starts_with("blk.") || t->ne[2] != 1 ||
                (t->type != GGML_Q8_0 && t->type != GGML_Q6_K)) continue;
            const int n = int(t->ne[1]), k = int(t->ne[0]);
            const auto slice = rs[0]->head_slice(t->name);
            // Head-split tensors: load_split built this rank's operands.
            if (slice.count) continue;
            const size_t bytes = inkling_ops::projection_xmx_bytes(n,k);
            if (!room_all(rs, bytes)) break;
            if (on_device) {
                for (auto* rk : rs) {
                    const auto* raw = rk->weights.at(t->name);
                    auto* dst = rk->alloc<uint32_t>(bytes/4);
                    inkling_ops::expand_projection_xmx_device(rk->queue(),t->type,n,k,raw,dst);
                    rk->expanded.emplace(raw,dst);
                }
                continue;
            }
            auto& q0 = rs[0]->queue();
            const auto* raw0 = rs[0]->weights.at(t->name);
            PageAlignedBuffer<uint8_t> packed;
            packed.resize(inkling_ops::dense_bytes(t->type,n,k));
            PageAlignedBuffer<uint32_t> operand;
            operand.resize(bytes/4);
            q0.memcpy(packed.data(),raw0,packed.count);
            q0.wait_and_throw();
            inkling_ops::expand_projection_xmx(t->type,n,k,packed.data(),operand.data());
            for (auto* rk : rs) {
                auto* dst = rk->alloc<uint32_t>(operand.count);
                rk->queue().memcpy(dst,operand.data(),bytes);
                rk->queue().wait_and_throw();
                rk->expanded.emplace(rk->weights.at(t->name),dst);
            }
        }
        if (on_device) wait_ranks(rs);
    }

    static void load_decode_operands(const std::vector<Inkling2Rank*>& rs, const std::vector<const TensorInfo*>& model_weights) {
        for (const auto* t : model_weights) {
            if (!t->name.starts_with("blk.") || t->ne[2] != 1 ||
                (t->type != GGML_Q8_0 && t->type != GGML_Q6_K)) continue;
            const int n = int(t->ne[1]), k = int(t->ne[0]);
            const auto slice = rs[0]->head_slice(t->name);
            // Head-split tensors: load_split built this rank's operands.
            if (slice.count) continue;
            const size_t bytes = inkling_ops::projection_decode_bytes(t->type,n,k);
            if (!room_all(rs, bytes)) break;
            PageAlignedBuffer<uint32_t> operand;
            operand.resize(bytes/4);
            inkling_ops::pack_projection_decode(t->type,n,k,t->host_ptr,operand.data());
            t->file_ptr->release_pages(t->host_ptr,t->nbytes);
            for (auto* rk : rs) {
                auto *dst=rk->alloc<uint32_t>(operand.count);
                rk->queue().memcpy(dst,operand.data(),bytes);
                rk->queue().wait_and_throw();
                rk->compact_projections.emplace(rk->weights.at(t->name),dst);
            }
        }
    }

    // Prompt supertiles share decoded codes across up to 64 token rows. Only
    // the original scale bytes need a second layout. Admit a complete layer
    // after mandatory allocations so larger contexts retain the 512 MiB reserve.
    static void load_nv_raw_scales(const std::vector<Inkling2Rank*>& rs) {
        auto& r0 = *rs[0];
        if (!r0.official_layout || !r0.compact_nv || r0.batch < 512) return;
        const char *setting = std::getenv("B70_INKLING_NV_RAW8");
        if (setting && std::string_view(setting) == "0") return;
        constexpr std::array<int,20> order{6,7,8,9,10,11,12,13,14,15,16,17,0,1,2,3,4,5,18,19};
        size_t added = 0;
        for (int physical : order) {
            const auto prefix = "blk." + std::to_string(physical) + ".ffn_";
            const auto &gu = r0.gg.require(prefix + "gate_up_exps.weight");
            const auto &dn = r0.gg.require(prefix + "down_exps.weight");
            // A rank keeps the scale words of its own experts only (expert_count of 128), at the one-card stride.
            const size_t bytes = (gu.nbytes + dn.nbytes) / 9 / experts_per_layer;   // one expert
            if (!std::all_of(rs.begin(), rs.end(), [&](const Inkling2Rank* rk) {
                    const size_t mine = bytes * size_t(rk->expert_count);
                    return rk->room(mine + rk->optional_kv_headroom); }))
                break;
            std::vector<uint32_t*> pair(rs.size());
            for (size_t r = 0; r < rs.size(); ++r)
                pair[r] = rs[r]->alloc<uint32_t>(bytes * size_t(rs[r]->expert_count) / sizeof(uint32_t));
            const size_t gu_words = gu.nbytes / 36 / experts_per_layer;   // per expert
            auto pack = [&](const TensorInfo &t, bool down) {
                const size_t blocks = t.ne[0] / 64, rows = t.ne[1];
                PageAlignedBuffer<uint32_t> tile;
                tile.resize(blocks * rows);
                for (int e = 0; e < experts_per_layer; ++e) {
                    const auto *raw = t.host_ptr + size_t(e) * rows * blocks * 36;
                    for (size_t row = 0; row < rows; ++row)
                        for (size_t j = 0; j < blocks; ++j)
                            std::memcpy(&tile[((row/16)*blocks+j)*16+row%16],
                                        raw+(row*blocks+j)*36, sizeof(uint32_t));
                    std::exception_ptr first_err;
                    try {
                        for (size_t r = 0; r < rs.size(); ++r) {
                            auto* rk = rs[r];
                            if (rk->shard && !rk->holds(physical, e)) continue;
                            const size_t base = down ? gu_words * size_t(rk->expert_count) : 0;
                            const int at = rk->shard ? rk->local_index(physical, e) : e;
                            rk->dc.q.memcpy(pair[r] + base + size_t(at) * tile.count,
                                            tile.data(), tile.count * sizeof(uint32_t));
                        }
                    } catch (...) {
                        first_err = std::current_exception();
                    }
                    wait_ranks(rs, first_err);
                }
                t.file_ptr->release_pages(t.host_ptr,t.nbytes);
            };
            pack(gu, false); pack(dn, true);
            for (size_t r = 0; r < rs.size(); ++r)
                rs[r]->raw_scales[physical] = {pair[r], pair[r] + gu_words * size_t(rs[r]->expert_count)};
            added += bytes * size_t(rs[0]->expert_count);
        }
        if (b70_prof_enabled()) std::fprintf(stderr, "[inkling2] NVFP4 raw scale bytes %zu per card\n", added);
    }

    // The shared NVFP4 workspace has no owning destructor. Allocate its fields
    // through this context so constructor failures and the reserve cover it too.
    void init_moe() {
        expert_hidden = alloc<float>(size_t(batch) * top_k * expert_width);
        route_ids = alloc<int32_t>(size_t(batch) * top_k);
        route_weights = alloc<float>(size_t(batch) * top_k);
        router_logits = alloc<float>(size_t(batch) * experts_per_layer);
        // Match moe(): general_experts reads only the buffers above. The official mixed layout
        // needs the full workspace for compact NVFP4 and the four packed tail layers.
        if (!official_layout) return;
        auto& w = nv_ws;
        w.max_tokens = batch; w.top_k = top_k; w.n_exp = experts_per_layer;
        w.max_k = width; w.max_n = width;
        w.max_tiles = nvfp4::max_tiles_for(batch, top_k, experts_per_layer);
        if (compact_nv && batch >= 256) group_offsets = alloc<int32_t>((size_t(batch)*8+255)/256*128);
        w.ntiles = alloc<int32_t>(1); w.tile_exp = alloc<int32_t>(w.max_tiles);
        w.tile_n = alloc<int32_t>(w.max_tiles); w.tile_slot = alloc<int32_t>(size_t(w.max_tiles) * nvfp4::TS);
        w.parts = alloc<uint16_t>(size_t(w.max_tiles) * width * 3 * nvfp4::TS);
        if (compact_nv && batch > 8)
            grouped_hidden = alloc<uint16_t>(size_t(w.max_tiles) * expert_width * 3 * nvfp4::TS);
        constexpr size_t small = size_t(width) * 3 * 8;
        w.xparts = alloc<uint16_t>(small); w.hparts = alloc<uint16_t>(small * nvfp4::SMALL_SLOTS);
        static_assert(small * nvfp4::SMALL_SLOTS >= 8 * 72 * 48, "split expert hidden buffer");
        w.lead = alloc<uint32_t>(1 + nvfp4::detail::LEAD_W * nvfp4::SMALL_SLOTS);
        if (!exact_sums) w.y = alloc<float>(size_t(batch) * top_k * width);   // exact TP: y is the exchanged buffer
    }
    // Each visit owns its KV and convolution history, even where weights repeat.
    static constexpr int block_width = 2304, query_heads = 24, kv_heads = 8, head_width = 128;
    static constexpr int kv_width = kv_heads * head_width, query_width = query_heads * head_width;
    static constexpr int rel_width = 16, window = 1024, applications = 48;
    static_assert(rel_width == swa_relpe::SG);
    static constexpr size_t conv_stride = 3 * (2 * kv_width + 2 * block_width);
    static constexpr float norm_epsilon = 1.0e-6f;

    struct AttentionHistory {
        sycl::half *key = nullptr, *value = nullptr;
        int stride = 0, mask = std::numeric_limits<int>::max();
    };
    // The repeated core has separate histories for each visit: eight logical full-attention
    // applications (il = 5, 11, ..., 47), even though only four physical layers supply weights.
    static constexpr int full_buffers = 2 * (applications / 6);
    size_t optional_kv_headroom = 0;    // keep the legacy KV budget when admitting optional weight operands
    int admitted_attn_part_blocks = 128;   // Wave-17X (#374): full-attention part tier admitted on every rank
    // #819: bumped whenever rows of the paged full-attention planes may have been lost: every release, and a growth
    // step that failed (its V relocation is in place). Never goes back, so equal values mean the same mapped rows.
    // Growth that succeeds keeps every live row: K in place, V moved to the new pitch (which a holder checks apart).
    uint64_t vmm_alloc_gen_ = 1;
#if defined(B70_HAS_L0_BCS_INTEROP)
    std::unique_ptr<VmmKvPool> vmm_kv;
    int vmm_committed_pos = 0;
    int vmm_channels() const { return (split_layer[5] ? nkv : kv_heads) * head_width; }
#endif
    bool paged_history(int il) const {
#if defined(B70_HAS_L0_BCS_INTEROP)
        return vmm_kv && il % 6 == 5;
#else
        (void)il;
        return false;
#endif
    }

    static void init_vmm_kv(const std::vector<Inkling2Rank*>& rs) {
        const char* env = std::getenv("B70_VMM_KV");
        std::string mode = env && *env ? env : "auto";
        for (char& c : mode) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (mode == "0" || mode == "false" || mode == "off") return;
        const bool forced = mode == "1" || mode == "true" || mode == "on";
        if (!forced && mode != "auto") {
            std::fprintf(stderr, "[Inkling2] unknown B70_VMM_KV=%s; using static KV\n", env);
            return;
        }
#if defined(B70_HAS_L0_BCS_INTEROP)
        const auto& base = *rs.front();
        const size_t linear = (size_t(base.capacity) + 15) / 16 * 16;
        const size_t ring = std::bit_ceil(size_t(window) + base.batch + swa_relpe::PVB);
        const size_t slot_bytes = linear * base.vmm_channels() * sizeof(sycl::half);
        const size_t swa_width = size_t(base.split_layer[0] ? base.nkv : kv_heads) * head_width;
        const size_t static_bytes = full_buffers * slot_bytes +
            (2 * applications - full_buffers) * std::min(ring, linear) * swa_width * sizeof(sycl::half);
        if (!forced && static_bytes < (256ULL << 20)) return;
        try {
            for (auto* rk : rs) {
                auto& d = rk->dc;
                if (!d.q.is_in_order() || !vmm_supported(d.q) || !d.dev.has(sycl::aspect::ext_intel_free_memory))
                    throw std::runtime_error("in-order Level Zero VMM and free VRAM are required");
                // At least reserve_bytes, plus the part of the card that B70_VRAM_CAP_MIB takes away.
                const size_t reserve = d.vmm_reserve_bytes() +
                                       (reserve_bytes - std::min(reserve_bytes, d.reserve_bytes()));
                rk->vmm_kv = std::make_unique<VmmKvPool>(d.q, full_buffers, slot_bytes, d.vram_limit(), reserve);
            }
        } catch (const std::exception& e) {
            for (auto* rk : rs) rk->vmm_kv.reset();
            std::fprintf(stderr, "[Inkling2] VMM KV unavailable (%s); using static KV on all ranks\n", e.what());
            return;
        }
        const auto& pool = *base.vmm_kv;
        for (auto* rk : rs) rk->optional_kv_headroom = full_buffers * rk->vmm_kv->slot_va_size();
        constexpr double mib = 1048576.0;
        std::fprintf(stderr, "[Inkling2] VMM Paged KV active (reserved=%.2f MiB VA, physical=%.2f MiB, page=%g MiB) on rank 0\n",
                     full_buffers * pool.slot_va_size() / mib, pool.total_physical_allocated_bytes() / mib, pool.page_size() / mib);
#else
        (void)rs;
        if (forced) std::fprintf(stderr, "[Inkling2] Level Zero VMM unavailable; using static KV\n");
#endif
    }

    // Copy disjoint, 16-half-aligned rows on the device. A compute copy also lets prefix-state
    // transfers stage native VA through existing device USM before a pageable host memcpy.
    struct CopyKvRows : inkling_ops::dense_detail::KernelProperties {
        const uint16_t* src;
        uint16_t* dst;
        size_t src_stride, dst_stride, blocks_per_row, blocks;
        void operator()(sycl::nd_item<1> it) const {
            const size_t i = it.get_global_linear_id();
            if (i >= blocks) return;
            const size_t row = i / blocks_per_row, block = i % blocks_per_row;
            sycl::vec<uint16_t, 16> bits;
            bits.load(block, src + row * src_stride);
            bits.store(block, dst + row * dst_stride);
        }
    };
    static void copy_kv_rows_on(sycl::queue& q, const uint16_t* src, uint16_t* dst, size_t rows, size_t cols,
                                size_t src_stride, size_t dst_stride) {
        const size_t blocks = rows * (cols / 16);
        prof_emit(q.parallel_for(sycl::nd_range<1>{(blocks + 63) / 64 * 64, 64},
                                 CopyKvRows{{}, src, dst, src_stride, dst_stride, cols / 16, blocks}));
    }
    void copy_kv_rows(const uint16_t* src, uint16_t* dst, size_t rows, size_t cols, size_t src_stride, size_t dst_stride) {
        copy_kv_rows_on(dc.q, src, dst, rows, cols, src_stride, dst_stride);
    }

    // Wave-17X (#379): zero exactly [dst, dst + bytes) of newly committed VMM pages, never a byte outside it.
    // Work-item i clears the i-th 16-byte chunk of the 16-byte-aligned body; items 0..15 also clear the unaligned
    // head and tail bytes. Committed ranges are page-aligned, so the engine's head and tail are empty.
    struct InkVmmClearKernel : inkling_ops::dense_detail::KernelProperties {
        uint8_t* dst = nullptr;
        size_t head = 0, chunks = 0, tail = 0;   // bytes before the body, 16-byte body chunks, bytes after it
        void operator()(sycl::nd_item<1> it) const {
            const size_t i = it.get_global_linear_id();
            if (i < chunks) sycl::vec<uint32_t, 4>{0, 0, 0, 0}.store(i, reinterpret_cast<uint32_t*>(dst + head));
            if (i < head) dst[i] = 0;
            if (i < tail) dst[head + chunks * 16 + i] = 0;
        }
        // Enqueue one clear on q; nothing for an empty range. No host wait.
        static void enqueue(sycl::queue& q, uint8_t* dst, size_t bytes) {
            if (!bytes) return;
            const uintptr_t at = reinterpret_cast<uintptr_t>(dst);
            if (!dst || at > std::numeric_limits<uintptr_t>::max() - bytes)
                throw std::invalid_argument("Inkling VMM clear range");
            const size_t head = std::min(bytes, size_t((16 - at % 16) % 16));
            const size_t chunks = (bytes - head) / 16, tail = (bytes - head) % 16;
            constexpr size_t wg = 64;
            const size_t items = std::max(chunks, std::max(head, tail));
            if (items > std::numeric_limits<size_t>::max() - (wg - 1))
                throw std::overflow_error("Inkling VMM clear range");
            prof_emit(q.parallel_for(sycl::nd_range<1>{(items + wg - 1) / wg * wg, wg},
                                     InkVmmClearKernel{{}, dst, head, chunks, tail}));
        }
    };

#if defined(B70_HAS_L0_BCS_INTEROP)
    // Paged full-attention visits: application 5 + 6 * idx keeps K in slot 2 * idx and V in slot 2 * idx + 1.
    static constexpr int vmm_visits = full_buffers / 2;
    static_assert(vmm_visits * 6 == applications, "one paged visit per six applications");
    using VmmVisits = std::array<AttentionHistory*, size_t(vmm_visits)>;
    // One growth step, for B70_INK_VMM_STATS.
    struct VmmGrowStats {
        int k_planes = 0, v_planes = 0, pitch_changes = 0;
        size_t old_pitch = 0, new_pitch = 0, fresh_pages = 0, recycled_pages = 0, cleared_bytes = 0;
        bool waited = false;
        double ms = 0.0;
    };

    // Wave-17X (#379): grow the paged K/V planes of all eight visits to cover [0, end_pos) as one transaction and
    // return the covered prefix (the caller publishes it). Phase 1 maps every growing plane and clears only its
    // newly committed bytes [old, new): with batch_clear one enqueued kernel per plane, otherwise the pool's own
    // clear and wait per plane. Phase 2 re-spaces V channels on the same in-order queue, behind those clears, and
    // waits once. Only then are the new V pitches published. A failure first waits for the submitted work, then
    // unmaps every plane back to its old prefix, trims the free list to its old size and rethrows: the strides and
    // the committed position are unchanged, and so is every live K/V byte when the failure precedes relocation.
    // The V move is in place, so a failure after it was submitted leaves those V rows undefined; the graph requires
    // reset() after any failed step either way. `fault` is a test seam (null in the engine), called after each
    // phase-1 plane (plane = slot) and once before the wait (plane = full_buffers).
    static int grow_vmm_kv_planes(VmmKvPool& pool, sycl::queue& q, const VmmVisits& visits, int end_pos, int capacity,
                                  size_t kd, bool batch_clear, VmmGrowStats* stats = nullptr,
                                  const std::function<void(int)>* fault = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        // Phase 2 relies on queue order (clears before moves) instead of a host wait per plane.
        if (!q.is_in_order()) throw std::logic_error("Inkling VMM KV growth requires an in-order queue");
        if (end_pos < 1 || end_pos > capacity || !kd || kd % 16)
            throw std::invalid_argument("Inkling VMM KV growth geometry");
        const size_t row_bytes = kd * sizeof(sycl::half), page = pool.page_size();
        size_t pitch = (size_t(capacity) + 15) / 16 * 16;
        // Choose from a fixed series of SG16-aligned pitches, each at most half the next.
        // This holds at the final pitch even when the requested context is not a power of two.
        const size_t min_pitch = std::max(size_t(end_pos), page / row_bytes);
        while (pitch / 32 * 16 >= min_pitch) pitch = pitch / 32 * 16;
        size_t covered = std::min(pitch, size_t(capacity));
        // Rollback state, taken before the first change.
        const size_t old_free_pages = pool.free_pool_bytes() / page;
        const size_t old_creates = pool.physical_create_count();
        std::array<size_t, size_t(vmm_visits)> old_k_bytes{}, old_v_bytes{}, old_strides{};
        for (int idx = 0; idx < vmm_visits; ++idx) {
            old_k_bytes[size_t(idx)] = pool.committed_bytes(2 * idx);
            old_v_bytes[size_t(idx)] = pool.committed_bytes(2 * idx + 1);
            old_strides[size_t(idx)] = size_t(visits[size_t(idx)]->stride);
        }
        VmmGrowStats s;
        s.old_pitch = old_strides[0];
        s.new_pitch = pitch;
        size_t mapped_pages = 0;
        bool gpu_enqueued = false;
        try {
            // Phase 1: map and clear every growing K and V plane before any live V row moves.
            auto grow = [&](int slot, size_t old_bytes, size_t needed) {
                const size_t now = pool.ensure_committed(slot, needed, /*zero_new=*/!batch_clear);
                if (now <= old_bytes) return now;
                if (batch_clear) {
                    gpu_enqueued = true;   // set first: a failed submission still drains the earlier ones
                    InkVmmClearKernel::enqueue(q, static_cast<uint8_t*>(pool.slot_ptr(slot)) + old_bytes,
                                               now - old_bytes);
                }
                s.cleared_bytes += now - old_bytes;
                mapped_pages += (now - old_bytes) / page;
                return now;
            };
            for (int idx = 0; idx < vmm_visits; ++idx) {
                const size_t i = size_t(idx);
                const size_t k_new = grow(2 * idx, old_k_bytes[i], size_t(end_pos) * row_bytes);
                s.k_planes += k_new > old_k_bytes[i];
                covered = std::min(covered, k_new / row_bytes);
                if (fault && *fault) (*fault)(2 * idx);
                if (pitch > old_strides[i])
                    s.v_planes += grow(2 * idx + 1, old_v_bytes[i], pitch * row_bytes) > old_v_bytes[i];
                if (fault && *fault) (*fault)(2 * idx + 1);
            }
            // Phase 2: relocate on the in-order queue, strictly after the phase-1 clears, with no host wait between.
            for (int idx = 0; idx < vmm_visits; ++idx) {
                const size_t old = old_strides[size_t(idx)];
                if (pitch <= old || !old) continue;
                auto* v = reinterpret_cast<uint16_t*>(visits[size_t(idx)]->value);
                gpu_enqueued = true;
                // V[channel][pitch], unlike K[position][channel], needs its rows re-spaced.
                // Move high channels first. For each band [lo, hi), lo*pitch >= hi*old,
                // so every destination is disjoint from every as-yet-unmoved source.
                for (size_t hi = kd; hi > 1;) {
                    const size_t lo = (hi + 1) / 2;
                    copy_kv_rows_on(q, v + lo * old, v + lo * pitch, hi - lo, old, old, pitch);
                    hi = lo;
                }
            }
            if (fault && *fault) (*fault)(full_buffers);
            if (gpu_enqueued) {
                q.wait_and_throw();   // once per growth step
                s.waited = true;
            }
        } catch (...) {
            // Every submitted clear and move finishes before any page leaves its VA.
            if (gpu_enqueued) {
                try { q.wait(); } catch (...) {}
            }
            // release_slot is a no-op for a plane that did not grow. A plane that cannot be released keeps its pages
            // in the pool (teardown unmaps them); the graph's reset() after the failed step releases every slot.
            bool complete = true;
            for (int idx = vmm_visits - 1; idx >= 0; --idx) {
                try { pool.release_slot(2 * idx + 1, old_v_bytes[size_t(idx)]); } catch (...) { complete = false; }
                try { pool.release_slot(2 * idx, old_k_bytes[size_t(idx)]); } catch (...) { complete = false; }
            }
            try { pool.shrink_free_pool(old_free_pages); } catch (...) { complete = false; }
            if (!complete)
                std::fputs("[Inkling2 VMM] growth rollback incomplete; the pool keeps the pages for teardown\n", stderr);
            throw;
        }
        // Publish only after the single wait succeeded.
        for (int idx = 0; idx < vmm_visits; ++idx)
            if (pitch > old_strides[size_t(idx)]) {
                visits[size_t(idx)]->stride = int(pitch);
                ++s.pitch_changes;
            }
        if (stats) {
            s.fresh_pages = pool.physical_create_count() - old_creates;
            s.recycled_pages = mapped_pages - std::min(mapped_pages, s.fresh_pages);
            s.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            *stats = s;
        }
        return int(covered);
    }
#endif

    void ensure_vmm_kv_rank(int end_pos) {
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (!vmm_kv || end_pos <= vmm_committed_pos) return;
        if (end_pos > capacity) throw std::out_of_range("Inkling VMM KV exceeds context");
        // Wave-17X (#379): B70_INK_VMM_BATCH_CLEAR=0 restores the pool's per-plane clear and wait.
        const bool batch_clear = env_flag("B70_INK_VMM_BATCH_CLEAR", true);
        const bool vmm_stats = env_flag("B70_INK_VMM_STATS", false);
        VmmVisits visits{};
        for (int idx = 0; idx < vmm_visits; ++idx) visits[size_t(idx)] = &history[size_t(5 + 6 * idx)];
        VmmGrowStats s;
        try {
            vmm_committed_pos = grow_vmm_kv_planes(*vmm_kv, dc.q, visits, end_pos, capacity, size_t(vmm_channels()),
                                                   batch_clear, vmm_stats ? &s : nullptr);
        } catch (...) {
            ++vmm_alloc_gen_;
            throw;
        }
        if (vmm_stats && s.k_planes + s.v_planes > 0)
            std::fprintf(stderr, "[Inkling2 VMM] rank %d end_pos %d covered %d: K planes +%d, V planes +%d, pitch "
                         "%zu->%zu on %d visits, pages fresh %zu recycled %zu, cleared %.2f MiB (%s), %s, %.3f ms\n",
                         rank, end_pos, vmm_committed_pos, s.k_planes, s.v_planes, s.old_pitch, s.new_pitch,
                         s.pitch_changes, s.fresh_pages, s.recycled_pages, s.cleared_bytes / 1048576.0,
                         batch_clear ? "batched" : "per plane", s.waited ? "one wait" : "no extra wait", s.ms);
#else
        (void)end_pos;
#endif
    }

    void release_vmm_kv() {
        ++vmm_alloc_gen_;
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (!vmm_kv) return;
        vmm_committed_pos = 0;
        for (int il = 5; il < applications; il += 6) history[size_t(il)].stride = 0;
        for (int slot = 0; slot < full_buffers; ++slot) vmm_kv->release_slot(slot);
#endif
    }
    // #819: the 16 paged full-attention planes as they are now (K of visit idx in plane 2 idx, V in 2 idx + 1).
    static_assert(full_buffers == ink_state::same_slot_planes, "one tag per paged K/V plane");
    ink_state::SameSlotPlanes full_kv_planes() const {
        ink_state::SameSlotPlanes p;
        p.vmm_alloc_gen = vmm_alloc_gen_;
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (!vmm_kv) return p;
        p.paged = true;
        p.committed = size_t(std::max(vmm_committed_pos, 0));
        p.v_pitch = size_t(std::max(history[5].stride, 0));
        for (int idx = 0; idx < vmm_visits; ++idx) {
            const auto& h = history[size_t(5 + 6 * idx)];
            p.va_tags[size_t(2 * idx)] = reinterpret_cast<uintptr_t>(h.key);
            p.va_tags[size_t(2 * idx + 1)] = reinterpret_cast<uintptr_t>(h.value);
            if (size_t(std::max(h.stride, 0)) != p.v_pitch) p.v_pitch = 0;
        }
#endif
        return p;
    }
    // #819: zero the mapped rows [p0, p1) of every paged plane, as newly mapped rows are (#379). Rows below p0 are not
    // touched. Uses the state transfers' scratch (bs.loop_messages), free between steps.
    void clear_full_kv_rows(int p0, int p1) {
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (!vmm_kv) return;
        p1 = std::min(p1, vmm_committed_pos);
        if (p0 < 0 || p1 <= p0) return;
        const int kd = vmm_channels();
        auto& q = dc.q;
        auto* zeros = reinterpret_cast<uint16_t*>(bs.loop_messages);
        const int chunk = int(std::min<size_t>(state_scratch_halfs() / size_t(kd), size_t(p1 - p0)));
        q.memset(zeros, 0, size_t(chunk) * size_t(kd) * sizeof(uint16_t));
        for (int il = 5; il < applications; il += 6) {
            const auto& h = history[size_t(il)];
            InkVmmClearKernel::enqueue(q, reinterpret_cast<uint8_t*>(h.key + size_t(p0) * size_t(kd)),
                                       size_t(p1 - p0) * size_t(kd) * sizeof(sycl::half));
            for (int p = p0; p < p1; p += chunk)
                ink_state::value_scatter(q, zeros, kd, h.stride, h.mask, p, std::min(chunk, p1 - p),
                                         reinterpret_cast<uint16_t*>(h.value));
        }
        q.wait_and_throw();
#else
        (void)p0;
        (void)p1;
#endif
    }
    size_t vmm_physical_bytes() const {
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (vmm_kv) return vmm_kv->total_physical_allocated_bytes();
#endif
        return 0;
    }
    struct VisitWeights {
        std::string prefix;
        const float *query = nullptr, *ffn_query = nullptr, *ffn_norm = nullptr;
        const float *norm[3]{};
        const float *qclip = nullptr, *rclip = nullptr, *bias = nullptr;
        const float *kconv = nullptr, *vconv = nullptr, *aconv = nullptr, *fconv = nullptr;
        const void *down[4]{}, *gain[4]{}, *forget[4]{};
        bool packed_control = false;
    };
    const inkling_ops::FeedbackMessages feedback_mix{/*wide=*/false};
    struct BlockScratch {
        std::array<float*, 8> boundary{};
        float *rolling[2]{}, *conv[2]{};
        uint16_t *proj_parts = nullptr;
        size_t proj_parts_elems = 0;
        float *decode_messages = nullptr;
        float *loop_messages = nullptr, *mixed = nullptr, *controlled = nullptr, *normalized = nullptr;
        float *q = nullptr, *k = nullptr, *v = nullptr, *r = nullptr, *rc = nullptr;
        float *kx = nullptr, *vx = nullptr, *table = nullptr, *tau = nullptr, *gate = nullptr;
        float *sink = nullptr, *kdyn = nullptr, *vdyn = nullptr, *att = nullptr, *projected = nullptr;
        float *attn_out = nullptr, *ffn_in = nullptr, *ffn_out = nullptr, *combined = nullptr, *z = nullptr;
    } bs;
    std::array<AttentionHistory, applications> history{};
    std::array<VisitWeights,24> visit_weights{};
    swa_relpe::Workspace attn_workspace;
    int block_parity = 0;
    const float *loop_query = nullptr, *loop_kv_query = nullptr;
    const float *final_query = nullptr, *final_norm = nullptr;

    // Speculative checks of up to verify_max rows. Every row but the last also writes its convolution
    // states (all applications) to conv_tok, so accepting k < m rows restores the state after row k - 1.
    // KV rows past the accepted ones are rewritten before any later query reads them (ring >= window +
    // the largest step), so they need no rollback.
    static constexpr int verify_max = 8;
    // Attention projections of up to this many rows read the loaded Q8_0 / Q6_K compact operands (project_attention:
    // 2..8 rows CompactProjectionRows, 9..32 rows CompactProjectionWide, as Inkling2WideGraph), independent of the
    // speculative-check limit; longer prompt steps use the expanded operands.
    static constexpr int compact_rows_max = 32;
    static constexpr size_t conv_all = size_t(applications) * conv_stride;
    float *conv_tok = nullptr;              // [verify_max - 1][conv_all]
    bool keep_states = false;
    // Drafter taps [batch][4][width] (rank 0 only): the streams entering applications 5, 23 and 41 and the final
    // normed rows of every step (nullptr: no drafter attached).
    float *taps = nullptr;
    // keep_draft_context(): the taps of the last ink_df2::WIN positions (slot = position mod WIN), rank 0 only, so a
    // prefix state can rebuild the drafter's context (Inkling2Graph::capture_state / restore_state).
    float *tap_ring = nullptr;
    float *head_lanes = nullptr;   // multi-row head input in sub-group lane layout (inkling_ops::output_q6)
    size_t head_lanes_cap = 0;     // its floats: inkling_ops::head_lanes_capacity(32, width), any head of <= 32 rows
    struct TapCopy : inkling_ops::dense_detail::KernelProperties {
        const float *src;
        float *dst;
        int plane;
        void operator()(sycl::nd_item<1> it) const {
            const size_t i = it.get_global_linear_id(), row = i / width, c = i % width;
            dst[(row * 4 + size_t(plane)) * width + c] = src[i];
        }
    };
    void tap(const float *src, int m, int plane) {
        prof_emit(queue().parallel_for(sycl::nd_range<1>(size_t(m) * width, 256), TapCopy{{}, src, taps, plane}));
    }


    // All twelve weights of a physical layer either use the packed ABI or keep
    // their original F32 layout on every rank. Check all low halfwords before replacing any.
    // Controller coefficients have no reader outside launch_control.
    static void pack_layer_controls(const std::vector<Inkling2Rank*>& rs, int p) {
        struct Packed {
            const char *suffix;
            int which, j;
            PageAlignedBuffer<uint32_t> words;
        };
        std::vector<Packed> tensors;
        auto& gg = rs[0]->gg;
        const auto &w0 = rs[0]->visit_weights[p];
        const bool per_block = gg.meta_i.contains("inkling2_loop.embedding_length");
        bool exact_all = true;
        for (int j = 0; j < 4 && exact_all; ++j) {
            const std::string base = w0.prefix + controller_stem(per_block, j);
            constexpr std::array<std::pair<const char*, int>, 3> specs{{{"down.weight", 0}, {"gain.weight", 1}, {"forget.weight", 2}}};
            for (const auto& [suffix, which] : specs) {
                Packed target{suffix, which, j, {}};
                const auto &ti = gg.require(base + target.suffix);
                // The GGUF shape check has run. Prepare from its pageable mapping;
                // packers reject any nonzero low halfword instead of rounding.
                target.words.resize(ti.nbytes / (2*sizeof(float)));
                if (reinterpret_cast<uintptr_t>(ti.host_ptr) % alignof(float)) { exact_all = false; break; }
                const auto *src = reinterpret_cast<const float *>(ti.host_ptr);
                const bool exact = target.which == 0
                    ? depth_mix::pack_ctl_down_host(src, depth_mix::RANK, 2*block_width, target.words.data())
                    : depth_mix::pack_ctl_out_host(src, block_width, target.words.data());
                ti.file_ptr->release_pages(ti.host_ptr, ti.nbytes);
                if (!exact) { exact_all = false; break; }
                tensors.push_back(std::move(target));
            }
        }
        // A tensor load_weights deferred (null slot) is allocated here: packed halfwords only when the whole layer
        // certifies, else its original F32 rows (the same bytes the generic loader uploads).
        auto slot = [](VisitWeights &w, int which, int j) -> const void *& {
            return which == 0 ? w.down[j] : which == 1 ? w.gain[j] : w.forget[j];
        };
        if (!exact_all) {
            PageAlignedBuffer<uint8_t> stage;
            for (int j = 0; j < 4; ++j) {
                const std::string base = w0.prefix + controller_stem(per_block, j);
                constexpr std::array<std::pair<const char*, int>, 3> specs{{{"down.weight", 0}, {"gain.weight", 1}, {"forget.weight", 2}}};
                for (const auto& [suffix, which] : specs) {
                    if (slot(rs[0]->visit_weights[p], which, j)) continue;   // loaded as F32 by load_weights
                    const auto &ti = gg.require(base + suffix);
                    if (stage.count < ti.nbytes) stage.resize(ti.nbytes);
                    std::memcpy(stage.data(), ti.host_ptr, ti.nbytes);
                    ti.file_ptr->release_pages(ti.host_ptr, ti.nbytes);
                    for (auto* rk : rs) {
                        auto *device = rk->alloc<uint8_t>(ti.nbytes);
                        rk->weights.emplace(base + suffix, device);
                        slot(rk->visit_weights[p], which, j) = device;
                        try {
                            rk->queue().memcpy(device, stage.data(), ti.nbytes);
                            rk->queue().wait_and_throw();
                        } catch (...) {
                            try { rk->queue().wait(); } catch (...) {}
                            throw;
                        }
                    }
                }
            }
            for (auto* rk : rs) rk->visit_weights[p].packed_control = false;
            return;
        }
        // Keep staging alive until the last copy completes. A queue exception
        // during submission is drained before unwinding the pageable buffers.
        for (auto* rk : rs) {
            auto &w = rk->visit_weights[p];
            const std::string base_prefix = w.prefix;
            try {
                for (const auto &t : tensors) {
                    const void *&device = slot(w, t.which, t.j);
                    if (!device) {
                        auto *packed = rk->alloc<uint32_t>(t.words.count);
                        rk->weights.emplace(base_prefix + controller_stem(per_block, t.j) + t.suffix,
                                            reinterpret_cast<const uint8_t*>(packed));
                        device = packed;
                    }
                    rk->queue().memcpy(const_cast<void*>(device),t.words.data(),t.words.count*sizeof(uint32_t));
                }
            } catch (...) {
                try { rk->queue().wait(); } catch (...) {}
                throw;
            }
            rk->queue().wait_and_throw();
            rk->visit_weights[p].packed_control = true;
        }
    }

    static size_t full_attn_base_part(int ctx, int max_step) {
        const size_t rows = size_t(std::min(8, max_step)) * query_heads;
        const size_t ctx_blks = (size_t(ctx) + 127) / 128;
        return rows * std::min<size_t>(ctx_blks, 128);
    }
    // Wave-17X (#374): the requested group-stream part blocks; 128 (the base tier) with group streaming off.
    int full_attn_req_blocks() const {
        if (!env_flag("B70_INK_FULL_ATTN_GROUP_STREAM", true)) return 128;
        return std::clamp(env_int("B70_INK_ATTN_PART_BLOCKS", world >= 2 ? 1024 : 128), 128, 2048);
    }
    // (row, block) part entries of a tier: the base at 128 blocks or fewer; above that, the full-attention rows of
    // a verify group (tier_heads per token) over min(context blocks, part_blocks), never less than the base.
    static size_t full_attn_tier_part(int ctx, int max_step, size_t tier_heads, int part_blocks) {
        const size_t base_part = full_attn_base_part(ctx, max_step);
        if (part_blocks <= 128) return base_part;
        const size_t full_rows = size_t(std::min(8, max_step)) * tier_heads;
        const size_t ctx_blks = (size_t(ctx) + 127) / 128;
        return std::max(base_part, full_rows * std::min<size_t>(ctx_blks, size_t(part_blocks)));
    }
    size_t full_attn_part_for_blocks(int ctx, int max_step, int part_blocks) const {
        const bool all_full_split = heads_split && split_layer[5] && split_layer[11] &&
                                    split_layer[17] && split_layer[23];
        return full_attn_tier_part(ctx, max_step, size_t(all_full_split ? nh : query_heads), part_blocks);
    }
    size_t full_attn_want_part(int ctx, int max_step) const {
        return full_attn_part_for_blocks(ctx, max_step, full_attn_req_blocks());
    }
    // Device bytes of the part and pml buffers for `part` entries.
    static size_t full_attn_part_bytes(size_t part) { return part * (size_t(head_width) + 2) * sizeof(float); }
    // Wave-17X (#374): the highest tier every rank admits. Candidates run from the request down through 1024, 512 and 256
    // blocks, never above the request and each once; 128 (the base) needs no admission. all_ranks_fit(cand) must
    // hold on every rank, so all ranks allocate one tier and run the same kernels.
    template <class AllRanksFit>
    static int admit_full_attn_tier(int req_blks, AllRanksFit&& all_ranks_fit) {
        int tried = 0;
        for (const int cand : std::array<int, 5>{req_blks, 1024, 512, 256, 128}) {
            if (cand <= 128) break;
            if (cand > req_blks || cand == tried) continue;
            tried = cand;
            if (all_ranks_fit(cand)) return cand;
        }
        return 128;
    }
    // One rank admits a tier above the base when it strictly enlarges the base workspace and room() keeps the legacy
    // KV budget and the mandatory init headroom beside it (the earlier all-or-nothing rule, applied per tier).
    bool full_attn_tier_fits(int part_blocks, size_t init_headroom) const {
        const size_t base_part = full_attn_base_part(capacity, batch);
        const size_t want_part = full_attn_part_for_blocks(capacity, batch, part_blocks);
        if (want_part <= base_part) return false;
        return room(full_attn_part_bytes(want_part) + optional_kv_headroom + init_headroom);
    }

    void init_blocks(int ctx, int max_step, int part_blocks = 128) {
        if (ctx < 1 || max_step < 1 || max_step > ctx ||
            ctx > std::numeric_limits<int>::max() - window - 256)
            throw std::invalid_argument("Inkling block context geometry");
        const size_t cells = size_t(max_step) * block_width;
        for (auto &p : bs.boundary) p = alloc<float>(cells);
        for (auto &p : bs.rolling) p = alloc<float>(cells);
        for (auto &p : bs.conv) p = alloc<float>(applications * conv_stride);
        bs.loop_messages = alloc<float>(4 * cells);
        bs.decode_messages = alloc<float>(feedback_mix.cells(max_step));
        bs.mixed = alloc<float>(3 * cells);
        bs.controlled = alloc<float>(3 * cells);
        bs.normalized = alloc<float>(3 * cells);
        // At M=2..8 each input uses 3 * 8 * cols halves in either split layout. Three block-width
        // inputs also cover the single wider WO input. Give the PE splitters the actual allocation bound.
        static_assert(3 * block_width >= query_width);
        bs.proj_parts_elems = 3 * inkling_ops::projection_part_cells(max_step, block_width);
        bs.proj_parts = alloc<uint16_t>(bs.proj_parts_elems);
        auto matrix = [&](int cols) { return alloc<float>(size_t(max_step) * cols); };
        bs.q = matrix(query_width); bs.k = matrix(kv_width); bs.v = matrix(kv_width);
        bs.r = matrix(query_heads * rel_width); bs.rc = matrix(query_heads * rel_width);
        bs.kx = matrix(kv_width); bs.vx = matrix(kv_width);
        bs.gate = matrix(query_width); bs.att = matrix(query_width); bs.sink = matrix(query_heads);
        bs.kdyn = matrix(kv_heads * 4); bs.vdyn = matrix(kv_heads * 4);
        bs.projected = matrix(block_width); bs.attn_out = matrix(block_width);
        bs.ffn_in = matrix(block_width); bs.ffn_out = matrix(block_width); bs.combined = matrix(block_width);
        bs.z = matrix(3 * depth_mix::RANK);
        bs.table = alloc<float>(size_t(std::min(max_step,15)) * query_heads * window);
        bs.tau = alloc<float>(ctx);
        std::vector<float> tau(ctx);
        for (int i = 0; i < ctx; ++i) {
            const float x = (float(i) + 1.0f) * (1.0f / 8192.0f);
            tau[i] = std::log(std::max(x, 1.0f)) * 0.1f + 1.0f;
        }
        queue().memcpy(bs.tau, tau.data(), tau.size() * sizeof(float));
        queue().wait_and_throw();

        const size_t linear = (size_t(ctx) + 15) / 16 * 16;
        const size_t ring = std::bit_ceil(size_t(window) + max_step + swa_relpe::PVB);
        for (int il = 0; il < applications; ++il) {
            auto &h = history[il];
            const bool wrapped = il % 6 != 5 && ring < linear;
            h.stride = static_cast<int>(wrapped ? ring : linear);
            if (wrapped) h.mask = h.stride - 1;
            // A split layer keeps this rank's KV heads only.
            const size_t kvw = size_t(split_layer[size_t(physical_of(il))] ? nkv : kv_heads) * head_width;
#if defined(B70_HAS_L0_BCS_INTEROP)
            if (paged_history(il)) {
                const int slot = 2 * (il / 6);
                h.key = static_cast<sycl::half*>(vmm_kv->slot_ptr(slot));
                h.value = static_cast<sycl::half*>(vmm_kv->slot_ptr(slot + 1));
                h.stride = 0;  // the first write establishes the transposed V pitch
                continue;
            }
#endif
            h.key = alloc<sycl::half>(size_t(h.stride) * kvw);
            h.value = alloc<sycl::half>(size_t(h.stride) * kvw);
        }
        // Enough parts for eight queries through 128 blocks (1x), or up to 1024 blocks on head-split TP >= 2
        // full-attention layers when room() allows across all ranks so <=128K verify runs in one launch pair.
        // Wave-17X (#374): part_blocks is the tier admitted on every rank (128, 256, 512 or the request).
        const size_t rows = size_t(std::min(8, max_step)) * query_heads;
        const size_t base_part = full_attn_base_part(ctx, max_step);
        const size_t want_part = full_attn_part_for_blocks(ctx, max_step, part_blocks);
        attn_workspace.part_rows_blocks = std::max(base_part, want_part);
        admitted_attn_part_blocks = part_blocks;
        attn_workspace.part = alloc<float>(attn_workspace.part_rows_blocks * head_width);
        attn_workspace.pml = alloc<float>(attn_workspace.part_rows_blocks * 2);
        attn_workspace.st_rows = rows;
        attn_workspace.st = alloc<float>(rows * (head_width + 2));
        if (max_step > 8) {
            attn_workspace.scr_floats = ((size_t(max_step) + 3) / 4 * 4) * query_heads * swa_relpe::win_tile_span(window);
            attn_workspace.scr = alloc<float>(attn_workspace.scr_floats);
        }

        const bool per_block = gg.meta_i.contains("inkling2_loop.embedding_length");
        if (per_block) {
            // The local rows are Q,K,V,FFN. The graph consumes Q,FFN and K,V in two banks.
            float* res = alloc<float>(24 * width);
            float* kv = alloc<float>(24 * width);
            for (int p = 6; p < 18; ++p) {
                const float* src = weight_f32("blk." + std::to_string(p) + ".loop_msg_query.weight");
                const size_t off = size_t(p - 6) * 2 * width;
                queue().memcpy(res + off, src, width * sizeof(float));
                queue().memcpy(res + off + width, src + 3 * width, width * sizeof(float));
                queue().memcpy(kv + off, src + width, 2 * width * sizeof(float));
            }
            queue().wait_and_throw();
            loop_query = res;
            loop_kv_query = kv;
        } else {
            loop_query = weight_f32("loop_res_query.weight");
            loop_kv_query = weight_f32("loop_kv_res_query.weight");
        }
        final_query = weight_f32("output_res_query.weight");
        final_norm = weight_f32("output_norm.weight");
        for (int p = 0; p < 24; ++p) {
            auto &w = visit_weights[p];
            w.prefix = "blk." + std::to_string(p) + ".";
            auto get = [&](const std::string &name) { return weight_f32(w.prefix + name + ".weight"); };
            if (p > 0) w.query = get("attn_res_query");
            w.ffn_query = get("ffn_res_query"); w.ffn_norm = get("ffn_norm");
            if (p % 6 == 5) {
                w.norm[0] = get("attn_q_inp_norm"); w.norm[1] = get("attn_k_inp_norm"); w.norm[2] = get("attn_v_inp_norm");
            } else {
                w.norm[0] = w.norm[1] = w.norm[2] = get("attn_norm");
            }
            w.qclip = get("attn_q_clip"); w.rclip = get("attn_rel_clip"); w.bias = get("attn_rel_bias");
            w.kconv = get("attn_k_conv"); w.vconv = get("attn_v_conv");
            w.aconv = get("attn_post_conv"); w.fconv = get("ffn_post_conv");
            if (p >= 6 && p < 18) {
                // Deferred F32 controllers (load_weights) stay null here; pack_layer_controls allocates them.
                auto ctl = [&](const std::string &name) -> const void* {
                    const auto it = weights.find(w.prefix + name + ".weight");
                    return it == weights.end() ? nullptr : it->second;
                };
                for (int j = 0; j < 4; ++j) {
                    const std::string name(controller_stem(per_block, j));
                    w.down[j] = ctl(name+"down"); w.gain[j] = ctl(name+"gain"); w.forget[j] = ctl(name+"forget");
                }
            }
        }
    }

    // ---- Prefix state (inkling2_cache.hpp): this rank's part of the one-card layout ----
    // Convolution states of every application (conv_stride floats each): a split application holds only its KV heads'
    // channels, K channel c at 3 c and V at 3 (kd + c) (kd = this rank's KV width), the post-convolutions at
    // 6 kv_width as one card. whole: this rank also gives / takes the parts every rank holds alike.
    void conv_to_canonical(const float* local, float* canon, bool whole) const {
        for (int il = 0; il < applications; ++il) {
            const float* src = local + size_t(il) * conv_stride;
            float* dst = canon + size_t(il) * conv_stride;
            if (!split_layer[size_t(physical_of(il))]) {
                if (whole) std::copy_n(src, conv_stride, dst);
                continue;
            }
            const size_t kd = size_t(nkv) * head_width, k0 = size_t(kvh0) * head_width;
            std::copy_n(src, 3 * kd, dst + 3 * k0);
            std::copy_n(src + 3 * kd, 3 * kd, dst + 3 * (kv_width + k0));
            if (whole) std::copy_n(src + 6 * kv_width, conv_stride - 6 * kv_width, dst + 6 * kv_width);
        }
    }
    void conv_from_canonical(const float* canon, float* local) const {
        std::fill_n(local, conv_all, 0.0f);
        for (int il = 0; il < applications; ++il) {
            const float* src = canon + size_t(il) * conv_stride;
            float* dst = local + size_t(il) * conv_stride;
            if (!split_layer[size_t(physical_of(il))]) {
                std::copy_n(src, conv_stride, dst);
                continue;
            }
            const size_t kd = size_t(nkv) * head_width, k0 = size_t(kvh0) * head_width;
            std::copy_n(src + 3 * k0, 3 * kd, dst);
            std::copy_n(src + 3 * (kv_width + k0), 3 * kd, dst + 3 * kd);
            std::copy_n(src + 6 * kv_width, conv_stride - 6 * kv_width, dst + 6 * kv_width);
        }
    }
    // FP16 halfs of bs.loop_messages (free between steps): the staging rows of a transposed value cache.
    size_t state_scratch_halfs() const { return size_t(4) * size_t(batch) * block_width * 2; }
    // Positions per host transfer piece of kv_rows / kv_load: the host scratch `part` is at most this many rows.
    static constexpr int state_piece = 4096;
    // #191: readable SWA snapshot tail (1,040 rows) covering WinTileK's 16-aligned jb0 = (pos0 - win + 1) & ~15 (<= 1,038 prior rows).
    static constexpr int swa_snapshot_tail = window + 16;
    static bool group_v_state_waits_enabled() noexcept {
        return env_int("B70_INK_GROUP_V_STATE_WAITS", 1) != 0;
    }
    // Split heads reuse a single piece for K and V. Whole rows go directly to the state.
    size_t kv_part_halfs(int il, int n) const {
        if (!split_layer[size_t(physical_of(il))] || nkv == kv_heads) return 0;
        return size_t(std::min(n, state_piece)) * size_t(nkv * head_width);
    }
    // Positions [p0, p0 + n) of application il's caches as one-card rows [n][kv_width] (this rank's columns of them),
    // in pieces of state_piece positions. The caller reserves part before the first device copy.
    void kv_rows(int il, int p0, int n, uint16_t* krows, uint16_t* vrows, PageAlignedBuffer<uint16_t>& part) {
        const auto& h = history[size_t(il)];
        const bool split = split_layer[size_t(physical_of(il))];
        const int kd = (split ? nkv : kv_heads) * head_width, c0 = split ? kvh0 * head_width : 0;
        auto& q = dc.q;
        auto* scratch = reinterpret_cast<uint16_t*>(bs.loop_messages);
        if (part.count < kv_part_halfs(il, n)) throw std::logic_error("Inkling state: short KV transfer scratch");
        ink_state::DrainOnThrow drain(q);   // after part: an unwinding copy finishes before part can be freed
        for (int f0 = 0; f0 < n; f0 += state_piece) {
            const int pn = std::min(state_piece, n - f0);
            const int chunk = int(std::min<size_t>(state_scratch_halfs() / size_t(kd), size_t(pn)));
            for (int pass = 0; pass < 2; ++pass) {
                uint16_t* rows = (pass ? vrows : krows) + size_t(f0) * kv_width;
                uint16_t* dst = kd == kv_width ? rows : part.data();
                if (pass == 0 && paged_history(il)) {
                    for (int f = 0; f < pn; f += chunk) {
                        const size_t cells = size_t(std::min(chunk, pn - f)) * size_t(kd);
                        copy_kv_rows(reinterpret_cast<const uint16_t*>(h.key) + size_t(p0 + f0 + f) * kd,
                                     scratch, 1, cells, cells, cells);
                        ink_state::copy_wait(q, dst + size_t(f) * kd, scratch, cells * sizeof(uint16_t));
                    }
                } else if (pass == 0) {
                    ink_state::slot_runs(p0 + f0, int64_t(p0) + f0 + pn, h.mask, [&](int64_t sl, int64_t first, int64_t cnt) {
                        ink_state::copy_wait(q, dst + size_t(first) * size_t(kd),
                                             reinterpret_cast<const uint16_t*>(h.key) + size_t(sl) * size_t(kd),
                                             size_t(cnt) * size_t(kd) * sizeof(uint16_t));
                    });
                } else {
                    for (int f = 0; f < pn; f += chunk) {
                        const int c = std::min(chunk, pn - f);
                        if (group_v_state_waits_enabled() && q.is_in_order()) {
                            ink_state::value_rows_copy_wait(q, reinterpret_cast<const uint16_t*>(h.value), kd,
                                                            h.stride, h.mask, p0 + f0 + f, c, scratch,
                                                            dst + size_t(f) * size_t(kd));
                        } else {
                            ink_state::value_rows(q, reinterpret_cast<const uint16_t*>(h.value), kd, h.stride, h.mask,
                                                  p0 + f0 + f, c, scratch);
                            ink_state::copy_wait(q, dst + size_t(f) * size_t(kd), scratch, size_t(c) * size_t(kd) * sizeof(uint16_t));
                        }
                    }
                }
                if (dst != rows)
                    for (int p = 0; p < pn; ++p)
                        std::copy_n(part.data() + size_t(p) * size_t(kd), kd, rows + size_t(p) * kv_width + size_t(c0));
            }
        }
    }
    // The inverse: one-card rows [n][kv_width] of positions [p0, p0 + n) into application il's caches.
    void kv_load(int il, int p0, int n, const uint16_t* krows, const uint16_t* vrows, PageAlignedBuffer<uint16_t>& part) {
        const auto& h = history[size_t(il)];
        const bool split = split_layer[size_t(physical_of(il))];
        const int kd = (split ? nkv : kv_heads) * head_width, c0 = split ? kvh0 * head_width : 0;
        auto& q = dc.q;
        auto* scratch = reinterpret_cast<uint16_t*>(bs.loop_messages);
        if (kd != kv_width && part.count < size_t(std::min(n, state_piece)) * size_t(kd))
            part.resize(size_t(std::min(n, state_piece)) * size_t(kd));
        ink_state::DrainOnThrow drain(q);   // after part
        for (int f0 = 0; f0 < n; f0 += state_piece) {
            const int pn = std::min(state_piece, n - f0);
            const int chunk = int(std::min<size_t>(state_scratch_halfs() / size_t(kd), size_t(pn)));
            for (int pass = 0; pass < 2; ++pass) {
                const uint16_t* rows = (pass ? vrows : krows) + size_t(f0) * kv_width;
                const uint16_t* src = rows;
                if (kd != kv_width) {
                    for (int p = 0; p < pn; ++p)
                        std::copy_n(rows + size_t(p) * kv_width + size_t(c0), kd, part.data() + size_t(p) * size_t(kd));
                    src = part.data();
                }
                if (pass == 0 && paged_history(il)) {
                    for (int f = 0; f < pn; f += chunk) {
                        const size_t cells = size_t(std::min(chunk, pn - f)) * size_t(kd);
                        ink_state::copy_wait(q, scratch, src + size_t(f) * kd, cells * sizeof(uint16_t));
                        copy_kv_rows(scratch, reinterpret_cast<uint16_t*>(h.key) + size_t(p0 + f0 + f) * kd,
                                     1, cells, cells, cells);
                    }
                } else if (pass == 0) {
                    ink_state::slot_runs(p0 + f0, int64_t(p0) + f0 + pn, h.mask, [&](int64_t sl, int64_t first, int64_t cnt) {
                        ink_state::copy_wait(q, reinterpret_cast<uint16_t*>(h.key) + size_t(sl) * size_t(kd),
                                             src + size_t(first) * size_t(kd), size_t(cnt) * size_t(kd) * sizeof(uint16_t));
                    });
                } else {
                    for (int f = 0; f < pn; f += chunk) {
                        const int c = std::min(chunk, pn - f);
                        if (group_v_state_waits_enabled() && q.is_in_order()) {
                            ink_state::copy_value_scatter_wait(q, src + size_t(f) * size_t(kd), scratch, kd,
                                                               h.stride, h.mask, p0 + f0 + f, c,
                                                               reinterpret_cast<uint16_t*>(h.value));
                        } else {
                            ink_state::copy_wait(q, scratch, src + size_t(f) * size_t(kd), size_t(c) * size_t(kd) * sizeof(uint16_t));
                            ink_state::value_scatter(q, scratch, kd, h.stride, h.mask, p0 + f0 + f, c,
                                                     reinterpret_cast<uint16_t*>(h.value));
                        }
                    }
                }
            }
        }
    }

    void reset_blocks() {
        // Every callback clears the read side. The next visit overwrites the
        // other side completely; each cache position is written before use.
        queue().memset(bs.conv[0], 0, applications * conv_stride * sizeof(float));
        block_parity = 0;
    }

    // One decode step reuses each six-layer boundary in many later mixes.
    // Keep the same normalized scores as the live mix kernel, indexed by
    // the physical query and the boundary's scratch slot in this step.
    std::unordered_map<const float*, int> mix_query_index;
    std::array<const float*,9> saved_boundaries{};
    size_t num_saved = 0;
    int query_count = 0;
    const float** decode_queries = nullptr;
    float *decode_inv = nullptr, *decode_scores = nullptr;

    void init_mix_tables() {
        std::vector<const float*> queries;
        auto add = [&](const float* query, int rows) {
            if (!query) return;
            mix_query_index.emplace(query, int(queries.size()));
            for (int i = 0; i < rows; ++i) queries.push_back(query + size_t(i) * width);
        };
        for (int p = 0; p < 24; ++p) {
            add(visit_weights[p].query, p % 6 == 5 ? 3 : 1);
            add(visit_weights[p].ffn_query, 1);
        }
        add(final_query, 1);
        query_count = int(queries.size());
        decode_queries = alloc<const float*>(queries.size());
        decode_inv = alloc<float>(saved_boundaries.size()*batch);
        decode_scores = alloc<float>(saved_boundaries.size() * queries.size() * batch);
        queue().memcpy(decode_queries, queries.data(), queries.size() * sizeof(const float*));
        queue().wait_and_throw();
    }

    using BlockList = std::vector<const float*>;
    depth_mix::MixArgs block_mix_args(const BlockList &saved, const float *current, const float *query,
                                      int queries, int m) {
        if (saved.size() >= depth_mix::MIX_MAX) throw std::logic_error("Inkling residual bank overflow");
        depth_mix::MixArgs mix{};
        mix.n = block_width; mix.ntok = m; mix.nq = queries; mix.ns = static_cast<int>(saved.size()) + 1;
        // Scores and FP32 softmax accumulation both follow newest block first.
        std::reverse_copy(saved.begin(), saved.end(), mix.st);
        mix.st[saved.size()] = current;
        mix.query = query; mix.eps = norm_epsilon;
        if (!saved.empty() && mix_query_index.contains(query)) {
            mix.tinv = decode_inv; mix.tsc = decode_scores; mix.T = batch;
            mix.NQA = query_count; mix.qi0 = mix_query_index.at(query);
            for (size_t i = 0; i < saved.size(); ++i) {
                const auto* ptr = mix.st[i];
                const auto end = saved_boundaries.begin() + num_saved;
                auto it = std::find(saved_boundaries.begin(), end, ptr);
                mix.slot[i] = int(it - saved_boundaries.begin());
                if (it != end) continue;
                if (num_saved == saved_boundaries.size()) throw std::logic_error("Inkling boundary table capacity");
                depth_mix::MixArgs save{};
                save.ntok = m; save.n = width; save.ns = 1; save.nq = 0; save.st[0] = ptr;
                save.T = batch; save.tinv = decode_inv; save.tsc = decode_scores; save.NQA = query_count;
                save.qall = decode_queries; save.save_slot = int(num_saved);
                depth_mix::launch_mix(queue(), save, ::b70::prof_emit);
                saved_boundaries[num_saved++] = ptr;
            }
        }
        return mix;
    }
    void block_mix(const BlockList &saved, const float *cur, const float *query, int queries,
                   int m, float *out) {
        auto mix = block_mix_args(saved, cur, query, queries, m);
        for (int j = 0; j < queries; ++j) mix.out[j] = out + size_t(j) * m * block_width;
        depth_mix::launch_mix(queue(), mix, ::b70::prof_emit);
    }

    void prepare_decode_messages(const BlockList &bank, const float *last, int m) {
        if (bank.size()!=1) throw std::logic_error("Inkling previous-pass bank geometry");
        const auto end = saved_boundaries.begin() + num_saved;
        const auto it = std::find(saved_boundaries.begin(), end, bank[0]);
        const float *inv_a = it != end ? decode_inv + size_t(it - saved_boundaries.begin()) * batch : nullptr;
        ScopedProfSink sink(profile(m), "feedback_msg");
        feedback_mix.launch(queue(), bank[0], last, loop_query, loop_kv_query, inv_a,
                            bs.loop_messages, bs.decode_messages, m);
    }

    void attention_inputs(const BlockList &saved, const VisitWeights &w, const float *cur,
                          bool full, const float *messages, int il, int m, const float *(&inputs)[3]) {
        const size_t cells = size_t(m) * block_width;
        const int queries = full ? 3 : 1;
        const bool feedback = messages != nullptr;
        for (int j = 0; j < 3; ++j)
            inputs[j] = bs.normalized + size_t(full || feedback ? j : 0) * cells;
        if (w.query && !feedback) {
            auto mix = block_mix_args(saved, cur, w.query, queries, m);
            mix.norm = true;
            for (int j = 0; j < queries; ++j) {
                mix.y[j] = bs.normalized + size_t(j) * cells;
                mix.norm_w[j] = w.norm[j];
                if (m == 1) { mix.ps = cells; mix.parts[j] = bs.proj_parts + 3 * j * cells; }
            }
            depth_mix::launch_mix(queue(), mix, ::b70::prof_emit);
            return;
        }
        depth_mix::NormArgs norm{};
        norm.n = block_width; norm.nrows = m; norm.eps = norm_epsilon;
        norm.nj = feedback ? 3 : queries;
        if (feedback) {
            block_mix(saved, cur, w.query, queries, m, bs.mixed);
            depth_mix::CtlArgs ctl{};
            ctl.n = block_width; ctl.ntok = m; ctl.nm = 3; ctl.half = w.packed_control; ctl.z = bs.z;
            // loop_res_query gives attention and MLP messages; loop_kv_res_query gives K and V.
            constexpr int message_index[] = {0, 2, 3};
            for (int j = 0; j < 3; ++j) {
                ctl.cur[j] = bs.mixed + size_t(full ? j : 0) * cells;
                ctl.msg[j] = messages + size_t(message_index[j]) * cells;
                ctl.down[j] = w.down[j]; ctl.gain[j] = w.gain[j]; ctl.forget[j] = w.forget[j];
                ctl.y[j] = bs.controlled + size_t(j) * cells;
            }
            { ScopedProfSink control(profile(m), "feedback_control"); depth_mix::launch_control(queue(), ctl, ::b70::prof_emit); }
            if (dumping()) dump_tensor("loop_q_inp-" + std::to_string(il), bs.controlled, block_width, m);
        }
        for (int j = 0; j < norm.nj; ++j) {
            const float *x = feedback ? bs.controlled + size_t(j) * cells : cur;
            norm.j[j] = {x, block_width, w.norm[j], bs.normalized + size_t(j) * cells, block_width};
            if (m == 1) { norm.j[j].ps = cells; norm.j[j].parts = bs.proj_parts + 3 * j * cells; }
        }
        ScopedProfSink sink(profile(m), "rmsnorm");
        depth_mix::launch_rmsnorm(queue(), norm, ::b70::prof_emit);
    }

    bool project_verify_esimd(const inkling_ops::ProjectionList& jobs, int m, int cols,
                              const float* const (&inputs)[3]) {
        if (!verify_dense_esimd || m < 2 || m > verify_max || !inkling_ops::pe_projection_supported(jobs, m, cols))
            return false;
        namespace pe = inkling_ops::dense_detail;
        if (inputs[0] == inputs[1])
            pe::split_projection_pe(queue(), inputs[0], bs.proj_parts, bs.proj_parts_elems, m, cols);
        else
            pe::split_projection_pe_inputs(queue(), inputs, bs.proj_parts, pe::pe_part_cells(m, cols),
                                           bs.proj_parts_elems, m, cols);
        inkling_ops::project_attention_pe(queue(), jobs, m, cols);
        return true;
    }

    bool attention_product(int il, int m, int pos, const VisitWeights &w, const float *const (&inputs)[3],
                           const float *residual, bool boundary) {
        const bool full = il % 6 == 5;
        // Head split (split_layer): this rank's query heads [h0, h0 + lnh) and KV heads [k0, k0 + lnkv) only.
        const bool hs = split_layer[size_t(physical_of(il))];
        const int lnh = hs ? nh : query_heads, lnkv = hs ? nkv : kv_heads, h0 = hs ? head0 : 0, k0 = hs ? kvh0 : 0;
        auto &q = queue();
        {
            ScopedProfSink projections(profile(m), "qkv_proj");
            const size_t cells = size_t(m) * block_width;
            const size_t stride = m == 1 ? 3 * cells : inkling_ops::projection_part_cells(m, block_width);
            inkling_ops::ProjectionList jobs{};
            auto add = [&](const char* key, int j, float* dst) {
                const auto name = w.prefix + key + ".weight";
                const auto& t = gg.require(name);
                const int rows = local_rows(name, t);
                const int plane = inputs[j] == inputs[0] ? 0 : j;
                const auto addr = weights.at(name);
                if (auto it = scalar_layout.find(addr); it != scalar_layout.end()) {
                    ScopedProfSink scalar(profile(m), "scalar_attn_proj");
                    inkling_ops::packed_scalar(q,addr,it->second,rows,block_width,inputs[j],m,dst,expert_hidden);
                    return;
                }
                if (!official_layout) {
                    inkling_ops::dense(q, t.type, addr, rows, block_width, inputs[j], m, dst, general_lut);
                    return;
                }
                const auto it = expanded.find(addr);
                jobs.jobs[jobs.n++] = {addr, inputs[j], bs.proj_parts + plane * stride, dst, t.type,
                                       rows, it == expanded.end() ? nullptr : it->second};
                if (m <= compact_rows_max) {   // one-row steps, checks and 9..32-row steps read the compact operands
                    const auto compact=compact_projections.find(addr);
                    if (compact!=compact_projections.end()) jobs.jobs[jobs.n-1].compact=compact->second;
                }
            };
            add("attn_q", 0, bs.q); add("attn_k", 1, bs.k); add("attn_v", 2, bs.v);
            add("attn_gate", 0, bs.gate); add("attn_rel", 0, bs.r); add("attn_sink_proj", 0, bs.sink);
            if (full) { add("attn_k_conv_proj", 1, bs.kdyn); add("attn_v_conv_proj", 2, bs.vdyn); }
            // Prompt steps and checks (2..verify_max rows) read split input planes.
            if (!project_verify_esimd(jobs, m, block_width, inputs)) {
                const bool split = jobs.n && m > 1 && (m <= verify_max || needs_parts(jobs, m));
                if (split) {
                    if (inputs[0] == inputs[1]) inkling_ops::split_projection_input(q, inputs[0], bs.proj_parts, m, block_width);
                    else inkling_ops::split_projection_inputs(q, inputs, bs.proj_parts, stride, m, block_width);
                }
                inkling_ops::project_attention(q, jobs, m, block_width, {}, split && m <= verify_max);
            }
        }
        auto &h = history[il];
        swa_relpe::PrepArgs prep{};
        prep.ntok = m; prep.pos0 = pos; prep.nh = lnh; prep.nkvh = lnkv; prep.ext = window;
        prep.full = full; prep.tau = bs.tau + pos; prep.Q = bs.q; prep.q_clip = w.qclip + size_t(h0) * head_width;
        prep.qk_clip = std::sqrt(512.0f);
        prep.Kr = bs.k; prep.Vr = bs.v; prep.dynK = bs.kdyn; prep.dynV = bs.vdyn;
        prep.k_conv = w.kconv + size_t(k0) * head_width * 4; prep.v_conv = w.vconv + size_t(k0) * head_width * 4;
        prep.kv_scale = 1.0f / std::sqrt(full ? 9.0f : 5.0f);
        prep.eps = norm_epsilon; prep.st_in = bs.conv[block_parity] + size_t(il) * conv_stride;
        prep.st_out = bs.conv[block_parity^1] + size_t(il) * conv_stride;
        if (keep_states) { prep.st_tok = conv_tok + size_t(il) * conv_stride; prep.sst = conv_all; }
        prep.Kx = dumping() ? bs.kx : nullptr; prep.Vx = dumping() ? bs.vx : nullptr;
        prep.Kc = h.key; prep.Vc = h.value; prep.vld = h.stride; prep.km = h.mask;
        prep.R = bs.r; prep.Rc = bs.rc; prep.rel_clip = w.rclip + size_t(h0) * rel_width; prep.rel_clip_thr = 8.0f;
        prep.rel_bias = w.bias; prep.tab = m < 16 ? bs.table : nullptr; prep.tab_live = std::min(window,pos+m);
        ScopedProfSink sink(profile(m), "attention");
        {
            ScopedProfSink prep_sink(profile(m), "attn_prep");
            swa_relpe::launch_prep(queue(), prep);
        }
        if (dumping() && !hs) {   // (a split layer holds a slice of the heads: these per-head rows are not dumped)
            const std::string suffix = dumping() ? "-" + std::to_string(il) : std::string{};
            dump_tensor("Qcur"+suffix, bs.q, head_width, query_heads, m);
            dump_tensor("Kcur"+suffix, bs.kx, head_width, kv_heads, m);
            dump_tensor("Vcur"+suffix, bs.vx, head_width, kv_heads, m);
            dump_tensor("Rcur"+suffix, bs.rc, rel_width, query_heads, m);
        }
        swa_relpe::AttnArgs attn{};
        attn.ntok = m; attn.pos0 = pos; attn.nh = lnh; attn.nkvh = lnkv;
        attn.win = full ? 0 : window; attn.ext = window; attn.scale = 1.0f / std::sqrt(float(head_width));
        attn.Q = bs.q; attn.K = h.key; attn.Vt = h.value; attn.vld = h.stride; attn.km = h.mask;
        attn.tab = prep.tab; attn.Rc = bs.rc; attn.rel_bias = w.bias;
        attn.sink = bs.sink; attn.gate = bs.gate; attn.out = bs.att;
        if (full) swa_relpe::launch_attn_full<3>(queue(), attn, attn_workspace);
        else swa_relpe::launch_attn_window<3>(queue(), attn, attn_workspace);
        ScopedProfSink output(profile(m), "wo_proj");
        const auto key = w.prefix + "attn_output.weight";
        if (hs) {
            // Fold all twelve segments in one-card order, either replicated or by column or token owner.
            // Fused steps also update this application's convolution history on every rank.
            inkling_ops::ProjectionTail tail{};
            if (m == 1) {
                const size_t off = size_t(il) * conv_stride + size_t(2 * kv_width) * 3;
                tail.w = w.aconv; tail.in = bs.conv[block_parity] + off; tail.state = bs.conv[block_parity ^ 1] + off;
                tail.scale = 1.0f / std::sqrt(5.0f);
                tail.y = boundary || dumping() ? bs.attn_out : nullptr;
                if (!boundary) { tail.residual = residual; tail.out = bs.ffn_in; }
            }
            const float* src[ink_p2p::max_ranks]{};
            if (!exact_sums) {
                // Partial sums (INK_TP_EXACT=0, lossy, beside the partial MoE sums): this rank's segments added
                // locally into one row per token, then the ranks' rows joined in the fixed tree (ink_p2p::wo_partial /
                // wo_reduce): 1 exchanged row per token instead of wo_segs.
                ink_p2p::wo_partial(q, reinterpret_cast<const uint32_t*>(weights.at(key)), bs.att, bs.proj_parts,
                                    partial_rows(m), m, wo_segs);
                exchange(m, m, src, [&] { ink_p2p::wo_reduce(q, world, src, m, bs.projected, m == 1 ? &tail : nullptr); });
                return m == 1;
            }
            const int rows = wo_segs * m;
            // Host staging gathers equal row counts. Direct peers share phase bases and can read
            // rank zero's prefix there while the rendezvous shape stays identical on every rank.
            const bool prefold = peers && wo_r0_prefold && (world == 2 || world == 4);
            const auto *weight = reinterpret_cast<const uint32_t*>(weights.at(key));
            if (prefold && rank == 0)
                ink_p2p::wo_partial(q, weight, bs.att, bs.proj_parts, partial_rows(rows), m, wo_segs);
            else
                ink_p2p::wo_segments(q, weight, bs.att, bs.proj_parts, partial_rows(rows), m, wo_segs);
            if (col_wo_fold(m)) {
                const int ph = phase;
                const size_t done_at = size_t(wo_segs) * size_t(batch) * width;
                float *done_local = const_cast<float*>(peers->src(rank, rank, ph)) + done_at;
                exchange(m, rows, src, [&] {
                    ink_p2p::wo_fold_col_split(q, world, src, m, done_local, prefold, rank);
                });
                // Publish compact slices in the consumed phase. Only exchange advances phase.
                const float *src_done[ink_p2p::max_ranks]{};
                for (int k = 0; k < world; ++k) src_done[k] = peers->src(rank, k, ph) + done_at;
                ScopedProfSink sink(profile(m), "tp_exchange");
                peers->gpu_barrier(dc.q, rank, mailbox_seq);
                static const bool col_tail_on = env_flag("B70_INK_TP_COL_WO_TAIL", true);
                const bool use_tail = m == 1 && col_tail_on && tail.w != nullptr;
                ink_p2p::gather_wo_cols(q, world, src_done, m, use_tail ? nullptr : bs.projected,
                                        use_tail ? &tail : nullptr);
                return use_tail;
            } else if (split_wo_fold(m)) {
                const int ph = phase;
                const size_t done_at = size_t(wo_segs) * size_t(batch) * width;
                float *done_local = const_cast<float*>(peers->src(rank, rank, ph)) + done_at;
                exchange(m, rows, src, [&] {
                    ink_p2p::wo_fold_split(q, world, src, m, done_local, prefold, rank);
                });
                // Publish finished rows without advancing again. The next sharded_moe writes ph ^ 1.
                // Its rendezvous follows every in-order gather, so no rank can reuse ph too soon.
                const float *src_done[ink_p2p::max_ranks]{};
                for (int k = 0; k < world; ++k) src_done[k] = peers->src(rank, k, ph) + done_at;
                ScopedProfSink sink(profile(m), "tp_exchange");
                peers->gpu_barrier(dc.q, rank, mailbox_seq);
                ink_p2p::gather_wo_rows(q, world, src_done, m, bs.projected);
                return false;
            }
            const bool fuse = fuse_verify_conv(m);
            exchange(m, rows, src, [&] {
                if (fuse) {
                    const auto conv = verify_tail(il, 2 * kv_width, w.aconv, boundary ? bs.attn_out : nullptr,
                                                  boundary ? nullptr : residual, boundary ? nullptr : bs.ffn_in);
                    ink_p2p::wo_fold_conv(q, world, src, m, conv, prefold);
                } else {
                    ink_p2p::wo_fold(q, world, src, m, bs.projected, m == 1 ? &tail : nullptr, prefold);
                }
            });
            return m == 1 || fuse;
        }
        const auto& t = gg.require(key);
        inkling_ops::ProjectionList jobs{};
        const auto addr = weights.at(key);
        if (auto it = scalar_layout.find(addr); it != scalar_layout.end()) {
            inkling_ops::packed_scalar(q,addr,it->second,block_width,query_width,bs.att,m,bs.projected,expert_hidden);
            return false;
        }
        if (!official_layout) {
            inkling_ops::dense(q, t.type, addr, block_width, query_width, bs.att, m, bs.projected, general_lut);
            return false;
        }
        const auto it = expanded.find(addr);
        jobs.jobs[jobs.n++] = {addr,bs.att,bs.proj_parts,bs.projected,t.type,block_width,
                               it == expanded.end() ? nullptr : it->second};
        inkling_ops::ProjectionTail tail{};
        if (m > 1 && m <= compact_rows_max) {
            const auto compact=compact_projections.find(addr);
            if (compact!=compact_projections.end()) jobs.jobs[0].compact=compact->second;
            if (project_verify_esimd(jobs, m, query_width, {bs.att, bs.att, bs.att})) return false;
        }
        const bool split = m > 1 && (m <= verify_max || needs_parts(jobs, m));
        if (split) inkling_ops::split_projection_input(q, bs.att, bs.proj_parts, m, query_width);
        if (m==1 && t.type==GGML_Q8_0) {
            const auto compact=compact_projections.find(addr);
            if (compact!=compact_projections.end()) {
                jobs.jobs[0].compact=compact->second;
                const size_t off=size_t(il)*conv_stride+size_t(2*kv_width)*3;
                tail.w=w.aconv; tail.in=bs.conv[block_parity]+off; tail.state=bs.conv[block_parity^1]+off;
                tail.scale=1.0f/std::sqrt(5.0f);
                tail.y=boundary || dumping() ? bs.attn_out : nullptr;
                if (!boundary) { tail.residual=residual; tail.out=bs.ffn_in; }
            }
        }
        inkling_ops::project_attention(q,jobs,m,query_width,tail,split && m <= verify_max);
        return tail.w!=nullptr;
    }

    // A prompt step (m > verify_max) reads split input planes; so does a check with a job lacking a compact operand.
    static bool needs_parts(const inkling_ops::ProjectionList &jobs, int m) {
        if (m > verify_max) return true;
        for (int i = 0; i < jobs.n; ++i)
            if (!jobs.jobs[i].compact && jobs.jobs[i].type != GGML_BF16) return true;
        return false;
    }

    bool fuse_verify_conv(int m) const {
        static const bool enabled = env_flag("B70_INK_FUSE_VERIFY_CONV", false);
        return enabled && m >= 2 && m <= verify_max && !dump_requested;
    }

    // st_off is in channels within a visit. Snapshot rows span every visit,
    // including both passes over the same physical layer.
    inkling_ops::VerifyConvTail verify_tail(int il, int state_offset, const float *weights,
                                           float *y, const float *residual, float *out) const {
        inkling_ops::VerifyConvTail tail{};
        const size_t base = size_t(il) * conv_stride;
        tail.st_in = bs.conv[block_parity] + base;
        tail.st_out = bs.conv[block_parity ^ 1] + base;
        if (keep_states) { tail.st_tok = conv_tok + base; tail.sst = conv_all; }
        tail.st_off = state_offset; tail.stride = block_width; tail.scale = 1.0f / std::sqrt(5.0f);
        tail.w = weights; tail.y = y; tail.res = residual; tail.out = out;
        return tail;
    }

    void block_convolution(int il, int m, int state_offset, const float *weights, const float *x,
                           float *convolved, const float *residual, float *out) {
        swa_relpe::ConvResArgs conv{};
        conv.ntok = m; conv.C = block_width; conv.scale = 1.0f / std::sqrt(5.0f);
        conv.st_in = bs.conv[block_parity] + size_t(il) * conv_stride;
        conv.st_out = bs.conv[block_parity^1] + size_t(il) * conv_stride;
        if (keep_states) { conv.st_tok = conv_tok + size_t(il) * conv_stride; conv.sst = conv_all; }
        conv.st_off = state_offset; conv.w = weights; conv.x = x; conv.y = convolved; conv.res = residual; conv.out = out;
        ScopedProfSink sink(profile(m), "convolution");
        swa_relpe::launch_conv_residual(queue(), conv);
    }

    float *forward_blocks(float *embedding, int m, int pos, bool capture_taps) {
        const size_t cells = size_t(m) * block_width;
        num_saved = 0;
        const bool batch_messages = m <= feedback_mix.max_rows;
        BlockList saved, prelude, bank;
        const float *cur = embedding, *prelude_cur = nullptr, *bank_last = nullptr;
        for (int il = 0; il < applications; ++il) {
            const int p = il < 6 ? il : il < 42 ? 6 + (il - 6) % 12 : il - 24;
            const auto &w = visit_weights[p];
            const bool feedback = il >= 18 && il < 42;
            if (il == 6) { prelude = saved; prelude_cur = cur; }
            if (il == 18 || il == 30) {
                // Drop the copy of the prelude endpoint at the first core boundary.
                bank.assign(saved.begin() + prelude.size() + 1, saved.end());
                bank_last = cur; saved = prelude; cur = prelude_cur;
                if (batch_messages) prepare_decode_messages(bank, bank_last, m);
            }
            const float *messages = nullptr;
            if (feedback && batch_messages) {
                messages = bs.decode_messages + size_t((p-6)*4) * cells;
            } else if (feedback) {
                messages = bs.loop_messages;
                const size_t row = size_t(2 * (p - 6)) * block_width;
                ScopedProfSink sink(profile(m), "feedback_msg");
                block_mix(bank, bank_last, loop_query + row, 2, m, bs.loop_messages);
                block_mix(bank, bank_last, loop_kv_query + row, 2, m, bs.loop_messages + 2 * cells);
            }
            if (capture_taps && taps && (il == 5 || il == 23 || il == 41)) tap(cur, m, il / 18);
            const float *inputs[3]{};
            attention_inputs(saved, w, cur, il % 6 == 5, messages, il, m, inputs);
            const bool boundary = p % 6 == 0;
            const bool fused = attention_product(il, m, pos, w, inputs, cur, boundary);
            if (!fused) block_convolution(il, m, 2 * kv_width, w.aconv, bs.projected, boundary || dumping() ? bs.attn_out : nullptr,
                              boundary ? nullptr : cur, boundary ? nullptr : bs.ffn_in);
            const float *ffn_input = boundary ? bs.attn_out : bs.ffn_in;
            if (boundary) saved.push_back(cur);
            const std::string suffix = dumping() ? "-" + std::to_string(il) : std::string{};
            if (dumping()) {
                if (!boundary) dump_tensor("attn_out"+suffix, bs.attn_out, block_width, m);
                dump_tensor("ffn_inp"+suffix, ffn_input, block_width, m);
            }
            auto mix = block_mix_args(saved, ffn_input, w.ffn_query, 1, m);
            if (feedback) {
                mix.out[0] = bs.mixed;
                depth_mix::launch_mix(queue(), mix, ::b70::prof_emit);
                depth_mix::CtlArgs ctl{};
                ctl.n = block_width; ctl.ntok = m; ctl.half = w.packed_control; ctl.z = bs.z;
                ctl.cur[0] = bs.mixed; ctl.msg[0] = messages + cells; ctl.y[0] = bs.controlled;
                ctl.down[0] = w.down[3]; ctl.gain[0] = w.gain[3]; ctl.forget[0] = w.forget[3];
                { ScopedProfSink control(profile(m), "feedback_control"); depth_mix::launch_control(queue(), ctl, ::b70::prof_emit); }
                if (dumping()) dump_tensor("loop_ffn_inp"+suffix, bs.controlled, block_width, m);
                depth_mix::NormArgs norm{};
                norm.n = block_width; norm.nrows = m; norm.nj = 1; norm.eps = norm_epsilon;
                norm.j[0] = {bs.controlled, block_width, w.ffn_norm, bs.normalized, block_width};
                if (m == 1 && p < 20 && compact_nv) {
                    norm.j[0].parts = bs.proj_parts; norm.j[0].ps = block_width;
                }
                ScopedProfSink norm_sink(profile(m), "rmsnorm");
                depth_mix::launch_rmsnorm(queue(), norm, ::b70::prof_emit);
            } else {
                mix.norm = true; mix.norm_w[0] = w.ffn_norm; mix.y[0] = bs.normalized;
                if (m == 1 && p < 20 && compact_nv) {
                    mix.parts[0] = bs.proj_parts; mix.ps = block_width;
                }
                depth_mix::launch_mix(queue(), mix, ::b70::prof_emit);
            }
            // Only the endpoint of each group of six is retained by later groups or passes.
            float *next = il % 6 == 5 ? bs.boundary[il / 6] : bs.rolling[il % 2];
            const size_t state = size_t(il)*conv_stride + 3*(2*kv_width+block_width);
            inkling_ops::compact_decode::Convolution tail{
                w.fconv,bs.conv[block_parity]+state,ffn_input,bs.conv[block_parity^1]+state,
                dumping() ? bs.ffn_out : nullptr,next};
            const bool fuse = fuse_verify_conv(m);
            inkling_ops::VerifyConvTail verify{};
            if (fuse) verify = verify_tail(il, 2 * kv_width + block_width, w.fconv, nullptr, ffn_input, next);
            if (!moe(p, bs.normalized, bs.combined, m, tail, fuse ? &verify : nullptr))
                block_convolution(il, m, 2 * kv_width + block_width, w.fconv, bs.combined,
                                  dumping() ? bs.ffn_out : nullptr, ffn_input, next);
            if (dumping()) {
                dump_tensor("ffn_out"+suffix, bs.ffn_out, block_width, m);
                dump_tensor("l_out"+suffix, next, block_width, m);
            }
            cur = next;
        }
        auto mix = block_mix_args(saved, cur, final_query, 1, m);
        mix.norm = true; mix.norm_w[0] = final_norm; mix.y[0] = bs.normalized;
        depth_mix::launch_mix(queue(), mix, ::b70::prof_emit);
        if (dumping()) dump_tensor("result_norm", bs.normalized, block_width, m);
        if (capture_taps && taps) tap(bs.normalized, m, 3);
        block_parity ^= 1;
        return bs.normalized;
    }

    // Construction runs in phases driven by Inkling2Graph so each host layout is prepared once for all ranks.
    Inkling2Rank(GGUFFile& file, DeviceContext& context, int r, int tp, ink2_tp::Collective* collective,
                 int ctx, int max_step, bool dump_owner)
        : gg(file), dc(context), rank(r), world(tp), coll(collective),
          decode_prof(r ? "inkling-decode-r" + std::to_string(r) : std::string("inkling-decode")),
          prefill_prof(r ? "inkling-prefill-r" + std::to_string(r) : std::string("inkling-prefill")),
          verify_prof(r ? "inkling-verify-r" + std::to_string(r) : std::string("inkling-verify")),
          capacity(ctx), batch(std::min(ctx, max_step)) {
        official_layout = is_official_layout(gg);
        bf16_embedding = gg.require("token_embd.weight").type == GGML_BF16;
        head_type = gg.require("output.weight").type;
        if (!dc.dev.has(sycl::aspect::ext_intel_free_memory))
            throw std::runtime_error("Free card memory unavailable (enable ZES_ENABLE_SYSMAN=1)");
        const size_t available = dc.effective_free_mem();
        if (available <= reserve_bytes) throw std::runtime_error("Insufficient free card memory");
        memory_budget = available - reserve_bytes;
        if (const char* dir = std::getenv("INK_DUMP"); dir && *dir) {
            dump_requested = true;
            if (dump_owner) {
                dump_dir = dir;
                dump_index.exceptions(std::ios::badbit | std::ios::failbit);
                dump_index.open(dump_dir / "index.tsv");
                if (const char* only = std::getenv("INK_DUMP_ONLY")) {
                    std::istringstream list(only);
                    for (std::string prefix; std::getline(list, prefix, ',');)
                        if (!prefix.empty()) dump_prefixes.push_back(prefix);
                }
            }
        }
        if (r == 0 && !route_trace_path.empty()) {
            std::ofstream test_open(route_trace_path, std::ios::app);
            if (!test_open) throw std::runtime_error("Inkling route trace: cannot open " + route_trace_path);
        }
        if (world > 1) {
            head_rows = padded_vocab / world;
            head_first = rank * head_rows;
            const char* replicated = std::getenv("INK_TP_REPLICATED");
            // General GGUF expert kernels index the complete expert bank. Replicate the
            // trunk on those ranks and partition the output projection by vocabulary row.
            shard = official_layout && !(replicated && std::string_view(replicated) == "1");
            head_sliced = !official_layout;
            exact_sums = shard && env_flag("INK_TP_EXACT", true);
            if (shard) {
                place = ink_p2p::placement(world, exact_sums);
                place_host = place.table(rank);
                place_mode = place.mode();
                expert_count = place.held();
                head_sliced = rank > 0;   // rank 0 keeps the whole head for the DFlash-2 drafter
                // INK_TP_HOST_EMBED (default 1): the ranks expand their steps' token rows on the host
                // (host_embedding) instead of holding the 470 MiB table (0: every card holds it).
                host_embed = env_flag("INK_TP_HOST_EMBED", true);
                // Attention heads (INK_TP_HEADS): split every layer (default), the full-attention layers only
                // ("full"), or none ("0"). The split output projection reads Q8_0 compact segments: a model with
                // another attn_output type keeps the attention whole on every rank.
                const char* hv = std::getenv("INK_TP_HEADS");
                if (const std::string err = ink_p2p::tp_heads_error(hv); !err.empty()) throw std::invalid_argument(err);
                const std::string_view hm = hv && *hv ? std::string_view(hv) : std::string_view("1");
                bool q8 = true;
                for (int p = 0; p < 24; ++p)
                    q8 = q8 && gg.require("blk." + std::to_string(p) + ".attn_output.weight").type == GGML_Q8_0;
                heads_split = hm != "0" && q8;
                for (int p = 0; p < 24; ++p) split_layer[size_t(p)] = heads_split && (hm == "1" || p % 6 == 5);
                nh = query_heads / world; nkv = kv_heads / world;
                head0 = rank * nh; kvh0 = rank * nkv; wo_segs = 12 / world;
            }
            for (int s = 0; s <= world; ++s) {
                hidden_bounds[s] = size_t(s) * inkling_ops::compact_decode::split_hidden_bytes(world);
                sum_bounds[s] = size_t(s) * inkling_ops::compact_decode::split_sum_bytes(world);
            }
        }
        const char* dpas = std::getenv("INK_NVFP4_DPAS_NONLOSSLESS");
        nvfp4_dpas_on = dpas && std::string_view(dpas) == "1" && official_layout && compact_nv && batch >= min_dpas_m &&
                        (world == 1 || (shard && !exact_sums && place_mode == 0));
    }

    // Buffers after the weights (same order as the one-card graph so its optional operands see the same free memory).
    void init_buffers(int part_blocks = 128) {
        if (!official_layout) {
            general_lut = alloc<iquant_detail::DeviceLut>(1);
            dc.q.memcpy(general_lut, &iquant_detail::host_lut(), sizeof(*general_lut));
            dc.q.wait_and_throw();
        }
        init_moe();
        init_blocks(capacity, batch, part_blocks);
    }
    // Expert-sharded ranks: the placement entries on the card, the step map, and each layer's expert scales in this
    // rank's local order (the shared launchers index them by local id; contiguous ranges give the old gs + lo values).
    void init_placement() {
        place_table = alloc<int32_t>(place_host.size());
        dc.q.memcpy(place_table, place_host.data(), place_host.size() * sizeof(int32_t));
        step_map = alloc<int32_t>(experts_per_layer);
        dc.q.memset(step_map, 0, experts_per_layer * sizeof(int32_t));
        for (int p = 0; p < ink_p2p::moe_layers; ++p) {
            const auto prefix = "blk." + std::to_string(p) + ".ffn_";
            for (auto [name, out] : {std::pair{prefix + "gate_up_exps.scale", &local_gs[size_t(p)]},
                                     std::pair{prefix + "down_exps.scale", &local_ds[size_t(p)]}}) {
                if (!weights.contains(name)) continue;
                const float* whole = weight_f32(name);
                float* mine = alloc<float>(size_t(expert_count));
                for (int e = 0; e < experts_per_layer; ++e)
                    if (const int i = local_index(p, e); i >= 0) dc.q.memcpy(mine + i, whole + e, sizeof(float));
                *out = mine;
            }
        }
        dc.q.wait_and_throw();
    }
    void init_tail_buffers(bool dump_head) {
        reset_blocks();
        init_mix_tables();
        staged_ids.resize(batch);
        if (embd_table) embd_host.resize(size_t(batch) * width);
        input_ids = alloc<int32_t>(batch);
        embedding = alloc<float>(size_t(batch) * width);
        const int logit_rows = dump_head ? batch : std::min(batch, verify_max);
        logits_buf = alloc<float>(size_t(head_rows) * logit_rows);
        conv_tok = alloc<float>(size_t(std::max(1, std::min(batch, verify_max) - 1)) * conv_all);
        // Sized for every head of up to 32 rows (checks: <= verify_max; a dumped prompt chunk: up to batch rows, of
        // which <= 32 use the scratch); a larger head gets nullptr (the scratch-free path, the same sums).
        head_lanes_cap = inkling_ops::head_lanes_capacity(std::max(verify_max, 32), width);
        head_lanes = alloc<float>(head_lanes_cap);
        next_ids = alloc<int32_t>(logit_rows);
        head_part_ids = alloc<int32_t>(size_t(logit_rows) * 64);
        pick_host.resize(2 * verify_max);
        if (world > 1) {
            pick_dev = alloc<int32_t>(2 * verify_max);
            if (split_moe && !shard) split_sums = alloc<float>(width);
        }
        if (shard) {
            local_route_ids = alloc<int32_t>(size_t(batch) * top_k);
            init_placement();
            // Two phases for peer reads, or one region per rank for host staging (sized for the larger, so the
            // exchange can fall back to host staging after a failed peer self-test without reallocating). Peer reads
            // need a pooled buffer (ink_p2p::ExchangePool); without one (B70_TP_P2P=0, another context, or the pool
            // at its bound on this card) the buffer is an ordinary allocation and the exchange uses host staging.
            const size_t part_count = size_t(std::max(2, world)) * part_stride();
            auto& pool = ink_p2p::ExchangePool::get();
            if (ink_p2p::p2p_requested() && dc.ctx == pool.context(dc.dev)) {
                const auto lease = pool.lease(dc.dev, part_count * sizeof(float),
                                              [this](size_t bytes) { return room(bytes); });
                if (lease.ptr) {
                    pooled_partials = lease.ptr;
                    pooled_bytes = lease.bytes;
                    if (lease.fresh) memory_budget -= lease.bytes;   // room() checked it fits the budget
                    partials = static_cast<float*>(lease.ptr);
                }
            }
            if (!partials) partials = alloc<float>(part_count);
            if (exact_sums) nv_ws.y = partials;   // re-pointed at this step's rows by sharded_moe
        }
    }

    // The embedding rows of tokens[0..m) without the table on the card: from the host table's Q8_0 rows, value c =
    // int8 code x half scale of its 32-block (the device lookup's product; 8 x 11 significant bits, so exact in
    // float), copied to embedding. The staging buffer is reused after the step's final wait.
    struct EmbedBF16 : inkling_ops::dense_detail::KernelProperties {
        const uint16_t* table;
        const int32_t* ids;
        float* output;
        void operator()(sycl::nd_item<1> it) const {
            const size_t i = it.get_global_linear_id();
            const uint32_t bits = uint32_t(table[size_t(ids[i / width]) * width + i % width]) << 16;
            output[i] = sycl::bit_cast<float>(bits);
        }
    };

    void host_embedding(const int32_t* tokens, int m) {
        constexpr size_t row_bytes = size_t(width) / 32 * 34;
        for (int i = 0; i < m; ++i) {
            if (tokens[i] >= picture_id0) {
                std::memcpy(embd_host.data() + size_t(i) * width, picture_row(tokens[i]), size_t(width) * sizeof(float));
                continue;
            }
            for (int b = 0; b < width / 32; ++b) {
                const uint8_t* blk = embd_table + size_t(tokens[i]) * row_bytes + size_t(b) * 34;
                const float d = float(sycl::bit_cast<sycl::half>(uint16_t(blk[0] | (blk[1] << 8))));
                float* out = embd_host.data() + size_t(i) * width + size_t(b) * 32;
                for (int c = 0; c < 32; ++c) out[c] = float(int8_t(blk[2 + c])) * d;
            }
        }
        dc.q.memcpy(embedding, embd_host.data(), size_t(m) * width * sizeof(float));
    }

    const float* picture_row(int32_t id) const {
        if (pictures)
            if (const auto it = pictures->find(id); it != pictures->end()) return it->second;
        throw std::out_of_range("Inkling picture row " + std::to_string(id) + " is not loaded");
    }
    // Card table: the lookup ran with 0 in place of each picture id; the picture rows overwrite those rows, run by run
    // (staged in embd_host, which a step reuses only after its final wait).
    void picture_embedding(const int32_t* tokens, int m) {
        if (embd_host.count < size_t(batch) * width) embd_host.resize(size_t(batch) * width);
        for (int i = 0; i < m;) {
            if (tokens[i] < picture_id0) { ++i; continue; }
            int j = i;
            for (; j < m && tokens[j] >= picture_id0; ++j)
                std::memcpy(embd_host.data() + size_t(j) * width, picture_row(tokens[j]), size_t(width) * sizeof(float));
            dc.q.memcpy(embedding + size_t(i) * width, embd_host.data() + size_t(i) * width,
                        size_t(j - i) * width * sizeof(float));
            i = j;
        }
    }

    // One step on this rank: embedding, the 48 applications and (rows > 0) the head over this rank's vocabulary
    // slice. ids_out (one card) receives the arg-max of the last row, or of every row when keep; at TP > 1 the
    // rank's picks go to pick_host instead. before_wait runs on this rank's queue before the final wait.
    void run_step(const int32_t* tokens, int m, int position, int rows, bool keep, int32_t* ids_out,
                  bool capture_taps, const std::function<void()>& before_wait, ProfPhase phase_now) {
        const uint32_t initial_seq = mailbox_seq;
        keep_states = keep;
        struct PhaseScope {   // every profile(m) below files this step's launches under its phase
            ProfPhase& cur;
            const ProfPhase prev;
            PhaseScope(ProfPhase& c, ProfPhase v) : cur(c), prev(std::exchange(c, v)) {}
            ~PhaseScope() { cur = prev; }
        } phase_scope(cur_phase_, phase_now);
        auto* prof = profile(phase_now);
        ScopedProfSink sink(prof, "depth_mix");
        const auto start = prof->on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::copy_n(tokens, m, staged_ids.data());
        bool pics = false;
        for (int i = 0; i < m; ++i)
            if (tokens[i] >= picture_id0) { pics = true; staged_ids[size_t(i)] = 0; }
        dc.q.memcpy(input_ids, staged_ids.data(), size_t(m) * sizeof(*tokens));
        if (embd_table) host_embedding(tokens, m);
        else {
            const auto* table = weights.at("token_embd.weight");
            if (bf16_embedding) {
                prof_emit(dc.q.parallel_for(sycl::nd_range<1>(size_t(m) * width, 256),
                        EmbedBF16{{}, reinterpret_cast<const uint16_t*>(table), input_ids, embedding}));
            } else inkling_ops::embedding_q8(dc.q, table, input_ids, m, width, embedding);
            if (pics) picture_embedding(tokens, m);
        }
        // The token norm, run by run of token rows when pictures are present (each row's norm stands alone).
        for (int i = 0; i < m;) {
            if (tokens[i] >= picture_id0) { ++i; continue; }
            int j = i;
            while (j < m && tokens[j] < picture_id0) ++j;
            float* rows0 = embedding + size_t(i) * width;
            depth_mix::NormArgs a{};
            a.nj = 1; a.nrows = j - i; a.n = width; a.eps = norm_epsilon;
            a.j[0] = {rows0, width, weight_f32("token_embd_norm.weight"), rows0, width};
            ScopedProfSink norm_sink(prof, "rmsnorm");
            depth_mix::launch_rmsnorm(dc.q, a, ::b70::prof_emit);
            i = j;
        }
        float* final = forward_blocks(embedding, m, position, capture_taps);
        keep_states = false;
        const int id_count = rows ? (keep ? rows : 1) : 0;
        if (rows) {
            ScopedProfSink head(prof, "output_head");
            if (head_type == GGML_Q6_K) {
                const auto* head_w = reinterpret_cast<const uint32_t*>(weights.at("output.weight")) +
                                     inkling_ops::head_bytes(1, width) / sizeof(uint32_t) * size_t(head_sliced ? 0 : head_first);
                inkling_ops::output_q6(dc.q, head_w, head_rows, width, final + size_t(m - rows) * width, rows, logits_buf,
                                       inkling_ops::head_lanes_for(head_lanes, head_lanes_cap, rows, width));
            } else {
                inkling_ops::dense(dc.q, head_type, weights.at("output.weight"), head_rows, width,
                                   final + size_t(m - rows) * width, rows, logits_buf, general_lut);
            }
            const int slice_vocab = std::min(head_rows, vocab - head_first);
            inkling_ops::softcap_argmax(dc.q, logits_buf, rows, head_rows, slice_vocab, 30.0f, next_ids, head_part_ids);
            if (world == 1) {
                dump_tensor("result_output", logits_buf, vocab, rows, 1, 1, padded_vocab);
                // Stage through 4 KiB-aligned pageable pick_host before populating ids_out.
                dc.q.memcpy(pick_host.data(), next_ids + (keep ? 0 : rows - 1), size_t(id_count) * sizeof(int32_t));
            } else {
                const int first = keep ? 0 : rows - 1;
                prof_emit(dc.q.parallel_for(sycl::nd_range<1>(16, 16),
                    ink2_tp::HeadPick{{}, logits_buf, next_ids, pick_dev, head_rows, slice_vocab, head_first, first, id_count}));
                dc.q.memcpy(pick_host.data(), pick_dev, size_t(2 * id_count) * sizeof(int32_t));
            }
        }
        if (before_wait) before_wait();
        // Check the sticky latch at the existing end-of-step drain, including steps with no logits.
        if (mailbox_seq != initial_seq) peers->copy_timeout(dc.q, rank, &mailbox_timeout);
        dc.q.wait_and_throw();
        if (mailbox_timeout)
            throw std::runtime_error("Inkling P2P GPU barrier timed out on rank " + std::to_string(rank) +
                                     " at sequence " + std::to_string(mailbox_timeout));
        if (rows && world == 1) {
            for (int i = 0; i < id_count; ++i) {
                const int32_t k = pick_host[size_t(i)];
                ids_out[i] = (k >= 0 && k < vocab) ? k : 0;
            }
        }
        if (prof->on)
            prof->collect(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(), m);
    }

public:
    ~Inkling2Rank() {
        decode_prof.report(stderr);
        prefill_prof.report(stderr);
        verify_prof.report(stderr);
        // The graph drained every queue and closed every peer import of this buffer before the ranks go.
        if (pooled_partials) {
            try { dc.q.wait(); } catch (...) {}
            ink_p2p::ExchangePool::get().give_back(pooled_partials);
        }
    }
};

// Inkling-2-Mini on one card or tensor-parallel over two or four (see ink2_tp above). Single sequence; plain greedy
// decoding, prompt chunks, speculative checks and DFlash-2 drafting (drafter on rank 0).
class Inkling2Graph final : public ModelGraph {
    static constexpr int width = Inkling2Rank::width, vocab = Inkling2Rank::vocab;
    static constexpr int padded_vocab = Inkling2Rank::padded_vocab;
    static constexpr int verify_max = Inkling2Rank::verify_max;
    static constexpr size_t conv_all = Inkling2Rank::conv_all;
    static constexpr size_t gather_bytes = size_t(1) << 20;
    GGUFFile gg;
    ink2_tp::Collective coll;            // declared before the contexts: its host buffers outlive every queue
    std::vector<DeviceContext> devs;     // one context and in-order queue per card
    ink_p2p::PeerMap peers;              // expert-sharded TP: peer mappings of the partial sums (closed before devs go)
    const char* exchange = "none";       // expert-sharded TP: "p2p" or "host"; "replicated" for INK_TP_REPLICATED=1
    std::vector<std::unique_ptr<Inkling2Rank>> ranks;
    // Only rank zero drafts. A lookup can reach accept() without calling the drafter.
    ProfAccum draft_prof{"inkling-draft"}, accept_prof{"inkling-accept"};
    int world, capacity, batch, position = 0;
    bool usable = true;
    bool dump_head = false;
    int checked_rows = 0;                   // rows of the last check() still waiting for accept()
    std::array<int32_t, verify_max> checked_ids{};
    int last_row = -1;                      // logits row of the newest committed token (-1: none)
    int valid_logits_rows = 0;
    // The token chosen after the newest committed position (-1: none yet): slot 0 after a regular step with a head,
    // slot k - 1 after accept(k), a restored state's next. A prefix state saves this one (never a logits-row index).
    int32_t committed_next = -1;
    uint64_t model_id = 0;                  // prefix states: model_identity()
    uint64_t arith_id = 0;                  // prefix states: arithmetic_identity()
    int draft_cold_until = 0;               // restored without drafter context: no drafts before this position
    ink_state::SameSlotGuard same_slot_guard_;   // #819: the prefix a same-slot state relies on, while it is intact
    // Drafter-context ring (keep_draft_context): positions [tap_lo, tap_hi) hold this request's taps, contiguous (its
    // steps', accepted rows' or a restored state's; a span the drafter skipped restarts the interval after it). A
    // state carries taps only when this interval covers all of them.
    int tap_lo = 0, tap_hi = 0;
    // #187 (set_keep_tap_ring): false while the engine runs a decode step. Its rows' taps still reach the drafter
    // (inject), but neither the ring nor [tap_lo, tap_hi) moves, so state_tap_rows() never claims a row the ring does
    // not hold. Prefix states (--cache-save, snapshots) are prompt states, taken with the ring kept.
    bool keep_tap_ring_ = true;
public:
    // #187: whether steps and accepted check rows put their taps into the drafter-context ring (default true;
    // NativeInklingEngine clears it for its decode steps, whose taps no prefix state carries)
    void set_keep_tap_ring(bool v) noexcept { keep_tap_ring_ = v; }
    bool keeps_tap_ring() const noexcept { return keep_tap_ring_; }
private:
    // Picture rows fed in this request: position and the digest of the row it stood for (a state records them).
    std::vector<ink_state::PictureSlot> fed_pictures;
    // Pictures (inkling2_vision.hpp): the image encoder on rank 0's card and the registered rows by id, in host memory
    // (the ranks read picture_rows; see Inkling2Rank::pictures), with each row's digest by id.
    std::unique_ptr<ink_vision::Encoder> vision;
    std::string vision_path;
    struct Picture {
        PageAlignedBuffer<float> rows;
        int count = 0, w = 0, h = 0;
        uint64_t used = 0, raw_content = 0;
        std::optional<uint64_t> projector_id;   // absent for externally supplied rows
    };
    std::map<uint32_t, Picture> pics;
    std::unordered_map<int32_t, const float*> picture_rows;
    std::unordered_map<int32_t, uint64_t> picture_digests;   // id -> XXH64 of its row's floats
    size_t picture_bytes = 0;
    uint64_t picture_clock = 0;
    static_assert(Inkling2Rank::picture_id0 == ink_state::picture_id0, "one picture id base");

    bool picture_projector_matches(int32_t id) const {
        if (id < picture_id0) return false;
        // Picture keys start disjoint ranges. Interior rows belong to the preceding key too.
        const uint32_t offset = uint32_t(id - picture_id0);
        auto it = pics.upper_bound(offset);
        if (it == pics.begin()) return false;
        const auto &[key, pic] = *--it;
        return offset - key < uint32_t(pic.count) &&
               (!pic.projector_id || (vision && pic.projector_id == vision->projector_identity()));
    }

    std::vector<sycl::queue*> all_queues() {
        std::vector<sycl::queue*> v;
        for (auto& d : devs) v.push_back(&d.q);
        return v;
    }
    // The drafter-context ring now holds this request's taps for positions [p0, p1) (p1 <= p0: none of a span ending
    // at p1, which restarts the interval there).
    void taps_written(int p0, int p1) {
        if (p1 <= p0) { tap_lo = tap_hi = p1; return; }
        if (tap_hi != p0) tap_lo = p0;
        tap_hi = p1;
    }
    // The taps a state taken now carries: min(position, WIN - 1) rows ending at position, when the ring holds all.
    int state_tap_rows() const {
        if (!df2 || !ranks[0]->tap_ring || position < 1) return 0;
        const int tc = std::min(position, ink_df2::WIN - 1);
        return tap_hi == position && tap_lo <= position - tc ? tc : 0;
    }

    // Taps of rows pos0 .. pos0 + n - 1 (src: rank 0's tap rows) into the drafter-context ring (keep_draft_context),
    // queued on rank 0 after the drafter read them.
    void ring_put(int pos0, int n, const float* src) {
        auto& d = r0();
        if (!d.tap_ring || n <= 0) return;
        ink_state::slot_runs(pos0, int64_t(pos0) + n, ink_df2::WIN - 1, [&](int64_t sl, int64_t first, int64_t cnt) {
            d.dc.q.memcpy(d.tap_ring + size_t(sl) * ink_df2::FCAT, src + size_t(first) * ink_df2::FCAT,
                          size_t(cnt) * ink_df2::FCAT * sizeof(float));
        });
    }

    Inkling2Rank& r0() { return *ranks[0]; }
    void wait_all() {
        for (auto& d : devs) d.q.wait_and_throw();
    }
    void drain_all() noexcept {
        for (auto& d : devs) {
            try { d.q.wait(); } catch (...) {}
        }
    }
    // Arg-max over the ranks' picks: largest non-NaN logit, lowest vocabulary index on ties (0 if all-NaN).
    void merge_picks(int count) {
        for (int i = 0; i < count; ++i) {
            float best = -std::numeric_limits<float>::infinity();
            int32_t id = -1;
            for (auto& rk : ranks) {
                const int32_t k = rk->pick_host[size_t(2 * i)];
                const float v = std::bit_cast<float>(rk->pick_host[size_t(2 * i + 1)]);
                if (k >= 0 && !std::isnan(v) && (id < 0 || v > best)) { best = v; id = k; }
            }
            checked_ids[size_t(i)] = id < 0 ? 0 : id;
        }
    }
    // Row r of the last head, assembled from the ranks' vocabulary slices into caller-provided 4 KiB-aligned staging.
    void copy_logits_row(int r, float* dst) {
        std::array<Inkling2Rank*, ink2_tp::max_ranks> submitted{};
        size_t count = 0;
        std::exception_ptr first_err;
        try {
            for (auto& rk : ranks) {
                const int n = std::min(rk->head_rows, vocab - rk->head_first);
                if (n <= 0) continue;
                rk->dc.q.memcpy(dst + rk->head_first, rk->logits_buf + size_t(r) * rk->head_rows,
                                size_t(n) * sizeof(float));
                submitted[count++] = rk.get();
            }
        } catch (...) {
            first_err = std::current_exception();
        }
        Inkling2Rank::wait_submitted(submitted, count, first_err);
    }
    std::vector<float> logits_row(int r) {
        PageAlignedBuffer<float> staged;
        staged.resize(size_t(vocab));
        copy_logits_row(r, staged.data());
        return std::vector<float>(staged.data(), staged.data() + vocab);
    }
    void dump_assembled_head(int rows) {
        auto& d = r0();
        if (!d.want_dump("result_output")) return;
        std::ofstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(d.dump_dir / "result_output.f32", std::ios::binary | std::ios::trunc);
        for (int r = 0; r < rows; ++r) {
            const auto row = logits_row(r);
            file.write(reinterpret_cast<const char*>(row.data()), std::streamsize(row.size() * sizeof(float)));
        }
        file.close();
        d.dump_index << "result_output\tf32\t" << vocab << '\t' << rows << "\t1\t1" << std::endl;
    }

    // Expert-sharded TP: map the peers' exchanged buffers (B70_TP_P2P=1, default) or size the host staging for them.
    void setup_exchange() {
        if (world == 1) return;
        if (!r0().shard) {
            exchange = "replicated";
            return;
        }
        std::string why = "B70_TP_P2P=0";
        bool p2p = false;
        if (ink_p2p::p2p_requested()) {
            std::array<float*, ink_p2p::max_ranks> own{};
            for (int r = 0; r < world; ++r) own[size_t(r)] = ranks[size_t(r)]->partials;
            p2p = peers.init(devs, own, r0().part_stride(), why);
        }
        if (p2p) {
            for (auto& rk : ranks) {
                rk->peers = &peers;
                (void)rk->fence.init(rk->dc);
            }
            if (const char* v = std::getenv("INK_TP_STAGED"); v && *v)
                std::fprintf(stderr, "[inkling2] INK_TP_STAGED=%s ignored: the host-signalled gate was withdrawn\n", v);
        } else {
            coll.reserve(size_t(world) * r0().part_stride() * sizeof(float));
        }
        exchange = p2p ? "p2p" : "host";
        std::fprintf(stderr, "[inkling2] TP=%d: experts sharded, %d per card (placement %s, %d shared per layer); "
                     "%s exchanged %s%s%s; attention heads %s\n", world, r0().expert_count, r0().place.source.c_str(),
                     r0().place.shared, r0().exact_sums ? "slot rows (one-card sum order)" : "partial sums",
                     p2p ? "by direct peer reads" : "through host staging", p2p ? "" : " (", p2p ? "" : (why + ")").c_str(),
                     heads_mode());
    }
    // After a failure or reset (every queue drained): all ranks restart the exchange phases together.
    void resync_exchange() noexcept {
        for (auto& rk : ranks) {
            rk->phase = 0;
            rk->fence.resync();
        }
    }

    // Prefix states: the one-card sum order (one card, replicated or exact expert-sharded TP give the same values, so
    // a state moves between TP = 1, 2 and 4), or partial sums named by their TP width and expert placement. The NVFP4
    // operand form (B70_INKLING_NV_COMPACT) is named too.
    uint64_t compute_arithmetic_identity() const {
        const auto& r = *ranks[0];
        const bool partial = r.shard && !r.exact_sums;
        ink_state::Xxh64 x(0x494e4b41524954ull);   // "INKARIT"
        // Partial sums with split heads also add the output projection in partials (Wave-15E, ink_p2p::wo_partial):
        // tag 3 and the split layers, so a state from the older partial form (exact wo fold, tag 2) is not restored.
        const bool partial_wo = partial && r.heads_split;
        const uint32_t tag[3] = {partial ? (partial_wo ? 3u : 2u) : 1u, r.compact_nv ? 1u : 0u,
                                 partial ? uint32_t(world) : 0u};
        x.update(tag, sizeof(tag));
        if (r.nvfp4_dpas_on) {
            // A DPAS prefix may contain FP16 expert results. Keep the historical identity for all other states.
            // The five-thread Down changes the FP32 sum tree only on the 128-expert path.
            const uint32_t dpas_version = r.use_dpas_down_2x5() && r.expert_count == 128 ? 0x4d380003 : 0x4d380002;
            x.update(&dpas_version, sizeof(dpas_version));
            x.update(&r.min_dpas_m, sizeof(r.min_dpas_m));
        }
        if (partial_wo) x.update(r.split_layer.data(), r.split_layer.size() * sizeof(bool));
        if (partial)
            for (const auto& rk : ranks) {
                x.update(&rk->place_mode, sizeof(rk->place_mode));
                x.update(rk->place_host.data(), rk->place_host.size() * sizeof(int32_t));
            }
        return x.digest();
    }

    static int validate_world_size(size_t n) {
        if (n != 1 && n != 2 && n != 4)
            throw std::invalid_argument("Inkling2Graph supports 1, 2 or 4 cards");
        return int(n);
    }

public:
    bool supports_vision() const override { return vision != nullptr; }
    // Prompt end, plain decode and DFlash-2 / lookup checks share target selection.
    // Unconstrained greedy keeps the original softcap-argmax picks.
    bool supports_sampling() const override { return true; }
    bool supports_json_schema() const override { return true; }
    // One card (the single-device form) or TP over 1, 2 or 4 distinct cards; one context per card.
    Inkling2Graph(const std::string& path, const std::vector<sycl::device>& devices, int ctx, int max_step = 512)
        : gg(path), world(validate_world_size(devices.size())), capacity(ctx), batch(std::min(ctx, max_step)) {
        for (int i = 0; i < world; ++i)
            for (int j = 0; j < i; ++j)
                if (devices[size_t(i)] == devices[size_t(j)]) throw std::invalid_argument("Inkling2Graph: repeated card");
        const auto context_it = gg.meta_i.contains("inkling2_loop.context_length")
            ? gg.meta_i.find("inkling2_loop.context_length") : gg.meta_i.find("inkling2.context_length");
        if (context_it == gg.meta_i.end()) throw std::invalid_argument("Inkling context_length metadata is missing");
        if (ctx <= 0 || ctx > context_it->second || batch <= 0)
            throw std::invalid_argument("Invalid Inkling context or prefill chunk");
        const auto model_weights = Inkling2Rank::validate_model(gg);
        {   // the model's identity for prefix states: its tensor table (names, types, shapes, offsets) and sampled bytes
            // of every tensor's data (ink_state::sample_bytes: its size and four 256-byte windows)
            ink_state::Xxh64 id;
            for (const auto* t : model_weights) {
                id.update(t->name.data(), t->name.size());
                id.update(&t->type, sizeof(t->type));
                id.update(t->ne, sizeof(t->ne));
                id.update(&t->offset, sizeof(t->offset));
                ink_state::sample_bytes(id, t->host_ptr, t->nbytes);
            }
            model_id = id.digest();
        }
        devs.reserve(size_t(world));
        // Peer reads: every card's context is the process-owned one of ink_p2p::ExchangePool, so the exchanged
        // buffers come from its bounded pool and their IPC exports are made once per process.
        const bool pooled = world > 1 && ink_p2p::p2p_requested();
        const bool discard_ev = env_int("B70_INK_DISCARD_EVENTS", 1) != 0;
        for (int r = 0; r < world; ++r) {
            const sycl::device& d = devices[size_t(r)];
            if (pooled) devs.emplace_back(d, ink_p2p::ExchangePool::get().context(d), r, discard_ev);
            else devs.emplace_back(d, r, discard_ev);
        }
        apply_vram_caps_from_env(devs);   // B70_VRAM_CAP_MIB, by rank order. Before any sizing or allocation.
        try {
            coll.init(devs, gather_bytes);
            for (int r = 0; r < world; ++r)
                ranks.push_back(std::unique_ptr<Inkling2Rank>(
                    new Inkling2Rank(gg, devs[size_t(r)], r, world, &coll, ctx, batch, r == 0)));
            // NG=9/12 exceeds the legacy multi-GPU ESIMD work-group limit. Check every selected device once.
            // Default false: 129/129 0-ULP bit-exact, but extra Split8K PE decomposition launch costs ~0.7% on 1x M=2..5.
            const bool verify_esimd = env_flag("B70_INK_VERIFY_DENSE_ESIMD", false) &&
                (world == 1 || std::all_of(devices.begin(), devices.end(), l0_driver_at_least_neo_26_44));
            for (auto& rk : ranks) {
                rk->verify_dense_esimd = verify_esimd;
                rk->pictures = &picture_rows;
            }
            std::vector<Inkling2Rank*> rs;
            for (auto& rk : ranks) rs.push_back(rk.get());
            dump_head = r0().want_dump("result_output");
            Inkling2Rank::init_vmm_kv(rs);
            Inkling2Rank::load_weights(rs, model_weights);
            // Admit optional full-attention workspace expansion symmetrically across all ranks only with
            // generous headroom above init_moe/init_blocks/pack_layer_controls/init_tail_buffers.
            constexpr size_t mandatory_init_headroom = size_t(640) << 20;
            // Wave-17X (#374): the highest of {request, 1024, 512, 256} blocks that every rank admits, else the 128-block
            // base, instead of all or nothing on the request.
            const int req_part_blocks = rs.front()->full_attn_req_blocks();
            const int admitted_part_blocks = Inkling2Rank::admit_full_attn_tier(req_part_blocks, [&](int cand) {
                return std::all_of(rs.begin(), rs.end(), [&](const Inkling2Rank* rk) {
                    return rk->full_attn_tier_fits(cand, mandatory_init_headroom);
                });
            });
            for (auto* rk : rs) rk->init_buffers(admitted_part_blocks);
            if (b70_prof_enabled() || env_flag("B70_INK_VMM_STATS", false))
                for (const auto* rk : rs)
                    std::fprintf(stderr, "[inkling2] rank %d/%d full-attention part tier %d blocks (requested %d): "
                                 "%zu part entries, %.2f MiB\n", rk->rank, world, rk->admitted_attn_part_blocks,
                                 req_part_blocks, rk->attn_workspace.part_rows_blocks,
                                 Inkling2Rank::full_attn_part_bytes(rk->attn_workspace.part_rows_blocks) / 1048576.0);
            for (int p = 6; p < 18; ++p) Inkling2Rank::pack_layer_controls(rs, p);
            for (auto* rk : rs) rk->init_tail_buffers(dump_head);
            setup_exchange();
            arith_id = compute_arithmetic_identity();
            if (r0().official_layout) {
                Inkling2Rank::load_decode_operands(rs, model_weights);
                Inkling2Rank::load_prefill_operands(rs, model_weights);
                Inkling2Rank::load_nv_raw_scales(rs);
            }
            if (b70_prof_enabled())
                for (auto* rk : rs)
                    std::fprintf(stderr, "[inkling2] rank %d/%d NVFP4 %s, VRAM allocated %zu, free %zu, reserve %zu bytes\n",
                                 rk->rank, world, rk->compact_nv ? "compact" : "NVT", rk->dc.total_vram_bytes + rk->pooled_bytes,
                                 size_t(rk->dc.effective_free_mem(rk->untracked_bytes())),
                                 Inkling2Rank::reserve_bytes);
            wait_all();
        } catch (...) {
            drain_all();
            peers.release();
            ranks.clear();
            coll.release();
            throw;
        }
    }
    Inkling2Graph(const std::string& path, const sycl::device& device, int ctx, int max_step = 512)
        : Inkling2Graph(path, std::vector<sycl::device>{device}, ctx, max_step) {}

    ~Inkling2Graph() override {
        try { finish_request_stats(stderr); } catch (...) {}
        drain_all();
        draft_prof.report(stderr);
        accept_prof.report(stderr);
        df2.reset();
        peers.release();   // close the peer imports after the drain, while every context is alive
        ranks.clear();
        coll.release();
    }

    const sycl::context& context() const { return devs[0].ctx; }
    int tp_world() const { return world; }
    int max_prefill_chunk() const override { return batch; }
    int current_pos() const override { return position; }
    // Device memory allocated on every card together; rank_vram_bytes(r) for one card.
    // A rank's pooled exchange buffer (ink_p2p::ExchangePool) counts too.
    size_t total_vram_bytes() const override {
        size_t sum = 0;
        for (int r = 0; r < int(devs.size()); ++r) sum += rank_vram_bytes(r);
        return sum;
    }
    size_t min_uncommitted_kv_bytes_per_rank(size_t rank = 0) const override {
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (rank >= ranks.size() || !ranks[rank] || !ranks[rank]->vmm_kv) return 0;
        const auto& rk = *ranks[rank];
        const size_t rows = static_cast<size_t>(std::max(1, std::min(rk.capacity, 256)));
        const size_t row_bytes = rk.vmm_channels() * sizeof(sycl::half);
        const size_t page = rk.vmm_kv->page_size();
        if (row_bytes > 0 && rows > std::numeric_limits<size_t>::max() / row_bytes)
            return std::numeric_limits<size_t>::max();
        const size_t raw = rows * row_bytes;
        const size_t plane = page > 0
            ? (raw > std::numeric_limits<size_t>::max() - (page - 1)
                   ? std::numeric_limits<size_t>::max()
                   : ((raw + page - 1) / page) * page)
            : raw;
        const size_t n = static_cast<size_t>(Inkling2Rank::full_buffers);
        if (n > 0 && plane > std::numeric_limits<size_t>::max() / n) return std::numeric_limits<size_t>::max();
        return plane * n;
#else
        (void)rank;
        return 0;
#endif
    }
    size_t rank_vram_bytes(int r) const {
        size_t bytes = devs.at(size_t(r)).total_vram_bytes;
        if (size_t(r) < ranks.size()) {
            const auto& rk = *ranks[size_t(r)];
            bytes += rk.pooled_bytes + rk.vmm_physical_bytes();
        }
        return bytes;
    }
    // TP > 1: "p2p" or "host" for sharded experts, "replicated" for a replicated trunk.
    const char* exchange_mode() const { return exchange; }
    bool experts_sharded() const { return world > 1 && ranks[0]->shard; }
    // Expert-sharded TP with one-card slot-order sums (INK_TP_EXACT, default): outputs equal one card's, bit for bit.
    bool sums_exact() const { return world > 1 && ranks[0]->exact_sums; }
    bool nvfp4_dpas_active() const { return !ranks.empty() && ranks[0]->nvfp4_dpas_on; }
    // Attention heads across the ranks (INK_TP_HEADS): "split" (every layer: 24 / TP query and 8 / TP KV heads per
    // card), "split-full" (the full-attention layers only) or "replicated" (also TP = 1). Exact either way.
    const char* heads_mode() const {
        if (world == 1 || !ranks[0]->heads_split) return "replicated";
        return std::all_of(ranks[0]->split_layer.begin(), ranks[0]->split_layer.end(), [](bool b) { return b; })
            ? "split" : "split-full";
    }

    // ---- Pictures (inkling2_vision.hpp) --------------------------------------------------------------------------
    // A picture's rows are fed as ids picture_id(key, 0 .. rows - 1), in the prompt where the picture goes; they
    // replace the token rows and skip the token norm (at any TP). Keys are 0 .. picture_span - 1 (e.g. a hash of the
    // picture) and a picture's ids are contiguous: key + rows <= picture_span (picture_key_fits), never wrapping.
    static constexpr int32_t picture_id0 = Inkling2Rank::picture_id0;
    static constexpr uint32_t picture_span = (uint32_t(1) << 30) - 1;
    static bool picture_key_fits(uint64_t key, int64_t rows) {
        return rows >= 1 && key < picture_span && key + uint64_t(rows) <= picture_span;
    }
    static int32_t picture_id(uint32_t key, int row) {
        if (row < 0 || !picture_key_fits(key, int64_t(row) + 1))
            throw std::invalid_argument("Inkling picture id: key " + std::to_string(key) + " row " + std::to_string(row) +
                                        " is outside the id range (key + rows <= " + std::to_string(picture_span) + ")");
        return picture_id0 + int32_t(key) + int32_t(row);
    }
    // The encoder on rank 0's card (its weights and buffers count against that card's reserve). INK_VISION_MAX_ROWS
    // (default and at most 4096) rows per picture at most. A failed attach frees what it allocated (after a drain).
    void attach_vision(const std::string& mmproj) {
        if (vision) throw std::logic_error("Inkling2Graph: an image encoder is attached already");
        const int max_rows = env_int("INK_VISION_MAX_ROWS", ink_vision::max_rows_limit);
        (void)ink_vision::check_image_geometry(1, 1, max_rows);   // 1 .. 4096, std::invalid_argument otherwise
        auto& d = r0();
        const size_t prev_allocs = d.dc.allocs.size();
        const size_t prev_vram = d.dc.total_vram_bytes;
        try {
            vision = std::make_unique<ink_vision::Encoder>(
                mmproj, d.dc.q, [&d](size_t bytes) -> void* { return d.alloc<uint8_t>(bytes); }, max_rows, batch);
            d.dc.q.wait_and_throw();
        } catch (...) {
            vision.reset();
            try { d.dc.q.wait(); } catch (...) {}
            while (d.dc.allocs.size() > prev_allocs) {
                sycl::free(d.dc.allocs.back(), d.dc.ctx);
                d.dc.allocs.pop_back();
            }
            d.dc.total_vram_bytes = prev_vram;
            throw;
        }
        vision_path = mmproj;
        std::fprintf(stderr, "[Inkling2] vision arithmetic: %s\n",
                     vision->uses_xmx() ? "XMX (reduced-precision operands)" : "scalar reference");
    }
    bool has_vision() const { return bool(vision); }
    const std::string& vision_file() const { return vision_path; }
    size_t vision_vram_bytes() const { return vision ? vision->device_bytes() : 0; }
    int max_picture_rows() const { return vision ? vision->max_picture_rows() : 0; }
    double last_picture_seconds() const { return vision ? vision->last_seconds() : 0.0; }
    bool is_picture(int32_t id) const noexcept override { return id >= picture_id0 && picture_rows.count(id); }
    // ModelGraph::add_picture (serve I): key/geometry checks, then the file (regular, exactly w x h x 3 bytes) is read,
    // encoded and registered; reply "@@IMG <key> <rows> <first id> <seconds>[ cached]". std::invalid_argument for a
    // bad request (no encoder included).
    void add_picture(int key, int w, int h, const std::string& path, std::string& reply) override {
        if (!has_vision()) throw std::invalid_argument("no image encoder (start with --vision <mmproj.gguf>)");
        const auto geo = ink_vision::check_image_geometry(w, h, max_picture_rows());
        if (key < 0 || !picture_key_fits(uint64_t(key), geo.rows))
            throw std::invalid_argument("key " + std::to_string(key) + " with " + std::to_string(geo.rows) +
                                        " rows: keys are 0.." + std::to_string(picture_span - 1) +
                                        " with key + rows <= " + std::to_string(picture_span));
        const auto rgb = ink_vision::read_rgb_file(path, geo.rgb_bytes);
        bool cached = false;
        const int rows = add_picture(uint32_t(key), rgb.data(), rgb.size(), w, h, &cached);
        char b[160];
        std::snprintf(b, sizeof(b), "@@IMG %d %d %d %.3f%s", key, rows, picture_id(uint32_t(key), 0),
                      cached ? 0.0 : last_picture_seconds(), cached ? " cached" : "");
        reply = b;
    }
    // The digest of the row a picture id stands for now (nullopt: not registered).
    std::optional<uint64_t> picture_digest(int32_t id) const {
        const auto it = picture_digests.find(id);
        return it == picture_digests.end() ? std::nullopt : std::optional<uint64_t>(it->second);
    }
    // Source identity stays the same when the projector changes precision.
    uint64_t picture_content(const uint8_t* rgb, size_t rgb_len, int w, int h) const {
        ink_state::Xxh64 x;
        const int32_t dims[2] = {w, h};
        x.update(dims, sizeof(dims));
        x.update(rgb, rgb_len);
        return x.digest();
    }
    // The rows (count x 2304) of an 8-bit RGB picture, w x h, rows top first (rgb_len: exactly w x h x 3 bytes);
    // nothing registered.
    int encode_picture(const uint8_t* rgb, size_t rgb_len, int w, int h, PageAlignedBuffer<float>& rows) {
        if (!vision) throw std::logic_error("Inkling2Graph: no image encoder (attach_vision)");
        int count = 0;
        vision->encode(rgb, rgb_len, w, h, rows, count);
        return count;
    }
    // A key fixes the pixels and dimensions. Reuse its rows only for the same projector mode.
    // Geometry and the id range are checked before anything is encoded or changed.
    int add_picture(uint32_t key, const uint8_t* rgb, size_t rgb_len, int w, int h, bool* cached = nullptr) {
        if (!vision) throw std::logic_error("Inkling2Graph: no image encoder (attach_vision)");
        const auto geo = ink_vision::check_image_geometry(w, h, vision->max_picture_rows());
        if (!rgb || rgb_len != geo.rgb_bytes) throw std::invalid_argument("Inkling picture: RGB data of the wrong size");
        if (!picture_key_fits(key, geo.rows))
            throw std::invalid_argument("image key " + std::to_string(key) + " with " + std::to_string(geo.rows) +
                                        " rows leaves the picture id range (key + rows <= " + std::to_string(picture_span) +
                                        ")");
        const uint64_t raw_content = picture_content(rgb, rgb_len, w, h);
        const uint64_t projector_id = vision->projector_identity();
        const auto it = pics.find(key);
        if (it != pics.end()) {
            if (it->second.raw_content != raw_content || it->second.w != w || it->second.h != h)
                throw std::invalid_argument("image-id-collision: key " + std::to_string(key) + " holds another picture");
            if (it->second.projector_id == projector_id) {
                it->second.used = ++picture_clock;
                if (cached) *cached = true;
                return it->second.count;
            }
        }
        PageAlignedBuffer<float> rows;
        const int count = encode_picture(rgb, rgb_len, w, h, rows);
        if (it == pics.end()) {
            add_picture_rows(key, std::move(rows), count, w, h, raw_content, projector_id);
        } else {
            // Keep all registered row pointers and the byte charge. Prefix snapshots check the row digests.
            Picture& held = it->second;
            if (count != held.count || rows.count != held.rows.count)
                throw std::logic_error("Inkling2Graph: encoder row count changed");
            std::memcpy(held.rows.data(), rows.data(), rows.count * sizeof(float));
            for (int r = 0; r < count; ++r)
                picture_digests.at(picture_id(key, r)) =
                    ink_state::Xxh64::of(held.rows.data() + size_t(r) * width, size_t(width) * sizeof(float));
            held.projector_id = projector_id;
            held.used = ++picture_clock;
        }
        if (cached) *cached = false;
        return count;
    }
    // Externally computed rows with no source identity use the rows' own digest. Held rows stay
    // within INK_VISION_HOST_MB (default 256) MiB: a picture larger than that is refused before anything changes; the
    // new picture's maps and accounting are committed together (or not at all); then the least recently registered or
    // reused other pictures go until the held rows fit.
    void add_picture_rows(uint32_t key, PageAlignedBuffer<float>&& rows, int count, int w, int h,
                          uint64_t raw_content = 0, std::optional<uint64_t> projector_id = std::nullopt) {
        if (count < 1 || rows.count != size_t(count) * width) throw std::invalid_argument("Inkling picture rows");
        if (!picture_key_fits(key, count))
            throw std::invalid_argument("image key " + std::to_string(key) + " with " + std::to_string(count) +
                                        " rows leaves the picture id range");
        if (pics.count(key)) throw std::invalid_argument("image-id-collision");
        for (int r = 0; r < count; ++r)
            if (picture_rows.count(picture_id(key, r))) throw std::invalid_argument("image-id-collision");
        const size_t nb = rows.count * sizeof(float);
        const size_t cap = size_t(std::max(1, env_int("INK_VISION_HOST_MB", 256))) << 20;
        if (nb > cap)
            throw std::invalid_argument("picture of " + std::to_string(nb >> 20) + " MiB exceeds INK_VISION_HOST_MB (" +
                                        std::to_string(cap >> 20) + " MiB)");
        std::vector<uint64_t> digests(static_cast<size_t>(count));
        for (int r = 0; r < count; ++r)
            digests[size_t(r)] = ink_state::Xxh64::of(rows.data() + size_t(r) * width, size_t(width) * sizeof(float));
        if (!projector_id && !raw_content) raw_content = ink_state::Xxh64::of(rows.data(), nb);
        picture_rows.reserve(picture_rows.size() + size_t(count));
        picture_digests.reserve(picture_digests.size() + size_t(count));
        const auto [it, fresh] = pics.try_emplace(key);
        (void)fresh;
        try {
            Picture& p = it->second;
            p.rows = std::move(rows);
            p.count = count;
            p.w = w;
            p.h = h;
            p.raw_content = raw_content;
            p.projector_id = projector_id;
            p.used = ++picture_clock;
            for (int r = 0; r < count; ++r) {
                const int32_t id = picture_id(key, r);
                picture_rows.emplace(id, p.rows.data() + size_t(r) * width);
                picture_digests.emplace(id, digests[size_t(r)]);
            }
        } catch (...) {
            for (int r = 0; r < count; ++r) {
                picture_rows.erase(picture_id0 + int32_t(key) + r);
                picture_digests.erase(picture_id0 + int32_t(key) + r);
            }
            pics.erase(it);
            throw;
        }
        picture_bytes += nb;
        while (picture_bytes > cap) {
            auto lru = pics.end();
            for (auto i = pics.begin(); i != pics.end(); ++i)
                if (i->first != key && (lru == pics.end() || i->second.used < lru->second.used)) lru = i;
            if (lru == pics.end()) break;
            drop_picture(lru->first);
        }
    }
    void drop_picture(uint32_t key) {
        const auto it = pics.find(key);
        if (it == pics.end()) return;
        for (int r = 0; r < it->second.count; ++r) {
            picture_rows.erase(picture_id0 + int32_t(it->first) + r);
            picture_digests.erase(picture_id0 + int32_t(it->first) + r);
        }
        picture_bytes -= it->second.rows.count * sizeof(float);
        pics.erase(it);
    }

    // ---- Prefix state (inkling2_cache.hpp): in-memory snapshot and cache file, one-card layout at any TP ----------
    uint64_t model_identity() const { return model_id; }
    uint64_t arithmetic_identity() const { return arith_id; }
    // What a state of this graph must be (model, arithmetic, sizes, positions kept, drafter context geometry).
    ink_state::Geometry state_geometry() const {
        using R = Inkling2Rank;
        ink_state::Geometry g;
        g.model_id = model_id;
        g.arith_id = arith_id;
        g.applications = R::applications;
        g.kv_width = R::kv_width;
        g.conv_stride = R::conv_stride;
        g.vocab = vocab;
        g.fcat = ink_df2::FCAT;
        g.tap_window = ink_df2::WIN - 1;
        for (int il = 0; il < R::applications; ++il)
            g.keep[size_t(il)] = il % 6 == 5 ? std::numeric_limits<uint64_t>::max() : uint64_t(R::window);
        return g;
    }
    // Keep up to WIN rows of DFlash-2 context inputs on rank 0 so snapshots can carry them.
    // Positions are bounded by capacity (including on restore). Below WIN no physical slot wraps or reaches capacity,
    // so the existing WIN mask works with only capacity rows allocated. Call before the first step.
    void keep_draft_context() {
        if (!df2) throw std::logic_error("Inkling drafter context: attach the DFlash-2 drafter first");
        if (position) throw std::logic_error("Inkling drafter context: call before the first step");
        auto& d = r0();
        if (!d.tap_ring) d.tap_ring = d.alloc<float>(size_t(std::min(capacity, ink_df2::WIN)) * ink_df2::FCAT);
        tap_lo = tap_hi = 0;
    }
    bool keeps_draft_context() const { return ranks[0]->tap_ring != nullptr; }
    // The header of the state capture_state() would take now (positions kept, pictures, taps; next unset).
    ink_state::Header state_header() const {
        using R = Inkling2Rank;
        ink_state::Header h{};
        std::memcpy(h.magic, ink_state::file_magic, sizeof(h.magic));
        h.model_id = model_id;
        h.arith_id = arith_id;
        h.n = uint64_t(std::max(position, 0));
        h.applications = R::applications;
        h.kv_width = R::kv_width;
        h.conv_stride = R::conv_stride;
        h.vocab = vocab;
        h.next = -1;
        h.picture_count = fed_pictures.size();
        const bool compact_swa = env_int("B70_INK_SWA_SNAPSHOT_TAIL", 1) != 0;
        for (int il = 0; il < R::applications; ++il) {
            const auto& hist = ranks[0]->history[size_t(il)];
            const bool full = (il % 6 == 5);
            const bool linear = hist.mask == std::numeric_limits<int>::max();
            int keep = linear ? position : std::min(position, hist.stride);
            if (!full && compact_swa) keep = std::min(keep, R::swa_snapshot_tail);
            h.count[il] = uint64_t(keep);
        }
        if (const int tc = state_tap_rows()) {
            h.fcat = uint64_t(ink_df2::FCAT);
            h.tap_count = uint64_t(tc);
        }
        return h;
    }
    // Host bytes of the state capture_state() would take now (the retained copy; its transfer scratch is bounded
    // apart: Inkling2Rank::state_piece positions).
    size_t capture_bytes() const { return position > 0 ? size_t(ink_state::state_bytes(state_header())) : 0; }
    // A state that ids can continue from: ids start with its tokens, and each picture id among them stands for the
    // same row now (registered, same digest) as when the state was taken.
    bool state_matches(const ink_state::State& st, const std::vector<int32_t>& ids) const {
        if (!st.fits(ids)) return false;
        for (const auto& slot : st.pictures) {
            if (slot.pos >= ids.size()) return false;
            const auto d = picture_digest(ids[size_t(slot.pos)]);
            if (!d || *d != slot.digest || !picture_projector_matches(ids[size_t(slot.pos)])) return false;
        }
        return true;
    }
    // The state after the tokens read so far (tokens: exactly those, current_pos() of them) once the last step
    // computed its logits row (a prompt's last chunk, a one-row step, or accept()).
    // full_kv false: without the full-attention rows (#819, capture_same_slot).
    ink_state::State capture_state(const std::vector<int32_t>& tokens,
                                   ink_state::CaptureMode mode = ink_state::CaptureMode::strict, bool full_kv = true) {
        using R = Inkling2Rank;
        if (!usable || checked_rows) throw std::logic_error("Inkling state: finish the step (accept the checked rows) first");
        if (logits_selection_active()) throw std::logic_error("Inkling prefix states require unconstrained greedy selection");
        if (position < 1 || tokens.size() != size_t(position))
            throw std::invalid_argument("Inkling state: the tokens must be the positions read");
        if (last_row < 0 || last_row >= valid_logits_rows || committed_next < 0)
            throw std::logic_error("Inkling state: no logits row to keep");
        if (const std::string err = ink_state::tokens_error(tokens, fed_pictures, uint64_t(vocab)); !err.empty())
            throw std::invalid_argument("Inkling state: " + err + " (the tokens must be the positions read)");
        wait_all();
        ink_state::CaptureBuffers buffers;
        auto& st = buffers.st;
        st.h = state_header();
        if (!full_kv) ink_state::omit_full_attention(st.h);
        st.h.next = committed_next;
        size_t part_halfs = 0;
        for (int il = 0; il < R::applications; ++il)
            for (const auto& rk : ranks)
                part_halfs = std::max(part_halfs, rk->kv_part_halfs(il, int(st.h.count[il])));
        try {
            buffers.reserve(tokens, fed_pictures, part_halfs);
        } catch (const std::bad_alloc&) {
            if (mode == ink_state::CaptureMode::automatic) return {};
            throw;
        }
        // No heap allocation for queue bookkeeping. Drain before any host buffer is freed on error.
        std::array<std::optional<ink_state::DrainOnThrow>, ink2_tp::max_ranks> drains;
        for (size_t i = 0; i < devs.size(); ++i) drains[i].emplace(devs[i].q);
        // Copy directly into the aligned state buffer; no transient assembled row or host recopy.
        copy_logits_row(last_row, st.logits.data());
        if (ink_state::argmax_row(st.logits.data(), st.logits.count) != committed_next)
            throw std::logic_error("Inkling state: the committed token is not the arg-max of the kept logits row");
        for (auto& rk : ranks) {
            ink_state::copy_wait(rk->dc.q, buffers.local.data(), rk->bs.conv[rk->block_parity], conv_all * sizeof(float));
            rk->conv_to_canonical(buffers.local.data(), st.conv.data(), rk->rank == 0);
        }
        for (int il = 0; il < R::applications; ++il) {
            const int cnt = int(st.h.count[il]);
            uint16_t* krows = st.kv.data() + st.kv_offset(il);
            for (auto& rk : ranks)
                if (rk->rank == 0 || rk->split_layer[size_t(R::physical_of(il))])
                    rk->kv_rows(il, position - cnt, cnt, krows, krows + size_t(cnt) * R::kv_width, buffers.part);
        }
        if (const int tc = int(st.h.tap_count)) {
            auto& d = r0();
            ink_state::slot_runs(position - tc, position, ink_df2::WIN - 1, [&](int64_t sl, int64_t first, int64_t cnt) {
                ink_state::copy_wait(d.dc.q, st.taps.data() + size_t(first) * ink_df2::FCAT,
                                     d.tap_ring + size_t(sl) * ink_df2::FCAT, size_t(cnt) * ink_df2::FCAT * sizeof(float));
            });
        }
        return std::move(st);
    }
    // Starts a request from a state (reset, then the state's positions and logits row as they were); returns the
    // token chosen after its last position (the next one to feed). Everything is checked before anything changes.
    // With a drafter, its context is rebuilt from the state's taps whether or not this graph keeps a tap ring (a
    // state without them: no drafts for the next WIN - 1 positions; the emitted tokens are the same).
    int32_t restore_state(const ink_state::State& st) {
        return restore_state_from(st, state_geometry(), [this] { reset(); });
    }

private:
    // restore_state's body. want: what the state must be; begin: empties the request state once every check passed
    // (reset(), or for a same-slot state rewind_on_live_kv(), which leaves the paged planes mapped).
    template <class Begin>
    int32_t restore_state_from(const ink_state::State& st, const ink_state::Geometry& want, Begin&& begin) {
        using R = Inkling2Rank;
        if (logits_selection_active()) throw std::logic_error("Inkling prefix states require unconstrained greedy selection");
        const auto& h = st.h;
        if (const std::string err = ink_state::header_error(h, want, uint64_t(capacity), false); !err.empty())
            throw std::invalid_argument("Inkling state: " + err);
        if (st.tokens.size() != h.n || st.pictures.size() != h.picture_count || st.logits.count != size_t(vocab) ||
            st.conv.count != conv_all || st.kv.count != st.kv_halfs() || st.taps.count != size_t(h.tap_count * h.fcat))
            throw std::invalid_argument("Inkling state: inconsistent sizes");
        if (const std::string err = ink_state::tokens_error(st.tokens, st.pictures, uint64_t(vocab)); !err.empty())
            throw std::invalid_argument("Inkling state: " + err);
        if (ink_state::argmax_row(st.logits.data(), st.logits.count) != h.next)
            throw std::invalid_argument("Inkling state: its next token is not the arg-max of its logits row");
        const int n = int(h.n);
        begin();
        usable = false;
        try {
            PageAlignedBuffer<float> local;
            local.resize(conv_all);
            PageAlignedBuffer<uint16_t> part;
            ink_state::DrainOnThrow drain(all_queues());   // after local / part
            for (auto& rk : ranks) {
                rk->ensure_vmm_kv_rank(n);
                rk->conv_from_canonical(st.conv.data(), local.data());
                rk->block_parity = 0;
                ink_state::copy_wait(rk->dc.q, rk->bs.conv[0], local.data(), conv_all * sizeof(float));
                for (int il = 0; il < R::applications; ++il) {
                    const auto& hist = rk->history[size_t(il)];
                    const bool linear = hist.mask == std::numeric_limits<int>::max();
                    const int cnt = int(h.count[il]), k = linear ? cnt : std::min(cnt, hist.stride);
                    const uint16_t* krows = st.kv.data() + st.kv_offset(il) + size_t(cnt - k) * R::kv_width;
                    rk->kv_load(il, n - k, k, krows, krows + size_t(cnt) * R::kv_width, part);
                }
                const int nv = std::min(rk->head_rows, vocab - rk->head_first);
                if (nv > 0)
                    ink_state::copy_wait(rk->dc.q, rk->logits_buf, st.logits.data() + rk->head_first, size_t(nv) * sizeof(float));
            }
            position = n;
            fed_pictures = st.pictures;
            tap_lo = tap_hi = n;
            if (df2) {
                seen = st.tokens;
                auto& d = r0();
                df2->reset();
                if (const int tc = int(h.tap_count)) {   // header_error: tc == min(n, WIN - 1), fcat == FCAT
                    if (d.tap_ring) {
                        ink_state::slot_runs(n - tc, n, ink_df2::WIN - 1, [&](int64_t sl, int64_t first, int64_t cnt) {
                            ink_state::copy_wait(d.dc.q, d.tap_ring + size_t(sl) * ink_df2::FCAT,
                                                 st.taps.data() + size_t(first) * ink_df2::FCAT,
                                                 size_t(cnt) * ink_df2::FCAT * sizeof(float));
                        });
                        for (int p = n - tc; p < n;) {
                            const int sl = p % ink_df2::WIN, len = std::min({n - p, ink_df2::WIN - sl, batch});
                            df2->inject(d.tap_ring + size_t(sl) * ink_df2::FCAT, p, len);
                            p += len;
                        }
                        tap_lo = n - tc;
                    } else {   // no ring kept: through the step tap buffer (batch rows), piece by piece
                        for (int p = n - tc; p < n;) {
                            const int len = std::min(n - p, batch);
                            ink_state::copy_wait(d.dc.q, d.taps, st.taps.data() + size_t(p - (n - tc)) * ink_df2::FCAT,
                                                 size_t(len) * ink_df2::FCAT * sizeof(float));
                            df2->inject(d.taps, p, len);
                            d.dc.q.wait_and_throw();   // the next piece reuses d.taps
                            p += len;
                        }
                    }
                } else {
                    draft_cold_until = n + ink_df2::WIN - 1;
                    std::fprintf(stderr, "[inkling2] state without drafter context: no drafts before position %d\n",
                                 draft_cold_until);
                }
            }
            wait_all();
        } catch (...) {
            drain_all();
            throw;   // usable stays false: reset() before the next request
        }
        checked_ids[0] = int32_t(h.next);
        committed_next = int32_t(h.next);
        last_row = 0;
        valid_logits_rows = 1;
        usable = true;
        return int32_t(h.next);
    }

    // reset()'s host side: no tokens read, no logits row, no drafter context.
    void clear_request_state() {
        position = 0;
        last_row = -1;
        valid_logits_rows = 0;
        committed_next = -1;
        checked_rows = 0;
        future_tokens = 0;
        seen.clear();
        fed_pictures.clear();
        tap_lo = tap_hi = 0;
        draft_cold_until = 0;
        draft_prof.pending.clear();
        accept_prof.pending.clear();
        if (df2) df2->reset();
        finish_request_stats(stderr);
        spec = SpecState{};
    }

public:
    void reset() override {
        usable = false;
        wait_all();
        for (auto& rk : ranks) {
            rk->release_vmm_kv();
            rk->reset_blocks();
        }
        wait_all();
        // A failed worker can have submitted fewer mailbox generations than its peers. All queues are idle now.
        peers.clear_inboxes();
        for (auto& rk : ranks) {
            rk->mailbox_seq = 0;
            rk->mailbox_timeout = 0;
            for (auto* a : {&rk->decode_prof, &rk->prefill_prof, &rk->verify_prof}) a->pending.clear();
        }
        coll.resync();
        resync_exchange();
        clear_request_state();
        usable = true;
    }

    int32_t forward_chunk(const int32_t* tokens, int m, bool compute_logits) override {
        const int rows = dump_head ? m : compute_logits ? 1 : 0;
        const bool hinted = std::exchange(prompt_hint_, false), more = future_tokens > 0;
        prompt_closing_ = hinted;   // also when the step throws: the feed loop still makes its closing call
        step(tokens, m, rows, false, nullptr, hinted || position == 0);
        prompt_closing_ = hinted && !more;
        return compute_logits ? checked_ids[0] : -1;
    }
    // The prompt loop calls this before every chunk and once more when it ends. The last call feeds nothing, so the
    // one-row step after it is decode.
    void set_prefill_future_tokens(int n_future_tokens) override {
        future_tokens = std::max(0, n_future_tokens);
        prompt_hint_ = !std::exchange(prompt_closing_, false);
    }

    // Check rows: tokens[0] is the newest committed token, tokens[1..m) the guesses. ids[i] is the target's
    // choice after row i, from the same per-row arithmetic as a one-row step. The position advances by m
    // until accept(k) keeps the first k rows.
    const int32_t* check(const int32_t* tokens, int m, const JsonVerifyPlan* plan = nullptr) {
        if (m < 1 || m > std::min(batch, verify_max)) throw std::invalid_argument("Inkling check rows");
        if (dump_head) throw std::logic_error("Inkling checks do not dump the head");
        step(tokens, m, m, true, plan);
        checked_rows = m;
        return checked_ids.data();
    }
    void accept(int k) {
        if (!usable || checked_rows < 1 || k < 1 || k > checked_rows)
            throw std::logic_error("Inkling accept without a matching check");
        const int m = checked_rows;
        const int pos0 = position - m;
        usable = false;
        using Clock = std::chrono::steady_clock;
        const auto start = df2 && accept_prof.on ? Clock::now() : Clock::time_point{};
        if (k < m)
            for (auto& rk : ranks)
                rk->dc.q.memcpy(rk->bs.conv[rk->block_parity], rk->conv_tok + size_t(k - 1) * conv_all,
                                conv_all * sizeof(float));
        if (df2) {
            ScopedProfSink sink(&accept_prof, "drafter_context");
            df2->inject(r0().taps, pos0, k);
            if (keep_tap_ring_) ring_put(pos0, k, r0().taps);   // #187
        }
        wait_all();
        if (df2) {
            if (keep_tap_ring_) taps_written(pos0, pos0 + k);
            if (accept_prof.on) accept_prof.collect(std::chrono::duration<double, std::milli>(Clock::now() - start).count(), k);
        }
        if (k < m) {
            position -= m - k;
            same_slot_guard_.rewound(size_t(position));
            if (df2) seen.resize(size_t(position));
            std::erase_if(fed_pictures, [&](const ink_state::PictureSlot& p) { return p.pos >= uint64_t(position); });
        }
        checked_rows = 0;
        last_row = k - 1;
        committed_next = checked_ids[size_t(k - 1)];
        usable = true;
    }

    // ---- Same-slot prefix (inkling2_cache.hpp, #819) ------------------------------------------------------------
    // A prompt's state without its full-attention rows, which stay where they are on the card: a later prompt that
    // starts with it goes back to it without a reset() and reads only what follows. One card, paged KV, unconstrained
    // greedy, no pictures. What voids it: reset() and a failed growth step (Inkling2Rank::vmm_alloc_gen_), a V pitch
    // change (compared on use), accept() rewinding below it, a sampled or constrained step, a failed step.
    ink_state::SameSlotLive same_slot_live(int mode) const {
        const auto& rk = *ranks[0];
        ink_state::SameSlotLive live;
        live.planes = rk.full_kv_planes();
        live.id.model_id = model_id;
        live.id.arith_id = arith_id;
        live.id.mode = mode;
        if (df2) {
            ink_state::Xxh64 x(0x494e4b44524654ull);   // "INKDRFT"
            const uint64_t f[4] = {uint64_t(ink_df2::WIN), uint64_t(ink_df2::FCAT), uint64_t(spec_max),
                                   rk.tap_ring ? 1u : 0u};
            x.update(f, sizeof(f));
            live.id.draft_id = x.digest();
        }
        live.id.vision_id = vision ? vision->projector_identity() : 0;
        live.ticket = same_slot_guard_.ticket();
        live.position = size_t(std::max(position, 0));
        live.tp_world = world;
        live.usable = usable;
        live.cancelled = last_prefill_cancelled() || cancel_requested();
        live.unchecked_rows = checked_rows != 0;
        live.selection = logits_selection_active();
        live.pictures = !fed_pictures.empty();
        return live;
    }
    // Host bytes capture_same_slot() would keep now.
    size_t same_slot_capture_bytes() const {
        if (position < 1) return 0;
        auto h = state_header();
        ink_state::omit_full_attention(h);
        return size_t(ink_state::state_bytes(h));
    }
    // The same-slot state after the tokens read so far (as capture_state). Nothing held when the host has no memory for
    // it; the one taken before then stays valid. A successful capture voids the one before.
    ink_state::SameSlotState capture_same_slot(const std::vector<int32_t>& tokens, int mode) {
        const auto live = same_slot_live(mode);
        if (const auto m = ink_state::same_slot_state_miss(live); m != ink_state::SameSlotMiss::none)
            throw std::logic_error(std::string("Inkling same-slot state: ") + ink_state::same_slot_miss_name(m));
        if (live.planes.v_pitch < live.position || live.planes.committed < live.position)
            throw std::logic_error("Inkling same-slot state: the paged KV does not cover the positions read");
        ink_state::SameSlotState s;
        s.mut = capture_state(tokens, ink_state::CaptureMode::automatic, /*full_kv=*/false);
        if (s.mut.held()) s.bind(live, same_slot_guard_.arm(live.position));
        return s;
    }
    // Continue from s for the prompt ids on the planes as they stand: position = s.prefix_len, no page released. Returns
    // the token chosen after the prefix. Everything is checked before anything changes; an error after that leaves the
    // graph unusable until reset(). s stays valid, as its rows do.
    int32_t restore_same_slot_on_live_kv(const ink_state::SameSlotState& s, const std::vector<int32_t>& ids, int mode) {
        if (const auto m = s.miss(same_slot_live(mode), ids); m != ink_state::SameSlotMiss::none)
            throw std::invalid_argument(std::string("Inkling same-slot state: ") + ink_state::same_slot_miss_name(m));
        for (int il = 5; il < Inkling2Rank::applications; il += 6)
            if (s.mut.h.count[il]) throw std::invalid_argument("Inkling same-slot state: it carries full-attention rows");
        const int n = int(s.prefix_len);
        return restore_state_from(s.mut, ink_state::same_slot_geometry(state_geometry()),
                                  [this, n] { rewind_on_live_kv(n); });
    }

private:
    // reset() for a one-card same-slot restore: the paged planes stay mapped with rows [0, n) as they are, and the rows
    // read after them are zeroed. Nothing of the exchange needs a resync on one card.
    void rewind_on_live_kv(int n) {
        usable = false;
        ink_state::DrainOnThrow drain(all_queues());
        wait_all();
        auto& rk = r0();
        rk.clear_full_kv_rows(n, position);
        wait_all();
        for (auto* a : {&rk.decode_prof, &rk.prefill_prof, &rk.verify_prof}) a->pending.clear();
        clear_request_state();
    }

public:
    // The parity driver uses this only when recording all greedy logit rows.
    std::vector<float> read_last_logits() {
        if (!usable || last_row < 0) throw std::logic_error("No completed Inkling head");
        return logits_row(last_row);
    }
    // Row r of the last head (a check's rows, before or after accept).
    std::vector<float> read_logits_row(int r) {
        if (!usable || r < 0 || r >= valid_logits_rows) throw std::logic_error("Inkling logits row");
        return logits_row(r);
    }

    // ---- DFlash-2 speculative decoding ------------------------------------------------------------------------
    // attach_dflash2 loads the drafter (b70::ink_df2) on rank 0 beside the target. Its context rows come from every
    // step (prompt chunks, one-row steps, accepted check rows); decode_step_mtp drafts, checks and commits only the
    // target's own choices, so the emitted tokens and their logits are those of one-row greedy decoding.
    // vocab_list: the draft head's token frequency list (one id per line; empty = INK_DF2_VOCAB or the whole vocabulary).
    // spec_k: at most this many guesses per check (1..7, Win #62's 7 by default), for the drafter and the lookup.
    void attach_dflash2(const std::string& draft_gguf_path, std::string vocab_list = {}, int spec_k = spec_limit) {
        if (df2) throw std::logic_error("Inkling DFlash-2 drafter already attached");
        if (!r0().official_layout)
            throw std::invalid_argument("Inkling DFlash-2 currently requires the official NVFP4 target layout");
        if (spec_k < 1 || spec_k > spec_limit)
            throw std::invalid_argument("Inkling DFlash-2 draft depth must be 1.." + std::to_string(spec_limit));
        if (dump_head) throw std::logic_error("Inkling DFlash-2 cannot be attached when dumping result_output");
        if (position || batch < verify_max) throw std::logic_error("Attach the Inkling drafter before the first step");
        double parsed_cost[verify_max];
        std::copy_n(cost0, verify_max, parsed_cost);
        const bool parsed_adapt = !inkling_spec::apply_checked_cost_override(std::getenv("INK_SPEC_COST"), parsed_cost);
        if (vocab_list.empty())
            if (const char* v = std::getenv("INK_DF2_VOCAB")) vocab_list = v;
        auto& d = r0();
        const size_t prev_allocs = d.dc.allocs.size();
        const size_t prev_vram = d.dc.total_vram_bytes;
        float* new_taps = nullptr;
        std::unique_ptr<ink_df2::Drafter> new_df2;
        const bool card_table = d.weights.contains("token_embd.weight");
        try {
            if (!card_table) {   // host-embedding ranks: the drafter reads anchor rows on rank 0's card
                auto* table = d.alloc<uint8_t>(d.embd_owned.count);
                ink_state::copy_wait(d.dc.q, table, d.embd_owned.data(), d.embd_owned.count);
                d.weights.emplace("token_embd.weight", table);
            }
            ink_df2::Target t{d.weights.at("token_embd.weight"), d.weight_f32("token_embd_norm.weight"),
                              reinterpret_cast<const uint32_t*>(d.weights.at("output.weight"))};
            new_taps = d.alloc<float>(size_t(batch) * ink_df2::FCAT);
            new_df2 = std::make_unique<ink_df2::Drafter>(
                draft_gguf_path, d.dc.q, t, batch,
                [&d](size_t bytes) -> void* { return d.alloc<uint8_t>(bytes); }, vocab_list);
            d.dc.q.wait_and_throw();
        } catch (...) {
            d.dc.q.wait();
            new_df2.reset();
            if (!card_table) d.weights.erase("token_embd.weight");
            while (d.dc.allocs.size() > prev_allocs) {
                sycl::free(d.dc.allocs.back(), d.dc.ctx);
                d.dc.allocs.pop_back();
            }
            d.dc.total_vram_bytes = prev_vram;
            throw;
        }
        d.taps = new_taps;
        df2 = std::move(new_df2);
        std::copy_n(parsed_cost, verify_max, cost0);
        adapt_m8 = parsed_adapt;
        spec_max = spec_k;
    }
    bool supports_mtp() const override { return df2 != nullptr; }
    int mtp_draft_count() const override { return df2 ? spec_max : 0; }
    bool mtp_is_adaptive() const override { return df2 != nullptr; }
    const char* spec_kind() const override { return df2 ? "dflash2" : "none"; }
    void set_spec_stats(bool on) override { spec_stats = on; }
    // Optional: every emitted token's chosen logit row (vocab floats) is written here (parity runs only).
    void set_gen_sink(std::ostream* os) { gen_sink = os; }

    void decode_step_mtp(int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens, int* out_drafted = nullptr,
                         int* out_accepted = nullptr, const std::vector<int32_t>* stop_ids = nullptr) override {
        if (out_drafted) *out_drafted = 0;
        if (out_accepted) *out_accepted = 0;
        out_tokens.clear();
        if (max_new <= 0) return;
        const bool constrained = json_active();
        if (constrained && json_engine_->stopped()) return;
        if (!usable) throw std::logic_error("Reset Inkling2Graph after a failed forward");
        if (checked_rows) throw std::logic_error("Accept the checked Inkling rows first");
        if (cur_tok < 0 || cur_tok >= vocab) throw std::out_of_range("Inkling token ID");
        spec_dirty = true;
        if (!df2) {
            out_tokens.reserve(1);
            const int32_t next = forward_chunk(&cur_tok, 1, true);
            out_tokens.assign(1, next);
            try {
                write_rows(0, 1, true);
            } catch (...) {
                usable = false;
                out_tokens.clear();
                throw;
            }
            return;
        }
        auto& sp = spec;
        // #134 D17 (B70_INK_D17, default 1): the shortlist is the history as it stood at this request's first decode
        // step; record that length now and build it only before the first actual draft (prepare_shortlist), so a
        // request that never drafts (room 0, lookup/plain-streak skips, no context room, cold restore) never
        // prepares. B70_INK_D17=0 prepares here, as before.
        if (!sp.prepared && sp.prep_len < 0) sp.prep_len = int64_t(seen.size());
        if (!sp.prepared && !defer_shortlist()) prepare_shortlist(sp);
        auto is_stop = [&](int32_t t) {
            return stop_ids ? std::find(stop_ids->begin(), stop_ids->end(), t) != stop_ids->end() : false;
        };
        const int room = std::min(max_new - 1, std::max(0, capacity - position - 1));
        const double np = double(std::max(0, position));
        double cost[verify_max];
        const double m8_cost = adapt_m8 && sp.guessed >= 64 && sp.kept >= 3 * sp.checks ? 15.0 : cost0[verify_max - 1];
        for (int k = 0; k < verify_max; ++k) {
            const double base = k == verify_max - 1 ? m8_cost : cost0[k];
            const double ck = base + np * (kv1 * double((k + 16) / 16) + kvx * k);
            cost[k] = std::isfinite(ck) && ck > 0.0 ? ck : cost0[k];
        }
        // Lookup guesses: the tokens after the most recent earlier occurrence of the last 4, 3 or 2 tokens.
        std::vector<int32_t> gl;
        int lnn = 0;
        // With no room to verify a guess, defer index catch-up until the next eligible step.
        if (room > 0) {
            seen.push_back(cur_tok);
            const int H = int(seen.size());
            for (int nn = 4; nn >= 2 && gl.empty(); --nn) {
                const int st = sp.find(seen, H, nn);
                if (st < 0) continue;
                lnn = nn;
                // (a picture row is never a guess: the target only picks tokens)
                for (int j = st + nn; j < H && int(gl.size()) < std::min(spec_max, room) && seen[size_t(j)] < vocab; ++j)
                    gl.push_back(seen[size_t(j)]);
            }
            seen.pop_back();
        }
        const float ql = lnn ? float(sp.lk_k[lnn] / sp.lk_n[lnn]) : 0.0f;
        bool skipd = lnn == 4 && gl.size() >= 4 && ql >= lk_skip;
        if (skipd) ++sp.lk_skipped;
        if (position >= qmin && sp.skip_drafts > 0) { skipd = true; --sp.skip_drafts; ++sp.draft_skipped; }
        if (capacity - position < ink_df2::B + 1) skipd = true;
        if (position < draft_cold_until) skipd = true;   // restored without the drafter's context
        const bool drafted = room > 0 && !skipd;
        std::vector<int32_t> g;
        float probs[ink_df2::MAX_DRAFT]{};
        if (drafted) {
            if (!sp.prepared) prepare_shortlist(sp);   // D17: outside the drafter timer, as the eager path was
            ScopedProfSink sink(&draft_prof, "drafter");
            const auto t0 = std::chrono::steady_clock::now();
            int32_t d[ink_df2::MAX_DRAFT];
            const int n = df2->draft(position, cur_tok, std::min(spec_max, room), d, probs);
            g.assign(d, d + n);
            const auto elapsed = std::chrono::steady_clock::now() - t0;
            sp.tdraft += std::chrono::duration<double>(elapsed).count();
            // draft() has already waited for the host guesses. Count this invocation at its own boundary.
            if (draft_prof.on) draft_prof.collect(std::chrono::duration<double, std::milli>(elapsed).count(), n);
        }
        if (int(g.size()) > room) g.resize(size_t(std::max(0, room)));
        // Keep the count of guesses (the drafter's, lookup's, or the drafter's agreeing prefix continued by lookup's)
        // with the most expected tokens per ms.
        auto rate = [&](const std::vector<float>& ch, int& bk) {
            double best = 1.0 / cost[0], ex = 1.0, pr = 1.0;
            bk = 0;
            for (int j = 0; j < int(ch.size()); ++j) {
                pr *= ch[size_t(j)];
                ex += pr;
                if (ex / cost[j + 1] > best) { best = ex / cost[j + 1]; bk = j + 1; }
            }
            return best;
        };
        std::vector<float> cd(g.size());
        for (size_t j = 0; j < g.size(); ++j) cd[j] = sp.qk[prob_bucket(probs[j])];
        int bd = 0, bl = 0, L = 0, lsrc = 0;
        const double rd = rate(cd, bd);
        double rl = -1;
        std::vector<float> cl;
        if (!gl.empty()) {
            while (L < int(g.size()) && L < int(gl.size()) && g[size_t(L)] == gl[size_t(L)]) ++L;
            cl.resize(gl.size());
            for (int j = 0; j < int(gl.size()); ++j)
                cl[size_t(j)] = j < L ? std::max(cd[size_t(j)], ql)
                              : j == L && L < int(g.size()) ? std::min(ql, 1.0f - cd[size_t(j)]) : ql;
            rl = rate(cl, bl);
        }
        if (rl > rd) {
            g = gl; g.resize(size_t(bl)); lsrc = std::min(L, bl);
            ++sp.lk_rounds[L > 0 ? 2 : 1];
        } else {
            g.resize(size_t(bd)); lsrc = bd;
            ++sp.lk_rounds[0];
        }
        // The worker already committed cur_tok to the JSON cursor. Plan the chosen
        // chain on a copy, keeping the correction row before an illegal or stop draft.
        std::array<int32_t, verify_max> tk;
        std::optional<JsonVerifyPlan> plan;
        if (!g.empty()) {
            tk[0] = cur_tok;
            std::copy(g.begin(), g.end(), tk.begin() + 1);
            if (constrained) {
                plan.emplace(json_verify_plan(tk.data(), int(g.size()) + 1));
                if (!plan->rows()) return;
                g.resize(size_t(plan->rows() - 1));
            }
        }
        ++sp.kchose[g.size()];
        if (position >= qmin && plain_skip > 0) {
            if (!g.empty()) sp.plain_run = 0;
            else if (drafted && ++sp.plain_run >= 3) { sp.skip_drafts = plain_skip; sp.plain_run = 0; }
        }
        auto score_lookup = [&](const int32_t* y, int a) {
            if (!lnn) return;
            for (int n = 2; n <= 4; ++n) { sp.lk_n[n] *= lk_decay; sp.lk_k[n] *= lk_decay; }
            for (int j = 0; j < int(gl.size()) && j <= a; ++j) {
                sp.lk_n[lnn] += 1;
                if (gl[size_t(j)] != y[j]) break;
                sp.lk_k[lnn] += 1;
            }
        };
        using wall = std::chrono::steady_clock;
        const auto tc0 = wall::now();
        if (g.empty()) {
            out_tokens.reserve(1);
            const int32_t next = forward_chunk(&cur_tok, 1, true);
            sp.tcheck[1] += std::chrono::duration<double>(wall::now() - tc0).count(); ++sp.ncheck[1];
            if (lnn && !gl.empty()) {
                for (int n = 2; n <= 4; ++n) { sp.lk_n[n] *= lk_decay; sp.lk_k[n] *= lk_decay; }
                sp.lk_n[lnn] += 1;
                if (gl[0] == next) sp.lk_k[lnn] += 1;
            }
            out_tokens.assign(1, next);
            ++sp.plain;
            try {
                write_rows(0, 1, true);
            } catch (...) {
                usable = false;
                out_tokens.clear();
                throw;
            }
            return;
        }
        const int m = int(g.size()) + 1;
        const int32_t* y = check(tk.data(), m, plan ? &*plan : nullptr);
        const auto tc1 = wall::now();
        sp.tcheck[m] += std::chrono::duration<double>(tc1 - tc0).count(); ++sp.ncheck[m];
        int a = 0;
        while (a < int(g.size()) && g[size_t(a)] == y[a] && !is_stop(y[a])) ++a;
        for (int j = 0; j <= a && j < int(g.size()); ++j) {
            if (j >= lsrc) { ++sp.lk_used; if (j < a) ++sp.lk_kept; continue; }
            const int b = prob_bucket(probs[j]);
            ++sp.pb_n[b];
            if (j < a) ++sp.pb_k[b];
            if (position >= qmin)   // (Win #62: the context after the check, before the accept)
                sp.qk[b] = float((double(sp.pb_k[b]) + 4.0 * qk_base[b]) / (double(sp.pb_n[b]) + 4.0));
        }
        std::array<int32_t, verify_max> yk{};
        if (json_active()) {
            for (int j = 0; j <= a; ++j) {
                if (y[j] < 0) {
                    usable = false;
                    throw sampler::JsonDeadEnd();
                }
            }
        }
        std::copy_n(y, a + 1, yk.data());
        out_tokens.reserve(size_t(a + 1));
        accept(a + 1);
        sp.taccept += std::chrono::duration<double>(wall::now() - tc1).count();
        score_lookup(yk.data(), a);
        out_tokens.assign(yk.begin(), yk.begin() + a + 1);
        ++sp.checks; sp.guessed += long(g.size()); sp.kept += a;
        if (out_drafted) *out_drafted = int(g.size());
        if (out_accepted) *out_accepted = a;
        try {
            write_rows(0, a + 1, false);
        } catch (...) {
            usable = false;
            out_tokens.clear();
            throw;
        }
    }

    // End of a request: with set_spec_stats(true) and a drafter, the [spec] summary of the request that just ran (once;
    // reset() and the destructor call it too, so no request's counters are dropped).
    void finish_request_stats(std::FILE* f) {
        if (spec_stats && df2 && spec_dirty) print_spec_stats(f);
        spec_dirty = false;
    }
    // Win #62-style [spec] summary of the current request.
    void print_spec_stats(std::FILE* f) const {
        const auto& sp = spec;
        std::fprintf(f, "[spec] %ld checks (%ld guesses, %ld kept: %.1f %%), %ld plain steps; %.2f tokens per check; drafting %.3f s\n",
                     sp.checks, sp.guessed, sp.kept, sp.guessed ? 100.0 * double(sp.kept) / double(sp.guessed) : 0.0, sp.plain,
                     sp.checks ? 1.0 + double(sp.kept) / double(sp.checks) : 0.0, sp.tdraft);
        std::fprintf(f, "[spec] lookup: rounds checking the drafter's (or no) / lookup's / merged guesses %ld / %ld / %ld (%ld without drafting); lookup guesses kept %ld of %ld\n",
                     sp.lk_rounds[0], sp.lk_rounds[1], sp.lk_rounds[2], sp.lk_skipped, sp.lk_kept, sp.lk_used);
        std::fprintf(f, "[spec] guesses checked per round:");
        for (int k = 0; k <= spec_max; ++k) std::fprintf(f, " %d x%ld", k, sp.kchose[k]);
        std::fprintf(f, "\n[spec] plain-streak draft skips: %ld\n[spec] kept by the drafter's probability:", sp.draft_skipped);
        for (int b = 0; b < 10; ++b) if (sp.pb_n[b]) std::fprintf(f, " 0.%d+ %ld/%ld", b, sp.pb_k[b], sp.pb_n[b]);
        std::fprintf(f, "\n");
        if (std::getenv("INK_SPEC_TIMES")) {
            std::fprintf(f, "[spec] ms per step by rows:");
            for (int m = 1; m <= verify_max; ++m)
                if (sp.ncheck[m]) std::fprintf(f, " %d: %.2f x%ld", m, 1e3 * sp.tcheck[m] / double(sp.ncheck[m]), sp.ncheck[m]);
            std::fprintf(f, "; accept %.3f ms per check\n", sp.checks ? 1e3 * sp.taccept / double(sp.checks) : 0.0);
            if (!sp.prepared) std::fprintf(f, "[spec] shortlist: not prepared (no draft this request)\n");
            else if (sp.prep.reused) std::fprintf(f, "[spec] shortlist: device map reused, %.3f ms\n", 1e3 * sp.tprep);
            else std::fprintf(f, "[spec] shortlist: %d of %d tiles regathered in %d launches, %.3f ms\n",
                              sp.prep.gathered_tiles, sp.prep.total_tiles, sp.prep.launches, 1e3 * sp.tprep);
        }
    }

private:
    // Win #62's speculation policy (inkling2/tools/ink_run.cpp, INK_SPEC=7 with the DFlash-2 calibration), restated.
    static constexpr int spec_limit = 7, qmin = 2048, plain_skip = 8;
    int spec_max = spec_limit;   // the draft ceiling of this graph (attach_dflash2's spec_k, 1..spec_limit)
    static constexpr double kv1 = 6.2e-5, kvx = 3.85e-6, lk_decay = 0.9;
    static constexpr float lk_skip = 0.8f;
    static constexpr float qk_base[10] = {0.12f, 0.16f, 0.25f, 0.35f, 0.41f, 0.48f, 0.58f, 0.64f, 0.74f, 0.935f};
    // Mixed-policy step cost (ms) for 1..8 rows (INK_SPEC_COST overrides and disables adaptivity). After 64
    // proposals, cumulative tokens/check >=4.0 (kept >=3*checks) selects the measured 15 ms M=8 arm; shorter chains
    // keep this mixed arm. Code/Code256 and Haiku/Long measured best on opposite sides of that cutoff.
    double cost0[verify_max] = {9.5, 13.9, 16.2, 17.5, 19.1, 20.3, 21.5, 22.6};
    bool adapt_m8 = true;
    static int prob_bucket(float p) { return !(p > 0.0f) ? 0 : p >= 0.9f ? 9 : int(p * 10.0f); }
    struct SpecState {
        // Prompt lookup index: for n = 2..4 each n-gram's most recent start among those ending before the newest token.
        std::unordered_map<uint64_t, int> ngrams[3];
        int upto[3] = {0, 0, 0};
        double lk_n[5] = {4, 4, 4, 4, 4}, lk_k[5] = {1, 1, 1, 1, 1};
        float qk[10] = {0.12f, 0.16f, 0.25f, 0.35f, 0.41f, 0.48f, 0.58f, 0.64f, 0.74f, 0.935f};
        long pb_n[10] = {}, pb_k[10] = {};
        int plain_run = 0, skip_drafts = 0;
        long checks = 0, plain = 0, guessed = 0, kept = 0, kchose[8] = {}, lk_rounds[3] = {};
        long lk_skipped = 0, lk_used = 0, lk_kept = 0, draft_skipped = 0;
        double tdraft = 0;
        double tcheck[verify_max + 1] = {}, taccept = 0;   // host wall seconds (INK_SPEC_TIMES report)
        long ncheck[verify_max + 1] = {};
        bool prepared = false;
        int64_t prep_len = -1;   // D17: seen.size() at this request's first decode step (-1: none yet)
        ink_df2::Drafter::PrepareStats prep;   // what that preparation did (INK_SPEC_TIMES report)
        double tprep = 0;
        static uint64_t key(const int32_t* p, int n) {
            uint64_t h = 1469598103934665603ull ^ uint64_t(n);
            for (int i = 0; i < n; ++i) { h ^= uint32_t(p[i]); h *= 1099511628211ull; }
            return h;
        }
        int find(const std::vector<int32_t>& hist, int H, int n) {
            if (n < 2 || n > 4 || H - 1 < n) return -1;
            for (int m = 2; m <= 4; ++m) {
                auto& mm = ngrams[m - 2];
                for (int s = upto[m - 2]; s + m <= H - 1; ++s) mm[key(hist.data() + s, m)] = s;
                upto[m - 2] = std::max(upto[m - 2], H - m);
            }
            const auto it = ngrams[n - 2].find(key(hist.data() + H - n, n));
            if (it == ngrams[n - 2].end()) return -1;
            const int st = it->second;
            return std::equal(hist.begin() + st, hist.begin() + st + n, hist.end() - n) ? st : -1;
        }
    } spec;
    static bool defer_shortlist() {
        static const bool on = [] {
            const char* e = std::getenv("B70_INK_D17");
            return !(e && std::string(e) == "0");
        }();
        return on;
    }
    // The drafter shortlist from the first sp.prep_len history ids. That prefix cannot change before the request
    // ends: seen only grows, accept() rolls back to no earlier than its check's position (>= the first decode step's
    // length), and reset()/restore_state() clear seen and spec together. Fail closed if that ever stops holding.
    void prepare_shortlist(SpecState& sp) {
        if (sp.prep_len < 0 || size_t(sp.prep_len) > seen.size())
            throw std::logic_error("Inkling DFlash-2 shortlist: the history prefix changed before preparation");
        const auto t0 = std::chrono::steady_clock::now();
        {
            ScopedProfSink sink(&draft_prof, "drafter_shortlist");
            df2->prepare(seen.data(), size_t(sp.prep_len));
        }
        sp.tprep = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        // prepare() waits for its uploads and gathers internally. Amortize this setup over actual draft calls.
        if (draft_prof.on) {
            draft_prof.add_host("drafter_shortlist", sp.tprep * 1000.0);
            // Fold the gathers here: other steps may run before the next draft, which must not count into its GPU span.
            draft_prof.collect(sp.tprep * 1000.0, 0);
            --draft_prof.steps;
        }
        sp.prep = df2->last_prepare();
        sp.prepared = true;
    }
    std::unique_ptr<ink_df2::Drafter> df2;
    std::vector<int32_t> seen;     // DFlash-2 request history: prompt and committed tokens
    int future_tokens = 0;
    // Profiler phase of a one-row forward_chunk: announced as a prompt chunk, and whether the loop's closing call is due.
    bool prompt_hint_ = false, prompt_closing_ = false;
    bool spec_stats = false;
    bool spec_dirty = false;       // the current request ran a drafted or plain step since its stats were printed
    std::ostream* gen_sink = nullptr;

    void write_rows(int r0_, int n, bool last) {
        if (!gen_sink) return;
        for (int r = r0_; r < r0_ + n; ++r) {
            const auto row = last ? read_last_logits() : read_logits_row(r);
            gen_sink->write(reinterpret_cast<const char*>(row.data()), std::streamsize(row.size() * sizeof(float)));
        }
    }

    // Wave-10B: replace the picks of logits rows [first, first + n) (softcapped in place by the head; row stride
    // head_rows, ids head_first + j) with sampled ones. Logits row j is token m - rows + j of this step, at
    // position + m - rows + j (position not yet advanced). A check row j is penalized over the history +
    // tokens[1..j] (tokens[0] is the committed token already in the history), so it equals the one-row step at
    // that position; a regular step's rows only see the history (the engine appended the whole chunk). Padded head columns are set to -inf (never live);
    // TP ranks hand the host <= 2 KiB per row each, never a full logit gather.
    void sample_step_rows(const int32_t* tokens, int m, int rows, int first, int n, bool is_check,
                          const JsonVerifyPlan* plan) {
        if (n < 1 || n > int(checked_ids.size())) throw std::logic_error("Inkling sampling rows");
        std::vector<sampler::RankLogits> rl;
        rl.reserve(ranks.size());
        for (auto& rk : ranks) {
            const int slice = std::min(rk->head_rows, vocab - rk->head_first);
            float* rows0 = rk->logits_buf + size_t(first) * size_t(rk->head_rows);
            if (slice < rk->head_rows)
                for (int i = 0; i < n; ++i)
                    rk->dc.q.fill(rows0 + size_t(i) * size_t(rk->head_rows) + size_t(slice),
                                  -std::numeric_limits<float>::infinity(), size_t(rk->head_rows - slice));
            rl.push_back(sampler::RankLogits{&rk->dc.q, rows0, uint32_t(rk->head_rows), uint32_t(rk->head_first)});
        }
        std::vector<uint64_t> abs_pos(static_cast<size_t>(n));
        std::vector<std::vector<int32_t>> hist(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            const int row = first + i;
            const int tok = m - rows + row;
            abs_pos[size_t(i)] = uint64_t(position) + uint64_t(tok);
            hist[size_t(i)] = (is_check && tok > 0) ? sampling_row_history(tokens + 1, size_t(tok))
                                                    : sampling_row_history();
        }
        std::vector<uint32_t> picks(static_cast<size_t>(n));
        sample_target_rows_tp(rl, uint32_t(n), abs_pos.data(), hist, picks.data(), plan);
        for (int i = 0; i < n; ++i) {
            uint32_t id = picks[size_t(i)];
            if (id >= uint32_t(vocab)) {
                if (json_active()) {
                    if (i == 0) throw sampler::JsonDeadEnd();
                    checked_ids[size_t(i)] = -1;
                    continue;
                }
                id = 0;
            }
            checked_ids[size_t(i)] = int32_t(id);
        }
    }

    // is_prompt only files a one-row step under the prompt's profile. Several unchecked rows are always a prompt.
    void step(const int32_t* tokens, int m, int rows, bool is_check, const JsonVerifyPlan* plan = nullptr,
              bool is_prompt = false) {
        using ProfPhase = Inkling2Rank::ProfPhase;
        const ProfPhase phase = is_check ? ProfPhase::Verify : is_prompt || m > 1 ? ProfPhase::Prefill : ProfPhase::Decode;
        if (!usable) throw std::logic_error("Reset Inkling2Graph after a failed forward");
        if (checked_rows) throw std::logic_error("Accept the checked Inkling rows first");
        if (!tokens || m < 1 || m > batch || m > capacity - position)
            throw std::invalid_argument("Invalid Inkling token count or context overflow");
        // The rows the picture ids stand for now (a state records them).
        std::vector<ink_state::PictureSlot> new_pictures;
        for (int i = 0; i < m; ++i) {
            const int32_t id = tokens[i];
            if (id >= 0 && id < vocab) continue;
            if (!is_picture(id)) throw std::out_of_range("Inkling token ID");
            if (!picture_projector_matches(id))
                throw std::invalid_argument("Inkling picture projector precision changed. Re-register the picture before use.");
            new_pictures.push_back({uint64_t(position) + uint64_t(i), picture_digests.at(id)});
        }
        usable = false;
        last_row = -1;
        valid_logits_rows = 0;
        committed_next = -1;
        const bool keep = is_check && m > 1;
        bool capture_taps = true;
        int ring_from = m;   // the first row of this step whose taps reach the drafter-context ring
        // #187: a decode step (keep_tap_ring_ false) leaves the ring and its interval alone
        const bool keep_ring = keep_tap_ring_;
        std::function<void()> inject;
        if (df2 && !is_check) {
            // Prompt rows more than a window before the end of the prompt are never read by a draft.
            const int64_t end_est = int64_t(position) + m + future_tokens;
            const int skip = int(std::clamp(end_est - ink_df2::WIN, int64_t(position), int64_t(position) + m) - position);
            // A wholly skipped span updates the draft cursors without reading taps.
            // Keep the callback and continue capturing checks for the subsequent accept().
            capture_taps = skip < m;
            ring_from = std::min(m, std::max(skip, m - ink_df2::WIN));
            inject = [this, m, skip, keep_ring, phase] {
                ScopedProfSink inj(r0().profile(phase), "drafter_context");
                df2->inject(r0().taps, position, m, skip);
                if (!keep_ring) return;
                const int from = std::max(skip, m - ink_df2::WIN);
                ring_put(position + from, m - from, r0().taps + size_t(from) * ink_df2::FCAT);
            };
        }
        const std::function<void()> none;
        try {
            coll.run([&](int r) {
                auto& rk = *ranks[size_t(r)];
                {   // K/V page growth belongs to the step that needs it: its launches and its time
                    ProfAccum* prof = rk.profile(phase);
                    ScopedProfSink sink(prof, "kv_grow");
                    const double t0 = prof->on ? now_s() : 0.0;
                    rk.ensure_vmm_kv_rank(position + m);
                    if (prof->on) prof->wall_ms += (now_s() - t0) * 1e3;
                }
                rk.run_step(tokens, m, position, rows, keep, checked_ids.data(),
                            capture_taps, r == 0 ? inject : none, phase);
            });
        } catch (...) {
            drain_all();
            coll.resync();
            resync_exchange();
            throw;
        }
        if (rows && world > 1) {
            merge_picks(keep ? rows : 1);
            if (dump_head) dump_assembled_head(rows);
        }
        if (rows && logits_selection_active()) [[unlikely]] {
            same_slot_guard_.invalidate();   // #819: only unconstrained greedy requests use one
            try {
                sample_step_rows(tokens, m, rows, keep ? 0 : rows - 1, keep ? rows : 1, is_check, plan);
            } catch (...) {
                // coll.run has joined every rank. Leave TP aborted until reset() rearms it.
                if (world > 1) coll.barrier.abort();
                drain_all();
                throw;
            }
        }
        future_tokens = 0;
        if (df2) seen.insert(seen.end(), tokens, tokens + m);
        if (df2 && !is_check && keep_ring) taps_written(position + ring_from, position + m);
        fed_pictures.insert(fed_pictures.end(), new_pictures.begin(), new_pictures.end());
        position += m;
        valid_logits_rows = rows;
        last_row = rows ? rows - 1 : -1;
        // Slot 0 holds the last row's pick after a regular step (world 1: run_step; TP: merge_picks of one row); a
        // check's picks wait for accept().
        committed_next = rows && !keep ? checked_ids[0] : -1;
        usable = true;
    }
};

} // namespace b70
