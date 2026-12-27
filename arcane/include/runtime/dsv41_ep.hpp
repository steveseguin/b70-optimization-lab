#pragma once
// runtime/dsv41_ep.hpp — DeepSeek-V4.1 six-card expert-parallel (EP=6) placement, routing plan and
// transport (Wave-17G Track A2). Blueprint: notes/2026-12-12-deepseek41-6xb70-blueprint.md
// ("Placement and expert exchange", "Compressed KV" mirrors of source 20).
//
// Part A (always compiled, also under -DB70_SHARED_HOST_ONLY with zero SYCL / Level Zero includes):
//   block ownership, route-plan partition (token, slot, local expert, weight) and the exact ordered combine
//   oracles for the target (six slots) and DSpark (three slots), adding shexp last.
// Part B (SYCL): Dsv41Ep6Comm, four collective primitives. Every primitive moves bytes only (memcpy), so the
//   staged and P2P transports are 0-ULP identical by construction; the only arithmetic is the owner-side
//   ordered combine, which folds the same slots in the same order on both transports.
// Part A2 / B2 (Wave-22T Track A): Dsv41PlacementPlan and Dsv41EpComm, the same placement and primitives for
//   1..8 ranks (uniform or per-card VRAM budgets). The six-rank API is unchanged; make_uniform(6) is its layout.
//   Gate: arcane/tests/test_dsv41_ep_topology_cpu.py.
//
// Transport (B70_DSV41_EP_P2P, resolved with --p2p / B70_TP_P2P by resolve_dsv41_ep_p2p_mode in
// dsv41_ep_p2p_policy.hpp: explicit --p2p auto|off / --no-p2p first, then B70_TP_P2P=0 -> 0, then this variable):
//   auto (default) Level Zero IPC peer reads on directed edges between distinct physical devices where
//                  zeDeviceCanAccessPeer + zeMemOpenIpcHandle + an import tag readback succeed; staged elsewhere.
//   1              try IPC on every cross-context edge (also same physical device), fall back edge by edge.
//   0              pageable host staging everywhere.
//   B70_DSV41_EP_GATHER_RUNS=0 restores one owner gather copy per hit.
//   B70_DSV41_CAND_SHARE=0 restores independent candidate exports for the two mirrors.
//   B70_DSV41_EP_OVERLAP=0 restores waited dispatch and per-rank gather fences.
//   B70_DSV41_EP_PREPACK_META=0 prepares peer metadata after the phase and activation waits.
//   B70_DSV41_EP_EARLY_SLOTMAP=0 uploads large direct slot maps after the experts.
//   B70_DSV41_EP_SLOTMAP192=0 restores the pageable upload for 97..192 slots (default 1: inline 192-slot map).
//   B70_DSV41_EP6_PARALLEL_DISPATCH=1 enables the prepared all-P2P rank workers (default 0; unprofiled W32 decode regressed 0.9904x in Wave-25R).
//   B70_DSV41_EP6_SPIN_ITERS sets the rank worker spin budget before sleeping (default 8192, 0 parks immediately).
//   B70_DSV41_EP_PARALLEL_PULL=0 pairs each pull with its local expert submission in sequential dispatch.
//   B70_DSV41_EP_PREFILL_PEER_FIRST=0 disables peer-first sequential prepared dispatch at M >= 128
//   unless B70_DSV41_EP_PEER_FIRST=1 explicitly requests it at every M.
//   B70_DSV41_EP_SORT_DISPATCH=0 restores ascending-rank peer pulls and launches (default: most hits first).
//   B70_DSV41_SINGLE_HOP_HANDOFF=0 restores the owner-state copy into the exchange region and both host waits.
//   B70_DSV41_EP_FUSED_HC_COMBINE=0 restores separate EP and HC launches at M=6 and M=32.
//   B70_DSV41_EP_VEC4_COMBINE=0 forces scalar loads in the device slot-table combine.
//   B70_DSV41_EP_LARGE_DIRECT_COMBINE=0 restores the gather above 96 slots (also disables inline 192-slot direct combine).
//   Queues sharing one SYCL context (the --single-card 6-queue test) use direct device copies unless mode 0.
//   Pull model: the producer stages into its OWN exported exchange region (dedicated zeMemAllocDevice BO, so
//   exporting never exports a SYCL USM pool), waits (producer-ready), then the reader copies from its IPC import
//   and waits (reader-done) before the phase is reused.
//
// Collective staging uses ordinary 4096-byte aligned pageable RAM (b70::PageAlignedBuffer). The separate
// router readback can use pinned USM. Every pageable copy is followed by its own wait (NEO 26.44 event-chained
// pageable copies can hang). IPC export handles are never put, and since zeMemFree closes NEO's internal
// dma-buf FD without evicting NEO's FD-keyed importer cache, release() parks retired FD slots on /dev/null
// (capped at 128 FDs/process) while allocate_and_connect() verifies a per-instance monotonic atomic tag.

#include "platform.hpp"
#include "dsv41_ep_p2p_policy.hpp"
#include "pinned_host_store.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

// Wave-22V: rank workers mirror the caller's thread-local VerifyScope / DrafterScope (kernel-family selection).
#if __has_include("dispatch_m.hpp")
  #include "dispatch_m.hpp"
  #define B70_DSV41_EP_HAS_DISPATCH_M 1
#endif

#ifndef B70_SHARED_HOST_ONLY
  #include "../kernels/norm_hc/xe2_dsv41_hc.hpp"
  #include "pci_bdf.hpp"
  #include "ze_dyn_loader.hpp"
  #include <sycl/sycl.hpp>
  #include <sycl/ext/intel/experimental/grf_size_properties.hpp>
  #if defined(__linux__)
    #include <fcntl.h>
    #include <unistd.h>
  #endif
  // device.hpp needs the engine include path (-I include/loaders for gguf.hpp). Without it this header still
  // compiles: preflight_vram_6cards is a template over any per-card context exposing dev/pci_bdf/card_idx.
  #if __has_include("gguf.hpp") && __has_include("safetensors.hpp")
    #include "device.hpp"
    #define B70_DSV41_EP_HAS_DEVICE_CONTEXT 1
  #endif
  #if __has_include(<level_zero/ze_api.h>) && __has_include(<sycl/ext/oneapi/backend/level_zero.hpp>)
    #include <level_zero/ze_api.h>
    #include <sycl/ext/oneapi/backend/level_zero.hpp>
    #define B70_DSV41_EP_HAS_L0 1
  #endif
#endif

namespace b70::dsv41_ep {

// =====================================================================================================
// Part A — host-only core
// =====================================================================================================
inline constexpr int kEpRanks = 6;
inline constexpr int kNumBlocks = 40;
inline constexpr int kTotalExperts = 384;
inline constexpr int kExpertsPerRank = 64;
inline constexpr int kTopK = 6;
inline constexpr int kDsparkTotalExperts = 128;
inline constexpr int kDsparkTopK = 3;
inline constexpr std::array<int, kEpRanks> kDsparkRankExperts = {22, 22, 21, 21, 21, 21};
inline constexpr int kEmbd = 5120;
inline constexpr int kHcStreams = 4;
inline constexpr int kCompRowHalfs = 640;  // 512 latent + 128 index K, full 16-bit
inline constexpr int kEmbdOwnerRank = 4;
inline constexpr int kHeadOwnerRank = 5;
inline constexpr int kSource20OwnerRank = 3;
inline constexpr std::array<int, 2> kSource20MirrorRanks = {4, 5};
inline constexpr int kStreamFloats = kHcStreams * kEmbd;  // 20480 per token

struct RankCopyTiming {
    double enq_ms = 0, wait_ms = 0;
    size_t bytes = 0;
    double batch_ms = 0;  // wall time on the first rank of each window
};

// A pageable blob can be released by the caller as soon as this returns or throws.
// Submissions are contiguous, so [first, touched_end) includes even a partial submit.
template <class ValidateFn, class QueueFn, class SubmitFn>
void hc_batched_rank_copies(int nr, int batch_width, ValidateFn&& validate_rank, QueueFn&& get_q,
                            SubmitFn&& submit_rank, RankCopyTiming* timings = nullptr) {
    if (nr <= 0) return;
    const int width = std::clamp(batch_width, 1, nr);
    for (int r = 0; r < nr; ++r) validate_rank(r);
    using Clock = std::chrono::steady_clock;
    const auto start = [&] { return timings ? Clock::now() : Clock::time_point{}; };
    const auto elapsed = [](auto t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    for (int first = 0; first < nr; ) {
        const int end = first + std::min(nr - first, width);
        int touched_end = first;
        const auto batch_t0 = start();
        try {
            for (int r = first; r < end; ++r) {
                touched_end = r + 1;
                const auto t0 = start();
                submit_rank(r);
                if (timings) timings[r].enq_ms = elapsed(t0);
            }
            for (int r = first; r < end; ++r) {
                const auto t0 = start();
                get_q(r).wait_and_throw();
                if (timings) timings[r].wait_ms = elapsed(t0);
            }
        } catch (...) {
            for (int r = first; r < touched_end; ++r) {
                try { get_q(r).wait(); } catch (...) {}
            }
            throw;
        }
        if (timings) timings[first].batch_ms = elapsed(batch_t0);
        first = end;
    }
}

static_assert(kExpertsPerRank * kEpRanks == kTotalExperts);
static_assert(kTopK == kEpRanks, "combine folds exactly six slots");
static_assert(kDsparkTopK <= kTopK, "DSpark must fit the existing per-phase exchange buffers");
static_assert([] {
    int total = 0;
    for (int n : kDsparkRankExperts) total += n;
    return total == kDsparkTotalExperts;
}());

inline size_t checked_mul(size_t a, size_t b, const char* msg) {
    if (a && b > SIZE_MAX / a) throw std::invalid_argument(msg);
    return a * b;
}

inline bool ranges_overlap_bytes(const void* a, size_t na, const void* b, size_t nb) noexcept {
    if (!a || !b || !na || !nb) return false;
    const auto pa = reinterpret_cast<uintptr_t>(a);
    const auto pb = reinterpret_cast<uintptr_t>(b);
    if (na > UINTPTR_MAX - pa || nb > UINTPTR_MAX - pb) return true;
    return pa < pb + nb && pb < pa + na;
}

// From steveseguin, PR #357 (89163f7db0eb, #356): a single waited copy of the
// [int32 IDs | float weights] router result, with no padding between views.
constexpr size_t ep6_router_id_bytes(size_t slots) noexcept { return slots * sizeof(int32_t); }
constexpr size_t ep6_router_packet_bytes(size_t slots) noexcept {
    return ep6_router_id_bytes(slots) + slots * sizeof(float);
}
static_assert(sizeof(int32_t) % alignof(float) == 0);

template <bool Pinned, class Queue>
void read_ep6_router_packet_impl(Queue& q, const std::byte* device, std::byte* staging,
                                 int32_t* ids, float* weights, size_t slots) {
    if constexpr (Pinned || requires { q.is_in_order(); }) {
        if (!q.is_in_order()) throw std::invalid_argument("read_ep6_router_packet: queue must be in-order");
    }
    if (!slots || slots > SIZE_MAX / (sizeof(int32_t) + sizeof(float)) ||
        !device || !staging || !ids || !weights)
        throw std::invalid_argument("read_ep6_router_packet: invalid slot count or null pointer");
    const size_t ids_bytes = ep6_router_id_bytes(slots);
    const size_t w_bytes = slots * sizeof(float);
    const size_t packet_bytes = ids_bytes + w_bytes;
    if (ranges_overlap_bytes(staging, packet_bytes, ids, ids_bytes) ||
        ranges_overlap_bytes(staging, packet_bytes, weights, w_bytes) ||
        ranges_overlap_bytes(ids, ids_bytes, weights, w_bytes))
        throw std::invalid_argument("read_ep6_router_packet: overlapping host destination buffers");
    if constexpr (Pinned) {
        if (ranges_overlap_bytes(device, packet_bytes, staging, packet_bytes) ||
            ranges_overlap_bytes(device, packet_bytes, ids, ids_bytes) ||
            ranges_overlap_bytes(device, packet_bytes, weights, w_bytes))
            throw std::invalid_argument("read_ep6_router_packet_pinned: overlapping source and destination");
#ifdef B70_SHARED_HOST_ONLY
        // Model the kernel's alignment and completion contract with a delayed host copy.
        if ((reinterpret_cast<uintptr_t>(device) | reinterpret_cast<uintptr_t>(staging)) & 3u)
            throw std::invalid_argument("read_ep6_router_packet_pinned: unaligned packet");
        q.memcpy(staging, device, packet_bytes);
        q.wait_and_throw();
#else
        b70::store_words_to_pinned_host(q, device, staging, packet_bytes);
#endif
    } else {
        q.memcpy(staging, device, packet_bytes);
        q.wait_and_throw();
    }
    std::memcpy(ids, staging, ids_bytes);
    std::memcpy(weights, staging + ids_bytes, w_bytes);
}

template <class Queue>
void read_ep6_router_packet(Queue& q, const std::byte* device, std::byte* pageable,
                            int32_t* ids, float* weights, size_t slots) {
    read_ep6_router_packet_impl<false>(q, device, pageable, ids, weights, slots);
}

// Pinned storage belongs to the producer queue's context and holds one full packet.
template <class Queue>
void read_ep6_router_packet_pinned(Queue& q, const std::byte* device, std::byte* pinned,
                                   int32_t* ids, float* weights, size_t slots) {
    read_ep6_router_packet_impl<true>(q, device, pinned, ids, weights, slots);
}

#ifndef B70_SHARED_HOST_ONLY
// Wave-28T: read_ep6_router_packet_pinned in two halves, so the caller can queue work that neither writes `device`
// nor touches `pinned` behind the store and still wait only for the store. Same PinnedHostStoreWordsKernel launch.
inline sycl::event enqueue_ep6_router_packet_pinned(sycl::queue& q, const std::byte* device, std::byte* pinned,
                                                    size_t slots) {
    if (!q.is_in_order()) throw std::invalid_argument("enqueue_ep6_router_packet_pinned: queue must be in-order");
    if (!slots || slots > SIZE_MAX / (2 * (sizeof(int32_t) + sizeof(float))) || !device || !pinned)
        throw std::invalid_argument("enqueue_ep6_router_packet_pinned: invalid slot count or null pointer");
    const size_t bytes = ep6_router_packet_bytes(slots);
    if (((reinterpret_cast<uintptr_t>(device) | reinterpret_cast<uintptr_t>(pinned)) & 3u) ||
        ranges_overlap_bytes(device, bytes, pinned, bytes))
        throw std::invalid_argument("enqueue_ep6_router_packet_pinned: unaligned or overlapping packet");
    constexpr size_t wg = 64;
    const size_t words = bytes / sizeof(uint32_t);
    return q.parallel_for(sycl::nd_range<1>{sycl::range<1>{(words + wg - 1) / wg * wg}, sycl::range<1>{wg}},
                          b70::PinnedHostStoreWordsKernel{device, pinned, words});
}

inline void finish_ep6_router_packet_pinned(sycl::event& stored, const std::byte* pinned, int32_t* ids,
                                            float* weights, size_t slots) {
    if (!slots || slots > SIZE_MAX / (2 * (sizeof(int32_t) + sizeof(float))))
        throw std::invalid_argument("finish_ep6_router_packet_pinned: invalid slot count");
    const size_t ids_bytes = ep6_router_id_bytes(slots), w_bytes = slots * sizeof(float);
    if (!pinned || !ids || !weights || ranges_overlap_bytes(pinned, ids_bytes + w_bytes, ids, ids_bytes) ||
        ranges_overlap_bytes(pinned, ids_bytes + w_bytes, weights, w_bytes) ||
        ranges_overlap_bytes(ids, ids_bytes, weights, w_bytes))
        throw std::invalid_argument("finish_ep6_router_packet_pinned: null or overlapping host buffers");
    stored.wait_and_throw();
    std::memcpy(ids, pinned, ids_bytes);
    std::memcpy(weights, pinned + ids_bytes, w_bytes);
}
#endif

// Caller serializes records. Native int32 header followed by global expert IDs
// in token/slot order, before any rank-local remapping.
inline void write_ep6_route_trace(std::FILE* file, int layer, int M, bool verify, const int32_t* ids) {
    if (!file || !ids || M <= 0 || layer < 0 || layer >= kNumBlocks)
        throw std::invalid_argument("EP6 route trace: invalid record");
    const int32_t header[] = {layer, M, verify ? 1 : 0};
    const size_t slots = size_t(M) * kTopK;
    if (std::fwrite(header, sizeof(header), 1, file) != 1 ||
        std::fwrite(ids, sizeof(int32_t), slots, file) != slots)
        throw std::runtime_error("DeepSeek41: route trace write failed");
}

// Exact blueprint split: 0-7 | 8-13 | 14-19 | 20-27 | 28-31 | 32-39.
constexpr int block_owner_or_neg(int il) noexcept {
    if (il < 0 || il >= kNumBlocks) return -1;
    if (il < 8) return 0;
    if (il < 14) return 1;
    if (il < 20) return 2;
    if (il < 28) return 3;
    if (il < 32) return 4;
    return 5;
}

constexpr int block_owner(int il) {
    const int r = block_owner_or_neg(il);
    if (r < 0) throw std::out_of_range("dsv41_ep::block_owner: block index outside [0, 40)");
    return r;
}

static_assert(block_owner_or_neg(0) == 0 && block_owner_or_neg(7) == 0 && block_owner_or_neg(8) == 1);
static_assert(block_owner_or_neg(13) == 1 && block_owner_or_neg(14) == 2 && block_owner_or_neg(19) == 2);
static_assert(block_owner_or_neg(20) == 3 && block_owner_or_neg(27) == 3 && block_owner_or_neg(28) == 4);
static_assert(block_owner_or_neg(31) == 4 && block_owner_or_neg(32) == 5 && block_owner_or_neg(39) == 5);
static_assert(block_owner_or_neg(-1) == -1 && block_owner_or_neg(40) == -1);
static_assert(block_owner_or_neg(20) == kSource20OwnerRank);

// Target only. The loader and the host router must use opposite directions
// of the same permutation. DSpark keeps its own unequal rank partitions.
struct Ep6BlockPlacement {
    using Table = std::array<std::array<uint16_t, kExpertsPerRank>, kEpRanks>;
    std::array<uint8_t, kTotalExperts> rank_of{};
    std::array<uint8_t, kTotalExperts> local_of{};
    Table global_of{};
    bool is_identity = true;
};

inline constexpr Ep6BlockPlacement make_identity_placement() {
    Ep6BlockPlacement p;
    for (int e = 0; e < kTotalExperts; ++e) {
        p.rank_of[e] = uint8_t(e / kExpertsPerRank);
        p.local_of[e] = uint8_t(e % kExpertsPerRank);
        p.global_of[p.rank_of[e]][p.local_of[e]] = uint16_t(e);
    }
    return p;
}

inline bool validate_block_placement(const Ep6BlockPlacement::Table& table, Ep6BlockPlacement& out,
                                     std::string* err = nullptr) {
    Ep6BlockPlacement p;
    std::array<bool, kTotalExperts> seen{};
    for (int r = 0; r < kEpRanks; ++r) {
        for (int l = 0; l < kExpertsPerRank; ++l) {
            const int e = table[r][l];
            if (e >= kTotalExperts || seen[e]) {
                if (err) *err = (e >= kTotalExperts ? "out-of-range expert " : "duplicate expert ") + std::to_string(e);
                return false;
            }
            seen[e] = true;
            p.rank_of[e] = uint8_t(r);
            p.local_of[e] = uint8_t(l);
            p.is_identity &= e == r * kExpertsPerRank + l;
        }
    }
    p.global_of = table;
    out = p;
    return true;
}

// One rank-major table per block. Parse whole decimal tokens before narrowing.
inline std::array<Ep6BlockPlacement, kNumBlocks> load_ep6_placement_file(const char* path) {
    if (!path || !*path) throw std::invalid_argument("EP6 placement: empty path");
    std::ifstream file(path);
    if (!file) throw std::invalid_argument(std::string("EP6 placement: cannot open ") + path);
    std::array<Ep6BlockPlacement, kNumBlocks> blocks;
    int il = 0, line_no = 0;
    const auto fail = [&](const std::string& why) {
        throw std::invalid_argument(std::string(path) + ":" + std::to_string(line_no) + ": EP6 placement: " + why);
    };
    for (std::string line; std::getline(file, line);) {
        ++line_no;
        std::istringstream row(line);
        row >> std::ws;
        if (row.eof() || row.peek() == '#') continue;
        if (il == kNumBlocks) fail("more than 40 blocks");
        Ep6BlockPlacement::Table table;
        std::string word;
        for (auto& rank : table) {
            for (auto& e : rank) {
                if (!(row >> word)) fail("expected 384 expert IDs");
                unsigned id;
                const auto end = word.data() + word.size();
                const auto [ptr, ec] = std::from_chars(word.data(), end, id);
                if (ec != std::errc{} || ptr != end || id >= kTotalExperts) fail("invalid expert ID " + word);
                e = uint16_t(id);
            }
        }
        if (row >> word) fail("extra data after 384 expert IDs");
        std::string err;
        if (!validate_block_placement(table, blocks[il], &err)) fail(err);
        ++il;
    }
    if (file.bad()) fail("read error");
    if (il != kNumBlocks) fail("expected 40 blocks, got " + std::to_string(il));
    return blocks;
}

struct EpRankHit {
    int token_idx;
    int slot_idx;
    int local_expert;
    float weight;
};

struct Ep6RoutePlan {
    int M = 0;
    std::array<std::vector<EpRankHit>, kEpRanks> rank_hits;

    int n_active_ranks() const noexcept {
        int n = 0;
        for (const auto& h : rank_hits) n += h.empty() ? 0 : 1;
        return n;
    }
    size_t total_hits() const noexcept {
        size_t n = 0;
        for (const auto& h : rank_hits) n += h.size();
        return n;
    }
};

// The graph uses "const auto plan = exchange_...()" to count hits. Returning
// even a const Ep6RoutePlan& would deep-copy all six vectors there. The view
// is valid until the next exchange on this communicator. Request an explicit
// Ep6RoutePlan to keep an independent copy beyond that point.
struct Ep6RoutePlanView {
    const Ep6RoutePlan& plan;
    const int M;
    const decltype(Ep6RoutePlan::rank_hits)& rank_hits;

    explicit Ep6RoutePlanView(const Ep6RoutePlan& p) noexcept : plan(p), M(p.M), rank_hits(p.rank_hits) {}
    Ep6RoutePlanView(const Ep6RoutePlan&&) = delete;
    int n_active_ranks() const noexcept { return plan.n_active_ranks(); }
    size_t total_hits() const noexcept { return plan.total_hits(); }
    operator Ep6RoutePlan() const { return plan; }
};

// expert_ids / weights are [M, kTopK] row-major. Hits keep (m, k) iteration order inside each rank, so
// duplicate experts and several hits of one token on one rank are preserved as separate slots.
inline void build_ep6_route_plan_into(Ep6RoutePlan& plan, const int32_t* expert_ids, const float* weights,
                                      int M, const Ep6BlockPlacement* place = nullptr,
                                      bool skip_zero_weights = false) {
    if (M < 1) throw std::invalid_argument("build_ep6_route_plan: M must be >= 1");
    if (!expert_ids || !weights) throw std::invalid_argument("build_ep6_route_plan: null ids or weights");
    for (auto& hits : plan.rank_hits) hits.clear();
    plan.M = M;
    // Estimate prefill skew from a small prefix instead of a full counting
    // pass. Reserve with 50% headroom, capped at the entire batch per rank.
    // This is only a capacity hint. The ordered loop validates every ID and
    // grows any underestimated rank, including ranks absent from the prefix.
    const size_t slots = size_t(M) * kTopK;
    if (M >= 128 && std::any_of(plan.rank_hits.begin(), plan.rank_hits.end(),
                               [slots](const auto& h) { return h.capacity() < slots; })) {
        constexpr size_t sample = 16 * kTopK;
        std::array<size_t, kEpRanks> counts{};
        for (size_t i = 0; i < sample; ++i) {
            const int32_t id = expert_ids[i];
            if (id < 0 || id >= kTotalExperts) break;
            ++counts[place ? place->rank_of[id] : id / kExpertsPerRank];
        }
        for (int r = 0; r < kEpRanks; ++r)
            plan.rank_hits[r].reserve(std::min(slots, counts[r] * slots * 3 / (2 * sample)));
    }
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < kTopK; ++k) {
            const size_t i = static_cast<size_t>(m) * kTopK + static_cast<size_t>(k);
            const int32_t id = expert_ids[i];
            if (id < 0 || id >= kTotalExperts)
                throw std::invalid_argument("build_ep6_route_plan: expert id " + std::to_string(id) +
                                            " outside [0, 384) at token " + std::to_string(m));
            if (skip_zero_weights && weights[i] == 0.0f) continue;
            const int rank = place ? place->rank_of[id] : id / kExpertsPerRank;
            const int local = place ? place->local_of[id] : id % kExpertsPerRank;
            plan.rank_hits[static_cast<size_t>(rank)].push_back(EpRankHit{m, k, local, weights[i]});
        }
    }
}

inline Ep6RoutePlan build_ep6_route_plan(const int32_t* expert_ids, const float* weights, int M,
                                         const Ep6BlockPlacement* place = nullptr,
                                         bool skip_zero_weights = false) {
    Ep6RoutePlan plan;
    build_ep6_route_plan_into(plan, expert_ids, weights, M, place, skip_zero_weights);
    return plan;
}

inline void build_dspark_ep6_route_plan_into(Ep6RoutePlan& plan, const int32_t* expert_ids,
                                             const float* weights, int M) {
    if (M < 1 || !expert_ids || !weights)
        throw std::invalid_argument("build_dspark_ep6_route_plan: null input or empty shape");
    for (auto& hits : plan.rank_hits) hits.clear();
    plan.M = M;
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < kDsparkTopK; ++k) {
            const size_t i = static_cast<size_t>(m) * kDsparkTopK + k;
            int local = expert_ids[i];
            if (local < 0 || local >= kDsparkTotalExperts)
                throw std::invalid_argument("build_dspark_ep6_route_plan: expert outside [0, 128)");
            // Walk the unequal contiguous partitions once for both rank and local index.
            size_t rank = 0;
            while (local >= kDsparkRankExperts[rank]) {
                local -= kDsparkRankExperts[rank];
                ++rank;
            }
            plan.rank_hits[rank].push_back(EpRankHit{m, k, local, weights[i]});
        }
    }
}

inline Ep6RoutePlan build_dspark_ep6_route_plan(const int32_t* expert_ids, const float* weights, int M) {
    Ep6RoutePlan plan;
    build_dspark_ep6_route_plan_into(plan, expert_ids, weights, M);
    return plan;
}

// Only active peers need a direct edge in the pull direction. A single staged
// peer keeps the entire dispatch on the caller, including all host_x accesses.
struct Ep6DispatchPeers {
    std::array<int, kEpRanks - 1> ranks{};
    int count = 0;
    bool all_p2p = true;
    bool parallel() const noexcept { return count > 0 && all_p2p; }
};

template <class PeerOk>
inline Ep6DispatchPeers ep6_dispatch_peers(const Ep6RoutePlan& plan, int owner, PeerOk peer_ok) {
    if (owner < 0 || owner >= kEpRanks) throw std::invalid_argument("EP6 dispatch: invalid owner");
    Ep6DispatchPeers peers;
    for (int r = 0; r < kEpRanks; ++r) {
        if (r == owner || plan.rank_hits[r].empty()) continue;
        peers.ranks[peers.count++] = r;
        if (!peer_ok(r)) peers.all_p2p = false;
    }
    return peers;
}

// Wave-28T: active remote ranks in submission order. By default the rank with the most hits goes first, so the
// longest peer run overlaps the submission of the others; ties and sort = false keep ascending rank. Every rank
// writes its own hit buffer and the combine folds by slot, so this order cannot change a bit of the output.
template <int MaxRanks>
struct EpDispatchOrder {
    std::array<int, MaxRanks> ranks{};
    int count = 0;
    const int* begin() const noexcept { return ranks.data(); }
    const int* end() const noexcept { return ranks.data() + count; }
};

template <int MaxRanks, class HitsOf>
constexpr EpDispatchOrder<MaxRanks> ep_dispatch_order(int n_ranks, int owner, bool sort, HitsOf&& hits_of) {
    if (n_ranks < 1 || n_ranks > MaxRanks || owner < 0 || owner >= n_ranks)
        throw std::invalid_argument("EP dispatch order: invalid rank count or owner");
    EpDispatchOrder<MaxRanks> o;
    std::array<size_t, MaxRanks> load{};
    for (int r = 0; r < n_ranks; ++r) {
        const size_t n = r == owner ? 0 : static_cast<size_t>(hits_of(r));
        if (!n) continue;
        int i = o.count++;
        for (; sort && i > 0 && load[size_t(i - 1)] < n; --i) {
            load[size_t(i)] = load[size_t(i - 1)];
            o.ranks[size_t(i)] = o.ranks[size_t(i - 1)];
        }
        load[size_t(i)] = n;
        o.ranks[size_t(i)] = r;
    }
    return o;
}

// A DSpark rank reads only the token rows named by its ordered route hits (#360 / PR #362).
// Preserve the original row offsets; this never adds a copy to skip an interior hole.
struct Ep6ActivationSpan {
    int first;
    int count;
};
inline constexpr int kDsparkPullSpanMaxM = 5;  // DSpark's live draft-block limit
inline Ep6ActivationSpan ep6_activation_span(const std::vector<EpRankHit>& hits, int M, bool trim) noexcept {
    if (hits.empty()) return {0, 0};
    if (!trim || M < 2) return {0, M};
    const int first = hits.front().token_idx;
    return {first, hits.back().token_idx - first + 1};
}
inline Ep6ActivationSpan ep6_dspark_activation_span(const std::vector<EpRankHit>& hits, int M, bool trim) noexcept {
    return ep6_activation_span(hits, M, trim && M <= kDsparkPullSpanMaxM);
}
inline bool ep6_dspark_activation_span_enabled(const char* value) noexcept {
    return value && value[0] == '1' && value[1] == '\0';
}

// Gather visitor and fixture from steveseguin, PR #354 (4cd13951e9c8, #353).
// The route planner orders each rank's hits by (token, slot), matching the
// contiguous source rows returned by the local expert callback.
template<class Emit>
inline void visit_ep6_gather_copies(const std::vector<EpRankHit>& hits, bool coalesce, Emit&& emit, int top_k = kTopK) {
    if (top_k < 1) throw std::invalid_argument("visit_ep6_gather_copies: top_k must be >= 1");
    const auto slot = [&hits, top_k](size_t j) {
        const auto& h = hits[j];
        if (h.token_idx < 0 || h.slot_idx < 0 || h.slot_idx >= top_k)
            throw std::invalid_argument("visit_ep6_gather_copies: invalid token_idx or slot_idx");
        return static_cast<size_t>(h.token_idx) * static_cast<size_t>(top_k) + static_cast<size_t>(h.slot_idx);
    };
    if (!coalesce) {
        for (size_t j = 0; j < hits.size(); ++j) emit(j, slot(j), 1);
        return;
    }
    for (size_t j = 0; j < hits.size();) {
        const size_t begin = j, dest = slot(j++);
        while (j < hits.size() && slot(j) == dest + (j - begin)) ++j;
        emit(begin, dest, j - begin);
    }
}

inline bool ep6_gather_runs_enabled(const char* v) noexcept {
    return !v || std::strcmp(v, "1") == 0;
}

inline bool env_flag_on_default_true(const char* name) noexcept {
    const char* v = std::getenv(name);
    return !v || std::strcmp(v, "0") != 0;
}

inline bool env_flag_with_fallback(const char* name, bool fallback) noexcept {
    const char* v = std::getenv(name);
    return v ? (std::strcmp(v, "0") != 0) : fallback;
}

inline bool target_gpu_route_from_env(bool gpu_route) noexcept {
    if (const char* v = std::getenv("B70_DSV41_TARGET_EP_GPU_ROUTE")) return std::strcmp(v, "0") != 0;
    if (const char* v = std::getenv("B70_DSV41_EP_GPU_ROUTE")) return gpu_route && std::strcmp(v, "1") == 0;
    return false;
}

namespace detail {
inline constexpr bool ep6_peers_first(bool prepared, int M, bool peer_first, bool prefill_peer_first) noexcept {
    return prepared && (peer_first || (prefill_peer_first && M >= 128));
}

// Wave-29H (B70_DSV41_EP_PREFILL_PARALLEL_DISPATCH): prefill exchanges run every peer on its own worker, and a worker waits
// for the owner's export alone, not for the other peers' metadata. 0 = sequential, 1 = all-peer barrier, 2 = barrier-free.
// Wave-29I: B70_DSV41_EP_PREFILL_PARALLEL_DISPATCH_MIN_M tunes the threshold (default 128).
inline constexpr int ep6_dispatch_mode(bool eligible, int M, bool parallel, bool prefill_parallel,
                                       int prefill_min_m = 128) noexcept {
    if (!eligible) return 0;
    if (prefill_parallel && M >= prefill_min_m) return 2;
    return parallel ? 1 : 0;
}

inline int env_int_clamped(const char* name, int fallback, int lo, int hi) noexcept {
    const char* p = std::getenv(name);
    if (!p || !*p) return fallback;
    const char* end = p + std::strlen(p);
    int val = fallback;
    auto res = std::from_chars(p, end, val);
    if (res.ec != std::errc{} || res.ptr != end) return fallback;
    return std::clamp(val, lo, hi);
}

// A pre-export has already been fenced by pre_ev or the owner queue drain.
// Otherwise the first direct reader must fence BOTH a fresh FP32 copy and a
// previously enqueued FP16 pack. Never publish readiness if the wait throws.
template <class Queue>
inline void ensure_ep6_export(Queue& qo, bool& exported, bool fp16_x_pull,
                              void* dst, const float* src, size_t bytes) {
    if (exported) return;
    if (!fp16_x_pull) qo.memcpy(dst, src, bytes);
    qo.wait_and_throw();
    exported = true;
}

inline size_t check_combine(const float* slots, const float* shexp, float* dst, int M, int D, int top_k) {
    if (M < 1 || D < 1 || !slots || !dst)
        throw std::invalid_argument("EP6 combine: null pointer or empty shape");
    const size_t n = checked_mul(static_cast<size_t>(M), static_cast<size_t>(D), "EP6 combine: size overflow");
    const size_t bytes = checked_mul(n, sizeof(float), "EP6 combine: byte overflow");
    const size_t slot_bytes = checked_mul(bytes, static_cast<size_t>(top_k), "EP6 combine: slot byte overflow");
    if (ranges_overlap_bytes(slots, slot_bytes, dst, bytes) || ranges_overlap_bytes(shexp, bytes, dst, bytes))
        throw std::invalid_argument("EP6 combine: output overlaps an input");
    return n;
}

// slot_down_flat is [M, TopK, D] (pre-weighted down vectors in slot order); shexp_down is [M, D] or null.
template <int TopK>
inline void combine_slots_cpu(const float* slot_down_flat, const float* shexp_down, float* dst, int M, int D) {
    check_combine(slot_down_flat, shexp_down, dst, M, D, TopK);
    for (int m = 0; m < M; ++m) {
        const float* s = slot_down_flat + static_cast<size_t>(m) * TopK * D;
        for (int d = 0; d < D; ++d) {
            float acc = s[d];
            for (int k = 1; k < TopK; ++k) acc = acc + s[static_cast<size_t>(k) * D + d];
            if (shexp_down) {
                dst[static_cast<size_t>(m) * D + d] = acc + shexp_down[static_cast<size_t>(m) * D + d];
            } else {
                // Match GPU IEEE-754 (-0.0f + +0.0f -> +0.0f) even when host compilers fold + 0.0f.
                float res = acc + 0.0f;
                if (res == 0.0f) {
                    const uint32_t pos_zero = 0u;
                    std::memcpy(&res, &pos_zero, sizeof(res));
                }
                dst[static_cast<size_t>(m) * D + d] = res;
            }
        }
    }
}
}  // namespace detail

inline void combine_ep6_slots_cpu(const float* slot_down_flat, const float* shexp_down, float* dst, int M,
                                  int D = kEmbd) {
    detail::combine_slots_cpu<kTopK>(slot_down_flat, shexp_down, dst, M, D);
}

inline void combine_dspark_ep6_slots_cpu(const float* slot_down_flat, const float* shexp_down, float* dst, int M,
                                         int D = kEmbd) {
    detail::combine_slots_cpu<kDsparkTopK>(slot_down_flat, shexp_down, dst, M, D);
}

// EpP2pMode, parse_ep_p2p_mode, ep_p2p_mode_from_env, ep_p2p_mode_name and resolve_dsv41_ep_p2p_mode live in the
// SYCL-free dsv41_ep_p2p_policy.hpp (Issue #505), shared with the b70_engine host preflight.

// Pure-scalar bit-packed slot table (zero C arrays -> private_size == 0) holding up to 96
// (rank, hit_idx) entries encoded as (rank & 7u) | (hit_idx << 3).
inline constexpr int kDirectCombineMaxSlots = 96;
// Wave-25J: a second inline (kernel-argument) table covers 97..192 slots (M = 17..32 at top-6).
inline constexpr int kDirectCombineMaxSlots192 = 192;
inline constexpr int kGpuRouteMaxSlots = 36;
inline constexpr uint16_t kEmptyDirectSlot = 0xFFFFu;

// The low three bits select a rank. The remaining 13 bits address hits 0..8191.
// Wave-23G: shared by Dsv41Ep6Comm (Ep6RoutePlan) and Dsv41EpComm (EpNRoutePlan). The direct kernels carry six
// rank pointers, so any hit on a rank >= kEpRanks is unreadable; peer_ok is the owner's row (peer_ok[r] = the
// owner reads rank r's export directly).
template <class Plan>
inline bool ep6_direct_hits_readable(const Plan& plan, int owner, const bool* peer_ok) noexcept {
    for (int r = 0; r < static_cast<int>(plan.rank_hits.size()); ++r) {
        const size_t n = plan.rank_hits[size_t(r)].size();
        if (!n) continue;
        if (r >= kEpRanks || n > 8192 || (r != owner && !peer_ok[r])) return false;
    }
    return true;
}

// Both the inline map and the large pageable map use the same rank-local hit order.
// ep6_direct_hits_readable bounds the hit index to 13 bits before packing.
template <int TopK, class Plan, class Set>
inline void pack_ep6_direct_slots(const Plan& plan, Set set) {
    static_assert(TopK == kTopK || TopK == kDsparkTopK);
    for (int r = 0; r < static_cast<int>(plan.rank_hits.size()); ++r) {
        const auto& hits = plan.rank_hits[size_t(r)];
        for (size_t j = 0; j < hits.size(); ++j) {
            const int slot = hits[j].token_idx * TopK + hits[j].slot_idx;
            set(slot, uint16_t((uint16_t(r) & 7u) | (uint16_t(j) << 3)));
        }
    }
}

// Optional prepared EP6 continuation. Only the graph knows when the next
// attention can consume the collapsed streams directly. A staged exchange
// or an unqualified shape leaves submitted false and produces moe_out.
struct EpHcCombine {
    float* streams;
    const float *post, *comb, *pre, *norm;
    float* cur;
    float eps;
    bool submitted = false;

    // Checked only for the two fixed-width fused shapes. The rank spans are
    // already known during direct-map validation, before queue submission.
    bool overlaps_output(const void* p, size_t span, size_t matrix_bytes) const noexcept {
        return ranges_overlap_bytes(p, span, streams, 4 * matrix_bytes) ||
               ranges_overlap_bytes(p, span, cur, matrix_bytes);
    }
};

namespace detail {
// Diagnostic gathers need only token/slot coordinates. Host routing appends
// hits in slot order, so replaying the large map recovers their rank-local order.
inline Ep6RoutePlan ep6_gather_plan_from_slots(const uint16_t* map, int M, int top_k) {
    Ep6RoutePlan plan;
    plan.M = M;
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < top_k; ++k) {
            const uint16_t e = map[size_t(m) * top_k + k];
            if (e == kEmptyDirectSlot) continue;
            auto& hits = plan.rank_hits.at(e & 7u);
            if (hits.size() != size_t(e >> 3)) throw std::logic_error("EP6 gather: inconsistent hit order");
            hits.push_back({m, k, 0, 0.f});
        }
    }
    return plan;
}

// Each rank's required spans are nested prefixes. Validate every slot, then
// check the longest prefix once per active rank, including unaligned fallbacks.
template <class Wire>
inline bool check_ep6_ptr_inputs(const Wire* const (&ptrs)[kEpRanks], const uint16_t* map, size_t slots,
                                 const uint16_t* device_map, const float* shexp, float* out,
                                 int D, size_t bytes, bool allow_vec4, const EpHcCombine* hc = nullptr) {
    std::array<size_t, kEpRanks> rows{};
    for (size_t s = 0; s < slots; ++s) {
        const uint16_t e = map[s];
        if (e == kEmptyDirectSlot) continue;
        const int r = int(e & 7u);
        const size_t h = size_t(e >> 3);
        if (r >= kEpRanks || h >= slots) throw std::invalid_argument("EP6 pointer combine: invalid rank or hit");
        rows[r] = std::max(rows[r], h + 1);
    }
    const size_t row_bytes = checked_mul(size_t(D), sizeof(Wire), "EP6 pointer combine row overflow");
    const auto aligned16 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; };
    bool vec4 = allow_vec4 && D % 4 == 0 && aligned16(shexp) && aligned16(out);
    for (int r = 0; r < kEpRanks; ++r) {
        if (!rows[r]) continue;
        const size_t span = checked_mul(rows[r], row_bytes, "EP6 pointer combine span overflow");
        if (!ptrs[r] || ranges_overlap_bytes(ptrs[r], span, out, bytes) ||
            ranges_overlap_bytes(ptrs[r], span, device_map, slots * sizeof(uint16_t)) ||
            (hc && hc->overlaps_output(ptrs[r], span, bytes)))
            throw std::invalid_argument("EP6 pointer combine: missing or overlapping active rank buffer");
        vec4 &= aligned16(ptrs[r]);
    }
    return vec4;
}
}  // namespace detail

struct EpDirectSlotMap96 {
    static constexpr int kSlots = kDirectCombineMaxSlots;
    uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0, w5 = 0, w6 = 0, w7 = 0;
    uint64_t w8 = 0, w9 = 0, w10 = 0, w11 = 0, w12 = 0, w13 = 0, w14 = 0, w15 = 0;
    uint64_t w16 = 0, w17 = 0, w18 = 0, w19 = 0, w20 = 0, w21 = 0, w22 = 0, w23 = 0;

    void set(int idx, uint16_t v) noexcept {
        if (idx < 0 || idx >= kDirectCombineMaxSlots) return;
        const uint64_t bits = uint64_t(v) << ((idx & 3) * 16);
        const uint64_t mask = uint64_t{0xFFFFu} << ((idx & 3) * 16);
        const int word = idx >> 2;
        if (word == 0) w0 = (w0 & ~mask) | bits;
        else if (word == 1) w1 = (w1 & ~mask) | bits;
        else if (word == 2) w2 = (w2 & ~mask) | bits;
        else if (word == 3) w3 = (w3 & ~mask) | bits;
        else if (word == 4) w4 = (w4 & ~mask) | bits;
        else if (word == 5) w5 = (w5 & ~mask) | bits;
        else if (word == 6) w6 = (w6 & ~mask) | bits;
        else if (word == 7) w7 = (w7 & ~mask) | bits;
        else if (word == 8) w8 = (w8 & ~mask) | bits;
        else if (word == 9) w9 = (w9 & ~mask) | bits;
        else if (word == 10) w10 = (w10 & ~mask) | bits;
        else if (word == 11) w11 = (w11 & ~mask) | bits;
        else if (word == 12) w12 = (w12 & ~mask) | bits;
        else if (word == 13) w13 = (w13 & ~mask) | bits;
        else if (word == 14) w14 = (w14 & ~mask) | bits;
        else if (word == 15) w15 = (w15 & ~mask) | bits;
        else if (word == 16) w16 = (w16 & ~mask) | bits;
        else if (word == 17) w17 = (w17 & ~mask) | bits;
        else if (word == 18) w18 = (w18 & ~mask) | bits;
        else if (word == 19) w19 = (w19 & ~mask) | bits;
        else if (word == 20) w20 = (w20 & ~mask) | bits;
        else if (word == 21) w21 = (w21 & ~mask) | bits;
        else if (word == 22) w22 = (w22 & ~mask) | bits;
        else if (word == 23) w23 = (w23 & ~mask) | bits;
    }

    [[gnu::always_inline]] uint16_t get(int idx) const noexcept {
        const int word = idx >> 2;
        uint64_t v = w0;
        if (word == 1) v = w1;
        else if (word == 2) v = w2;
        else if (word == 3) v = w3;
        else if (word == 4) v = w4;
        else if (word == 5) v = w5;
        else if (word == 6) v = w6;
        else if (word == 7) v = w7;
        else if (word == 8) v = w8;
        else if (word == 9) v = w9;
        else if (word == 10) v = w10;
        else if (word == 11) v = w11;
        else if (word == 12) v = w12;
        else if (word == 13) v = w13;
        else if (word == 14) v = w14;
        else if (word == 15) v = w15;
        else if (word == 16) v = w16;
        else if (word == 17) v = w17;
        else if (word == 18) v = w18;
        else if (word == 19) v = w19;
        else if (word == 20) v = w20;
        else if (word == 21) v = w21;
        else if (word == 22) v = w22;
        else if (word == 23) v = w23;
        return uint16_t((v >> ((idx & 3) * 16)) & 0xFFFFu);
    }
};

static_assert(sizeof(EpDirectSlotMap96) == 192 && alignof(EpDirectSlotMap96) == 8);

// Wave-25J: 192-slot inline table (384 B by value, the byte layout of std::array<uint16_t, 192> on a little-endian
// host). Two 96-slot halves keep the device read as the vetted select chain over uniform kernel-argument words, so
// no slot is ever indexed dynamically out of private memory. Slot s holds the same encoding as the 96 map.
struct EpDirectSlotMap192 {
    static constexpr int kSlots = kDirectCombineMaxSlots192;
    EpDirectSlotMap96 lo{}, hi{};

    void set(int idx, uint16_t v) noexcept {
        if (idx < 0 || idx >= kSlots) return;
        if (idx < kDirectCombineMaxSlots) lo.set(idx, v);
        else hi.set(idx - kDirectCombineMaxSlots, v);
    }

    [[gnu::always_inline]] uint16_t get(int idx) const noexcept {
        return idx < kDirectCombineMaxSlots ? lo.get(idx) : hi.get(idx - kDirectCombineMaxSlots);
    }
};
static_assert(sizeof(EpDirectSlotMap192) == sizeof(std::array<uint16_t, kDirectCombineMaxSlots192>) &&
              alignof(EpDirectSlotMap192) == 8 && std::is_trivially_copyable_v<EpDirectSlotMap192>);

// Device-resident per-rank route plan for small-M EP6 exchanges (M * TopK <= 36).
// Holds both the grouped plan (for deepseek41_moe_hits.hpp) and raw (m, k) ordered
// hits (for DSpark MXFP4 and on-demand last_gather_dev reconstruction).
struct alignas(64) Dsv41Ep6GpuRankPlan36 {
    int32_t n_hits;
    int32_t n_groups;
    int32_t max_group_len;
    int32_t span_first;
    int32_t span_count;
    int32_t M;
    int32_t pad0;
    int32_t pad1;
    uint16_t group_expert[kGpuRouteMaxSlots];
    uint8_t group_start[kGpuRouteMaxSlots];
    uint8_t group_len[kGpuRouteMaxSlots];
    uint16_t group_tok[kGpuRouteMaxSlots];
    uint16_t group_slot[kGpuRouteMaxSlots];
    float group_weight[kGpuRouteMaxSlots];
    uint16_t hit_tok[kGpuRouteMaxSlots];
    uint8_t hit_slot_k[kGpuRouteMaxSlots];
    uint8_t pad_raw[kGpuRouteMaxSlots];
    uint16_t hit_expert[kGpuRouteMaxSlots];
    float hit_weight[kGpuRouteMaxSlots];
    uint32_t pad_tail[2];
};
static_assert(sizeof(Dsv41Ep6GpuRankPlan36) == 832);
static_assert((sizeof(Dsv41Ep6GpuRankPlan36) % 64) == 0);

struct alignas(64) Dsv41Ep6GpuOwnerPlan36 {
    EpDirectSlotMap96 slot_map;
    int32_t M;
    int32_t top_k;
    int32_t bad_route;
    int32_t pad0;
    int32_t rank_n_hits[kEpRanks];
    int32_t pad_tail[6];
};
static_assert(sizeof(Dsv41Ep6GpuOwnerPlan36) == 256);
static_assert((sizeof(Dsv41Ep6GpuOwnerPlan36) % 64) == 0);

// =====================================================================================================
// Part A2 — N-rank (1..8) placement plan and route partition (Wave-22T Track A). Everything above is the
// unchanged six-rank API; Dsv41PlacementPlan::make_ep6_compat() == make_uniform(6) reproduces it exactly.
// =====================================================================================================
inline constexpr int kMaxEpRanks = 8;
inline constexpr int kBlocks = kNumBlocks;
inline constexpr int kDsparkMaxExperts = 4096;  // bound for a non-default DSpark expert count
// attention.kv_source_layers: a compressed block reads the latest KV source at or before it.
inline constexpr std::array<int, 4> kCompressedKvSources = {2, 8, 14, 20};
inline constexpr int kKvMirrorSource = 20;
// A rank's contiguous block range may only start at an indexer source layer >= 8 (indexer sources are
// 2, 8, 14, 20, 24, 28, 32, 36). Every block then reads its top-k source on its own rank, and KV sources
// 2 / 8 / 14 serve blocks of a single range, so source 20 is the only KV source that can need mirrors.
// Seven legal cuts give at most eight ranks.
inline constexpr std::array<int, 7> kLegalBlockCuts = {8, 14, 20, 24, 28, 32, 36};
static_assert(int(kLegalBlockCuts.size()) + 1 == kMaxEpRanks);
static_assert(kEpRanks <= kMaxEpRanks && kCompressedKvSources.back() == kKvMirrorSource);

// Byte model for placing blocks on unequal cards. The routed-expert size is exact (blueprint
// notes/2026-12-12-deepseek41-6xb70-blueprint.md: 26,146,897,920 B per 64 experts in all 40 blocks); the dense
// block, embedding and head sizes are estimates fitted to that note's per-card table. Pass measured values to
// override. kv_mirror_bytes (per source-20 mirror rank) depends on context length and defaults to 0.
struct Dsv41PlanCosts {
    uint64_t expert_bytes = 408'545'280;
    uint64_t block_bytes = uint64_t(0.180 * double(uint64_t{1} << 30));
    uint64_t embd_bytes = uint64_t(0.467 * double(uint64_t{1} << 30));
    uint64_t head_bytes = uint64_t(0.129 * double(uint64_t{1} << 30));
    uint64_t kv_mirror_bytes = 0;
};
static_assert(uint64_t{408'545'280} * kExpertsPerRank == uint64_t{26'146'897'920});

struct Dsv41PlacementPlan;

namespace detail {
// Largest-remainder apportionment of `total` over n weights; ties go to the lower rank, so equal weights
// give the balanced split with the remainder on the first ranks (128 over six -> 22/22/21/21/21/21).
inline void apportion(int total, const uint64_t* w, int n, int* out) {
    if (total < 0 || n < 1 || n > kMaxEpRanks) throw std::invalid_argument("apportion: bad total or rank count");
    unsigned __int128 sum = 0;
    for (int r = 0; r < n; ++r) sum += w[r];
    if (sum == 0) throw std::invalid_argument("apportion: all weights are zero");
    std::array<unsigned __int128, kMaxEpRanks> rem{};
    std::array<bool, kMaxEpRanks> bumped{};
    int given = 0;
    for (int r = 0; r < n; ++r) {
        const unsigned __int128 q = static_cast<unsigned __int128>(total) * w[r];
        out[r] = static_cast<int>(q / sum);
        rem[r] = q % sum;
        given += out[r];
    }
    for (; given < total; ++given) {
        int best = -1;
        for (int r = 0; r < n; ++r)
            if (!bumped[r] && (best < 0 || rem[r] > rem[best])) best = r;
        if (best < 0) throw std::logic_error("apportion: remainder exceeds rank count");
        bumped[best] = true;
        ++out[best];
    }
}

inline int kv_source_of_block(int il) noexcept {
    int src = -1;
    for (int s : kCompressedKvSources) src = s <= il ? s : src;
    return src;
}
}  // namespace detail

// Runtime placement for 1..8 ranks. Target experts [target_exp_offset[r], target_exp_offset[r + 1]) and DSpark
// experts [dspark_exp_offset[r], dspark_exp_offset[r + 1]) live on rank r in every block; each block has one
// owner for everything else. Ranks own non-empty contiguous block ranges in rank order.
struct Dsv41PlacementPlan {
    int n_ranks = 0;
    int dspark_total_experts = kDsparkTotalExperts;
    std::array<int, kMaxEpRanks + 1> target_exp_offset{};
    std::array<int, kMaxEpRanks + 1> dspark_exp_offset{};
    std::array<int, kNumBlocks> block_owner{};
    std::array<int, kCompressedKvSources.size()> kv_source_owner{};
    uint32_t kv_mirror_mask = 0;  // bit r: rank r holds a mirror of KV source 20 (and its candidates)
    int embd_owner = 0;
    int lm_head_owner = 0;
    std::array<uint64_t, kMaxEpRanks> usable_vram_bytes{};  // all 0 for make_uniform / make_ep6_compat
    std::array<uint64_t, kMaxEpRanks> modeled_bytes{};      // weights the cost model puts on each rank

    // The measured blueprint split: blocks 0-7 | 8-13 | 14-19 | 20-27 | 28-31 | 32-39, experts [64r, 64r + 64),
    // DSpark 22/22/21/21/21/21, embedding on 4, head on 5, source-20 mirrors on 4 and 5.
    static Dsv41PlacementPlan make_ep6_compat(int dspark_total = kDsparkTotalExperts,
                                              const Dsv41PlanCosts& costs = {}) {
        Dsv41PlacementPlan p;
        p.n_ranks = kEpRanks;
        p.dspark_total_experts = dspark_total;
        for (int il = 0; il < kNumBlocks; ++il) p.block_owner[size_t(il)] = block_owner_or_neg(il);
        p.embd_owner = kEmbdOwnerRank;
        p.lm_head_owner = kHeadOwnerRank;
        p.finish(nullptr, costs);
        return p;
    }

    // Balanced experts on n equal ranks. n == 6 is the blueprint split above (6-card continuity).
    static Dsv41PlacementPlan make_uniform(int n, int dspark_total = kDsparkTotalExperts,
                                           const Dsv41PlanCosts& costs = {}, bool pin_head_last = false) {
        check_n(n, "make_uniform");
        if (n == kEpRanks) return make_ep6_compat(dspark_total, costs);
        std::array<uint64_t, kMaxEpRanks> ones{};
        std::fill_n(ones.begin(), n, uint64_t{1});
        Dsv41PlacementPlan p = search_blocks(n, ones.data(), costs, pin_head_last);
        p.dspark_total_experts = dspark_total;
        p.finish(nullptr, costs);
        return p;
    }

    // Per-rank usable VRAM. Blocks / embedding / head minimize the worst modeled dense share of a budget;
    // experts are then split in proportion to what each budget has left. Equal budgets give make_uniform(n).
    static Dsv41PlacementPlan make_from_vram(const std::vector<uint64_t>& usable_vram_bytes,
                                             int dspark_total = kDsparkTotalExperts,
                                             const Dsv41PlanCosts& costs = {}, bool pin_head_last = false) {
        const int n = static_cast<int>(std::min<size_t>(usable_vram_bytes.size(), kMaxEpRanks + 1));
        check_n(n, "make_from_vram");
        for (uint64_t b : usable_vram_bytes)
            if (b == 0 || b > (uint64_t{1} << 50))
                throw std::invalid_argument("Dsv41PlacementPlan::make_from_vram: budget outside (0, 1 PiB]");
        Dsv41PlacementPlan p;
        if (std::all_of(usable_vram_bytes.begin(), usable_vram_bytes.end(),
                        [&](uint64_t b) { return b == usable_vram_bytes[0]; })) {
            p = make_uniform(n, dspark_total, costs, pin_head_last);
        } else {
            p = search_blocks(n, usable_vram_bytes.data(), costs, pin_head_last);
            p.dspark_total_experts = dspark_total;
            p.finish(usable_vram_bytes.data(), costs);
        }
        std::copy(usable_vram_bytes.begin(), usable_vram_bytes.end(), p.usable_vram_bytes.begin());
        return p;
    }

    int target_experts(int r) const { return target_exp_offset.at(size_t(r) + 1) - target_exp_offset.at(size_t(r)); }
    int dspark_experts(int r) const { return dspark_exp_offset.at(size_t(r) + 1) - dspark_exp_offset.at(size_t(r)); }
    int target_rank_of(int e) const { return rank_of(target_exp_offset, kTotalExperts, e, "target_rank_of"); }
    int dspark_rank_of(int e) const { return rank_of(dspark_exp_offset, dspark_total_experts, e, "dspark_rank_of"); }
    int block_owner_of(int il) const {
        if (il < 0 || il >= kNumBlocks) throw std::out_of_range("Dsv41PlacementPlan: block outside [0, 40)");
        return block_owner[size_t(il)];
    }
    int first_block(int r) const {
        for (int il = 0; il < kNumBlocks; ++il) if (block_owner[size_t(il)] == r) return il;
        return -1;
    }
    int n_blocks(int r) const {
        return static_cast<int>(std::count(block_owner.begin(), block_owner.end(), r));
    }
    int kv_source20_owner() const { return kv_source_owner.back(); }
    bool is_kv_mirror(int r) const noexcept { return r >= 0 && r < kMaxEpRanks && ((kv_mirror_mask >> r) & 1u); }
    std::vector<int> kv_mirror_ranks() const {
        std::vector<int> v;
        for (int r = 0; r < n_ranks; ++r) if (is_kv_mirror(r)) v.push_back(r);
        return v;
    }
    bool has_budgets() const noexcept { return usable_vram_bytes[0] != 0; }
    bool fits() const noexcept {
        if (!has_budgets()) return true;
        for (int r = 0; r < n_ranks; ++r) if (modeled_bytes[size_t(r)] > usable_vram_bytes[size_t(r)]) return false;
        return true;
    }

    bool validate(std::string* err = nullptr) const {
        const auto fail = [&](const std::string& why) {
            if (err) *err = why;
            return false;
        };
        if (n_ranks < 1 || n_ranks > kMaxEpRanks) return fail("n_ranks outside [1, 8]");
        if (dspark_total_experts < 1 || dspark_total_experts > kDsparkMaxExperts)
            return fail("dspark_total_experts outside [1, 4096]");
        const auto offsets_ok = [&](const std::array<int, kMaxEpRanks + 1>& off, int total) {
            if (off[0] != 0 || off[size_t(n_ranks)] != total) return false;
            for (int r = 0; r < n_ranks; ++r) if (off[size_t(r) + 1] < off[size_t(r)]) return false;
            return true;
        };
        if (!offsets_ok(target_exp_offset, kTotalExperts)) return fail("target expert offsets do not partition 384");
        if (!offsets_ok(dspark_exp_offset, dspark_total_experts)) return fail("DSpark expert offsets do not partition");
        if (block_owner[0] != 0 || block_owner[kNumBlocks - 1] != n_ranks - 1) return fail("block ranges miss a rank");
        for (int il = 1; il < kNumBlocks; ++il) {
            const int a = block_owner[size_t(il) - 1], b = block_owner[size_t(il)];
            if (b != a && b != a + 1) return fail("block owners are not contiguous in rank order");
            if (b != a && std::find(kLegalBlockCuts.begin(), kLegalBlockCuts.end(), il) == kLegalBlockCuts.end())
                return fail("block range starts at " + std::to_string(il) + ", not at an indexer source >= 8");
        }
        if (embd_owner < 0 || embd_owner >= n_ranks || lm_head_owner < 0 || lm_head_owner >= n_ranks)
            return fail("embedding / head owner outside [0, n_ranks)");
        for (size_t i = 0; i < kCompressedKvSources.size(); ++i)
            if (kv_source_owner[i] != block_owner[size_t(kCompressedKvSources[i])])
                return fail("KV source owner differs from its block owner");
        if (kv_mirror_mask != mirror_mask_for(block_owner)) return fail("source-20 mirror set is inconsistent");
        return true;
    }

    // True when this plan is exactly the six-rank layout used by Dsv41Ep6Comm and deepseek41_graph.hpp.
    bool matches_ep6() const {
        if (!validate() || n_ranks != kEpRanks || embd_owner != kEmbdOwnerRank || lm_head_owner != kHeadOwnerRank ||
            kv_source20_owner() != kSource20OwnerRank)
            return false;
        for (int r = 0; r <= kEpRanks; ++r)
            if (target_exp_offset[size_t(r)] != r * kExpertsPerRank) return false;
        for (int il = 0; il < kNumBlocks; ++il)
            if (block_owner[size_t(il)] != block_owner_or_neg(il)) return false;
        if (kv_mirror_ranks() != std::vector<int>(kSource20MirrorRanks.begin(), kSource20MirrorRanks.end()))
            return false;
        if (dspark_total_experts == kDsparkTotalExperts)
            for (int r = 0; r < kEpRanks; ++r)
                if (dspark_experts(r) != kDsparkRankExperts[size_t(r)]) return false;
        return true;
    }

    // Identity Ep6BlockPlacement (expert e on rank e / 64); only for plans that match the six-rank layout.
    Ep6BlockPlacement to_ep6_placement() const {
        if (!matches_ep6()) throw std::invalid_argument("Dsv41PlacementPlan: not the six-rank layout");
        return make_identity_placement();
    }

    std::string describe() const {
        std::string s = "n=" + std::to_string(n_ranks) + " blocks=";
        for (int r = 0; r < n_ranks; ++r) {
            const int f = first_block(r);
            s += (r ? "|" : "") + std::to_string(f) + "-" + std::to_string(f + n_blocks(r) - 1);
        }
        s += " experts=";
        for (int r = 0; r < n_ranks; ++r) s += (r ? "/" : "") + std::to_string(target_experts(r));
        s += " dspark=";
        for (int r = 0; r < n_ranks; ++r) s += (r ? "/" : "") + std::to_string(dspark_experts(r));
        s += " embd=" + std::to_string(embd_owner) + " head=" + std::to_string(lm_head_owner) + " kv20=" +
             std::to_string(kv_source20_owner()) + " mirrors=";
        const auto m = kv_mirror_ranks();
        if (m.empty()) s += "-";
        for (size_t i = 0; i < m.size(); ++i) s += (i ? "," : "") + std::to_string(m[i]);
        return s;
    }

private:
    static void check_n(int n, const char* who) {
        if (n < 1 || n > kMaxEpRanks)
            throw std::invalid_argument(std::string("Dsv41PlacementPlan::") + who + ": n_ranks outside [1, 8]");
    }

    static int rank_of(const std::array<int, kMaxEpRanks + 1>& off, int total, int e, const char* who) {
        if (e < 0 || e >= total) throw std::out_of_range(std::string("Dsv41PlacementPlan::") + who + ": expert");
        int r = 0;
        while (r + 1 < kMaxEpRanks && e >= off[size_t(r) + 1]) ++r;
        return r;
    }

    static uint32_t mirror_mask_for(const std::array<int, kNumBlocks>& owner) noexcept {
        uint32_t mask = 0;
        const int src_owner = owner[kKvMirrorSource];
        for (int il = kKvMirrorSource + 1; il < kNumBlocks; ++il)
            if (owner[size_t(il)] != src_owner) mask |= 1u << owner[size_t(il)];
        return mask;
    }

    std::array<uint64_t, kMaxEpRanks> dense_bytes(const Dsv41PlanCosts& c) const {
        std::array<uint64_t, kMaxEpRanks> d{};
        for (int il = 0; il < kNumBlocks; ++il) d[size_t(block_owner[size_t(il)])] += c.block_bytes;
        d[size_t(embd_owner)] += c.embd_bytes;
        d[size_t(lm_head_owner)] += c.head_bytes;
        for (int r = 0; r < n_ranks; ++r) if (is_kv_mirror(r)) d[size_t(r)] += c.kv_mirror_bytes;
        return d;
    }

    // Exhaustive search over the C(7, n - 1) legal cut sets and n^2 embedding / head owners. Minimizes the
    // worst dense share max_r(dense_r / budget_r), then the number of embedding / head handoffs, then takes
    // the first candidate in enumeration order (deterministic).
    static Dsv41PlacementPlan search_blocks(int n, const uint64_t* budget, const Dsv41PlanCosts& c,
                                            bool pin_head_last = false) {
        Dsv41PlacementPlan best;
        bool have = false;
        unsigned __int128 best_num = 0, best_den = 1;
        int best_handoffs = 0;
        const int h_lo = pin_head_last ? n - 1 : 0;
        for (uint32_t cuts = 0; cuts < (1u << kLegalBlockCuts.size()); ++cuts) {
            if (std::popcount(cuts) != n - 1) continue;
            Dsv41PlacementPlan p;
            p.n_ranks = n;
            for (int il = 0, r = 0; il < kNumBlocks; ++il) {
                for (size_t i = 0; i < kLegalBlockCuts.size(); ++i)
                    if (((cuts >> i) & 1u) && kLegalBlockCuts[i] == il) ++r;
                p.block_owner[size_t(il)] = r;
            }
            p.kv_mirror_mask = mirror_mask_for(p.block_owner);
            for (int e = 0; e < n; ++e) {
                for (int h = h_lo; h < n; ++h) {
                    p.embd_owner = e;
                    p.lm_head_owner = h;
                    const auto d = p.dense_bytes(c);
                    unsigned __int128 num = 0, den = 1;  // worst d[r] / budget[r]
                    for (int r = 0; r < n; ++r) {
                        if (static_cast<unsigned __int128>(d[size_t(r)]) * den > num * budget[r]) {
                            num = d[size_t(r)];
                            den = budget[r];
                        }
                    }
                    const int handoffs = (e != 0 ? 1 : 0) + (h != n - 1 ? 1 : 0);
                    const unsigned __int128 lhs = num * best_den, rhs = best_num * den;
                    if (!have || lhs < rhs || (lhs == rhs && handoffs < best_handoffs)) {
                        best = p;
                        best_num = num;
                        best_den = den;
                        best_handoffs = handoffs;
                        have = true;
                    }
                }
            }
        }
        if (!have) throw std::logic_error("Dsv41PlacementPlan: no legal block split");
        return best;
    }

    // Expert offsets, KV owners / mirrors and the modeled bytes. budget == nullptr -> balanced experts.
    void finish(const uint64_t* budget, const Dsv41PlanCosts& c) {
        check_n(n_ranks, "finish");
        if (dspark_total_experts < 1 || dspark_total_experts > kDsparkMaxExperts)
            throw std::invalid_argument("Dsv41PlacementPlan: dspark_total_experts outside [1, 4096]");
        for (size_t i = 0; i < kCompressedKvSources.size(); ++i)
            kv_source_owner[i] = block_owner[size_t(kCompressedKvSources[i])];
        kv_mirror_mask = mirror_mask_for(block_owner);
        const auto dense = dense_bytes(c);
        std::array<uint64_t, kMaxEpRanks> w{};
        for (int r = 0; r < n_ranks; ++r)
            w[size_t(r)] = budget ? (budget[r] > dense[size_t(r)] ? budget[r] - dense[size_t(r)] : 0) : 1;
        if (std::all_of(w.begin(), w.begin() + n_ranks, [](uint64_t v) { return v == 0; }))
            throw std::invalid_argument("Dsv41PlacementPlan: no VRAM left for routed experts on any rank");
        std::array<int, kMaxEpRanks> te{}, de{};
        detail::apportion(kTotalExperts, w.data(), n_ranks, te.data());
        detail::apportion(dspark_total_experts, w.data(), n_ranks, de.data());
        target_exp_offset.fill(kTotalExperts);
        dspark_exp_offset.fill(dspark_total_experts);
        target_exp_offset[0] = dspark_exp_offset[0] = 0;
        for (int r = 0; r < n_ranks; ++r) {
            target_exp_offset[size_t(r) + 1] = target_exp_offset[size_t(r)] + te[size_t(r)];
            dspark_exp_offset[size_t(r) + 1] = dspark_exp_offset[size_t(r)] + de[size_t(r)];
        }
        modeled_bytes.fill(0);
        for (int r = 0; r < n_ranks; ++r)
            modeled_bytes[size_t(r)] = dense[size_t(r)] + uint64_t(te[size_t(r)]) * c.expert_bytes;
        std::string err;
        if (!validate(&err)) throw std::logic_error("Dsv41PlacementPlan: built an invalid plan: " + err);
    }
};

// Wave-22W: B70_DSV41_VRAM_CAP_MIB (opt-in, e.g. to plan a 12 GiB card next to 32 GiB ones). One positive MiB
// count for every rank, or exactly n_ranks comma-separated counts in rank (--cards) order. Unset or empty -> no cap
// (empty result); a single value is expanded to n_ranks entries. Anything else throws std::invalid_argument: a
// non-digit, sign, space or empty token, 0, a value above kMaxVramCapMib, or a count other than 1 or n_ranks.
inline constexpr uint32_t kMaxVramCapMib = uint32_t{1} << 24;   // 16 TiB

inline std::vector<uint32_t> parse_dsv41_vram_cap_mib(const char* v, int n_ranks) {
    std::vector<uint32_t> caps;
    if (!v || !*v) return caps;
    if (n_ranks < 1 || n_ranks > kMaxEpRanks)
        throw std::invalid_argument("B70_DSV41_VRAM_CAP_MIB: rank count outside [1, 8]");
    const char* const end = v + std::strlen(v);
    for (const char* p = v;;) {
        const char* const comma = std::find(p, end, ',');
        uint32_t x = 0;
        const auto [ptr, ec] = std::from_chars(p, comma, x);
        if (p == comma || ec != std::errc{} || ptr != comma || x == 0 || x > kMaxVramCapMib)
            throw std::invalid_argument("B70_DSV41_VRAM_CAP_MIB: '" + std::string(p, comma) +
                                        "' is not a MiB count in [1, " + std::to_string(kMaxVramCapMib) + "]");
        caps.push_back(x);
        if (comma == end) break;
        p = comma + 1;
    }
    if (caps.size() != 1 && caps.size() != size_t(n_ranks))
        throw std::invalid_argument("B70_DSV41_VRAM_CAP_MIB: " + std::to_string(caps.size()) +
                                    " values for " + std::to_string(n_ranks) + " ranks (give 1 or " +
                                    std::to_string(n_ranks) + ")");
    if (caps.size() == 1) caps.assign(size_t(n_ranks), caps[0]);
    return caps;
}

// min(actual, cap[r] MiB); the actual value when no cap is set.
inline uint64_t apply_dsv41_vram_cap(uint64_t actual_bytes, const std::vector<uint32_t>& caps, int r) {
    if (caps.empty()) return actual_bytes;
    return std::min<uint64_t>(actual_bytes, uint64_t(caps.at(size_t(r))) << 20);
}

// N-rank route partition. Hits keep (token, slot) order inside each rank, like build_ep6_route_plan.
struct EpNRoutePlan {
    int M = 0;
    int n_ranks = 0;
    int top_k = 0;
    std::array<std::vector<EpRankHit>, kMaxEpRanks> rank_hits;

    int n_active_ranks() const noexcept {
        int n = 0;
        for (const auto& h : rank_hits) n += h.empty() ? 0 : 1;
        return n;
    }
    size_t total_hits() const noexcept {
        size_t n = 0;
        for (const auto& h : rank_hits) n += h.size();
        return n;
    }
};

// expert_ids / weights are [M, kTopK] (target) or [M, kDsparkTopK] (DSpark) row-major global expert IDs.
inline EpNRoutePlan build_epn_route_plan(const Dsv41PlacementPlan& place, const int32_t* expert_ids,
                                         const float* weights, int M, bool dspark) {
    if (M < 1 || !expert_ids || !weights) throw std::invalid_argument("build_epn_route_plan: null input or M < 1");
    if (place.n_ranks < 1 || place.n_ranks > kMaxEpRanks)
        throw std::invalid_argument("build_epn_route_plan: n_ranks outside [1, 8]");
    const int top_k = dspark ? kDsparkTopK : kTopK;
    const int total = dspark ? place.dspark_total_experts : kTotalExperts;
    const auto& off = dspark ? place.dspark_exp_offset : place.target_exp_offset;
    if (off[0] != 0 || off[size_t(place.n_ranks)] != total)
        throw std::invalid_argument("build_epn_route_plan: plan offsets do not partition the experts");
    for (int r = 0; r < place.n_ranks; ++r)
        if (off[size_t(r)] > off[size_t(r) + 1])
            throw std::invalid_argument("build_epn_route_plan: non-monotonic expert offsets");
    EpNRoutePlan plan;
    plan.M = M;
    plan.n_ranks = place.n_ranks;
    plan.top_k = top_k;
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < top_k; ++k) {
            const size_t i = static_cast<size_t>(m) * size_t(top_k) + size_t(k);
            const int32_t id = expert_ids[i];
            if (id < 0 || id >= total)
                throw std::invalid_argument("build_epn_route_plan: expert id " + std::to_string(id) + " outside [0, " +
                                            std::to_string(total) + ") at token " + std::to_string(m));
            int r = 0;
            while (id >= off[size_t(r) + 1]) ++r;
            plan.rank_hits[size_t(r)].push_back(EpRankHit{m, k, id - off[size_t(r)], weights[i]});
        }
    }
    return plan;
}

// Wave-23G: B70_DSV41_EPN_FAST (default 1; "0" restores the Wave-22V fanout + gather path for clean ABBA). Parsed
// like every other default-on EP flag here: unset or any value other than "0" enables it.
inline bool epn_fast_from_env() noexcept { return env_flag_on_default_true("B70_DSV41_EPN_FAST"); }

// Wave-23G EP-N direct combine guard: the owner reads every active rank's hit export in place, which needs at most
// six ranks (the direct kernels carry six rank pointers), a direct owner<-peer edge for every active peer and
// rank-local hit indices below 8192 (13 bits). owner_peer_ok is the owner's peer_ok row.
inline bool epn_direct_combine_ok(const EpNRoutePlan& plan, int n_ranks, int owner, const bool* owner_peer_ok) noexcept {
    return n_ranks >= 1 && n_ranks <= kEpRanks && owner >= 0 && owner < n_ranks && owner_peer_ok &&
           ep6_direct_hits_readable(plan, owner, owner_peer_ok);
}

// Wave-23G: the inline (kernel-argument) slot table holds up to kDirectCombineMaxSlots slots; larger exchanges
// upload the same encoding into the owner's idle gather region.
inline constexpr bool epn_direct_inline_map(size_t slots) noexcept {
    return slots <= static_cast<size_t>(kDirectCombineMaxSlots);
}

// Slot maps for the direct combine, shared by EP6 and EP-N: every slot starts kEmptyDirectSlot, then
// slot (token * TopK + k) = rank | (rank-local hit index << 3). Callers check ep6_direct_hits_readable first.
template <int TopK, class Plan>
inline void build_direct_slot_map(const Plan& plan, size_t slots, uint16_t* map) {
    if (!map && slots) throw std::invalid_argument("build_direct_slot_map: null map");
    std::fill_n(map, slots, kEmptyDirectSlot);
    pack_ep6_direct_slots<TopK>(plan, [&](int slot, uint16_t e) {
        if (slot < 0 || static_cast<size_t>(slot) >= slots)
            throw std::invalid_argument("build_direct_slot_map: hit outside the slot range");
        map[size_t(slot)] = e;
    });
}

// Wave-25J/29F: 97..192 slots ride the 192-slot inline table when enabled (B70_DSV41_EP_SLOTMAP192, default 1),
// so M = 17..32 never uploads a pageable map or drains the owner queue for it.
inline constexpr bool epn_direct_inline_map192(size_t slots, bool enabled) noexcept {
    return enabled && slots > static_cast<size_t>(kDirectCombineMaxSlots) &&
           slots <= static_cast<size_t>(kDirectCombineMaxSlots192);
}

// Packs a plan into an inline map type (EpDirectSlotMap96 or EpDirectSlotMap192); unused slots stay zero.
template <int TopK, class SlotMap, class Plan>
inline SlotMap build_direct_slot_map_inline(const Plan& plan, size_t slots) {
    if (slots > static_cast<size_t>(SlotMap::kSlots))
        throw std::invalid_argument("build_direct_slot_map_inline: more slots than the inline map holds");
    std::array<uint16_t, SlotMap::kSlots> flat{};
    build_direct_slot_map<TopK>(plan, slots, flat.data());
    SlotMap map{};
    for (size_t s = 0; s < slots; ++s) map.set(int(s), flat[s]);
    return map;
}

template <int TopK, class Plan>
inline EpDirectSlotMap192 build_direct_slot_map192(const Plan& plan, size_t slots) {
    return build_direct_slot_map_inline<TopK, EpDirectSlotMap192>(plan, slots);
}

template <int TopK, class Plan>
inline EpDirectSlotMap96 build_direct_slot_map96(const Plan& plan, size_t slots) {
    if (!epn_direct_inline_map(slots)) throw std::invalid_argument("build_direct_slot_map96: more than 96 slots");
    std::array<uint16_t, kDirectCombineMaxSlots> flat{};
    build_direct_slot_map<TopK>(plan, slots, flat.data());
    EpDirectSlotMap96 map{};
    for (size_t s = 0; s < slots; ++s) map.set(int(s), flat[s]);
    return map;
}

// Single dispatcher. Each worker owns its queue until done_seq publishes the result.
// run(), start() and stop() are serialized by the owner. Workers only take a
// mutex when parking, and the owner only takes it to wake a parked worker.
class EpRankWorkerPool {
    struct alignas(64) Slot {
        std::atomic<uint32_t> req_seq{0}, done_seq{0};
        std::atomic<bool> parked{false}, stop{false}, joining{false};
        int rank = 0;
        void* ctx = nullptr;
        void (*invoke)(void*, int) = nullptr;
        std::exception_ptr error;
        std::mutex mutex;
        std::condition_variable cv;
        std::thread thread;
    };

    std::array<Slot, kMaxEpRanks - 1> slots_{};
    int size_ = 0;
    static constexpr uint32_t kDefaultSpinIters = 8192;
    uint32_t spin_iters_ = kDefaultSpinIters;

    static void signal(Slot& s) {
        // SC pairs the request and parked checks with the reverse order
        // under the lock. Either the worker sees the request or we wake it.
        s.req_seq.store(s.req_seq.load(std::memory_order_relaxed) + 1, std::memory_order_seq_cst);
        if (s.parked.load(std::memory_order_seq_cst)) {
            std::lock_guard lock(s.mutex);
            s.cv.notify_one();
        }
    }

    void worker(Slot& s) {
        uint32_t seen = 0;
        for (;;) {
            auto ready = [&] { return s.req_seq.load(std::memory_order_acquire) != seen; };
            if (!spin(ready)) {
                std::unique_lock lock(s.mutex);
                s.parked.store(true, std::memory_order_seq_cst);
                if (s.req_seq.load(std::memory_order_seq_cst) == seen) s.cv.wait(lock, ready);
                s.parked.store(false, std::memory_order_relaxed);
            }
            if (s.stop.load(std::memory_order_relaxed)) return;
            ++seen;
            try {
                s.invoke(s.ctx, s.rank);
            } catch (...) {
                s.error = std::current_exception();
            }
            // As for req_seq/parked, never miss a dispatcher switching
            // from spinning to a blocking wait on this completion.
            s.done_seq.store(seen, std::memory_order_seq_cst);
            if (s.joining.load(std::memory_order_seq_cst)) s.done_seq.notify_one();
        }
    }

public:
    EpRankWorkerPool() = default;
    EpRankWorkerPool(const EpRankWorkerPool&) = delete;
    EpRankWorkerPool& operator=(const EpRankWorkerPool&) = delete;
    ~EpRankWorkerPool() { stop(); }

    void start(int n) {
        if (n < 0 || n >= kMaxEpRanks) throw std::invalid_argument("EpRankWorkerPool: worker count outside [0, 7]");
        stop();
        spin_iters_ = kDefaultSpinIters;
        if (const char* p = std::getenv("B70_DSV41_EP6_SPIN_ITERS")) {
            const char* end = p + std::strlen(p);
            uint32_t iters;
            auto result = std::from_chars(p, end, iters);
            if (result.ec == std::errc{} && result.ptr == end) spin_iters_ = std::min<uint32_t>(iters, 1000000u);
        }
        try {
            for (; size_ < n; ++size_) {
                Slot& s = slots_[size_];
                s.req_seq = s.done_seq = 0;
                s.stop = false;
                s.thread = std::thread([this, &s] { worker(s); });
            }
        } catch (...) {
            stop();
            throw;
        }
    }

    void stop() noexcept {
        for (int i = 0; i < size_; ++i) {
            slots_[i].stop.store(true, std::memory_order_relaxed);
            signal(slots_[i]);
        }
        for (int i = 0; i < size_; ++i) slots_[i].thread.join();
        size_ = 0;
    }

    int size() const noexcept { return size_; }
    int parked_count() const noexcept {
        int n = 0;
        for (int i = 0; i < size_; ++i) n += slots_[i].parked.load(std::memory_order_acquire);
        return n;
    }

    template <class Ready>
    bool spin(Ready ready) const noexcept {
        for (uint32_t i = 0; i < spin_iters_; ++i) {
            if (ready()) return true;
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#else
            std::this_thread::yield();
#endif
        }
        return ready();
    }

    template <class RankFn, class CallerFn>
    void run(const int* ranks, int count, RankFn& fn, CallerFn&& caller) {
        if (count < 0 || count > size() || (count && !ranks))
            throw std::invalid_argument("EpRankWorkerPool: more ranks than workers");
        for (int i = 0; i < count; ++i) {
            Slot& s = slots_[i];
            s.ctx = &fn;
            s.invoke = [](void* ctx, int rank) { (*static_cast<RankFn*>(ctx))(rank); };
            s.rank = ranks[i];
            signal(s);
        }
        std::exception_ptr error;
        try {
            caller();
        } catch (...) {
            error = std::current_exception();
        }
        // Drain every rank before unwinding the caller's stack. Caller
        // exceptions take priority, then the first failing dispatch index.
        for (int i = 0; i < count; ++i) {
            Slot& s = slots_[i];
            const uint32_t seq = s.req_seq.load(std::memory_order_relaxed);
            if (!spin([&] { return s.done_seq.load(std::memory_order_acquire) == seq; })) {
                s.joining.store(true, std::memory_order_seq_cst);
                if (s.done_seq.load(std::memory_order_seq_cst) != seq)
                    s.done_seq.wait(seq - 1, std::memory_order_seq_cst);
                s.joining.store(false, std::memory_order_relaxed);
            }
            if (!error) std::swap(error, s.error);
            else s.error = nullptr;
        }
        if (error) std::rethrow_exception(error);
    }
};

namespace detail {
// Wave-29H (B70_DSV41_EP_PINNED_META): two pinned host buffers for one in-order queue's uploads. acquire() waits for the
// copy that last read the next buffer, never for the queue; commit() records the copy and moves on. Not ready() (null
// allocation or lever off): the caller keeps its pageable buffer and its waits. Host memory only.
template <class Event, class Free>
class PinnedDoubleStage {
    std::array<std::unique_ptr<uint8_t, Free>, 2> slot_;
    std::array<Event, 2> ev_{};
    std::array<bool, 2> busy_{};
    size_t bytes_ = 0;
    int next_ = 0;

public:
    PinnedDoubleStage(const PinnedDoubleStage&) = delete;
    PinnedDoubleStage& operator=(const PinnedDoubleStage&) = delete;
    PinnedDoubleStage() : slot_{std::unique_ptr<uint8_t, Free>(nullptr, Free{}), std::unique_ptr<uint8_t, Free>(nullptr, Free{})} {}

    // alloc(bytes) returns null on failure. All or nothing: one missing buffer leaves the stage not ready.
    template <class Alloc>
    bool allocate(size_t bytes, Free free, Alloc&& alloc) {
        reset();
        std::array<std::unique_ptr<uint8_t, Free>, 2> s{std::unique_ptr<uint8_t, Free>(nullptr, free),
                                                       std::unique_ptr<uint8_t, Free>(nullptr, free)};
        for (auto& p : s) {
            p.reset(bytes ? alloc(bytes) : nullptr);
            if (!p) return false;
        }
        slot_ = std::move(s);
        bytes_ = bytes;
        return true;
    }
    void reset() noexcept {
        for (auto& p : slot_) p.reset();
        ev_ = {};
        busy_ = {};
        bytes_ = 0;
        next_ = 0;
    }
    bool ready() const noexcept { return bytes_ != 0; }
    size_t bytes() const noexcept { return bytes_; }
    int next_slot() const noexcept { return next_; }
    uint8_t* acquire() {
        const size_t s = size_t(next_);
        if (busy_[s]) {
            ev_[s].wait_and_throw();
            ev_[s] = Event{};
            busy_[s] = false;
        }
        return slot_[s].get();
    }
    void commit(Event ev) {
        const size_t s = size_t(next_);
        ev_[s] = std::move(ev);
        busy_[s] = true;
        next_ ^= 1;
    }
};

// Worker threads start with default thread-local dispatch state: mirror the caller's.
struct ThreadModes {
#if defined(B70_DSV41_EP_HAS_DISPATCH_M)
    bool verify = ::b70::detail::verify_mode_flag();
    bool drafter = ::b70::detail::drafter_mode_flag();
#endif
};
struct ThreadModeScope {
#if defined(B70_DSV41_EP_HAS_DISPATCH_M)
    bool verify, drafter;
    explicit ThreadModeScope(const ThreadModes& m) noexcept
        : verify(::b70::detail::verify_mode_flag()), drafter(::b70::detail::drafter_mode_flag()) {
        ::b70::detail::verify_mode_flag() = m.verify;
        ::b70::detail::drafter_mode_flag() = m.drafter;
    }
    ~ThreadModeScope() {
        ::b70::detail::verify_mode_flag() = verify;
        ::b70::detail::drafter_mode_flag() = drafter;
    }
#else
    explicit ThreadModeScope(const ThreadModes&) noexcept {}
#endif
    ThreadModeScope(const ThreadModeScope&) = delete;
    ThreadModeScope& operator=(const ThreadModeScope&) = delete;
};

// One dispatch per layer. Overlap metadata with export, then let the same
// workers pull and run their experts in place. No pull may start on a
// failed export or metadata upload, even when another peer is already ready.
// barrier_free (Wave-29H, prepack only): a peer waits for the export alone. A
// peer whose prepare throws stops there; the others touch only their own ranks,
// and pool.run still joins everyone before it rethrows. The owner waits for no
// peer inside, so no failure can block it.
template <class Pool, class Prepare, class Export, class Peer, class Owner>
inline double ep6_parallel_dispatch(Pool& pool, const Ep6DispatchPeers& peers,
                                    bool prepack, bool profile, Prepare&& prepare, Export&& export_x,
                                    Peer&& peer_work, Owner&& owner_work, bool barrier_free = false) {
    const ThreadModes modes{};
    if (prepack && barrier_free) {
        std::atomic<int> export_state{0};   // 0 = pending, 1 = ok, -1 = failed
        const auto publish = [&](int state) {
            // SC store drains store buffer before GCC 13 libstdc++ _M_waiting() plain load (PR 113148).
            export_state.store(state, std::memory_order_seq_cst);
            export_state.notify_all();
        };
        double start = 0.0;
        auto work = [&](int r) {
            const ThreadModeScope scope(modes);
            prepare(r);
            if (!pool.spin([&] { return export_state.load(std::memory_order_acquire) != 0; }))
                export_state.wait(0, std::memory_order_seq_cst);
            if (export_state.load(std::memory_order_acquire) == 1) peer_work(r);
        };
        pool.run(peers.ranks.data(), peers.count, work, [&] {
            try {
                export_x();
            } catch (...) {
                publish(-1);
                throw;
            }
            publish(1);
            if (profile) start = now_s();
            owner_work();
        });
        return start;
    }
    if (!prepack) export_x();
    double dispatch_start = !prepack && profile ? now_s() : 0.0;
    std::atomic<int> remaining{peers.count + 1};
    std::atomic<bool> failed{false};
    auto arrive = [&] {
        // The last arrival publishes every preparation (including any
        // failure) through SC before notify_all() (GCC 13 libstdc++ PR 113148).
        if (remaining.fetch_sub(1, std::memory_order_seq_cst) == 1) remaining.notify_all();
    };
    auto prepare_and_wait = [&](auto&& fn) {
        try {
            fn();
        } catch (...) {
            failed.store(true, std::memory_order_relaxed);
            arrive();
            throw;
        }
        arrive();
        if (!pool.spin([&] { return remaining.load(std::memory_order_acquire) == 0; })) {
            while (int n = remaining.load(std::memory_order_acquire))
                remaining.wait(n, std::memory_order_seq_cst);
        }
        return !failed.load(std::memory_order_relaxed);
    };
    auto work = [&](int r) {
        const ThreadModeScope scope(modes);
        if (prepack) {
            if (!prepare_and_wait([&] { prepare(r); })) return;
        } else {
            prepare(r);
        }
        peer_work(r);
    };
    pool.run(peers.ranks.data(), peers.count, work, [&] {
        if (prepack && !prepare_and_wait([&] { export_x(); })) return;
        if (prepack && profile) dispatch_start = now_s();
        owner_work();
    });
    return dispatch_start;
}
}  // namespace detail

// =====================================================================================================
// Part B — SYCL + Level Zero transport
// =====================================================================================================
#ifndef B70_SHARED_HOST_ONLY

namespace detail {
inline bool ranges_overlap(const void* a, size_t na, const void* b, size_t nb) noexcept {
    return ranges_overlap_bytes(a, na, b, nb);
}
inline size_t checked_product(size_t a, size_t b, const char* msg) { return checked_mul(a, b, msg); }
inline void require(bool ok, const char* msg) {
    if (!ok) throw std::invalid_argument(msg);
}
}  // namespace detail

inline std::string ep_device_pci_bdf(const sycl::device& dev) noexcept {
#if defined(B70_DSV41_EP_HAS_L0)
    try {
        if (dev.get_backend() != sycl::backend::ext_oneapi_level_zero) return {};
        static const ZeDynLoader loader;
        using FnPciProps = ze_result_t(ZE_APICALL*)(ze_device_handle_t, PciExtProps*);
        static const auto get_pci = loader.symbol<FnPciProps>("zeDevicePciGetPropertiesExt");
        if (!get_pci) return {};
        PciExtProps props{};
        if (get_pci(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev), &props) == ZE_RESULT_SUCCESS)
            return format_pci_bdf(props);
    } catch (...) {}
#else
    (void)dev;
#endif
    return {};
}

struct PreflightReport {
    bool ok = false;
    std::string why;
    std::array<std::string, kEpRanks> bdf{};
    std::array<size_t, kEpRanks> free_bytes{};
    std::array<size_t, kEpRanks> total_bytes{};
};

// Ctx: DeviceContext (device.hpp) or any per-card context exposing `dev`, `pci_bdf`, `card_idx`.
// Needs six distinct physical BDFs and `min_free_bytes_per_card` live free VRAM (ZES_ENABLE_SYSMAN=1).
template <class Ctx>
PreflightReport preflight_vram_6cards(const std::array<Ctx*, kEpRanks>& devs, size_t min_free_bytes_per_card) {
    PreflightReport rep;
    for (int r = 0; r < kEpRanks; ++r) {
        const Ctx* c = devs[static_cast<size_t>(r)];
        if (!c) { rep.why = "rank " + std::to_string(r) + ": null device context"; return rep; }
        const sycl::device& dev = c->dev;
        if (!dev.is_gpu() || dev.get_backend() != sycl::backend::ext_oneapi_level_zero) {
            rep.why = "rank " + std::to_string(r) + ": not a Level Zero GPU";
            return rep;
        }
        std::string bdf = c->pci_bdf.empty() ? ep_device_pci_bdf(dev) : c->pci_bdf;
        if (bdf.empty()) { rep.why = "rank " + std::to_string(r) + ": PCI BDF unavailable"; return rep; }
        for (int k = 0; k < r; ++k) {
            if (rep.bdf[static_cast<size_t>(k)] == bdf) {
                rep.why = "ranks " + std::to_string(k) + " and " + std::to_string(r) + " share BDF " + bdf;
                return rep;
            }
        }
        rep.bdf[static_cast<size_t>(r)] = bdf;
        rep.total_bytes[static_cast<size_t>(r)] = dev.get_info<sycl::info::device::global_mem_size>();
        if (!dev.has(sycl::aspect::ext_intel_free_memory)) {
            rep.why = "rank " + std::to_string(r) + ": free-memory query unsupported (set ZES_ENABLE_SYSMAN=1)";
            return rep;
        }
        const size_t avail = dev.get_info<sycl::ext::intel::info::device::free_memory>();
        rep.free_bytes[static_cast<size_t>(r)] = avail;
        if (avail < min_free_bytes_per_card) {
            rep.why = "rank " + std::to_string(r) + " (card " + std::to_string(c->card_idx) + ", " + bdf +
                      "): free " + std::to_string(avail >> 20) + " MiB < required " +
                      std::to_string(min_free_bytes_per_card >> 20) + " MiB";
            return rep;
        }
    }
    rep.ok = true;
    return rep;
}

// Ordered six-slot fold on the owner. One work item per output float; HasShexp is a template mode
// (no runtime branch), and the no-shexp variant still adds +0.0f to match combine_ep6_slots_cpu bit for bit.
template <bool HasShexp>
struct Dsv41EpCombineKernel {
    const float* gather;  // [M, 6, D]
    const float* shexp;   // [M, D] or null
    float* out;           // [M, D]
    size_t n;             // M * D
    int D;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        const size_t m = i / static_cast<size_t>(D);
        const size_t d = i - m * static_cast<size_t>(D);
        const float* s = gather + m * kTopK * static_cast<size_t>(D) + d;
        const size_t st = static_cast<size_t>(D);
        float acc = s[0];
        acc = acc + s[st];
        acc = acc + s[2 * st];
        acc = acc + s[3 * st];
        acc = acc + s[4 * st];
        acc = acc + s[5 * st];
        float sh = 0.0f;
        if constexpr (HasShexp) sh = shexp[i];
        out[i] = acc + sh;
    }
};

template <bool HasShexp>
struct Dsv41DsparkEpCombineKernel {
    const float* gather;  // [M, 3, D]
    const float* shexp;
    float* out;
    size_t n;
    int D;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        const size_t st = static_cast<size_t>(D);
        const float* s = gather + (i / st) * kDsparkTopK * st + i % st;
        float acc = s[0];
        acc = acc + s[st];
        acc = acc + s[2 * st];
        float sh = 0.0f;
        if constexpr (HasShexp) sh = shexp[i];
        out[i] = acc + sh;
    }
};

namespace detail {
template <template <bool> class Kernel>
inline void launch_combine(sycl::queue& q, const float* gather, const float* shexp, float* out, int M, int D, int top_k) {
    require(q.is_in_order(), "EP6 combine: queue must be in-order");
    const size_t n = check_combine(gather, shexp, out, M, D, top_k);
    constexpr size_t wg = 256;
    require(n <= SIZE_MAX - (wg - 1), "EP6 combine: grid overflow");
    const sycl::nd_range<1> range{sycl::range<1>{(n + wg - 1) / wg * wg}, sycl::range<1>{wg}};
    if (shexp) q.parallel_for(range, Kernel<true>{gather, shexp, out, n, D});
    else q.parallel_for(range, Kernel<false>{gather, nullptr, out, n, D});
}

template <bool HalfWire>
using EpWire = std::conditional_t<HalfWire, sycl::half, float>;

template <bool Vec4, class Wire>
[[gnu::always_inline]] inline auto load_ep_hit(const Wire* p, size_t i) {
    if constexpr (Vec4) {
        sycl::vec<Wire, 4> v;
        std::memcpy(&v, p + i * 4u, sizeof(v));
        if constexpr (std::is_same_v<Wire, float>) return v;
        else return v.template convert<float>();
    } else {
        const Wire v = p[i];
        if constexpr (std::is_same_v<Wire, float>) return v;
        else return static_cast<float>(v);
    }
}
}  // namespace detail

namespace detail {
// For short rows the HC launcher normally uses separate post and collapse
// kernels. Fold the six slots into post and store the collapsed value in
// cur, saving the moe_out round trip and the reread of four streams.
template <class Wire, class Map>
struct EpHcPostCollapse : dsv41_hc::detail::Properties {
    const Wire *p0, *p1, *p2, *p3, *p4, *p5;
    Map map;
    const float* shexp;
    float* streams;
    const float *post, *comb, *pre;
    float* cur;

    void operator()(sycl::nd_item<1> it) const {
        using V = sycl::float4;
        constexpr uint32_t stride = kEmbd / 4;
        const uint32_t i = it.get_global_linear_id(), m = i / stride, d = i % stride;
        const auto load = [&](int k) -> V {
            const int slot = int(m) * kTopK + k;
            uint16_t e;
            if constexpr (std::is_pointer_v<Map>) e = map[slot];
            else e = map.get(slot);
            if (e == kEmptyDirectSlot) return V(0.0f);
            const int r = int(e & 7u);
            const Wire* pr = r == 0 ? p0 : r == 1 ? p1 : r == 2 ? p2 : r == 3 ? p3 : r == 4 ? p4 : p5;
            return load_ep_hit<true>(pr, (e >> 3) * stride + d);
        };
        V y = load(0);
#pragma unroll
        for (int k = 1; k < kTopK; ++k) y = y + load(k);
        V sv;
        std::memcpy(&sv, shexp + i * 4u, sizeof(sv));
        y = y + sv;

        // All four residuals must be read before the first in-place store.
        float* x = streams + (m * 4 * stride + d) * 4u;
        const size_t st4 = stride * 4u;
        V x0, x1, x2, x3;
        std::memcpy(&x0, x, sizeof(V));
        std::memcpy(&x1, x + st4, sizeof(V));
        std::memcpy(&x2, x + 2u * st4, sizeof(V));
        std::memcpy(&x3, x + 3u * st4, sizeof(V));
        const float* c = comb + m * 16;
        V h;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const V r = c[j] * x0 + c[4 + j] * x1 + c[8 + j] * x2 + c[12 + j] * x3;
            const V o = post[m * 4 + j] * y + r;
            std::memcpy(x + size_t(j) * st4, &o, sizeof(V));
            if (j == 0) h = pre[m * 4] * o;
            else h = h + pre[m * 4 + j] * o;
        }
        std::memcpy(cur + i * 4u, &h, sizeof(V));
    }
};

// Same lane order, SG16 butterflies and final multiplies as CollapseNormCached.
struct EpHcRmsNorm : dsv41_hc::detail::Properties {
    float* cur;
    const float* norm;
    float eps;
    dsv41_hc::detail::Partials partials;

    void operator()(sycl::nd_item<1> it) const {
        constexpr uint32_t wg = dsv41_hc::detail::WG;
        const uint32_t l = it.get_local_linear_id();
        float* row = cur + it.get_group(0) * kEmbd;
        // Issue the independent weight loads before the subgroup reduction.
        float h[kEmbd / wg], weight[kEmbd / wg];
        float ss = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < kEmbd / wg; ++i) {
            h[i] = row[l + wg * i];
            weight[i] = norm[l + wg * i];
            ss += h[i] * h[i];
        }
        const float r = sycl::rsqrt(dsv41_hc::detail::sum256(it, partials, ss) / kEmbd + eps);
#pragma unroll
        for (uint32_t i = 0; i < kEmbd / wg; ++i) {
            const uint32_t d = l + wg * i;
            row[d] = (h[i] * r) * weight[i];
        }
    }
};

template <class Wire, class Map>
inline sycl::event launch_ep_hc(sycl::queue& q, const Wire* const* p, Map map, const float* shexp,
                                EpHcCombine& hc, int M) {
    static_assert(kEmbd == dsv41_hc::D && dsv41_hc::S == 4);
    require(q.is_in_order(), "EP6 HC combine: queue must be in-order");
    dsv41_hc::detail::validate_rms_eps(hc.eps);
    dsv41_hc::detail::validate_post_combine_collapse_io(
        shexp, hc.streams, hc.post, hc.comb, hc.pre, hc.norm, hc.streams, hc.cur, M);
    q.parallel_for(sycl::nd_range<1>{size_t(M) * kEmbd / 4, 64},
                   EpHcPostCollapse<Wire, Map>{{}, p[0], p[1], p[2], p[3], p[4], p[5], map, shexp,
                                               hc.streams, hc.post, hc.comb, hc.pre, hc.cur});
    auto done = q.submit([&](sycl::handler& h) {
        constexpr size_t wg = dsv41_hc::detail::WG;
        dsv41_hc::detail::Partials partials(dsv41_hc::detail::SG, h);
        h.parallel_for(sycl::nd_range<1>{size_t(M) * wg, wg},
                       EpHcRmsNorm{{}, hc.cur, hc.norm, hc.eps, partials});
    });
    hc.submitted = true;
    return done;
}
}  // namespace detail

namespace detail {
// Wave-29J: B70_DSV41_EP_VEC8_COMBINE. Eight FP16 wire values (16 B) per lane, 256 contiguous bytes of one hit row per
// sub-group, as block messages: lane l holds elements l + 16 j. The FP32 sums keep the k order of the Vec4 kernels, so the
// bits match. Every row must be whole sub-groups: then all 16 lanes share one m and one slot entry, and M * D / 8 leaves no
// sub-group that straddles n_items. (16 B scatter reads per lane instead lost 0.59-0.79x to Vec4 on Card 4.)
inline constexpr bool direct_vec8_shape(int D) noexcept { return D >= 128 && D % 128 == 0; }
template <int TopK, bool HasShexp, class Slot>
[[gnu::always_inline]] inline void direct_combine_vec8(const sycl::nd_item<1>& it, const sycl::half* const (&p)[kEpRanks],
                                                       const float* shexp, float* out, size_t n_items, int D,
                                                       const Slot& slot) {
    namespace sx = sycl::ext::oneapi::experimental;
    constexpr sx::properties block{sx::data_placement_striped, sx::contiguous_memory, sx::full_group, sx::alignment<16>};
    const auto global = [](auto* q) {
        return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(q)
            .get_decorated();
    };
    const auto sg = it.get_sub_group();
    const size_t first = it.get_global_id(0) - sg.get_local_linear_id();   // uniform
    if (first >= n_items) return;   // padding of the last work-group: whole sub-groups
    const uint32_t g = sycl::group_broadcast(sg, uint32_t(first / 16)), row = uint32_t(D) / 128u;
    const size_t m = g / row, d = size_t(g % row) * 128u, at = size_t(g) * 128u;
    const auto load = [&](int k) {
        const uint16_t e = slot(sg, m * TopK + size_t(k));
        if (e == kEmptyDirectSlot) return sycl::float8(0.0f);
        const int r = int(e & 7u);
        const sycl::half* pr = r == 0 ? p[0] : r == 1 ? p[1] : r == 2 ? p[2] : r == 3 ? p[3] : r == 4 ? p[4] : p[5];
        sycl::vec<sycl::half, 8> v;
        sx::group_load(sg, global(pr + size_t(e >> 3) * size_t(D) + d), v, block);
        return v.template convert<float>();
    };
    sycl::float8 acc = load(0);
    #pragma unroll
    for (int k = 1; k < TopK; ++k) acc = acc + load(k);
    sycl::float8 sv(0.0f);
    if constexpr (HasShexp) sx::group_load(sg, global(shexp + at), sv, block);
    acc = acc + sv;
    sx::group_store(sg, acc, global(out + at), block);
}
}  // namespace detail

// Wave-46A: B70_DSV41_EP_MXFP8_COMBINE. Hit rows as OCP MXFP8 in two planes of the hit region: row h has D bytes of E4M3FN at
// data + h * D and D / 32 bytes of E8M0 (2^(s - 127), one per 32 columns) at data + scale_off + h * D / 32. scale_off depends on
// M * TopK alone, so the ranks and the owner agree on it. The bytes are the encoding of the clamped FP16 row: every number is
// finite, the shared exponent s puts the largest one in (224, 448], and s is 0 for a row of zeros and 95 .. 135 otherwise.
// A rank path without an MXFP8 store writes FP16 rows at stage_off, behind both planes, and converts them. All three parts
// (D * 33 / 32 + 2 D bytes per slot) fit in the FP32 rows that the region is sized for.
struct EpMxRows {
    uint8_t* data = nullptr;
    size_t scale_off = 0;
    static constexpr int kGroup = 32, kMinM = 128;   // decode widths lose: 0.877x at M = 6
    static constexpr size_t row_bytes(int D) noexcept { return size_t(D) + size_t(D) / kGroup; }
};
struct EpMxLayout {
    size_t scale_off = 0, stage_off = 0, bytes = 0;
    bool ok = false;
};
// 256 contiguous columns per sub-group, hence D % 256 == 0. ok is false if the parts do not fit in capacity bytes.
inline constexpr EpMxLayout ep_mx_layout(size_t slots, int D, size_t capacity) noexcept {
    if (slots < 1 || D < 256 || D % 256 != 0 || slots > (std::numeric_limits<size_t>::max() - 512) / (size_t(D) * 4)) return {};
    const auto al = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    EpMxLayout l;
    l.scale_off = al(slots * size_t(D));
    l.stage_off = al(l.scale_off + slots * (size_t(D) / EpMxRows::kGroup));
    l.bytes = l.stage_off + slots * size_t(D) * sizeof(sycl::half);
    l.ok = l.bytes <= capacity;
    return l;
}
#ifndef B70_XE_LPG
namespace detail {
// The bits of an E4M3FN byte are those of an FP16 number 2^8 times smaller, subnormals included; the factor returns in the
// scale 2^(s - 127 + 8), a normal FP32 number for every s that the encoder writes (s = 0 too).
[[gnu::always_inline]] inline float ep_mx_scale(uint32_t s) { return sycl::bit_cast<float>((s + 8u) << 23); }
[[gnu::always_inline]] inline float ep_mx_value(uint8_t c, float scale) {
    const auto h = uint16_t((uint32_t(c & 0x80u) << 8) | (uint32_t(c & 0x7fu) << 7));
    return static_cast<float>(sycl::bit_cast<sycl::half>(h)) * scale;
}
}  // namespace detail

// The FP32 sums of direct_combine_vec8 on MXFP8 rows: 16 bytes per lane and hit.
template <int TopK, bool HasShexp>
struct Dsv41EpDirectCombineMxKernel {
    const uint8_t *p0, *p1, *p2, *p3, *p4, *p5;
    size_t scale_off;
    const float* shexp;
    float* out;
    const uint16_t* slot_map;
    size_t n_items;
    int D;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        namespace sx = sycl::ext::oneapi::experimental;
        constexpr sx::properties block{sx::data_placement_striped, sx::contiguous_memory, sx::full_group, sx::alignment<16>};
        const auto global = [](auto* q) {
            return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(q)
                .get_decorated();
        };
        const auto sg = it.get_sub_group();
        const size_t first = it.get_global_id(0) - sg.get_local_linear_id();   // uniform
        if (first >= n_items) return;   // padding of the last work-group: whole sub-groups
        const uint32_t g = sycl::group_broadcast(sg, uint32_t(first / 16)), row = uint32_t(D) / 256u;
        const size_t m = g / row, d = size_t(g % row) * 256u, at = size_t(g) * 256u;
        using V = sycl::vec<float, 16>;
        const auto load = [&](int k) {
            const uint16_t e = sycl::group_broadcast(sg, sg.leader() ? slot_map[m * TopK + size_t(k)] : uint16_t{0});
            if (e == kEmptyDirectSlot) return V(0.0f);
            const int r = int(e & 7u);
            const uint8_t* pr = r == 0 ? p0 : r == 1 ? p1 : r == 2 ? p2 : r == 3 ? p3 : r == 4 ? p4 : p5;
            const size_t hit = size_t(e >> 3);
            sycl::vec<uint8_t, 16> c;
            sx::group_load(sg, global(pr + hit * size_t(D) + d), c, block);
            const uint8_t* ps = pr + scale_off + (hit * size_t(D) + d) / EpMxRows::kGroup;
            const uint64_t s8 = sycl::group_broadcast(sg, sg.leader() ? *reinterpret_cast<const uint64_t*>(ps) : uint64_t{0});
            V v;
            #pragma unroll
            for (int j = 0; j < 16; ++j)   // lane l holds column l + 16 j: one scale for all lanes, the same for j and j ^ 1
                v[j] = detail::ep_mx_value(c[j], detail::ep_mx_scale(uint32_t(s8 >> ((j >> 1) * 8)) & 0xffu));
            return v;
        };
        V acc = load(0);
        #pragma unroll
        for (int k = 1; k < TopK; ++k) acc = acc + load(k);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {   // block messages take at most eight FP32 values per lane
            sycl::float8 y(0.0f);
            if constexpr (HasShexp) sx::group_load(sg, global(shexp + at + size_t(h) * 128u), y, block);
            #pragma unroll
            for (int j = 0; j < 8; ++j) y[j] = acc[h * 8 + j] + y[j];
            sx::group_store(sg, y, global(out + at + size_t(h) * 128u), block);
        }
    }
};
#endif  // !B70_XE_LPG

// Direct P2P EP6 combine: reads pre-weighted hit rows straight from each rank's IPC import/local
// hit buffer and reduces in exact left-to-right FP32 order, eliminating owner-queue gather memcpys.
template <int TopK, bool HasShexp, bool Vec4, bool HalfWire = false, class SlotMap = EpDirectSlotMap96, bool Vec8 = false>
struct Dsv41EpDirectCombineKernel {
    static_assert(!Vec8 || (Vec4 && HalfWire));
    using Wire = detail::EpWire<HalfWire>;
    const Wire *p0, *p1, *p2, *p3, *p4, *p5;
    const float* shexp;
    float* out;
    SlotMap slot_map;
    size_t n_items;
    int D;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        if constexpr (Vec8) {
            detail::direct_combine_vec8<TopK, HasShexp>(it, {p0, p1, p2, p3, p4, p5}, shexp, out, n_items, D,
                                                        [&](auto, size_t s) { return slot_map.get(static_cast<int>(s)); });
            return;
        } else {
            combine(it);
        }
    }

    [[gnu::always_inline]] void combine(sycl::nd_item<1> it) const {
        using Value = std::conditional_t<Vec4, sycl::float4, float>;
        const size_t i = it.get_global_id(0);
        if (i >= n_items) return;
        const size_t stride = Vec4 ? size_t(D >> 2) : size_t(D);
        const size_t m = i / stride, d = i - m * stride;
        const size_t base = m * TopK;
        const auto load = [&](size_t slot_idx) -> Value {
            const uint16_t e = slot_map.get(static_cast<int>(slot_idx));
            if (e == kEmptyDirectSlot) return Value(0.0f);
            const int r = int(e & 7u);
            const Wire* pr = r == 0 ? p0 : r == 1 ? p1 : r == 2 ? p2 : r == 3 ? p3 : r == 4 ? p4 : p5;
            return detail::load_ep_hit<Vec4>(pr, size_t(e >> 3) * stride + d);
        };
        Value acc = load(base);
        #pragma unroll
        for (int k = 1; k < TopK; ++k) acc = acc + load(base + k);
        if constexpr (Vec4) {
            if constexpr (HasShexp) {
                Value sv;
                std::memcpy(&sv, shexp + i * 4u, sizeof(sv));
                acc = acc + sv;
            } else {
                acc = acc + Value(0.0f);
            }
            std::memcpy(out + i * 4u, &acc, sizeof(acc));
        } else {
            if constexpr (HasShexp) acc = acc + shexp[i];
            else acc = acc + 0.0f;
            out[i] = acc;
        }
    }
};

template <int TopK, bool HalfWire = false, class SlotMap = EpDirectSlotMap96>
inline sycl::event launch_direct_combine(
    sycl::queue& q, const detail::EpWire<HalfWire>* p0, const detail::EpWire<HalfWire>* p1,
    const detail::EpWire<HalfWire>* p2, const detail::EpWire<HalfWire>* p3,
    const detail::EpWire<HalfWire>* p4, const detail::EpWire<HalfWire>* p5, const float* shexp,
    float* out, const SlotMap& slot_map, int M, int D, EpHcCombine* hc = nullptr,
    bool allow_vec8 = env_flag_on_default_true("B70_DSV41_EP_VEC4_COMBINE") &&
                      env_flag_on_default_true("B70_DSV41_EP_VEC8_COMBINE")) {
    static_assert(TopK == kTopK || TopK == kDsparkTopK);
    static_assert(std::is_same_v<SlotMap, EpDirectSlotMap96> || std::is_same_v<SlotMap, EpDirectSlotMap192>);
    detail::require(q.is_in_order(), "EP6 direct combine: queue must be in-order");
    detail::require(M >= 1 && M <= SlotMap::kSlots / TopK && D >= 1 && out,
                    "EP6 direct combine: invalid shape or null out");
    const size_t total = checked_mul(static_cast<size_t>(M), static_cast<size_t>(D), "EP6 direct combine overflow");
    const size_t bytes = checked_mul(total, sizeof(float), "EP6 direct combine byte overflow");
    detail::require(!ranges_overlap_bytes(shexp, shexp ? bytes : 0, out, bytes),
                    "EP6 direct combine: shexp overlaps out");
    const detail::EpWire<HalfWire>* rank_ptrs[kEpRanks] = {p0, p1, p2, p3, p4, p5};
    auto aligned16 = [](const void* p) noexcept { return !p || (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    bool vec4 = (D % 4 == 0) && aligned16(shexp) && aligned16(out);
    bool vec8 = HalfWire && allow_vec8 && detail::direct_vec8_shape(D);
    if (hc) {
        hc->submitted = false;
        if (M != 6 || D != kEmbd || !vec4 || !shexp || !aligned16(hc->streams) || !aligned16(hc->cur))
            hc = nullptr;
    }
    const int n_slots = M * TopK;
    for (int s = 0; s < n_slots; ++s) {
        const uint16_t e = slot_map.get(s);
        if (e == kEmptyDirectSlot) continue;
        const int r = int(e & 7u);
        detail::require(r >= 0 && r < kEpRanks, "EP6 direct combine: rank outside [0, 6)");
        const auto* pr = rank_ptrs[r];
        const size_t h = size_t(e >> 3);
        detail::require(pr != nullptr, "EP6 direct combine: null active rank pointer");
        // Verify the referenced row (at least through h+1 rows) does not overlap out.
        const size_t row_bytes = checked_mul(static_cast<size_t>(D), sizeof(*pr), "EP6 direct combine row overflow");
        const size_t need_bytes = checked_mul(h + 1, row_bytes, "EP6 direct combine span overflow");
        detail::require(!ranges_overlap_bytes(pr, need_bytes, out, bytes) &&
                            (!hc || !hc->overlaps_output(pr, need_bytes, bytes)),
                        "EP6 direct combine: active rank buffer overlaps out");
        vec4 &= (reinterpret_cast<uintptr_t>(pr) & (4 * sizeof(*pr) - 1)) == 0;
        vec8 &= aligned16(pr);   // vec4 takes FP16 rows from 8 bytes on
    }
    if constexpr (TopK == kTopK && std::is_same_v<SlotMap, EpDirectSlotMap96>) {
        if (hc && vec4)
            return detail::launch_ep_hc(q, rank_ptrs, slot_map, shexp, *hc, M);
    }
    vec8 &= vec4;
    const size_t n_items = vec8 ? (total >> 3) : vec4 ? (total >> 2) : total;
    constexpr size_t wg = 256;
    detail::require(n_items <= SIZE_MAX - (wg - 1), "EP6 direct combine: grid overflow");
    const sycl::nd_range<1> range{sycl::range<1>{(n_items + wg - 1) / wg * wg}, sycl::range<1>{wg}};
    auto launch = [&]<bool HasShexp, bool Vec4, bool Vec8 = false>() -> sycl::event {
        return q.parallel_for(range, Dsv41EpDirectCombineKernel<TopK, HasShexp, Vec4, HalfWire, SlotMap, Vec8>{
            p0, p1, p2, p3, p4, p5, shexp, out, slot_map, n_items, D});
    };
    if constexpr (HalfWire) {
        if (vec8) return shexp ? launch.template operator()<true, true, true>()
                               : launch.template operator()<false, true, true>();
    }
    if (shexp && vec4) return launch.template operator()<true, true>();
    else if (shexp) return launch.template operator()<true, false>();
    else if (vec4) return launch.template operator()<false, true>();
    else return launch.template operator()<false, false>();
}

// Full chunks use the idle gather region for a device slot table. Keep the inline
// map kernel above independent so decode and verify never need an upload.
template <int TopK, bool HasShexp, bool Vec4, bool HalfWire = false, bool Vec8 = false>
struct Dsv41EpDirectCombinePtrKernel {
    static_assert(!Vec8 || (Vec4 && HalfWire));
    using Wire = detail::EpWire<HalfWire>;
    const Wire *p0, *p1, *p2, *p3, *p4, *p5;
    const float* shexp;
    float* out;
    const uint16_t* slot_map;
    size_t n_items;
    int D;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        if constexpr (Vec8) {
            detail::direct_combine_vec8<TopK, HasShexp>(it, {p0, p1, p2, p3, p4, p5}, shexp, out, n_items, D,
                                                        [&](auto sg, size_t s) {
                                                            return sycl::group_broadcast(
                                                                sg, sg.leader() ? slot_map[s] : uint16_t{0});
                                                        });
            return;
        } else {
            combine(it);
        }
    }

    [[gnu::always_inline]] void combine(sycl::nd_item<1> it) const {
        using Value = std::conditional_t<Vec4, sycl::float4, float>;
        const size_t i = it.get_global_id(0);
        if (i >= n_items) return;
        const size_t stride = Vec4 ? size_t(D >> 2) : size_t(D);
        const size_t m = i / stride, d = i - m * stride;
        const size_t base = m * TopK;
        const auto load = [&](size_t slot_idx) -> Value {
            const uint16_t e = slot_map[slot_idx];
            if (e == kEmptyDirectSlot) return Value(0.0f);
            const int r = int(e & 7u);
            const Wire* pr = r == 0 ? p0 : r == 1 ? p1 : r == 2 ? p2 : r == 3 ? p3 : r == 4 ? p4 : p5;
            return detail::load_ep_hit<Vec4>(pr, size_t(e >> 3) * stride + d);
        };
        Value acc = load(base);
        #pragma unroll
        for (int k = 1; k < TopK; ++k) acc = acc + load(base + k);
        if constexpr (Vec4) {
            if constexpr (HasShexp) {
                Value sv;
                std::memcpy(&sv, shexp + i * 4u, sizeof(sv));
                acc = acc + sv;
            } else {
                acc = acc + Value(0.0f);
            }
            std::memcpy(out + i * 4u, &acc, sizeof(acc));
        } else {
            if constexpr (HasShexp) acc = acc + shexp[i];
            else acc = acc + 0.0f;
            out[i] = acc;
        }
    }
};

template <int TopK, bool HalfWire = false>
inline sycl::event launch_direct_combine_ptr(
    sycl::queue& q, const detail::EpWire<HalfWire>* p0, const detail::EpWire<HalfWire>* p1,
    const detail::EpWire<HalfWire>* p2, const detail::EpWire<HalfWire>* p3,
    const detail::EpWire<HalfWire>* p4, const detail::EpWire<HalfWire>* p5, const float* shexp,
    float* out, const uint16_t* d_slot_map, const uint16_t* host_slot_map,
    int M, int D, int max_M, bool allow_vec4 = env_flag_on_default_true("B70_DSV41_EP_VEC4_COMBINE"),
    EpHcCombine* hc = nullptr, bool allow_vec8 = env_flag_on_default_true("B70_DSV41_EP_VEC8_COMBINE")) {
    static_assert(TopK == kTopK || TopK == kDsparkTopK);
    detail::require(q.is_in_order(), "EP6 pointer combine: queue must be in-order");
    detail::require(M >= 1 && M <= max_M && D >= 1 && out && d_slot_map && host_slot_map,
                    "EP6 pointer combine: invalid shape or null pointer");
    const size_t slots = checked_mul(size_t(M), TopK, "EP6 pointer combine slot overflow");
    const size_t slot_bytes = checked_mul(slots, sizeof(uint16_t), "EP6 pointer combine map overflow");
    const size_t bytes = checked_mul(checked_mul(size_t(M), size_t(D), "EP6 pointer combine overflow"),
                                     sizeof(float), "EP6 pointer combine byte overflow");
    detail::require(!ranges_overlap_bytes(shexp, shexp ? bytes : 0, out, bytes) &&
                    !ranges_overlap_bytes(shexp, shexp ? bytes : 0, d_slot_map, slot_bytes) &&
                    !ranges_overlap_bytes(d_slot_map, slot_bytes, out, bytes),
                    "EP6 pointer combine: overlapping shexp, slot map or output");
    const detail::EpWire<HalfWire>* rank_ptrs[kEpRanks] = {p0, p1, p2, p3, p4, p5};
    if (hc) {
        hc->submitted = false;
        if (M != 32 || D != kEmbd || !allow_vec4 || !shexp || !dsv41_hc::detail::aligned16(hc->streams) ||
            !dsv41_hc::detail::aligned16(hc->cur))
            hc = nullptr;
    }
    const bool vec4 = detail::check_ep6_ptr_inputs(rank_ptrs, host_slot_map, slots, d_slot_map,
                                                   shexp, out, D, bytes, allow_vec4, hc);
    if constexpr (TopK == kTopK) {
        if (hc && vec4) {
            detail::require(!hc->overlaps_output(d_slot_map, slot_bytes, bytes), "EP6 HC: slot map overlaps output");
            return detail::launch_ep_hc(q, rank_ptrs, d_slot_map, shexp, *hc, M);
        }
    }
    // vec4 already means that every active rank pointer, shexp and out are 16-byte aligned here.
    const bool vec8 = HalfWire && allow_vec8 && vec4 && detail::direct_vec8_shape(D);
    const size_t n_items = bytes / sizeof(float) / (vec8 ? 8 : vec4 ? 4 : 1);
    constexpr size_t wg = 256;
    detail::require(n_items <= SIZE_MAX - (wg - 1), "EP6 pointer combine: grid overflow");
    const sycl::nd_range<1> range{sycl::range<1>{(n_items + wg - 1) / wg * wg}, sycl::range<1>{wg}};
    auto launch = [&]<bool HasShexp, bool Vec4, bool Vec8 = false>() -> sycl::event {
        return q.parallel_for(range, Dsv41EpDirectCombinePtrKernel<TopK, HasShexp, Vec4, HalfWire, Vec8>{
            p0, p1, p2, p3, p4, p5, shexp, out, d_slot_map, n_items, D});
    };
    if constexpr (HalfWire) {
        if (vec8) return shexp ? launch.template operator()<true, true, true>()
                               : launch.template operator()<false, true, true>();
    }
    if (shexp && vec4) return launch.template operator()<true, true>();
    if (shexp) return launch.template operator()<true, false>();
    if (vec4) return launch.template operator()<false, true>();
    return launch.template operator()<false, false>();
}

#ifndef B70_XE_LPG
// p: the data plane of every rank, 16-byte aligned like shexp and out. The caller has checked the layout (ep_mx_layout).
template <int TopK>
inline sycl::event launch_direct_combine_mx(sycl::queue& q, const uint8_t* const (&p)[kEpRanks], size_t scale_off,
                                            const float* shexp, float* out, const uint16_t* d_slot_map,
                                            const uint16_t* host_slot_map, int M, int D, int max_M) {
    detail::require(q.is_in_order(), "EP6 MXFP8 combine: queue must be in-order");
    detail::require(M >= 1 && M <= max_M && D >= 256 && D % 256 == 0 && out && d_slot_map && host_slot_map,
                    "EP6 MXFP8 combine: invalid shape or null pointer");
    const size_t slots = checked_mul(size_t(M), TopK, "EP6 MXFP8 combine slot overflow");
    const size_t map_bytes = checked_mul(slots, sizeof(uint16_t), "EP6 MXFP8 combine map overflow");
    const size_t total = checked_mul(size_t(M), size_t(D), "EP6 MXFP8 combine overflow");
    const size_t bytes = checked_mul(total, sizeof(float), "EP6 MXFP8 combine byte overflow");
    const size_t plane = checked_mul(slots, size_t(D), "EP6 MXFP8 combine plane overflow"), scales = plane / EpMxRows::kGroup;
    detail::require(scale_off >= plane && scale_off % 256 == 0 && scale_off <= std::numeric_limits<size_t>::max() - scales,
                    "EP6 MXFP8 combine: overlapping planes");
    detail::require(!ranges_overlap_bytes(shexp, shexp ? bytes : 0, out, bytes) &&
                    !ranges_overlap_bytes(shexp, shexp ? bytes : 0, d_slot_map, map_bytes) &&
                    !ranges_overlap_bytes(d_slot_map, map_bytes, out, bytes),
                    "EP6 MXFP8 combine: overlapping shexp, slot map or output");
    const bool aligned = detail::check_ep6_ptr_inputs(p, host_slot_map, slots, d_slot_map, shexp, out, D, bytes, true);
    detail::require(aligned, "EP6 MXFP8 combine: unaligned buffer");
    for (size_t s = 0; s < slots; ++s) {
        const uint16_t e = host_slot_map[s];
        if (e == kEmptyDirectSlot) continue;
        const size_t scale_bytes_row = size_t(D) / EpMxRows::kGroup;
        const size_t ps_off = scale_off + size_t(e >> 3) * scale_bytes_row;
        const uintptr_t base = reinterpret_cast<uintptr_t>(p[e & 7u]);
        detail::require(ps_off <= std::numeric_limits<uintptr_t>::max() - base,
                        "EP6 MXFP8 combine: scale pointer overflow");
        const uint8_t* ps = p[e & 7u] + ps_off;
        detail::require(!ranges_overlap_bytes(ps, scale_bytes_row, out, bytes),
                        "EP6 MXFP8 combine: scales overlap the output");
    }
    const size_t n_items = total / 16;
    constexpr size_t wg = 256;
    const sycl::nd_range<1> range{sycl::range<1>{(n_items + wg - 1) / wg * wg}, sycl::range<1>{wg}};
    const auto launch = [&]<bool HasShexp>() {
        return q.parallel_for(range, Dsv41EpDirectCombineMxKernel<TopK, HasShexp>{
            p[0], p[1], p[2], p[3], p[4], p[5], scale_off, shexp, out, d_slot_map, n_items, D});
    };
    return shexp ? launch.template operator()<true>() : launch.template operator()<false>();
}

// Diagnostic gather only (last_gather_dev).
struct Dsv41MxToFloatKernel {
    const uint8_t *data, *scale;
    float* dst;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        dst[i] = detail::ep_mx_value(data[i], detail::ep_mx_scale(scale[i / EpMxRows::kGroup]));
    }
};
#endif  // !B70_XE_LPG

template <int TopK>
inline sycl::event launch_direct_combine_half(
    sycl::queue& q, const sycl::half* p0, const sycl::half* p1, const sycl::half* p2,
    const sycl::half* p3, const sycl::half* p4, const sycl::half* p5, const float* shexp,
    float* out, const EpDirectSlotMap96& slot_map, int M, int D) {
    return launch_direct_combine<TopK, true>(q, p0, p1, p2, p3, p4, p5, shexp, out, slot_map, M, D);
}

template <int TopK>
inline sycl::event launch_direct_combine_ptr_half(
    sycl::queue& q, const sycl::half* p0, const sycl::half* p1, const sycl::half* p2,
    const sycl::half* p3, const sycl::half* p4, const sycl::half* p5, const float* shexp,
    float* out, const uint16_t* d_slot_map, const uint16_t* host_slot_map, int M, int D, int max_M) {
    return launch_direct_combine_ptr<TopK, true>(q, p0, p1, p2, p3, p4, p5, shexp, out,
                                               d_slot_map, host_slot_map, M, D, max_M);
}

// Diagnostic gather only. Each EP row has kEmbd elements, a multiple of 256.
struct Dsv41HalfToFloatKernel {
    const sycl::half* src;
    float* dst;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        dst[i] = static_cast<float>(src[i]);
    }
};

inline void launch_ep6_combine(sycl::queue& q, const float* gather, const float* shexp, float* out, int M,
                               int D = kEmbd) {
    detail::launch_combine<Dsv41EpCombineKernel>(q, gather, shexp, out, M, D, kTopK);
}

inline void launch_dspark_ep6_combine(sycl::queue& q, const float* gather, const float* shexp, float* out, int M,
                                      int D = kEmbd) {
    detail::launch_combine<Dsv41DsparkEpCombineKernel>(q, gather, shexp, out, M, D, kDsparkTopK);
}

namespace gpu_route_detail {

inline constexpr size_t kMboxBytes = 4096;
inline constexpr unsigned kMboxStride = 64u / sizeof(uint32_t);
inline constexpr unsigned kMboxReadySeq = 0u * kMboxStride;
inline constexpr unsigned kMboxDoneBase = 1u * kMboxStride;        // slots 1..6: rank 0..5 done
inline constexpr unsigned kMboxCombineDoneSeq = 7u * kMboxStride;  // slot 7: combine done
inline constexpr unsigned kMboxTimeout = 8u * kMboxStride;         // slot 8[0]: sticky timeout seq
inline constexpr unsigned kMboxBadRoute = kMboxTimeout + 1u;       // slot 8[1]: sticky invalid route flag (8B total)
inline constexpr unsigned kGpuPollLimit = 18000000u;
inline constexpr int kBuildWg = 128;

static_assert((kMboxBadRoute + 1u) * sizeof(uint32_t) <= kMboxBytes);

[[gnu::always_inline]] inline void store_peer_seq(uint32_t* slot_ptr, uint32_t val) noexcept {
    // Peer writes cross PCIe BARs where posted store writes are guaranteed even when peer atomics are unsupported;
    // receiver spins with atomic_ref::load(acquire) on its own local VRAM mailbox.
    *static_cast<volatile uint32_t*>(slot_ptr) = val;
}

[[gnu::always_inline]] inline void set_slot_map_word(EpDirectSlotMap96& map, int word, uint64_t val) noexcept {
    switch (word) {
        case 0: map.w0 = val; break;
        case 1: map.w1 = val; break;
        case 2: map.w2 = val; break;
        case 3: map.w3 = val; break;
        case 4: map.w4 = val; break;
        case 5: map.w5 = val; break;
        case 6: map.w6 = val; break;
        case 7: map.w7 = val; break;
        case 8: map.w8 = val; break;
        case 9: map.w9 = val; break;
        case 10: map.w10 = val; break;
        case 11: map.w11 = val; break;
        case 12: map.w12 = val; break;
        case 13: map.w13 = val; break;
        case 14: map.w14 = val; break;
        case 15: map.w15 = val; break;
        case 16: map.w16 = val; break;
        case 17: map.w17 = val; break;
        case 18: map.w18 = val; break;
        case 19: map.w19 = val; break;
        case 20: map.w20 = val; break;
        case 21: map.w21 = val; break;
        case 22: map.w22 = val; break;
        case 23: map.w23 = val; break;
        default: break;
    }
}

struct RankPlanPtrs {
    Dsv41Ep6GpuRankPlan36 *p0, *p1, *p2, *p3, *p4, *p5;
    [[gnu::always_inline]] Dsv41Ep6GpuRankPlan36* ptr(int r) const noexcept {
        if (r == 0) return p0;
        if (r == 1) return p1;
        if (r == 2) return p2;
        if (r == 3) return p3;
        if (r == 4) return p4;
        return p5;
    }
};

struct MboxPtrs {
    uint32_t *p0, *p1, *p2, *p3, *p4, *p5;
    [[gnu::always_inline]] uint32_t* ptr(int r) const noexcept {
        if (r == 0) return p0;
        if (r == 1) return p1;
        if (r == 2) return p2;
        if (r == 3) return p3;
        if (r == 4) return p4;
        return p5;
    }
};

struct BuildSlm {
    uint8_t slot_rank[kGpuRouteMaxSlots];
    uint16_t slot_expert[kGpuRouteMaxSlots];
    uint16_t slot_tok[kGpuRouteMaxSlots];
    uint8_t slot_k[kGpuRouteMaxSlots];
    float slot_wt[kGpuRouteMaxSlots];
    uint16_t slot_entry[kGpuRouteMaxSlots];
    int32_t rank_cnt[kEpRanks];
    uint32_t abort_flag;
    Dsv41Ep6GpuOwnerPlan36 owner;
    Dsv41Ep6GpuRankPlan36 ranks[kEpRanks];
};

template <int TopK, bool IsDspark>
struct Dsv41BuildGpuRoutePlanKernel {
    const int32_t* route_ids;
    const float* route_w;
    const float* owner_norm_x_src;
    float* own_norm_x_dst;
    Dsv41Ep6GpuOwnerPlan36* owner_plan_dst;
    RankPlanPtrs rank_plan_dst;
    MboxPtrs peer_mbox;
    uint32_t* own_mbox;
    int owner_rank;
    int M;
    int D;
    bool vec4_x;
    bool group_hits;
    bool trim_span;
    bool use_mailbox;
    bool need_wait_prev_combine;
    uint32_t seq;
    uint32_t prev_seq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        using Slot = sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                                      sycl::access::address_space::global_space>;
        auto& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<BuildSlm>(it.get_group());
        const int tid = static_cast<int>(it.get_local_linear_id());
        if (tid == 0) slm.abort_flag = 0u;

        if (use_mailbox) {
            if (tid == 0) {
                Slot timeout(own_mbox[kMboxTimeout]);
                if (timeout.load(sycl::memory_order::relaxed) != 0u) {
                    slm.abort_flag = 1u;
                } else if (need_wait_prev_combine) {
                    Slot cdone(own_mbox[kMboxCombineDoneSeq]);
                    unsigned polls = 0;
                    while (static_cast<int32_t>(cdone.load(sycl::memory_order::acquire) - prev_seq) < 0) {
                        if (++polls == kGpuPollLimit) {
                            timeout.store(seq, sycl::memory_order::relaxed);
                            slm.abort_flag = 1u;
                            break;
                        }
                    }
                }
            }
            sycl::group_barrier(it.get_group(), sycl::memory_scope::system);
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
            if (slm.abort_flag != 0u) {
                if (tid == 0) {
                    owner_plan_dst->M = 0;
                    Dsv41Ep6GpuRankPlan36* own_rp = rank_plan_dst.ptr(owner_rank);
                    own_rp->n_hits = 0;
                    own_rp->n_groups = 0;
                    own_rp->span_count = 0;
                }
                return;
            }
        }

        // Copy owner_norm_x_src -> own_norm_x_dst (local VRAM) across all 128 work-items.
        const size_t total = static_cast<size_t>(M) * static_cast<size_t>(D);
        if (vec4_x) {
            const size_t n4 = total >> 2;
            for (size_t i = static_cast<size_t>(tid); i < n4; i += kBuildWg) {
                sycl::float4 v;
                std::memcpy(&v, owner_norm_x_src + i * 4u, sizeof(v));
                std::memcpy(own_norm_x_dst + i * 4u, &v, sizeof(v));
            }
        } else {
            for (size_t i = static_cast<size_t>(tid); i < total; i += kBuildWg) {
                own_norm_x_dst[i] = owner_norm_x_src[i];
            }
        }

        const int slots = M * TopK;
        if (tid == 0) {
            constexpr int kMaxExp = IsDspark ? kDsparkTotalExperts : kTotalExperts;
            for (int r = 0; r < kEpRanks; ++r) slm.rank_cnt[r] = 0;
            for (int i = 0; i < kGpuRouteMaxSlots; ++i) slm.slot_entry[i] = 0u;
            int32_t bad = 0;
            for (int i = 0; i < slots; ++i) {
                const int m = i / TopK;
                const int k = i - m * TopK;
                int32_t id = route_ids[i];
                float w = route_w[i];
                if (id < 0 || id >= kMaxExp || !sycl::isfinite(w)) {
                    bad = 1;
                    id = 0;
                    w = 0.0f;
                }
                int r = 0;
                int le = id;
                if constexpr (IsDspark) {
                    if (le >= 44) {
                        const int rem = le - 44;
                        r = 2 + rem / 21;
                        le = rem - (r - 2) * 21;
                    } else {
                        r = le / 22;
                        le = le - r * 22;
                    }
                } else {
                    r = le / kExpertsPerRank;
                    le = le - r * kExpertsPerRank;
                }
                const int j = slm.rank_cnt[r]++;
                slm.slot_rank[i] = static_cast<uint8_t>(r);
                slm.slot_expert[i] = static_cast<uint16_t>(le);
                slm.slot_tok[i] = static_cast<uint16_t>(m);
                slm.slot_k[i] = static_cast<uint8_t>(k);
                slm.slot_wt[i] = w;
                slm.slot_entry[i] = static_cast<uint16_t>((uint16_t(r) & 7u) | (uint16_t(j) << 3));
            }
            slm.owner.M = M;
            slm.owner.top_k = TopK;
            slm.owner.bad_route = bad;
            slm.owner.pad0 = 0;
            for (int r = 0; r < kEpRanks; ++r) slm.owner.rank_n_hits[r] = slm.rank_cnt[r];
            for (int i = 0; i < 6; ++i) slm.owner.pad_tail[i] = 0;
            if (bad && own_mbox) {
                Slot(own_mbox[kMboxBadRoute]).store(1u, sycl::memory_order::relaxed);
            }
        }
        sycl::group_barrier(it.get_group());
        if (tid < 24) {
            uint64_t w = 0;
            if (tid < 9) {
                const int base = tid * 4;
                w = uint64_t(slm.slot_entry[base + 0]) | (uint64_t(slm.slot_entry[base + 1]) << 16) |
                    (uint64_t(slm.slot_entry[base + 2]) << 32) | (uint64_t(slm.slot_entry[base + 3]) << 48);
            }
            set_slot_map_word(slm.owner.slot_map, tid, w);
        }
        // Partition hits and build grouped metadata in parallel across all 6 ranks.
        if (tid < kEpRanks) {
            const int r = tid;
            Dsv41Ep6GpuRankPlan36& rp = slm.ranks[r];
            rp = Dsv41Ep6GpuRankPlan36{};
            rp.M = M;
            int nh = 0;
            int first_tok = 0;
            int last_tok = 0;
            for (int i = 0; i < slots; ++i) {
                if (static_cast<int>(slm.slot_rank[i]) != r) continue;
                const uint16_t tok = slm.slot_tok[i];
                if (nh == 0) first_tok = static_cast<int>(tok);
                last_tok = static_cast<int>(tok);
                rp.hit_tok[nh] = tok;
                rp.hit_slot_k[nh] = slm.slot_k[i];
                rp.pad_raw[nh] = 0;
                rp.hit_expert[nh] = slm.slot_expert[i];
                rp.hit_weight[nh] = slm.slot_wt[i];
                ++nh;
            }
            rp.n_hits = nh;
            if (nh == 0) {
                rp.span_first = 0;
                rp.span_count = 0;
                rp.n_groups = 0;
                rp.max_group_len = 0;
            } else {
                if (!trim_span || M < 2) {
                    rp.span_first = 0;
                    rp.span_count = M;
                } else {
                    rp.span_first = first_tok;
                    rp.span_count = last_tok - first_tok + 1;
                }
                uint64_t used = 0;
                int next = 0;
                int max_len = 0;
                int ng = 0;
                for (int i = 0; i < nh; ++i) {
                    if (used & (uint64_t{1} << i)) continue;
                    const int g = ng++;
                    const uint16_t exp = rp.hit_expert[i];
                    rp.group_expert[g] = exp;
                    rp.group_start[g] = static_cast<uint8_t>(next);
                    int glen = 0;
                    for (int j = i; j < nh; ++j) {
                        if (rp.hit_expert[j] != exp || (used & (uint64_t{1} << j))) continue;
                        used |= uint64_t{1} << j;
                        rp.group_tok[next] = rp.hit_tok[j];
                        rp.group_slot[next] = static_cast<uint16_t>(j);
                        rp.group_weight[next] = rp.hit_weight[j];
                        ++next;
                        ++glen;
                        if (!group_hits || glen == 4) break;
                    }
                    rp.group_len[g] = static_cast<uint8_t>(glen);
                    if (glen > max_len) max_len = glen;
                }
                rp.n_groups = ng;
                rp.max_group_len = max_len;
            }
        }
        sycl::group_barrier(it.get_group());

        // Publish owner plan locally and push rank plans to owner local VRAM + peer IPC imports.
        constexpr int kOwnerWords = static_cast<int>(sizeof(Dsv41Ep6GpuOwnerPlan36) / sizeof(uint32_t));
        constexpr int kRankWords = static_cast<int>(sizeof(Dsv41Ep6GpuRankPlan36) / sizeof(uint32_t));
        const auto* own_src_b = reinterpret_cast<const unsigned char*>(&slm.owner);
        auto* own_dst_b = reinterpret_cast<unsigned char*>(owner_plan_dst);
        for (int w = tid; w < kOwnerWords; w += kBuildWg) {
            uint32_t val = 0;
            std::memcpy(&val, own_src_b + static_cast<size_t>(w) * sizeof(uint32_t), sizeof(uint32_t));
            std::memcpy(own_dst_b + static_cast<size_t>(w) * sizeof(uint32_t), &val, sizeof(uint32_t));
        }

        #pragma unroll
        for (int r = 0; r < kEpRanks; ++r) {
            const auto* r_src_b = reinterpret_cast<const unsigned char*>(&slm.ranks[r]);
            auto* r_dst_b = reinterpret_cast<unsigned char*>(rank_plan_dst.ptr(r));
            for (int w = tid; w < kRankWords; w += kBuildWg) {
                uint32_t val = 0;
                std::memcpy(&val, r_src_b + static_cast<size_t>(w) * sizeof(uint32_t), sizeof(uint32_t));
                std::memcpy(r_dst_b + static_cast<size_t>(w) * sizeof(uint32_t), &val, sizeof(uint32_t));
            }
        }

        if (use_mailbox) {
            sycl::group_barrier(it.get_group(), sycl::memory_scope::system);
            if (tid == 0) {
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                #pragma unroll
                for (int r = 0; r < kEpRanks; ++r) {
                    if (r != owner_rank) {
                        store_peer_seq(&peer_mbox.ptr(r)[kMboxReadySeq], seq);
                    }
                }
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            }
        }
    }
};

struct Dsv41WaitAndPullSpanKernel {
    Dsv41Ep6GpuRankPlan36* d_rank_plan;
    const float* peer_owner_norm_x;
    float* own_norm_x;
    uint32_t* own_mbox;
    int D;
    bool use_mailbox;
    uint32_t seq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        using Slot = sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                                      sycl::access::address_space::global_space>;
        const int tid = static_cast<int>(it.get_local_linear_id());
        if (use_mailbox) {
            if (tid == 0) {
                Slot timeout(own_mbox[kMboxTimeout]);
                if (timeout.load(sycl::memory_order::relaxed) == 0u) {
                    Slot ready(own_mbox[kMboxReadySeq]);
                    unsigned polls = 0;
                    while (static_cast<int32_t>(ready.load(sycl::memory_order::acquire) - seq) < 0) {
                        if (++polls == kGpuPollLimit) {
                            timeout.store(seq, sycl::memory_order::relaxed);
                            break;
                        }
                    }
                }
            }
            sycl::group_barrier(it.get_group(), sycl::memory_scope::system);
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
            if (Slot(own_mbox[kMboxTimeout]).load(sycl::memory_order::relaxed) != 0u) {
                if (tid == 0) {
                    d_rank_plan->n_hits = 0;
                    d_rank_plan->n_groups = 0;
                    d_rank_plan->span_count = 0;
                }
                return;
            }
        }
        const int nh = d_rank_plan->n_hits;
        const int span_count = d_rank_plan->span_count;
        if (nh <= 0 || span_count <= 0) return;
        const size_t first_elem = static_cast<size_t>(d_rank_plan->span_first) * static_cast<size_t>(D);
        const size_t count_elems = static_cast<size_t>(span_count) * static_cast<size_t>(D);
        if ((count_elems & 3u) == 0u && ((reinterpret_cast<uintptr_t>(peer_owner_norm_x + first_elem) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(own_norm_x + first_elem) & 15u) == 0u)) {
            const size_t n4 = count_elems >> 2;
            const float* src = peer_owner_norm_x + first_elem;
            float* dst = own_norm_x + first_elem;
            for (size_t i = static_cast<size_t>(tid); i < n4; i += kBuildWg) {
                sycl::float4 v;
                std::memcpy(&v, src + i * 4u, sizeof(v));
                std::memcpy(dst + i * 4u, &v, sizeof(v));
            }
        } else {
            const float* src = peer_owner_norm_x + first_elem;
            float* dst = own_norm_x + first_elem;
            for (size_t i = static_cast<size_t>(tid); i < count_elems; i += kBuildWg) dst[i] = src[i];
        }
    }
};

struct Dsv41SignalPeerDoneKernel {
    uint32_t* own_mbox;
    uint32_t* owner_mbox_import;
    int rank;
    uint32_t seq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()() const {
        using Slot = sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                                      sycl::access::address_space::global_space>;
        if (Slot(own_mbox[kMboxTimeout]).load(sycl::memory_order::relaxed) != 0u) return;
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        store_peer_seq(&owner_mbox_import[kMboxDoneBase + static_cast<unsigned>(rank) * kMboxStride], seq);
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    }
};

struct Dsv41WaitPeersDoneKernel {
    uint32_t* own_mbox;
    Dsv41Ep6GpuOwnerPlan36* owner_plan_dst;
    int owner_rank;
    uint32_t seq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()() const {
        using Slot = sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                                      sycl::access::address_space::global_space>;
        Slot timeout(own_mbox[kMboxTimeout]);
        if (timeout.load(sycl::memory_order::relaxed) != 0u) {
            owner_plan_dst->M = 0;
            return;
        }
        unsigned polls = 0;
        #pragma unroll
        for (int r = 0; r < kEpRanks; ++r) {
            if (r == owner_rank) continue;
            Slot done(own_mbox[kMboxDoneBase + static_cast<unsigned>(r) * kMboxStride]);
            while (static_cast<int32_t>(done.load(sycl::memory_order::acquire) - seq) < 0) {
                if (++polls == kGpuPollLimit) {
                    timeout.store(seq, sycl::memory_order::relaxed);
                    owner_plan_dst->M = 0;
                    return;
                }
            }
        }
        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    }
};

struct Dsv41SignalCombineDoneKernel {
    MboxPtrs peer_mbox;
    uint32_t* own_mbox;
    int owner_rank;
    uint32_t seq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()() const {
        using Slot = sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                                      sycl::access::address_space::global_space>;
        if (Slot(own_mbox[kMboxTimeout]).load(sycl::memory_order::relaxed) != 0u) return;
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        #pragma unroll
        for (int r = 0; r < kEpRanks; ++r) {
            if (r == owner_rank) {
                Slot(own_mbox[kMboxCombineDoneSeq]).store(seq, sycl::memory_order::release);
            } else {
                store_peer_seq(&peer_mbox.ptr(r)[kMboxCombineDoneSeq], seq);
            }
        }
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    }
};

template <int TopK, bool HasShexp, bool Vec4>
struct Dsv41EpGpuDirectCombineKernel {
    const float *p0, *p1, *p2, *p3, *p4, *p5;
    const float* shexp;
    float* out;
    const Dsv41Ep6GpuOwnerPlan36* owner_plan;
    size_t n_items;
    int D;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    [[gnu::always_inline]] const float* rank_ptr(int rank) const noexcept {
        if (rank == 0) return p0;
        if (rank == 1) return p1;
        if (rank == 2) return p2;
        if (rank == 3) return p3;
        if (rank == 4) return p4;
        return p5;
    }

    void operator()(sycl::nd_item<1> it) const {
        if (owner_plan->M <= 0) return;
        const size_t i = it.get_global_id(0);
        if (i >= n_items) return;
        const size_t st = Vec4 ? static_cast<size_t>(D >> 2) : static_cast<size_t>(D);
        const size_t m = i / st;
        const size_t d = i - m * st;
        const int base = static_cast<int>(m) * TopK;
        if constexpr (Vec4) {
            const auto load4 = [&](int slot_idx) -> sycl::float4 {
                const uint16_t e = owner_plan->slot_map.get(slot_idx);
                const float* pr = rank_ptr(int(e & 7u));
                const size_t h = size_t(e >> 3);
                sycl::float4 v;
                std::memcpy(&v, pr + (h * st + d) * 4u, sizeof(v));
                return v;
            };
            sycl::float4 acc = load4(base);
            #pragma unroll
            for (int k = 1; k < TopK; ++k) acc = acc + load4(base + k);
            if constexpr (HasShexp) {
                sycl::float4 sv;
                std::memcpy(&sv, shexp + i * 4u, sizeof(sv));
                acc = acc + sv;
            } else {
                acc = acc + sycl::float4(0.0f);
            }
            std::memcpy(out + i * 4u, &acc, sizeof(acc));
        } else {
            const auto load1 = [&](int slot_idx) -> float {
                const uint16_t e = owner_plan->slot_map.get(slot_idx);
                const float* pr = rank_ptr(int(e & 7u));
                const size_t h = size_t(e >> 3);
                return pr[h * st + d];
            };
            float acc = load1(base);
            #pragma unroll
            for (int k = 1; k < TopK; ++k) acc = acc + load1(base + k);
            if constexpr (HasShexp) acc = acc + shexp[i];
            else acc = acc + 0.0f;
            out[i] = acc;
        }
    }
};

struct Dsv41EpPackXHalfKernel {
    const float* x;
    sycl::half* x_hf;
    size_t n_elems;  // M * kEmbd (divisible by 4)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_linear_id() * 4u;
        if (idx >= n_elems) return;
        sycl::float4 v;
        std::memcpy(&v, x + idx, sizeof(v));
        sycl::vec<sycl::half, 4> h;
        h[0] = static_cast<sycl::half>(sycl::fmin(sycl::fmax(v[0], -65504.0f), 65504.0f));
        h[1] = static_cast<sycl::half>(sycl::fmin(sycl::fmax(v[1], -65504.0f), 65504.0f));
        h[2] = static_cast<sycl::half>(sycl::fmin(sycl::fmax(v[2], -65504.0f), 65504.0f));
        h[3] = static_cast<sycl::half>(sycl::fmin(sycl::fmax(v[3], -65504.0f), 65504.0f));
        std::memcpy(x_hf + idx, &h, sizeof(h));
    }
};

}  // namespace gpu_route_detail

// Wave-28Z (B70_DSV41_EP_PREEXPORT_I8). The owner's activations of one exchange as 8-bit token rows of kRow bytes, written by the
// caller of try_enqueue_preexport_x_i8, with the FP16 rows right behind them. A rank callback asks for rows() or, for its FP16
// path, half(); either queues the peer copy on the rank's own in-order queue unless the exchange has done so. A prepare
// callback that returns bool says which: true copies the token rows, false the FP16 rows, ahead of every expert launch.
struct Ep6TokenRows {
    static constexpr size_t kRow = 6400, kHalfRow = size_t(kEmbd) * sizeof(sycl::half);
    static_assert(kRow + kHalfRow <= size_t(kEmbd) * sizeof(float) && kRow % 64 == 0);
    static constexpr size_t half_offset(int M) noexcept { return size_t(M) * kRow; }
    sycl::queue* q = nullptr;        // null on the owner, which reads its own rows
    uint8_t* dst = nullptr;          // this rank's exchange slot
    const uint8_t* src = nullptr;    // the owner's slot as this rank maps it
    int M = 0, first = 0, count = 0; // tokens of the exchange, and the span this rank needs
    bool has_rows = false, has_half = false;   // copied already
    const uint8_t* rows() const { return pull(0, kRow, has_rows); }
    const sycl::half* half() const { return reinterpret_cast<const sycl::half*>(pull(half_offset(M), kHalfRow, has_half)); }

  private:
    const uint8_t* pull(size_t base, size_t row, bool has) const {
        if (q && !has) q->memcpy(dst + base + size_t(first) * row, src + base + size_t(first) * row, size_t(count) * row);
        return dst + base;
    }
};

struct EpPrimitiveStats {
    uint64_t calls = 0;
    double seconds = 0.0;
    uint64_t bytes = 0;
};

struct EpSubProfile {
    uint64_t calls = 0;
    double pre_wait_s = 0.0;
    double dispatch_enq_s = 0.0;
    double experts_wait_s = 0.0;
    double combine_s = 0.0;
    double combine_enq_s = 0.0;
    uint64_t combine_unprofiled = 0;
};

// Wave-31 (--kv fp4): rows of a buffer that keeps each row in up to four pieces: row r has row_bytes bytes at off + r * row_bytes
// of every plane. An exact-890 FP4 slab has four planes, packed FP4 rows [n, 356 bytes] have one. The owner's and the mirrors'
// buffers share one layout.
struct Dsv41KvPlanes {
    struct Plane { size_t off = 0, row_bytes = 0; };
    std::array<Plane, 4> p{};
    int n = 0;
    size_t row_bytes() const noexcept {
        if (n < 0 || n > 4) return 0;
        size_t b = 0;
        for (int i = 0; i < n; ++i) {
            const size_t r = p[size_t(i)].row_bytes;
            if (r > (std::numeric_limits<size_t>::max)() - b) return 0;
            b += r;
        }
        return b;
    }
    // Bytes up to the end of row `rows` - 1 in the last plane that has it.
    size_t extent(size_t rows) const noexcept {
        if (!rows || n < 0 || n > 4) return 0;
        size_t b = 0;
        for (int i = 0; i < n; ++i) {
            const size_t r = p[size_t(i)].row_bytes;
            if (r && rows > (std::numeric_limits<size_t>::max)() / r) return 0;
            const size_t sz = rows * r;
            if (p[size_t(i)].off > (std::numeric_limits<size_t>::max)() - sz) return 0;
            b = std::max(b, p[size_t(i)].off + sz);
        }
        return b;
    }
};

class Dsv41Ep6Comm {
public:
    // Callback signature for exchange_moe_ep6 and exchange_dspark_ep6:
    //   void(int rank, const EpRankHit* hits, int n_hits, const float* rank_norm_x_dev /*[M, 5120]*/,
    //        float* rank_hit_out_dev /*[n_hits, 5120]*/)
    // It must enqueue its work on queue(rank) (in-order) or finish it before returning. Slot j of
    // rank_hit_out_dev receives the PRE-WEIGHTED down vector of hits[j]: hits[j].weight * expert(token) —
    // the communicator never multiplies, it only moves bytes and folds the slots in order.
    Dsv41Ep6Comm(const std::array<sycl::queue*, kEpRanks>& queues, int max_M, int max_cand,
                 int mirror_chunk_rows = 4096, EpP2pMode mode = ep_p2p_mode_from_env(), bool verbose = true)
        : mode_(mode), max_M_(max_M), max_cand_(max_cand), mirror_rows_(mirror_chunk_rows), verbose_(verbose) {
        if (max_M < 1 || max_cand < 0 || mirror_chunk_rows < 1)
            throw std::invalid_argument("Dsv41Ep6Comm: max_M >= 1, max_cand >= 0, mirror_chunk_rows >= 1");
        for (int r = 0; r < kEpRanks; ++r) {
            sycl::queue* q = queues[static_cast<size_t>(r)];
            if (!q) throw std::invalid_argument("Dsv41Ep6Comm: null queue for rank " + std::to_string(r));
            if (!q->is_in_order()) throw std::invalid_argument("Dsv41Ep6Comm: rank queue must be in-order");
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            if (q->has_property<sycl::ext::oneapi::property::queue::discard_events>())
                throw std::invalid_argument("Dsv41Ep6Comm: rank queue must not use discard_events");
#pragma clang diagnostic pop
            q_[static_cast<size_t>(r)] = q;
        }
        same_device_ = true;
        for (int r = 1; r < kEpRanks; ++r) same_device_ &= q(r).get_device() == q(0).get_device();
        // Fallback GEMMs may share device-keyed scratch. Keep same-device
        // emulation (including its serial test callbacks) on the caller.
        for (int r = 1; r < kEpRanks && (parallel_dispatch_ || prefill_parallel_dispatch_); ++r)
            for (int j = 0; j < r; ++j)
                if (q(r).get_device() == q(j).get_device()) parallel_dispatch_ = prefill_parallel_dispatch_ = false;
        layout();
        try {
            allocate_and_connect();
        } catch (...) {
            release();
            throw;
        }
        if (parallel_dispatch_ || prefill_parallel_dispatch_) {
            try {
                rank_pool_.start(kEpRanks - 1);
            } catch (const std::exception& e) {
                // start() has already joined any workers that were created.
                parallel_dispatch_ = prefill_parallel_dispatch_ = false;
                if (verbose_) std::fprintf(stderr, "EP6 using sequential dispatch (%s)\n", e.what());
            }
        }
    }

    Dsv41Ep6Comm(const Dsv41Ep6Comm&) = delete;
    Dsv41Ep6Comm& operator=(const Dsv41Ep6Comm&) = delete;
    ~Dsv41Ep6Comm() {
        release();
        print_ep_profile();
    }

    sycl::queue& queue(int r) const { return q(r); }
    bool overlap_enabled() const noexcept { return overlap_; }
    bool parallel_dispatch_enabled() const noexcept { return parallel_dispatch_; }
    bool prefill_parallel_dispatch_enabled() const noexcept { return prefill_parallel_dispatch_; }
    int prefill_parallel_min_m() const noexcept { return prefill_parallel_min_m_; }
    bool skip_owner_wait_enabled() const noexcept { return skip_owner_wait_; }
    bool prepack_meta_enabled() const noexcept { return prepack_meta_; }
    // Wave-29H: an exchange owned by `rank` can upload its slot map from pinned memory without draining the owner queue.
    bool pinned_map_ready(int rank) const noexcept {
        return rank >= 0 && rank < kEpRanks && host_slot_pin_[size_t(rank)][0] && host_slot_pin_[size_t(rank)][1];
    }
    // FP16 rows of the pending pre-export, for work queued behind it on the in-order owner queue. Null if none is pending.
    const sycl::half* preexported_x_hf() const noexcept {
        if (preexported_phase_ < 0 || preexported_owner_ < 0 || !(preexported_half_ || preexported_i8_)) return nullptr;
        return reinterpret_cast<const sycl::half*>(own(preexported_owner_) + off_norm_x_[preexported_phase_] +
                                                   (preexported_i8_ ? Ep6TokenRows::half_offset(preexported_M_) : 0));
    }
    bool early_slotmap_enabled() const noexcept { return early_slotmap_; }
    bool slotmap192_enabled() const noexcept { return slotmap192_; }
    // Borrowed only while on_owner_ready submits work on the in-order owner queue.
    const sycl::half* active_owner_x_hf() const noexcept { return active_owner_x_hf_; }
    bool parallel_pull_enabled() const noexcept { return parallel_pull_; }
    bool prefill_peer_first_enabled() const noexcept { return prefill_peer_first_; }
    bool vec4_combine_enabled() const noexcept { return vec4_combine_; }
    bool vec8_combine_enabled() const noexcept { return vec8_combine_ && vec4_combine_; }
    bool owner_ready_first_enabled() const noexcept { return owner_ready_first_; }
    bool large_direct_combine_enabled() const noexcept { return large_direct_combine_; }
    bool direct_combine_enabled() const noexcept { return direct_combine_; }
    bool async_combine_enabled() const noexcept { return async_combine_; }
    bool preexport_x_enabled() const noexcept { return preexport_x_; }
    bool preexport_half_enabled() const noexcept { return preexport_half_; }
    // Exchanges that consumed an FP16 pre-export instead of packing x again.
    uint64_t preexport_half_consumed() const noexcept { return preexport_half_consumed_; }
    bool preexport_i8_enabled() const noexcept { return preexport_i8_ && preexport_x_ && preexport_half_ && overlap_; }
    uint64_t preexport_i8_consumed() const noexcept { return preexport_i8_consumed_; }
    bool profile_ep_enabled() const noexcept { return profile_ep_; }
    bool gpu_route_enabled() const noexcept { return gpu_route_; }
    bool target_gpu_route_enabled() const noexcept { return target_gpu_route_; }
    bool draft_gpu_route_enabled() const noexcept { return draft_gpu_route_; }
    bool gpu_mailbox_ready() const noexcept { return gpu_mailbox_supported_; }
    bool same_device() const noexcept { return same_device_; }
    EpP2pMode mode() const noexcept { return mode_; }
    bool edge_p2p(int src, int dst) const noexcept { return peer_ok_[dst][src]; }
    int max_M() const noexcept { return max_M_; }
    int mirror_chunk_rows() const noexcept { return mirror_rows_; }
    int p2p_edge_count() const noexcept {
        int n = 0;
        for (int d = 0; d < kEpRanks; ++d)
            for (int s = 0; s < kEpRanks; ++s) n += (s != d && peer_ok_[d][s]) ? 1 : 0;
        return n;
    }
    bool can_gpu_route_moe_ep6(int M) const noexcept {
        return target_gpu_route_ && can_gpu_route_ep6(M) && static_cast<size_t>(M) * kTopK <= kGpuRouteMaxSlots;
    }
    bool can_gpu_route_dspark_ep6(int M) const noexcept {
        return draft_gpu_route_ && can_gpu_route_ep6(M) && static_cast<size_t>(M) * kDsparkTopK <= kGpuRouteMaxSlots;
    }
    size_t per_rank_bytes() const noexcept { return region_bytes_ + recv_bytes_; }
    size_t total_exchange_bytes() const noexcept { return per_rank_bytes() * static_cast<size_t>(kEpRanks); }
    const EpPrimitiveStats& stats(int primitive) const { return stats_.at(static_cast<size_t>(primitive)); }
    const EpSubProfile& sub_profile() const noexcept { return sub_prof_; }
    void print_ep_profile(FILE* f = stderr) const noexcept {
        if (!profile_ep_ || !f || profile_printed_) return;
        profile_printed_ = true;
        const auto mm = std::minmax_element(profile_rank_hits_.begin(), profile_rank_hits_.end());
        const size_t max_rank = static_cast<size_t>(std::distance(profile_rank_hits_.begin(), mm.second));
        std::fprintf(f,
                     "[dsv41_ep] ep_profile_rank_hits: r0=%llu r1=%llu r2=%llu r3=%llu r4=%llu r5=%llu "
                     "max_rank=r%zu max_rank_skew=%llu\n",
                     (unsigned long long)profile_rank_hits_[0], (unsigned long long)profile_rank_hits_[1],
                     (unsigned long long)profile_rank_hits_[2], (unsigned long long)profile_rank_hits_[3],
                     (unsigned long long)profile_rank_hits_[4], (unsigned long long)profile_rank_hits_[5], max_rank,
                     (unsigned long long)(*mm.second - *mm.first));
    }
    enum Primitive { kEmbdHandoff = 0, kOwnerState = 1, kMirror = 2, kExchange = 3 };

    void log_edges(FILE* f = stderr) const {
        std::fprintf(f, "[dsv41_ep] mode=%s same_device=%d p2p_edges=%d/30\n", ep_p2p_mode_name(mode_),
                     same_device_ ? 1 : 0, p2p_edge_count());
        for (int s = 0; s < kEpRanks; ++s)
            for (int d = 0; d < kEpRanks; ++d)
                if (s != d)
                    std::fprintf(f, "[dsv41_ep]   edge %d->%d %s%s%s\n", s, d, peer_ok_[d][s] ? "p2p" : "staged",
                                 edge_why_[d][s].empty() ? "" : " (", edge_why_[d][s].empty() ? "" : (edge_why_[d][s] + ")").c_str());
    }

    // 1. Embedding rows [M, 5120] FP32. The target and DSpark share the export region.
    void handoff_embedding(int src_rank, int dst_rank, const float* src_dev, float* dst_dev, int M) {
        check_rank(src_rank, "handoff_embedding");
        check_rank(dst_rank, "handoff_embedding");
        check_M(M, "handoff_embedding");
        detail::require(src_dev && dst_dev, "handoff_embedding: null pointer");
        const size_t bytes = static_cast<size_t>(M) * kEmbd * sizeof(float);
        detail::require(q(src_rank).get_device() != q(dst_rank).get_device() ||
                            !detail::ranges_overlap(src_dev, bytes, dst_dev, bytes),
                        "handoff_embedding: overlapping buffers");
        const double t0 = now_s();
        const int ph = flip();
        copy_edge(src_rank, dst_rank, src_dev, dst_dev, bytes, off_embd_[ph], cap_embd_);
        account(kEmbdHandoff, t0, bytes);
    }

    void handoff_embedding_4_to_0(const float* src_rank4_dev, float* dst_rank0_dev, int M) {
        handoff_embedding(kEmbdOwnerRank, 0, src_rank4_dev, dst_rank0_dev, M);
    }

    // Wave-28T: where the owner on src_rank may write [M, 20480] FP32 streams so that the next handoff_owner_state
    // (src_rank -> dst_rank, this pointer as src_streams_dev) skips its first copy. Null: use the rank's own buffer.
    // The slot belongs to the phase the next flip selects; nothing else that flips may run in between (a mismatch is
    // still correct: the handoff then copies as usual).
    float* direct_handoff_streams(int src_rank, int dst_rank, int M) {
        if (!single_hop_handoff_ || src_rank < 0 || src_rank >= kEpRanks || dst_rank < 0 || dst_rank >= kEpRanks ||
            src_rank == dst_rank || !peer_ok_[dst_rank][src_rank] || M < 1 || M > max_M_)
            return nullptr;
        const int ph = phase_ ^ 1;
        wait_handoff_reader(ph);
        return reinterpret_cast<float*>(own(src_rank) + off_streams_[ph]);
    }
    bool single_hop_handoff_enabled() const noexcept { return single_hop_handoff_; }

    // 2. Owner change: four FP32 HC streams [M, 20480] plus lagged pre-mix weights [M, 4] (pre is optional).
    // Wave-28T: src_streams_dev may be the pointer direct_handoff_streams returned for this handoff; the streams then
    // cross in one copy. wait_dst = false (single hop only) leaves the peer copies pending on the in-order
    // q(dst_rank). The caller must then submit only device work there before its next wait on that queue.
    void handoff_owner_state(int src_rank, int dst_rank, const float* src_streams_dev, const float* src_pre_dev,
                             float* dst_streams_dev, float* dst_pre_dev, int M, bool wait_dst = true) {
        check_rank(src_rank, "handoff_owner_state");
        check_rank(dst_rank, "handoff_owner_state");
        check_M(M, "handoff_owner_state");
        detail::require(src_streams_dev && dst_streams_dev, "handoff_owner_state: null stream pointer");
        detail::require(!src_pre_dev || dst_pre_dev,
                        "handoff_owner_state: null dst_pre_dev with non-null src_pre_dev");
        const size_t sb = static_cast<size_t>(M) * kStreamFloats * sizeof(float);
        const size_t pb = static_cast<size_t>(M) * kHcStreams * sizeof(float);
        const bool with_pre = src_pre_dev && dst_pre_dev;
        const bool same_dev = (src_rank == dst_rank) || (q(src_rank).get_device() == q(dst_rank).get_device());
        if (same_dev) {
            detail::require(!detail::ranges_overlap(src_streams_dev, sb, dst_streams_dev, sb) &&
                                (!with_pre ||
                                 (!detail::ranges_overlap(src_pre_dev, pb, dst_pre_dev, pb) &&
                                  !detail::ranges_overlap(src_pre_dev, pb, dst_streams_dev, sb))),
                            "handoff_owner_state: overlapping buffers");
        }
        detail::require(!detail::ranges_overlap(dst_streams_dev, sb, dst_pre_dev, with_pre ? pb : 0),
                        "handoff_owner_state: destination streams and pre overlap");
        const double t0 = now_s();
        wait_handoff_reader(phase_ ^ 1);
        const int ph = flip();
        const bool p2p = src_rank != dst_rank && peer_ok_[dst_rank][src_rank] && sb <= cap_streams_ && pb <= cap_pre_;
        // The producer already wrote this phase's exported slot. Any other pointer takes the copy below.
        const bool direct = p2p && reinterpret_cast<const uint8_t*>(src_streams_dev) == own(src_rank) + off_streams_[ph];
        if (p2p && (with_pre || direct)) {
            if (!direct) q(src_rank).memcpy(own(src_rank) + off_streams_[ph], src_streams_dev, sb);
            if (with_pre) q(src_rank).memcpy(own(src_rank) + off_pre_[ph], src_pre_dev, pb);
            q(src_rank).wait_and_throw();  // producer-ready: no event crosses the two contexts
            sycl::event read = q(dst_rank).memcpy(dst_streams_dev, peer(dst_rank, src_rank) + off_streams_[ph], sb);
            if (with_pre) read = q(dst_rank).memcpy(dst_pre_dev, peer(dst_rank, src_rank) + off_pre_[ph], pb);
            if (wait_dst || !direct || !overlap_) {
                q(dst_rank).wait_and_throw();
            } else {
                handoff_read_ev_[size_t(ph)] = std::move(read);
                handoff_read_pending_[size_t(ph)] = true;
            }
        } else {
            copy_edge(src_rank, dst_rank, src_streams_dev, dst_streams_dev, sb, off_streams_[ph], cap_streams_);
            if (with_pre) copy_edge(src_rank, dst_rank, src_pre_dev, dst_pre_dev, pb, off_pre_[ph], cap_pre_);
        }
        account(kOwnerState, t0, sb + (with_pre ? pb : 0));
    }

    // 3a. Newly completed source-20 rows [row_offset, row_offset + n_new_rows) x 640 halfs plus candidate IDs
    //     (cand_elems, may be 0) from rank 3 to the mirrors on ranks 4 and 5.
    void mirror_source20_rows(const sycl::half* src3_rows_dev, sycl::half* dst4_rows_dev, sycl::half* dst5_rows_dev,
                              int row_offset, int n_new_rows, const int32_t* src3_cand_dev, int32_t* dst4_cand_dev,
                              int32_t* dst5_cand_dev, int cand_elems) {
        detail::require(src3_rows_dev && dst4_rows_dev && dst5_rows_dev, "mirror_source20_rows: null row pointer");
        detail::require(row_offset >= 0 && n_new_rows >= 0, "mirror_source20_rows: negative row range");
        detail::require(cand_elems >= 0 && cand_elems <= max_cand_, "mirror_source20_rows: cand_elems > max_cand");
        detail::require(cand_elems == 0 || (src3_cand_dev && dst4_cand_dev && dst5_cand_dev),
                        "mirror_source20_rows: null candidate pointer");
        const size_t row_bytes = kCompRowHalfs * sizeof(sycl::half);
        const size_t roff_halfs = static_cast<size_t>(row_offset) * kCompRowHalfs;
        const size_t nbytes = static_cast<size_t>(n_new_rows) * row_bytes;
        if (q(kSource20MirrorRanks[0]).get_device() == q(kSource20MirrorRanks[1]).get_device()) {
            detail::require(!detail::ranges_overlap(dst4_rows_dev + roff_halfs, nbytes, dst5_rows_dev + roff_halfs, nbytes),
                            "mirror_source20_rows: mirror outputs overlap");
        }
        if (q(kSource20OwnerRank).get_device() == q(kSource20MirrorRanks[0]).get_device()) {
            detail::require(!detail::ranges_overlap(src3_rows_dev + roff_halfs, nbytes, dst4_rows_dev + roff_halfs, nbytes),
                            "mirror_source20_rows: src3 overlaps dst4");
        }
        if (q(kSource20OwnerRank).get_device() == q(kSource20MirrorRanks[1]).get_device()) {
            detail::require(!detail::ranges_overlap(src3_rows_dev + roff_halfs, nbytes, dst5_rows_dev + roff_halfs, nbytes),
                            "mirror_source20_rows: src3 overlaps dst5");
        }
        const size_t cb = static_cast<size_t>(cand_elems) * sizeof(int32_t);
        if (cb) {
            if (q(kSource20MirrorRanks[0]).get_device() == q(kSource20MirrorRanks[1]).get_device())
                detail::require(!detail::ranges_overlap(dst4_cand_dev, cb, dst5_cand_dev, cb),
                                "mirror_source20_rows: cand outputs overlap");
            if (q(kSource20OwnerRank).get_device() == q(kSource20MirrorRanks[0]).get_device())
                detail::require(!detail::ranges_overlap(src3_cand_dev, cb, dst4_cand_dev, cb),
                                "mirror_source20_rows: cand src3 overlaps dst4");
            if (q(kSource20OwnerRank).get_device() == q(kSource20MirrorRanks[1]).get_device())
                detail::require(!detail::ranges_overlap(src3_cand_dev, cb, dst5_cand_dev, cb),
                                "mirror_source20_rows: cand src3 overlaps dst5");
        }
        const double t0 = now_s();
        mirror_rows_range(src3_rows_dev, dst4_rows_dev, dst5_rows_dev, static_cast<size_t>(row_offset) * row_bytes,
                          nbytes);
        if (cb) {
            const int ph = flip();
            constexpr int s = kSource20OwnerRank;
            const auto [a, b] = kSource20MirrorRanks;
            const bool direct = peer_ok_[a][s] && peer_ok_[b][s] && cb <= cap_cand_;
            const bool staged = !peer_ok_[a][s] && !peer_ok_[b][s] && cb <= stage_bytes_;
            if (share_cand_ && (direct || staged)) {
                // #355: one immutable producer buffer until both readers have finished.
                if (!direct) q(s).wait_and_throw();
                q(s).memcpy(direct ? own(s) + off_cand_[ph] : stage(s), src3_cand_dev, cb);
                q(s).wait_and_throw();
                for (int d : kSource20MirrorRanks) {
                    const uint8_t* src = direct ? peer(d, s) + off_cand_[ph] : stage(s);
                    q(d).memcpy(d == a ? dst4_cand_dev : dst5_cand_dev, src, cb);
                    q(d).wait_and_throw();
                }
            } else {
                copy_edge(s, a, src3_cand_dev, dst4_cand_dev, cb, off_cand_[ph], cap_cand_);
                copy_edge(s, b, src3_cand_dev, dst5_cand_dev, cb, off_cand_[ph], cap_cand_);
            }
        }
        account(kMirror, t0, 2 * (nbytes + cb));
    }

    // 3a'. Wave-30B (#637): the source-20 selection of one prefill chunk on ranks 3, 4 and 5. Rank 3 keeps query rows
    //      [0, m1), rank 4 takes [m1, m2) and rank 5 [m2, M). scatter_source20_idx, three selections, then
    //      allgather_source20_idx; nothing else on this communicator may run in between.
    //      Only the embedding, mirror-row and candidate regions are used: every other user of them is synchronous, so no
    //      pending combine, owner-state read or pre-export can be reading what these two write.
    bool can_dist_idx20() const noexcept {
        constexpr int s = kSource20OwnerRank, a = kSource20MirrorRanks[0], b = kSource20MirrorRanks[1];
        return peer_ok_[a][s] && peer_ok_[b][s] && peer_ok_[s][a] && peer_ok_[b][a] && peer_ok_[s][b] && peer_ok_[a][b];
    }

    // The new rows [row_offset, row_offset + n_new_rows) go to both mirrors (row pointers are the cache bases). src3_iq /
    // src3_iw are the [M, dim] bases on rank 3; dst4_* receive rows [m1, m2) and dst5_* rows [m2, M), each from its start.
    // Returns the phase for allgather_source20_idx. The pulls are still pending on the in-order queues of ranks 4 and 5:
    // submit only device work there until the allgather, and wait both queues before unwinding from an exception.
    int scatter_source20_idx(const sycl::half* src3_rows, sycl::half* dst4_rows, sycl::half* dst5_rows, int row_offset,
                             int n_new_rows, const float* src3_iq, float* dst4_iq, float* dst5_iq, int iq_dim,
                             const float* src3_iw, float* dst4_iw, float* dst5_iw, int iw_dim, int m1, int m2, int M) {
        constexpr int s = kSource20OwnerRank, a = kSource20MirrorRanks[0], b = kSource20MirrorRanks[1];
        constexpr const char* kSize = "scatter_source20_idx: payload exceeds the exchange region";
        detail::require(can_dist_idx20(), "scatter_source20_idx: needs all six P2P edges of ranks 3, 4, 5");
        check_idx20_split(m1, m2, M, "scatter_source20_idx: invalid query split");
        detail::require(row_offset >= 0 && n_new_rows >= 0 && n_new_rows <= mirror_rows_,
                        "scatter_source20_idx: invalid row range");
        detail::require(iq_dim > 0 && iw_dim > 0, "scatter_source20_idx: invalid query width");
        const size_t row_bytes = kCompRowHalfs * sizeof(sycl::half);
        const size_t rbytes = size_t(n_new_rows) * row_bytes, roff = size_t(row_offset) * kCompRowHalfs;
        const auto bytes_of = [&](int rows, int dim) {
            return detail::checked_product(detail::checked_product(size_t(rows), size_t(dim), kSize), sizeof(float), kSize);
        };
        const size_t iq4_b = bytes_of(m2 - m1, iq_dim), iq45_b = bytes_of(M - m1, iq_dim), iq5_b = iq45_b - iq4_b;
        const size_t iw4_b = bytes_of(m2 - m1, iw_dim), iw45_b = bytes_of(M - m1, iw_dim), iw5_b = iw45_b - iw4_b;
        detail::require(rbytes <= cap_rows_ && iq45_b <= cap_embd_ && iw45_b <= cap_embd_ - iq45_b, kSize);
        const size_t iq_all_b = bytes_of(M, iq_dim), iw_all_b = bytes_of(M, iw_dim);
        detail::require(!rbytes || (src3_rows && dst4_rows && dst5_rows), "scatter_source20_idx: null row pointer");
        detail::require(src3_iq && dst4_iq && dst5_iq && src3_iw && dst4_iw && dst5_iw,
                        "scatter_source20_idx: null query pointer");
        const float *iq_src = src3_iq + size_t(m1) * size_t(iq_dim), *iw_src = src3_iw + size_t(m1) * size_t(iw_dim);
        const auto at = [roff, rbytes](auto* p) { return rbytes ? p + roff : nullptr; };
        const auto *r3 = at(src3_rows);
        auto *r4 = at(dst4_rows), *r5 = at(dst5_rows);
        // Check rank 3's entire [M, dim] query spans so pulls cannot overwrite its live prefix [0, m1).
        require_idx20_disjoint({{s, r3, rbytes, false}, {s, src3_iq, iq_all_b, false}, {s, src3_iw, iw_all_b, false},
                                {a, r4, rbytes, true}, {a, dst4_iq, iq4_b, true}, {a, dst4_iw, iw4_b, true},
                                {b, r5, rbytes, true}, {b, dst5_iq, iq5_b, true}, {b, dst5_iw, iw5_b, true}},
                               "scatter_source20_idx: overlapping buffers");
        int ph = -1;
        const auto pull = [&](int d, sycl::half* rows, float* iq, size_t iq_off, size_t iq_n, float* iw, size_t iw_off,
                              size_t iw_n) {
            const uint8_t* embd = peer(d, s) + off_embd_[ph];
            if (rbytes) q(d).memcpy(rows, peer(d, s) + off_rows_[ph], rbytes);
            q(d).memcpy(iq, embd + iq_off, iq_n);
            q(d).memcpy(iw, embd + iq45_b + iw_off, iw_n);
        };
        try {
            // A scatter whose allgather never ran (its caller threw) may still have pulls that read these regions.
            if (dist_idx20_ph_ >= 0) {
                q(a).wait_and_throw();
                q(b).wait_and_throw();
                dist_idx20_ph_ = -1;
                dist_idx20_m1_ = dist_idx20_m2_ = dist_idx20_M_ = 0;
            }
            dist_idx20_t0_ = now_s();
            dist_idx20_bytes_ = 2 * rbytes + iq45_b + iw45_b;
            ph = flip();
            uint8_t* const rows_x = own(s) + off_rows_[ph];
            uint8_t* const iq_x = own(s) + off_embd_[ph];
            if (rbytes) q(s).memcpy(rows_x, r3, rbytes);
            q(s).memcpy(iq_x, iq_src, iq45_b);
            q(s).memcpy(iq_x + iq45_b, iw_src, iw45_b);
            q(s).wait_and_throw();  // producer-ready: no event crosses the contexts
            pull(a, r4, dst4_iq, 0, iq4_b, dst4_iw, 0, iw4_b);
            pull(b, r5, dst5_iq, iq4_b, iq5_b, dst5_iw, iw4_b, iw5_b);
        } catch (...) {
            drain_idx20();
            dist_idx20_ph_ = -1;
            dist_idx20_m1_ = dist_idx20_m2_ = dist_idx20_M_ = 0;
            throw;
        }
        dist_idx20_ph_ = ph;
        dist_idx20_m1_ = m1;
        dist_idx20_m2_ = m2;
        dist_idx20_M_ = M;
        return ph;
    }

    // cand3 / cand4 / cand5 are the [M, kb] bases on their ranks: each holds its own query rows on entry and all M rows on
    // return. topk3_dst is the [M, kr] base on rank 3 with rows [0, m1) in place; topk4_src / topk5_src hold rows [m1, m2) and
    // [m2, M) from their start. ph is what scatter_source20_idx returned. All three queues are drained on return.
    void allgather_source20_idx(int ph, int32_t* cand3, int32_t* cand4, int32_t* cand5, int kb, int32_t* topk3_dst,
                                const int32_t* topk4_src, const int32_t* topk5_src, int kr, int m1, int m2, int M) {
        constexpr int s = kSource20OwnerRank, a = kSource20MirrorRanks[0], b = kSource20MirrorRanks[1];
        constexpr const char* kSize = "allgather_source20_idx: payload exceeds the exchange region";
        detail::require(can_dist_idx20(), "allgather_source20_idx: needs all six P2P edges of ranks 3, 4, 5");
        detail::require((ph == 0 || ph == 1) && ph == dist_idx20_ph_,
                        "allgather_source20_idx: phase is not that of the pending scatter");
        check_idx20_split(m1, m2, M, "allgather_source20_idx: invalid query split");
        detail::require(m1 == dist_idx20_m1_ && m2 == dist_idx20_m2_ && M == dist_idx20_M_,
                        "allgather_source20_idx: split does not match the pending scatter");
        detail::require(kb > 0 && kr > 0, "allgather_source20_idx: invalid list width");
        detail::require(cand3 && cand4 && cand5 && topk3_dst && topk4_src && topk5_src,
                        "allgather_source20_idx: null pointer");
        const auto bytes_of = [&](int rows, int width) {
            return detail::checked_product(detail::checked_product(size_t(rows), size_t(width), kSize), sizeof(int32_t), kSize);
        };
        const size_t c3 = bytes_of(m1, kb), c4 = bytes_of(m2 - m1, kb), c5 = bytes_of(M - m2, kb), cm = bytes_of(M, kb);
        const size_t k4 = bytes_of(m2 - m1, kr), k5 = bytes_of(M - m2, kr), km = bytes_of(M, kr);
        detail::require(c3 <= cap_cand_ && c4 <= cap_cand_ && c5 <= cap_cand_ && k4 <= cap_embd_ && k5 <= cap_embd_, kSize);
        require_idx20_disjoint({{s, cand3, cm, true}, {a, cand4, cm, true}, {b, cand5, cm, true}, {s, topk3_dst, km, true},
                                {a, topk4_src, k4, false}, {b, topk5_src, k5, false}},
                               "allgather_source20_idx: overlapping buffers");
        const size_t c4_at = size_t(m1) * size_t(kb), c5_at = size_t(m2) * size_t(kb);
        dist_idx20_ph_ = -1;
        dist_idx20_m1_ = dist_idx20_m2_ = dist_idx20_M_ = 0;
        try {
            q(s).memcpy(own(s) + off_cand_[ph], cand3, c3);
            q(a).memcpy(own(a) + off_cand_[ph], cand4 + c4_at, c4);
            q(a).memcpy(own(a) + off_embd_[ph], topk4_src, k4);
            q(b).memcpy(own(b) + off_cand_[ph], cand5 + c5_at, c5);
            q(b).memcpy(own(b) + off_embd_[ph], topk5_src, k5);
            for (int r : {s, a, b}) q(r).wait_and_throw();  // producers ready
            q(s).memcpy(cand3 + c4_at, peer(s, a) + off_cand_[ph], c4);
            q(s).memcpy(cand3 + c5_at, peer(s, b) + off_cand_[ph], c5);
            q(s).memcpy(topk3_dst + size_t(m1) * size_t(kr), peer(s, a) + off_embd_[ph], k4);
            q(s).memcpy(topk3_dst + size_t(m2) * size_t(kr), peer(s, b) + off_embd_[ph], k5);
            q(a).memcpy(cand4, peer(a, s) + off_cand_[ph], c3);
            q(a).memcpy(cand4 + c5_at, peer(a, b) + off_cand_[ph], c5);
            q(b).memcpy(cand5, peer(b, s) + off_cand_[ph], c3);
            q(b).memcpy(cand5 + c4_at, peer(b, a) + off_cand_[ph], c4);
            for (int r : {s, a, b}) q(r).wait_and_throw();  // readers done
        } catch (...) {
            drain_idx20();
            throw;
        }
        // The seconds cover the three selections between the two calls as well.
        account(kMirror, dist_idx20_t0_, dist_idx20_bytes_ + 2 * (c3 + c4 + c5) + k4 + k5);
    }

    // 3b. After a snapshot restore on rank 3, rewrite rows [0, total_rows) of both mirrors.
    void refill_source20_mirrors(const sycl::half* src3_rows_dev, sycl::half* dst4_rows_dev, sycl::half* dst5_rows_dev,
                                 int total_rows) {
        detail::require(src3_rows_dev && dst4_rows_dev && dst5_rows_dev && total_rows >= 0,
                        "refill_source20_mirrors: null pointer or negative rows");
        const size_t bytes = static_cast<size_t>(total_rows) * kCompRowHalfs * sizeof(sycl::half);
        if (q(kSource20MirrorRanks[0]).get_device() == q(kSource20MirrorRanks[1]).get_device())
            detail::require(!detail::ranges_overlap(dst4_rows_dev, bytes, dst5_rows_dev, bytes),
                            "refill_source20_mirrors: mirror outputs overlap");
        if (q(kSource20OwnerRank).get_device() == q(kSource20MirrorRanks[0]).get_device())
            detail::require(!detail::ranges_overlap(src3_rows_dev, bytes, dst4_rows_dev, bytes),
                            "refill_source20_mirrors: src3 overlaps dst4");
        if (q(kSource20OwnerRank).get_device() == q(kSource20MirrorRanks[1]).get_device())
            detail::require(!detail::ranges_overlap(src3_rows_dev, bytes, dst5_rows_dev, bytes),
                            "refill_source20_mirrors: src3 overlaps dst5");
        const double t0 = now_s();
        mirror_rows_range(src3_rows_dev, dst4_rows_dev, dst5_rows_dev, 0, bytes);
        account(kMirror, t0, 2 * bytes);
    }

    // 3c. Wave-31: 3a (and, for a whole refill, 3b) for rows kept in planes. The planes of a chunk cross as one packed export.
    void mirror_source20_planes(const uint8_t* src3_dev, uint8_t* dst4_dev, uint8_t* dst5_dev, const Dsv41KvPlanes& planes,
                                int row_offset, int n_new_rows, const int32_t* src3_cand_dev = nullptr,
                                int32_t* dst4_cand_dev = nullptr, int32_t* dst5_cand_dev = nullptr, int cand_elems = 0) {
        constexpr int s = kSource20OwnerRank, a = kSource20MirrorRanks[0], b = kSource20MirrorRanks[1];
        detail::require(src3_dev && dst4_dev && dst5_dev, "mirror_source20_planes: null pointer");
        detail::require(row_offset >= 0 && n_new_rows >= 0, "mirror_source20_planes: negative row range");
        detail::require(planes.n >= 1 && planes.n <= 4, "mirror_source20_planes: invalid plane count");
        const size_t rb = planes.row_bytes(), chunk = rb ? std::min(cap_rows_, stage_bytes_) / rb : 0;
        detail::require(rb && chunk, "mirror_source20_planes: invalid planes");
        const size_t span = n_new_rows ? planes.extent(size_t(row_offset) + size_t(n_new_rows)) : 0;
        detail::require(!n_new_rows || span > 0, "mirror_source20_planes: extent overflow");
        const auto apart = [&](int ra, const uint8_t* pa, int rbk, const uint8_t* pb) {
            return !(q(ra).get_device() == q(rbk).get_device()) || !detail::ranges_overlap(pa, span, pb, span);
        };
        detail::require(apart(s, src3_dev, a, dst4_dev) && apart(s, src3_dev, b, dst5_dev) && apart(a, dst4_dev, b, dst5_dev),
                        "mirror_source20_planes: overlapping buffers");
        if (n_new_rows) {
            const double t0 = now_s();
            // The n rows from `first` on, plane by plane between their places and one packed buffer.
            const auto each = [&](size_t first, size_t n, auto&& copy) {
                size_t at = 0;
                for (int i = 0; i < planes.n; ++i) {
                    const auto& pl = planes.p[size_t(i)];
                    copy(pl.off + first * pl.row_bytes, at, n * pl.row_bytes);
                    at += n * pl.row_bytes;
                }
            };
            for (size_t done = 0; done < size_t(n_new_rows); done += chunk) {
                const size_t n = std::min(chunk, size_t(n_new_rows) - done), first = size_t(row_offset) + done;
                const int ph = flip();
                bool exported = false, staged = false;
                for (int d : kSource20MirrorRanks) {
                    uint8_t* const dst = d == a ? dst4_dev : dst5_dev;
                    const bool direct = peer_ok_[d][s];
                    if (direct ? !exported : !staged) {
                        uint8_t* const out = direct ? own(s) + off_rows_[ph] : stage(s);
                        if (!direct) q(s).wait_and_throw();   // drain the producer before a pageable D2H copy
                        each(first, n, [&](size_t row_at, size_t at, size_t bytes) { q(s).memcpy(out + at, src3_dev + row_at, bytes); });
                        q(s).wait_and_throw();
                        (direct ? exported : staged) = true;
                    }
                    const uint8_t* const in = direct ? peer(d, s) + off_rows_[ph] : stage(s);
                    each(first, n, [&](size_t row_at, size_t at, size_t bytes) { q(d).memcpy(dst + row_at, in + at, bytes); });
                    q(d).wait_and_throw();
                }
            }
            account(kMirror, t0, 2 * size_t(n_new_rows) * rb);
        }
        if (cand_elems)   // no rows: the row pointers are only checked for null
            mirror_source20_rows(reinterpret_cast<const sycl::half*>(src3_dev), reinterpret_cast<sycl::half*>(dst4_dev),
                                 reinterpret_cast<sycl::half*>(dst5_dev), 0, 0, src3_cand_dev, dst4_cand_dev, dst5_cand_dev,
                                 cand_elems);
    }

    // 4. EP6 dispatch + ordered combine. host_ids/host_weights are [M, 6] (target) or [M, 3] (DSpark); owner_norm_x_dev and
    //    owner_shexp_dev (nullable) are [M, 5120] on owner_rank; owner_out_dev [M, 5120] on owner_rank.
    // With B70_DSV41_EP_ACTIVATION_SPAN=1, a direct peer callback must not read x rows outside its hit span.
    // With B70_DSV41_EP_ASYNC_COMBINE=1, direct combine is enqueued in-order on queue(owner_rank) without
    // host-waiting on return: device kernels on queue(owner_rank) are serialized automatically, while pageable
    // D2H callers of owner_out_dev must wait queue(owner_rank) or call wait_pending_combines() first. When
    // profile_ep_ is enabled, combine_s adds the combine event's GPU timestamps at the deferred phase wait; otherwise
    // timing counters are not accumulated and any N-2 phase wait occurs in the next reuse of that phase.
    // on_owner_ready may enqueue formation of owner_shexp_dev on the owner queue,
    // even if that rank has no routed hits. All callbacks finish before return.
    void wait_pending_combines() {
        wait_gpu_route_pending();
        wait_phase_combine(0);
        wait_phase_combine(1);
    }

    void reset_gpu_route_state() {
        drain_pending_combines();
        reset_preexport_state();
        for (int r = 0; r < kEpRanks; ++r) q(r).wait_and_throw();
        for (int r = 0; r < kEpRanks; ++r) {
            q(r).memset(own(r) + off_mbox_, 0, gpu_route_detail::kMboxBytes);
        }
        for (int r = 0; r < kEpRanks; ++r) q(r).wait_and_throw();
        handoff_read_pending_ = {false, false};
        handoff_read_ev_ = {};
        gpu_seq_ = 0;
        prev_gpu_owner_ = -1;
        gpu_route_pending_ = false;
        gpu_route_failed_ = false;
        gpu_route_warmed_ = true;
        last_exchange_was_gpu_ = false;
        last_exchange_half_out_ = false;
        last_exchange_mx_scale_off_ = 0;
        last_exchange_owner_ = -1;
        last_gather_ready_ = true;
    }

    // Call after the caller has already synchronized all six queues (or at least all queues
    // touched by GPU-routed EP6 steps); drains peers if needed when draining=true and
    // raises immediately if any rank hit a mailbox timeout or invalid expert route.
    void on_all_queues_synced_check_health() {
        check_not_failed("on_all_queues_synced_check_health");
        if (!gpu_route_pending_) return;
        gpu_route_pending_ = false;
        check_gpu_route_mailbox_flags();
    }

    void wait_gpu_route_pending() {
        check_not_failed("wait_gpu_route_pending");
        if (!gpu_route_pending_) return;
        std::exception_ptr first_err;
        for (int r = 0; r < kEpRanks; ++r) {
            try {
                q(r).wait_and_throw();
            } catch (...) {
                if (!first_err) first_err = std::current_exception();
            }
        }
        gpu_route_pending_ = false;
        if (first_err) {
            gpu_route_failed_ = true;
            std::rethrow_exception(first_err);
        }
        check_gpu_route_mailbox_flags();
    }

    template <class Fn, class OnOwnerReady = void (*)()>
    Ep6RoutePlan exchange_moe_ep6(int owner_rank, int M, const float* owner_norm_x_dev, const int32_t* host_ids,
                                  const float* host_weights, Fn&& run_local_experts, const float* owner_shexp_dev,
                                  float* owner_out_dev, OnOwnerReady&& on_owner_ready = []() {},
                                  const Ep6BlockPlacement* place = nullptr) {
        auto noop_prepare = [](int, const EpRankHit*, int) {};
        return exchange_impl<kTopK>(owner_rank, M, owner_norm_x_dev, host_ids, host_weights, run_local_experts,
                                    owner_shexp_dev, owner_out_dev, on_owner_ready, noop_prepare, place);
    }

    // Prepared callbacks may run concurrently for distinct ranks. Use only
    // rank-local mutable state. The returned view expires at the next exchange.
    // A seven-argument callback also receives x_hf and out_hf. Exactly one
    // output is non-null. Staged exchanges always require FP32 hit rows.
    // Peer preparation may precede the phase fence. It may use the host hits
    // and rank-local metadata only, never activation or hit buffers.
    // Prepared peers may run before on_owner_ready and cannot depend on shared
    // output. The graph's rk.cur, Q5_K scratch and rk.sh_out are separate from
    // the communication allocation. shared() may only READ active_owner_x_hf()
    // while peers pull that same phase's off_norm_x_ into their own storage.
    // owner_meta_pinned (Wave-29H): the owner's callbacks queue no pageable copy, so the slot map may stay in flight on
    // the owner queue and the owner queue may enter with work behind the pre-export.
    // mx_out_combine (Wave-46A), on top of fp16_out_combine: a callback that also takes an EpMxRows gets the hit region as MXFP8
    // rows where the exchange can combine them (direct, M >= EpMxRows::kMinM). out_hf is then room for FP16 rows in the same
    // region, which the callback must convert before it returns if its kernels do not write the MXFP8 rows themselves.
    template <class Fn, class OnOwnerReady, class PrepareRank>
    Ep6RoutePlanView exchange_moe_ep6_prepared(int owner_rank, int M, const float* owner_norm_x_dev, const int32_t* host_ids,
                                           const float* host_weights, Fn&& run_local_experts, const float* owner_shexp_dev,
                                           float* owner_out_dev, OnOwnerReady&& on_owner_ready,
                                           PrepareRank&& prepare_local_experts, const Ep6BlockPlacement* place = nullptr,
                                           bool fp16_x_pull = false, bool fp16_out_combine = false,
                                           bool skip_zero_weights = false, EpHcCombine* hc = nullptr,
                                           bool owner_meta_pinned = false, bool mx_out_combine = false) {
        return exchange_impl<kTopK, true>(owner_rank, M, owner_norm_x_dev, host_ids, host_weights, run_local_experts,
                                    owner_shexp_dev, owner_out_dev, on_owner_ready, prepare_local_experts, place,
                                    fp16_x_pull, fp16_out_combine, skip_zero_weights, hc, owner_meta_pinned,
                                    mx_out_combine);
    }

    // With B70_DSV41_DRAFT_ACTIVATION_SPAN=1 / B70_DSV41_EP_ACTIVATION_SPAN=1, a direct peer callback must not read x rows
    // outside its hit span. The returned view expires at the next exchange.
    template <class Fn, class OnOwnerReady = void (*)()>
    Ep6RoutePlanView exchange_dspark_ep6(int owner_rank, int M, const float* owner_norm_x_dev, const int32_t* host_ids,
                                     const float* host_weights, Fn&& run_local_experts, const float* owner_shexp_dev,
                                     float* owner_out_dev, OnOwnerReady&& on_owner_ready = []() {}) {
        auto noop_prepare = [](int, const EpRankHit*, int) {};
        return exchange_impl<kDsparkTopK>(owner_rank, M, owner_norm_x_dev, host_ids, host_weights, run_local_experts,
                                          owner_shexp_dev, owner_out_dev, on_owner_ready, noop_prepare);
    }

    // Device-resident EP6 routing + GPU mailbox dispatch + GPU direct combine (0 per-layer host waits).
    // Callback signature:
    //   void(int rank, const Dsv41Ep6GpuRankPlan36* d_rank_plan, const float* rank_norm_x_dev,
    //        float* rank_hit_out_dev, int max_hits)
    template <class Fn, class OnOwnerReady = void (*)()>
    void exchange_moe_ep6_gpu(int owner_rank, int M, const float* owner_norm_x_dev, const int32_t* route_ids_dev,
                              const float* route_w_dev, Fn&& run_local_gpu_plan, const float* owner_shexp_dev,
                              float* owner_out_dev, bool group_hits = true,
                              OnOwnerReady&& on_owner_ready = []() {}) {
        exchange_gpu_impl<kTopK, false>(owner_rank, M, owner_norm_x_dev, route_ids_dev, route_w_dev,
                                        run_local_gpu_plan, owner_shexp_dev, owner_out_dev, group_hits, on_owner_ready);
    }

    template <class Fn, class OnOwnerReady = void (*)()>
    void exchange_dspark_ep6_gpu(int owner_rank, int M, const float* owner_norm_x_dev, const int32_t* route_ids_dev,
                                 const float* route_w_dev, Fn&& run_local_gpu_plan, const float* owner_shexp_dev,
                                 float* owner_out_dev, OnOwnerReady&& on_owner_ready = []() {}) {
        exchange_gpu_impl<kDsparkTopK, true>(owner_rank, M, owner_norm_x_dev, route_ids_dev, route_w_dev,
                                            run_local_gpu_plan, owner_shexp_dev, owner_out_dev, false, on_owner_ready);
    }

    // Pre-enqueue the owner's normalized input export before the router D2H wait completes
    // so exchange_*_ep6 skips the prepare wait/copy when overlap_ and all peer->owner edges are P2P.
    bool try_enqueue_preexport_x(int owner_rank, const float* owner_norm_x_dev, int M) {
        reset_preexport_state();
        if (!preexport_x_ || !overlap_ || !owner_norm_x_dev) return false;
        if (owner_rank < 0 || owner_rank >= kEpRanks || M < 1 || M > max_M_) return false;
        for (int r = 0; r < kEpRanks; ++r)
            if (r != owner_rank && !peer_ok_[r][owner_rank]) return false;
        const int target_ph = ex_phase_ ^ 1;
        const size_t nb = static_cast<size_t>(M) * static_cast<size_t>(kEmbd) * sizeof(float);
        preexported_ev_ = q(owner_rank).memcpy(own(owner_rank) + off_norm_x_[target_ph], owner_norm_x_dev, nb);
        preexported_phase_ = target_ph;
        preexported_owner_ = owner_rank;
        preexported_src_ = owner_norm_x_dev;
        preexported_M_ = M;
        return true;
    }

    // Wave-20Q. FP16 twin of try_enqueue_preexport_x for fp16_x_pull exchanges
    // (B70_DSV41_EP_PREEXPORT_HALF, default on): the owner packs its [M, 5120]
    // FP32 activations straight into the next exchange phase's off_norm_x_ slot
    // with the same Dsv41EpPackXHalfKernel launch exchange_moe_ep6_prepared would
    // issue, so a matching fp16_x_pull exchange skips its pack. Same safety
    // invariants as the FP32 path: every earlier reader of off_norm_x_[target_ph]
    // (peer pulls and run() two exchanges ago) finished before that exchange
    // returned, because exchange_impl drains every active peer queue and qo
    // before returning. A mismatched exchange (FP32 wire, other owner/src/M or phase)
    // ignores the buffer and repacks or recopies on the same in-order queue.
    bool try_enqueue_preexport_x_half(int owner_rank, const float* owner_norm_x_dev, int M) {
        reset_preexport_state();
        if (!preexport_x_ || !preexport_half_ || !overlap_ || !owner_norm_x_dev) return false;
        if (owner_rank < 0 || owner_rank >= kEpRanks || M < 1 || M > max_M_) return false;
        for (int r = 0; r < kEpRanks; ++r)
            if (r != owner_rank && !peer_ok_[r][owner_rank]) return false;
        const int target_ph = ex_phase_ ^ 1;
        const size_t n_elems = static_cast<size_t>(M) * static_cast<size_t>(kEmbd);
        auto* dst_hf = reinterpret_cast<sycl::half*>(own(owner_rank) + off_norm_x_[target_ph]);
        if (!pack_x_half_aligned(owner_norm_x_dev, dst_hf, n_elems)) return false;
        preexported_ev_ = enqueue_pack_x_half(q(owner_rank), owner_norm_x_dev, dst_hf, n_elems);
        preexported_half_ = true;
        preexported_phase_ = target_ph;
        preexported_owner_ = owner_rank;
        preexported_src_ = owner_norm_x_dev;
        preexported_M_ = M;
        return true;
    }

    // Wave-28Z: launch(queue, x, token_rows, x_hf) queues one kernel on the owner queue that writes the 8-bit token rows and,
    // behind them, the FP16 rows of the pack above. Same slot, fences and mismatch rules as try_enqueue_preexport_x_half: an
    // exchange that does not consume it packs its FP16 rows again. No extra memory: the slot holds FP32 rows.
    template <class Launch>
    bool try_enqueue_preexport_x_i8(int owner_rank, const float* owner_norm_x_dev, int M, Launch&& launch) {
        reset_preexport_state();
        if (!preexport_i8_ || !preexport_x_ || !preexport_half_ || !overlap_ || !owner_norm_x_dev) return false;
        if (owner_rank < 0 || owner_rank >= kEpRanks || M < 1 || M > max_M_) return false;
        for (int r = 0; r < kEpRanks; ++r)
            if (r != owner_rank && !peer_ok_[r][owner_rank]) return false;
        const int target_ph = ex_phase_ ^ 1;
        uint8_t* dst = own(owner_rank) + off_norm_x_[target_ph];
        const size_t bytes = size_t(M) * (Ep6TokenRows::kRow + Ep6TokenRows::kHalfRow);
        if (((reinterpret_cast<uintptr_t>(owner_norm_x_dev) | reinterpret_cast<uintptr_t>(dst)) & 63u) != 0 || bytes > cap_embd_ ||
            ranges_overlap_bytes(dst, bytes, owner_norm_x_dev, size_t(M) * size_t(kEmbd) * sizeof(float)))
            return false;
        preexported_ev_ = launch(q(owner_rank), owner_norm_x_dev, dst,
                                 reinterpret_cast<sycl::half*>(dst + Ep6TokenRows::half_offset(M)));
        preexported_i8_ = true;
        preexported_phase_ = target_ph;
        preexported_owner_ = owner_rank;
        preexported_src_ = owner_norm_x_dev;
        preexported_M_ = M;
        return true;
    }

    // Owner-side view of the last gather, packed [M, TopK, 5120] FP32. When direct P2P combine
    // skipped building off_gather_, materialize it on demand for test inspection.
    const float* last_gather_dev(int owner_rank) {
        check_rank(owner_rank, "last_gather_dev");
        wait_gpu_route_pending();
        wait_phase_combine(last_exchange_phase_);
        uint8_t* gather = own(owner_rank) + off_gather_[last_exchange_phase_];
        if (!last_gather_ready_ && owner_rank == last_exchange_owner_) {
            if (last_exchange_was_gpu_) {
                last_exchange_plan_ = {};
                last_exchange_plan_.M = last_exchange_M_;
                for (int r = 0; r < kEpRanks; ++r) {
                    Dsv41Ep6GpuRankPlan36 rp{};
                    q(r).memcpy(&rp, own(r) + off_gpu_rank_plan_[last_exchange_phase_], sizeof(rp));
                    q(r).wait_and_throw();
                    for (int j = 0; j < rp.n_hits; ++j) {
                        last_exchange_plan_.rank_hits[r].push_back(
                            EpRankHit{int(rp.hit_tok[j]), int(rp.hit_slot_k[j]), int(rp.hit_expert[j]),
                                      rp.hit_weight[j]});
                    }
                }
                last_exchange_was_gpu_ = false;
            } else if (last_exchange_map_) {
                last_exchange_plan_ = detail::ep6_gather_plan_from_slots(
                    last_exchange_map_, last_exchange_M_, last_exchange_topk_);
            }
            const size_t row = static_cast<size_t>(kEmbd) * sizeof(float);
            auto& qo = q(owner_rank);
            const size_t expect_hits = static_cast<size_t>(last_exchange_M_) * static_cast<size_t>(last_exchange_topk_);
            if (static_cast<size_t>(last_exchange_plan_.total_hits()) < expect_hits)
                qo.memset(gather, 0, expect_hits * row);
            for (int r = 0; r < kEpRanks; ++r) {
                const auto& hits = last_exchange_plan_.rank_hits[r];
                if (hits.empty()) continue;
                const uint8_t* src = (r == owner_rank ? own(r) : peer(owner_rank, r)) + off_hit_[last_exchange_phase_];
                visit_ep6_gather_copies(hits, coalesce_gather_, [&](size_t j, size_t slot, size_t count) {
                    static_assert(kEmbd % 256 == 0);
                    if (last_exchange_mx_scale_off_) {
#ifndef B70_XE_LPG
                        qo.parallel_for(sycl::nd_range<1>(count * kEmbd, 256),
                                        Dsv41MxToFloatKernel{src + j * kEmbd,
                                                             src + last_exchange_mx_scale_off_ + j * (kEmbd / EpMxRows::kGroup),
                                                             reinterpret_cast<float*>(gather) + slot * kEmbd});
#else
                        throw std::runtime_error("EP6 MXFP8 combine unavailable on Xe-LPG");
#endif
                    } else if (last_exchange_half_out_) {
                        qo.parallel_for(sycl::nd_range<1>(count * kEmbd, 256),
                                        Dsv41HalfToFloatKernel{reinterpret_cast<const sycl::half*>(src) + j * kEmbd,
                                                               reinterpret_cast<float*>(gather) + slot * kEmbd});
                    } else {
                        qo.memcpy(gather + slot * row, src + j * row, count * row);
                    }
                }, last_exchange_topk_);
            }
            qo.wait_and_throw();
            last_gather_ready_ = true;
        }
        return reinterpret_cast<const float*>(gather);
    }

private:
    bool can_gpu_route_ep6(int M) const noexcept {
        return direct_combine_ && (same_device_ || gpu_mailbox_supported_) &&
               p2p_edge_count() == kEpRanks * (kEpRanks - 1) && M >= 1 && M <= max_M_;
    }

    static bool device_supports_system_scope(const sycl::device& dev) noexcept {
        try {
            const auto mem_scopes = dev.get_info<sycl::info::device::atomic_memory_scope_capabilities>();
            const auto fence_scopes = dev.get_info<sycl::info::device::atomic_fence_scope_capabilities>();
            return std::find(mem_scopes.begin(), mem_scopes.end(), sycl::memory_scope::system) != mem_scopes.end() &&
                   std::find(fence_scopes.begin(), fence_scopes.end(), sycl::memory_scope::system) != fence_scopes.end();
        } catch (...) {
            return false;
        }
    }

    uint32_t* mbox_own_ptr(int r) const noexcept {
        return reinterpret_cast<uint32_t*>(own(r) + off_mbox_);
    }

    uint32_t* mbox_peer_ptr(int src_ctx_rank, int dst_phys_rank) const noexcept {
        const uint8_t* base = (src_ctx_rank == dst_phys_rank) ? own(dst_phys_rank) : peer(src_ctx_rank, dst_phys_rank);
        return reinterpret_cast<uint32_t*>(const_cast<uint8_t*>(base) + off_mbox_);
    }

    Dsv41Ep6GpuOwnerPlan36* gpu_owner_plan_ptr(int r, int ph) const noexcept {
        return reinterpret_cast<Dsv41Ep6GpuOwnerPlan36*>(own(r) + off_gpu_owner_plan_[ph]);
    }

    Dsv41Ep6GpuRankPlan36* gpu_rank_plan_ptr(int r, int ph) const noexcept {
        return reinterpret_cast<Dsv41Ep6GpuRankPlan36*>(own(r) + off_gpu_rank_plan_[ph]);
    }

    Dsv41Ep6GpuRankPlan36* gpu_rank_plan_peer_ptr(int src_ctx_rank, int dst_phys_rank, int ph) const noexcept {
        const uint8_t* base = (src_ctx_rank == dst_phys_rank) ? own(dst_phys_rank) : peer(src_ctx_rank, dst_phys_rank);
        return reinterpret_cast<Dsv41Ep6GpuRankPlan36*>(const_cast<uint8_t*>(base) + off_gpu_rank_plan_[ph]);
    }

    void check_not_failed(const char* who) const {
        if (gpu_route_failed_) {
            throw std::runtime_error(std::string(who) + ": GPU route is in failed state; call reset_gpu_route_state()");
        }
    }

    void check_gpu_route_mailbox_flags() {
        uint32_t bad_flags[kEpRanks][2]{};
        std::exception_ptr first_err;
        for (int r = 0; r < kEpRanks; ++r) {
            try {
                q(r).memcpy(&bad_flags[r][0], mbox_own_ptr(r) + gpu_route_detail::kMboxTimeout, 2u * sizeof(uint32_t));
            } catch (...) {
                if (!first_err) first_err = std::current_exception();
            }
        }
        for (int r = 0; r < kEpRanks; ++r) {
            try {
                q(r).wait_and_throw();
            } catch (...) {
                if (!first_err) first_err = std::current_exception();
            }
        }
        if (first_err) {
            gpu_route_failed_ = true;
            std::rethrow_exception(first_err);
        }
        for (int r = 0; r < kEpRanks; ++r) {
            if (bad_flags[r][0] != 0u) {
                gpu_route_failed_ = true;
                throw std::runtime_error("Dsv41Ep6Comm: GPU route mailbox timed out on rank " + std::to_string(r) +
                                         " at seq " + std::to_string(bad_flags[r][0]));
            }
            if (bad_flags[r][1] != 0u) {
                gpu_route_failed_ = true;
                throw std::runtime_error("Dsv41Ep6Comm: GPU router produced invalid expert id or non-finite weight on rank " +
                                         std::to_string(r));
            }
        }
    }

    template <int TopK, bool IsDspark, class Fn, class OnOwnerReady>
    void exchange_gpu_impl(int owner_rank, int M, const float* owner_norm_x_dev, const int32_t* route_ids_dev,
                           const float* route_w_dev, Fn& run_local_gpu_plan, const float* owner_shexp_dev,
                           float* owner_out_dev, bool group_hits, OnOwnerReady& on_owner_ready) {
        static_assert(TopK == kTopK || TopK == kDsparkTopK);
        const char* name = IsDspark ? "exchange_dspark_ep6_gpu" : "exchange_moe_ep6_gpu";
        check_not_failed(name);
        check_rank(owner_rank, name);
        check_M(M, name);
        detail::require(static_cast<size_t>(M) * TopK <= kGpuRouteMaxSlots, "EP6 GPU exchange: M * TopK > 36");
        detail::require(IsDspark ? can_gpu_route_dspark_ep6(M) : can_gpu_route_moe_ep6(M),
                        "EP6 GPU exchange: full P2P GPU routing unavailable");
        detail::require(owner_norm_x_dev && route_ids_dev && route_w_dev && owner_out_dev,
                        "EP6 GPU exchange: null pointer");
        const size_t row = static_cast<size_t>(kEmbd) * sizeof(float);
        const size_t nb = static_cast<size_t>(M) * row;
        detail::require(!ranges_overlap_bytes(owner_out_dev, nb, owner_norm_x_dev, nb) &&
                            !ranges_overlap_bytes(owner_out_dev, nb, owner_shexp_dev, owner_shexp_dev ? nb : 0),
                        "EP6 GPU exchange: output overlaps norm_x or shexp");
        // Any FP32 or FP16 pre-export is ignored; the GPU route rewrites norm_x itself.
        reset_preexport_state();

        const double t0 = now_s();
        const int ph = flip_exchange();
        // If a prior host-routed async combine is still running on this phase, wait on it before reusing phase buffers.
        wait_phase_combine(ph);
        last_exchange_owner_ = -1;
        last_gather_ready_ = true;
        last_exchange_was_gpu_ = false;
        last_exchange_half_out_ = false;
        last_exchange_mx_scale_off_ = 0;

        const bool use_mailbox = !same_device_ && gpu_mailbox_supported_;
        if (use_mailbox && (!gpu_route_warmed_ || gpu_seq_ >= 0x7FFFFFFEu)) {
            for (int r = 0; r < kEpRanks; ++r) q(r).wait_and_throw();
            if (gpu_seq_ >= 0x7FFFFFFEu) {
                for (int r = 0; r < kEpRanks; ++r) {
                    q(r).memset(own(r) + off_mbox_, 0, gpu_route_detail::kMboxBytes);
                }
                for (int r = 0; r < kEpRanks; ++r) q(r).wait_and_throw();
                gpu_seq_ = 0;
                prev_gpu_owner_ = -1;
            }
            gpu_route_warmed_ = true;
        }
        const uint32_t prev_seq = gpu_seq_;
        const uint32_t seq = gpu_seq_ + 1u;
        const int prev_owner = prev_gpu_owner_;
        const bool need_wait_prev_combine = use_mailbox && (prev_owner >= 0) && (prev_owner != owner_rank);

        auto& qo = q(owner_rank);
        const bool trim_span = IsDspark ? dspark_activation_span_ : target_activation_span_;
        const bool vec4_x = (reinterpret_cast<uintptr_t>(owner_norm_x_dev) & 15u) == 0u;
        const int max_hits = M * TopK;

        gpu_route_detail::RankPlanPtrs rank_ptrs{
            gpu_rank_plan_peer_ptr(owner_rank, 0, ph), gpu_rank_plan_peer_ptr(owner_rank, 1, ph),
            gpu_rank_plan_peer_ptr(owner_rank, 2, ph), gpu_rank_plan_peer_ptr(owner_rank, 3, ph),
            gpu_rank_plan_peer_ptr(owner_rank, 4, ph), gpu_rank_plan_peer_ptr(owner_rank, 5, ph)};
        gpu_route_detail::MboxPtrs mbox_ptrs{
            mbox_peer_ptr(owner_rank, 0), mbox_peer_ptr(owner_rank, 1), mbox_peer_ptr(owner_rank, 2),
            mbox_peer_ptr(owner_rank, 3), mbox_peer_ptr(owner_rank, 4), mbox_peer_ptr(owner_rank, 5)};

        try {
            if (!use_mailbox && prev_owner >= 0 && prev_owner != owner_rank) {
                q(prev_owner).wait_and_throw();
            }
            if (!overlap_) on_owner_ready();

            float* own_norm_x = reinterpret_cast<float*>(own(owner_rank) + off_norm_x_[ph]);
            Dsv41Ep6GpuOwnerPlan36* own_owner_plan = gpu_owner_plan_ptr(owner_rank, ph);
            qo.parallel_for(
                sycl::nd_range<1>{sycl::range<1>{gpu_route_detail::kBuildWg},
                                  sycl::range<1>{gpu_route_detail::kBuildWg}},
                gpu_route_detail::Dsv41BuildGpuRoutePlanKernel<TopK, IsDspark>{
                    route_ids_dev, route_w_dev, owner_norm_x_dev, own_norm_x, own_owner_plan, rank_ptrs, mbox_ptrs,
                    mbox_own_ptr(owner_rank), owner_rank, M, kEmbd, vec4_x, group_hits, trim_span, use_mailbox,
                    need_wait_prev_combine, seq, prev_seq});

            if (!use_mailbox) qo.wait_and_throw();
            if (overlap_) on_owner_ready();

            for (int r = 0; r < kEpRanks; ++r) {
                if (r == owner_rank) continue;
                float* r_norm_x = reinterpret_cast<float*>(own(r) + off_norm_x_[ph]);
                const float* p_owner_norm_x = reinterpret_cast<const float*>(peer(r, owner_rank) + off_norm_x_[ph]);
                Dsv41Ep6GpuRankPlan36* d_rp = gpu_rank_plan_ptr(r, ph);
                q(r).parallel_for(
                    sycl::nd_range<1>{sycl::range<1>{gpu_route_detail::kBuildWg},
                                      sycl::range<1>{gpu_route_detail::kBuildWg}},
                    gpu_route_detail::Dsv41WaitAndPullSpanKernel{
                        d_rp, p_owner_norm_x, r_norm_x, mbox_own_ptr(r), kEmbd, use_mailbox, seq});
                run_local_gpu_plan(r, d_rp, r_norm_x, reinterpret_cast<float*>(own(r) + off_hit_[ph]), max_hits);
                if (use_mailbox) {
                    q(r).single_task(gpu_route_detail::Dsv41SignalPeerDoneKernel{
                        mbox_own_ptr(r), mbox_peer_ptr(r, owner_rank), r, seq});
                }
            }

            run_local_gpu_plan(owner_rank, gpu_rank_plan_ptr(owner_rank, ph), own_norm_x,
                               reinterpret_cast<float*>(own(owner_rank) + off_hit_[ph]), max_hits);

            if (use_mailbox) {
                qo.single_task(gpu_route_detail::Dsv41WaitPeersDoneKernel{
                    mbox_own_ptr(owner_rank), own_owner_plan, owner_rank, seq});
            } else {
                for (int r = 0; r < kEpRanks; ++r) q(r).wait_and_throw();
            }

            auto aligned16 = [](const void* p) noexcept { return !p || (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
            const bool vec4 = ((kEmbd % 4) == 0) && aligned16(owner_shexp_dev) && aligned16(owner_out_dev);
            const size_t total = static_cast<size_t>(M) * static_cast<size_t>(kEmbd);
            const size_t n_items = vec4 ? (total >> 2) : total;
            constexpr size_t wg = 256;
            const sycl::nd_range<1> range{sycl::range<1>{(n_items + wg - 1) / wg * wg}, sycl::range<1>{wg}};
            const auto ptr_for = [&](int r) -> const float* {
                const uint8_t* base = (r == owner_rank) ? own(r) : peer(owner_rank, r);
                return reinterpret_cast<const float*>(base + off_hit_[ph]);
            };
            auto launch_comb = [&]<bool HasShexp, bool Vec4>() -> sycl::event {
                return qo.parallel_for(
                    range, gpu_route_detail::Dsv41EpGpuDirectCombineKernel<TopK, HasShexp, Vec4>{
                               ptr_for(0), ptr_for(1), ptr_for(2), ptr_for(3), ptr_for(4), ptr_for(5),
                               owner_shexp_dev, owner_out_dev, own_owner_plan, n_items, kEmbd});
            };
            sycl::event cev;
            if (owner_shexp_dev && vec4) cev = launch_comb.template operator()<true, true>();
            else if (owner_shexp_dev) cev = launch_comb.template operator()<true, false>();
            else if (vec4) cev = launch_comb.template operator()<false, true>();
            else cev = launch_comb.template operator()<false, false>();

            if (use_mailbox) {
                qo.single_task(gpu_route_detail::Dsv41SignalCombineDoneKernel{
                    mbox_ptrs, mbox_own_ptr(owner_rank), owner_rank, seq});
            }
            if (!async_combine_) {
                qo.wait_and_throw();
            }
            gpu_seq_ = seq;
            prev_gpu_owner_ = owner_rank;
            gpu_route_pending_ = true;
            last_exchange_phase_ = ph;
            last_exchange_owner_ = owner_rank;
            last_exchange_topk_ = TopK;
            last_exchange_M_ = M;
            last_exchange_was_gpu_ = true;
            last_gather_ready_ = false;
            if (profile_ep_) {
                ++sub_prof_.calls;
                sub_prof_.dispatch_enq_s += now_s() - t0;
            }
        } catch (...) {
            gpu_route_pending_ = false;
            prev_gpu_owner_ = -1;
            gpu_route_failed_ = true;
            for (int r = 0; r < kEpRanks; ++r) {
                try { q(r).wait(); } catch (...) {}
            }
            throw;
        }
        account(kExchange, t0, static_cast<size_t>(M) * TopK * row);
    }

    template <int TopK, bool Prepared = false, class Fn, class OnOwnerReady, class PrepareRank>
    Ep6RoutePlanView exchange_impl(int owner_rank, int M, const float* owner_norm_x_dev, const int32_t* host_ids,
                               const float* host_weights, Fn& run_local_experts, const float* owner_shexp_dev,
                               float* owner_out_dev, OnOwnerReady& on_owner_ready,
                               PrepareRank& prepare_local_experts,
                               const Ep6BlockPlacement* place = nullptr,
                               bool fp16_x_pull = false, bool fp16_out_combine = false,
                               bool skip_zero_weights = false, EpHcCombine* hc = nullptr,
                               bool owner_meta_pinned = false, bool mx_out_combine = false) {
        static_assert(TopK == kTopK || TopK == kDsparkTopK);
        if (hc) hc->submitted = false;
        wait_gpu_route_pending();
        const bool pre_match = overlap_ && preexport_x_ && (preexported_phase_ == (ex_phase_ ^ 1)) &&
                               (preexported_owner_ == owner_rank) && (preexported_src_ == owner_norm_x_dev) &&
                               (preexported_M_ == M);
        // A pre-export is consumed only when its wire matches this exchange. On a
        // mismatch the in-order owner queue overwrites the slot before any reader.
        constexpr bool accepts_tok = std::is_invocable_v<Fn&, int, const EpRankHit*, int, const float*, float*,
                                                         const sycl::half*, sycl::half*, const Ep6TokenRows*>;
        const bool tok = accepts_tok && Prepared && pre_match && preexported_i8_ && fp16_x_pull;
        const bool was_preexported_fp32 = pre_match && !preexported_half_ && !preexported_i8_ && !fp16_x_pull;
        const bool was_preexported_half = pre_match && preexported_half_ && preexport_half_ && fp16_x_pull;
        sycl::event pre_ev = preexported_ev_;
        reset_preexport_state();
        const char* name = TopK == kTopK ? "exchange_moe_ep6" : "exchange_dspark_ep6";
        check_rank(owner_rank, name);
        check_M(M, name);
        detail::require(owner_norm_x_dev && owner_out_dev && host_ids && host_weights, "EP6 exchange: null pointer");
        const size_t row = static_cast<size_t>(kEmbd) * sizeof(float);
        const size_t row_x = fp16_x_pull ? (static_cast<size_t>(kEmbd) * sizeof(sycl::half)) : row;
        const size_t nb = static_cast<size_t>(M) * row;
        const size_t nb_x = static_cast<size_t>(M) * row_x;
        detail::require(!ranges_overlap_bytes(owner_out_dev, nb, owner_norm_x_dev, nb) &&
                            !ranges_overlap_bytes(owner_out_dev, nb, owner_shexp_dev, owner_shexp_dev ? nb : 0),
                        "EP6 exchange: output overlaps norm_x or shexp");
        if constexpr (TopK == kDsparkTopK)
            build_dspark_ep6_route_plan_into(scratch_plan_, host_ids, host_weights, M);
        else
            build_ep6_route_plan_into(scratch_plan_, host_ids, host_weights, M, place, skip_zero_weights);
        const auto& plan = scratch_plan_;
        if (profile_ep_)
            for (int r = 0; r < kEpRanks; ++r) profile_rank_hits_[static_cast<size_t>(r)] += plan.rank_hits[r].size();
        const size_t slots = static_cast<size_t>(M) * TopK;
        // Wave-25J/29F: 97..192 slots use the 192-slot kernel-argument map instead of the pageable upload,
        // without changing EP_LARGE_DIRECT_COMBINE=0, EP_VEC4_COMBINE=0, or M=32 fused EP+HC eligibility.
        const bool allow_direct_size = slots <= static_cast<size_t>(kDirectCombineMaxSlots) || large_direct_combine_;
        const bool inline192 = epn_direct_inline_map192(slots, slotmap192_) && large_direct_combine_ &&
                               vec4_combine_ && !(TopK == kTopK && hc && M == 32);
        const bool large = slots > kDirectCombineMaxSlots && !inline192;
        const bool can_direct = direct_combine_ && allow_direct_size &&
                                ep6_direct_hits_readable(plan, owner_rank, peer_ok_[owner_rank]);
        const bool use_fp16_out = fp16_out_combine && can_direct;
        constexpr bool accepts_half_out = std::is_invocable_v<Fn&, int, const EpRankHit*, int, const float*,
                                                               float*, const sycl::half*, sycl::half*>;
        if constexpr (!accepts_half_out)
            detail::require(!use_fp16_out, "EP6 exchange: fp16_out_combine requires 7-arg local expert callback");
        constexpr bool accepts_mx = TopK == kTopK && std::is_invocable_v<Fn&, int, const EpRankHit*, int, const float*, float*,
                                        const sycl::half*, sycl::half*, const Ep6TokenRows*, const EpMxRows&>;
        const double t0 = now_s();
        const int ph = flip_exchange();
        // Wave-46A: decided here for every rank at once. The slot map of these widths is always the device one (large).
#ifndef B70_XE_LPG
        const EpMxLayout mx = accepts_mx && mx_out_combine && use_fp16_out && large && M >= EpMxRows::kMinM && vec4_combine_ &&
                              vec8_combine_ ? ep_mx_layout(slots, kEmbd, cap_hit_) : EpMxLayout{};
#else
        const EpMxLayout mx{};
#endif
        const bool use_mx = mx.ok && [&] {
            uintptr_t low = (reinterpret_cast<uintptr_t>(owner_shexp_dev) | reinterpret_cast<uintptr_t>(owner_out_dev)) & 15u;
            for (int r = 0; r < kEpRanks; ++r) {
                if (plan.rank_hits[r].empty()) continue;
                low |= reinterpret_cast<uintptr_t>(own(r) + off_hit_[ph]) & 63u;
                if (r != owner_rank) low |= reinterpret_cast<uintptr_t>(peer(owner_rank, r) + off_hit_[ph]) & 15u;
            }
            return low == 0;
        }();
        last_exchange_owner_ = -1;
        last_gather_ready_ = true;
        last_exchange_was_gpu_ = false;
        last_exchange_half_out_ = false;
        last_exchange_mx_scale_off_ = 0;
        auto& qo = q(owner_rank);
        const size_t x_off = off_norm_x_[ph];
        uint8_t* host_x = stage(owner_rank);
        // FP16 pre-export wrote own(owner_rank) + x_off directly, like the FP32 copy.
        bool exported = was_preexported_fp32 || was_preexported_half || tok, staged = false;
        const size_t half_off = x_off + (tok ? Ep6TokenRows::half_offset(M) : 0);   // the owner's FP16 rows
        const auto owner_ready = [&] {
            struct ClearView {
                const sycl::half*& view;
                ~ClearView() { view = nullptr; }
            } clear{active_owner_x_hf_};
            if (fp16_x_pull)
                active_owner_x_hf_ = reinterpret_cast<const sycl::half*>(own(owner_rank) + half_off);
            on_owner_ready();
        };
        const auto active = [&](int r) { return !plan.rank_hits[r].empty(); };
        const auto remote_x = [&](int r) { return own(r) + x_off; };
        const auto prepare = [&](int r) {
            if (peer_ok_[r][owner_rank]) {
                detail::ensure_ep6_export(qo, exported, fp16_x_pull, own(owner_rank) + x_off, owner_norm_x_dev, nb);
            } else if (nb_x > stage_bytes_) {
                // Complete oversized transfers and drain producer + any prior pageable upload before staged copy (NEO 26.44).
                qo.wait_and_throw();
                q(r).wait_and_throw();
                const void* src_ptr = fp16_x_pull ? static_cast<const void*>(own(owner_rank) + x_off)
                                                  : static_cast<const void*>(owner_norm_x_dev);
                copy_staged(owner_rank, r, src_ptr, remote_x(r), nb_x);
            } else if (!staged) {
                qo.wait_and_throw();   // NEO 26.44: drain pack event before staged pageable D2H readback
                const void* src_ptr = fp16_x_pull ? static_cast<const void*>(own(owner_rank) + x_off)
                                                  : static_cast<const void*>(owner_norm_x_dev);
                qo.memcpy(host_x, src_ptr, nb_x);
                qo.wait_and_throw();
                staged = true;
            }
        };
        const auto span_of = [&](int r) {
            if constexpr (TopK == kDsparkTopK) return ep6_dspark_activation_span(plan.rank_hits[r], M, dspark_activation_span_);
            else return ep6_activation_span(plan.rank_hits[r], M, target_activation_span_);
        };
        constexpr bool kHints = std::is_same_v<std::invoke_result_t<PrepareRank&, int, const EpRankHit*, int>, bool>;
        std::array<bool, kEpRanks> wants_rows{};
        std::array<Ep6TokenRows, kEpRanks> tok_rows{};
        if (tok)
            for (int r = 0; r < kEpRanks; ++r) {
                tok_rows[size_t(r)] = Ep6TokenRows{nullptr, own(r) + x_off, nullptr, M, 0, M};
                if (r == owner_rank || !active(r)) continue;
                const Ep6ActivationSpan span = span_of(r);
                tok_rows[size_t(r)] = Ep6TokenRows{&q(r), own(r) + x_off, peer(r, owner_rank) + x_off, M, int(span.first), int(span.count)};
            }
        const auto pull = [&](int r) {
            if (tok) {   // without a hint the rank callback copies the rows that its plan reads
                auto& t = tok_rows[size_t(r)];
                if constexpr (kHints) {
                    if (wants_rows[size_t(r)]) (void)t.rows(), t.has_rows = true;
                    else (void)t.half(), t.has_half = true;
                }
                return;
            }
            if (peer_ok_[r][owner_rank]) {
                const Ep6ActivationSpan span = span_of(r);
                const size_t offset = static_cast<size_t>(span.first) * row_x;
                q(r).memcpy(remote_x(r) + offset, peer(r, owner_rank) + x_off + offset,
                            static_cast<size_t>(span.count) * row_x);
                if (!overlap_) q(r).wait_and_throw();
            } else if (nb_x <= stage_bytes_) {
                q(r).wait_and_throw();  // Never chain host_x pageable H2D behind async d_meta H2D on NEO 26.44.
                q(r).memcpy(remote_x(r), host_x, nb_x);
                q(r).wait_and_throw();
            }
        };
        const auto run = [&](int r) {
            const auto& hits = plan.rank_hits[r];
            const float* x = fp16_x_pull
                ? (r == owner_rank ? owner_norm_x_dev : nullptr)
                : (r == owner_rank ? owner_norm_x_dev : reinterpret_cast<const float*>(remote_x(r)));
            auto* hit = own(r) + off_hit_[ph];
            float* out = use_fp16_out ? nullptr : reinterpret_cast<float*>(hit);
            const int n = static_cast<int>(hits.size());
            if constexpr (accepts_mx) {
                if (use_mx) {
                    const sycl::half* x_hf = !fp16_x_pull || tok ? nullptr
                        : reinterpret_cast<const sycl::half*>(r == owner_rank ? own(owner_rank) + x_off : remote_x(r));
                    run_local_experts(r, hits.data(), n, x, nullptr, x_hf, reinterpret_cast<sycl::half*>(hit + mx.stage_off),
                                      tok ? &tok_rows[size_t(r)] : nullptr, EpMxRows{hit, mx.scale_off});
                    return;
                }
            }
            if constexpr (accepts_tok) {
                if (tok) {
                    run_local_experts(r, hits.data(), n, x, out, nullptr,
                                      use_fp16_out ? reinterpret_cast<sycl::half*>(hit) : nullptr, &tok_rows[size_t(r)]);
                    return;
                }
            }
            if constexpr (accepts_half_out ||
                          std::is_invocable_v<Fn&, int, const EpRankHit*, int, const float*, float*, const sycl::half*>) {
                const sycl::half* x_hf = fp16_x_pull
                    ? reinterpret_cast<const sycl::half*>(r == owner_rank ? own(owner_rank) + x_off : remote_x(r))
                    : nullptr;
                if constexpr (accepts_half_out)
                    run_local_experts(r, hits.data(), n, x, out, x_hf,
                                      use_fp16_out ? reinterpret_cast<sycl::half*>(hit) : nullptr);
                else
                    run_local_experts(r, hits.data(), n, x, out, x_hf);
            } else {
                detail::require(!fp16_x_pull, "EP6 exchange: fp16_x_pull requires 6-arg local expert callback");
                run_local_experts(r, hits.data(), n, x, out);
            }
        };
        const auto peers = ep6_dispatch_peers(plan, owner_rank, [&](int r) { return peer_ok_[r][owner_rank]; });
        const int dispatch_mode = detail::ep6_dispatch_mode(Prepared && peers.parallel(), M, parallel_dispatch_,
                                                            prefill_parallel_dispatch_, prefill_parallel_min_m_);
        const bool parallel = dispatch_mode != 0;
        auto prepare_rank = [&](int r) {
            const auto& hits = plan.rank_hits[r];
            if constexpr (kHints) wants_rows[size_t(r)] = prepare_local_experts(r, hits.data(), static_cast<int>(hits.size()));
            else prepare_local_experts(r, hits.data(), static_cast<int>(hits.size()));
        };
        const auto prepare_peers = [&] {
            for (int i = 0; i < peers.count; ++i) prepare_rank(peers.ranks[i]);
        };
        const bool needs_map = can_direct && large;
        const bool early_map = early_slotmap_ && needs_map;
        auto* d_slot_map = reinterpret_cast<uint16_t*>(own(owner_rank) + off_gather_[ph]);
        // Wave-29H: the pinned map of (owner, phase). Its last copy is fenced by wait_phase_combine(ph)
        // (for both normal exchanges and EARLY_SLOTMAP=0 + async_combine_, where the combine follows upload_map()
        // on the in-order owner queue), so the upload needs no wait before or after it.
        const bool pin_map = owner_meta_pinned && pinned_map_ready(owner_rank);
        // Wave-29I: when the direct combine is ordered on the in-order owner queue and both owner metadata and slot
        // map are pinned, skip the owner queue drain before submitting the combine (peer queues still wait; staged
        // !can_direct keeps the drain so copy_staged never submits pageable H2D behind unfinished owner kernels).
        const bool skip_owner_wait = skip_owner_wait_ && can_direct && pin_map && owner_meta_pinned && !profile_ep_;
        // Wave-29J: only with pinned metadata, as pageable metadata must not follow running kernels on qo (NEO 26.44).
        // on_owner_ready reads the activations and writes the shared-expert buffers, never the metadata.
        const bool owner_first = owner_ready_first_ && owner_meta_pinned;
        uint16_t* const host_map = pin_map ? host_slot_pin_[size_t(owner_rank)][size_t(ph)] : host_slot_map_.data();
        const auto pack_host_map = [&] {
            if (static_cast<size_t>(plan.total_hits()) < slots)
                std::fill_n(host_map, slots, kEmptyDirectSlot);
            pack_ep6_direct_slots<TopK>(plan, [&](int slot, uint16_t e) { host_map[size_t(slot)] = e; });
        };
        const auto upload_map = [&] {
            // NEO 26.44: a pageable copy enters with qo drained, and finishes
            // before host_slot_map_ is reused or another pageable copy is queued.
            sycl::event ev = qo.memcpy(d_slot_map, host_map, slots * sizeof(uint16_t));
            if (pin_map) {
                host_slot_pin_ev_[size_t(owner_rank)][size_t(ph)] = ev;
                host_slot_pin_ev_valid_[size_t(owner_rank)][size_t(ph)] = true;
            } else {
                qo.wait_and_throw();
            }
        };
        try {
            const double tp_pre0 = profile_ep_ ? now_s() : 0.0;
            // Previous experts have drained. Peer metadata uses only q(r) and
            // its own persistent host stage. Workers cannot pull x until export succeeds.
            const auto prepare_export = [&] {
                if (early_map && !pin_map) pack_host_map();
                wait_phase_combine(ph);
                if (early_map && pin_map) pack_host_map();
                // The phase fence releases off_gather_[ph]. For an early pageable upload,
                // drain even work submitted after the pre-export on the in-order qo.
                if (exported && (!early_map || pin_map)) pre_ev.wait_and_throw();
                else qo.wait_and_throw();
                if (early_map) upload_map();
                if (tok) {
                    ++preexport_i8_consumed_;
                } else if (fp16_x_pull && was_preexported_half) {
                    ++preexport_half_consumed_;  // pre_ev (the same pack) already completed above
                } else if (fp16_x_pull) {
                    const size_t n_elems = static_cast<size_t>(M) * static_cast<size_t>(kEmbd);
                    auto* dst_hf = reinterpret_cast<sycl::half*>(own(owner_rank) + x_off);
                    detail::require(pack_x_half_aligned(owner_norm_x_dev, dst_hf, n_elems),
                                    "EP6 fp16_x_pull: unaligned activation buffer");
                    enqueue_pack_x_half(qo, owner_norm_x_dev, dst_hf, n_elems);
                }
                if (parallel) {
                    // Pre-exports are already fenced above. Otherwise wait for
                    // the FP32 copy or FP16 pack *before* publishing peer work.
                    detail::ensure_ep6_export(qo, exported, fp16_x_pull, own(owner_rank) + x_off,
                                              owner_norm_x_dev, nb);
                }
            };
            double tp_disp0 = 0.0, tp_wait0 = 0.0;
            if (parallel) {
                // Distinct in-order queues. A pending pageable d_meta upload
                // can precede the device pull, never a staged host_x upload.
                std::array<double, kEpRanks> submitted{};
                const auto peer_work = [&](int r) {
                    pull(r);
                    run(r);
                    if (profile_ep_) submitted[r] = now_s();
                    q(r).wait_and_throw();
                };
                const auto owner_work = [&] {
                    // Wave-29J: the shared experts start on the owner's queue while this thread packs its metadata.
                    if (owner_first) owner_ready();
                    if (active(owner_rank)) prepare_rank(owner_rank);
                    if (!owner_first) owner_ready();
                    if (active(owner_rank)) run(owner_rank);
                    if (needs_map && !early_map) pack_host_map();
                    if (profile_ep_) submitted[owner_rank] = now_s();
                    if (!skip_owner_wait) qo.wait_and_throw();
                    if (needs_map && !early_map) upload_map();
                };
                tp_disp0 = detail::ep6_parallel_dispatch(rank_pool_, peers, prepack_meta_, profile_ep_,
                                                         prepare_rank, prepare_export, peer_work, owner_work,
                                                         dispatch_mode == 2);
                // Wall time until the last enqueue, then the remaining drain
                // time. No worker writes shared counters or adds overlapping waits.
                if (profile_ep_) tp_wait0 = *std::max_element(submitted.begin(), submitted.end());
            } else {
                if (prepack_meta_) prepare_peers();
                prepare_export();
                if (!overlap_) owner_ready();
                if (!prepack_meta_) prepare_peers();
                tp_disp0 = profile_ep_ ? now_s() : 0.0;
                for (int r = 0; r < kEpRanks; ++r) {
                    if (r == owner_rank || !active(r)) continue;
                    prepare(r);
                    if (!overlap_) pull(r);
                }
                if (active(owner_rank)) prepare_rank(owner_rank);
                if (overlap_) {
                    // Legacy target and DSpark callbacks expect owner-ready before
                    // any local run. Prepared peers need only read-only activations.
                    const bool peers_first = detail::ep6_peers_first(Prepared, M, peer_first_, prefill_peer_first_);
                    if (!peers_first) owner_ready();
                    // A local expert can wait for pageable metadata on its in-order
                    // queue. Start every direct DMA before the first such wait.
                    const auto order = ep_dispatch_order<kEpRanks>(
                        kEpRanks, owner_rank, sort_dispatch_, [&](int r) { return plan.rank_hits[r].size(); });
                    if (parallel_pull_) {
                        for (int r : order)
                            if (peer_ok_[r][owner_rank]) pull(r);
                    }
                    for (bool direct : {true, false}) {
                        for (int r : order) {
                            if (peer_ok_[r][owner_rank] != direct) continue;
                            if (!parallel_pull_ || !direct) pull(r);
                            run(r);
                        }
                    }
                    if (peers_first) owner_ready();
                    if (active(owner_rank)) run(owner_rank);
                } else {
                    for (int r = 0; r < kEpRanks; ++r)
                        if (active(r)) run(r);
                }
                if (needs_map && !early_map) pack_host_map();
                tp_wait0 = profile_ep_ ? now_s() : 0.0;
                // A synchronous combine drains qo on return. An async return must
                // still release the owner's host metadata for the next exchange,
                // where this rank may be prepared as a peer. Profiling times all experts.
                if (profile_ep_ || (!skip_owner_wait && (!early_map || async_combine_))) qo.wait_and_throw();
                if (needs_map && !early_map) upload_map();
                for (int r = 0; r < kEpRanks; ++r)
                    if (r != owner_rank && active(r)) q(r).wait_and_throw();
            }
            const double tp_comb0 = profile_ep_ ? now_s() : 0.0;
            bool deferred_combine_prof = false;

            if (can_direct) {
                const auto launch = [&]<bool HalfWire>() -> sycl::event {
                    using Wire = detail::EpWire<HalfWire>;
                    const auto ptr_for = [&](int r) {
                        const auto* base = (r == owner_rank || !active(r)) ? own(owner_rank) : peer(owner_rank, r);
                        return reinterpret_cast<const Wire*>(base + off_hit_[ph]);
                    };
                    const auto inline_combine = [&]<class SlotMap>() -> sycl::event {
                        SlotMap slot_map{};
                        if (static_cast<size_t>(plan.total_hits()) < slots)
                            for (size_t s = 0; s < slots; ++s) slot_map.set(int(s), kEmptyDirectSlot);
                        pack_ep6_direct_slots<TopK>(plan, [&](int slot, uint16_t e) { slot_map.set(slot, e); });
                        return launch_direct_combine<TopK, HalfWire, SlotMap>(
                            qo, ptr_for(0), ptr_for(1), ptr_for(2), ptr_for(3), ptr_for(4), ptr_for(5),
                            owner_shexp_dev, owner_out_dev, slot_map, M, kEmbd, hc, vec8_combine_ && vec4_combine_);
                    };
                    if (inline192) return inline_combine.template operator()<EpDirectSlotMap192>();
                    if (!large) return inline_combine.template operator()<EpDirectSlotMap96>();
                    return launch_direct_combine_ptr<TopK, HalfWire>(
                        qo, ptr_for(0), ptr_for(1), ptr_for(2), ptr_for(3), ptr_for(4), ptr_for(5),
                        owner_shexp_dev, owner_out_dev, d_slot_map, host_map, M, kEmbd, max_M_,
                        vec4_combine_, hc, vec8_combine_);
                };
                const sycl::event cev = [&] {
#ifndef B70_XE_LPG
                    if constexpr (accepts_mx) {
                        if (use_mx) {
                            const uint8_t* p[kEpRanks];
                            for (int r = 0; r < kEpRanks; ++r)
                                p[r] = ((r == owner_rank || !active(r)) ? own(owner_rank) : peer(owner_rank, r)) + off_hit_[ph];
                            return launch_direct_combine_mx<TopK>(qo, p, mx.scale_off, owner_shexp_dev, owner_out_dev,
                                                                  d_slot_map, host_map, M, kEmbd, max_M_);
                        }
                    }
#endif
                    return use_fp16_out ? launch.template operator()<true>() : launch.template operator()<false>();
                }();
                if (async_combine_) {
                    const size_t pi = static_cast<size_t>(ph);
                    phase_combine_ev_[pi] = cev;
                    phase_combine_valid_[pi] = true;
                    const bool gpu_prof = profile_ep_ && qo.has_property<sycl::property::queue::enable_profiling>();
                    phase_combine_profiled_[pi] = gpu_prof;
                    deferred_combine_prof = profile_ep_;
                    if (profile_ep_ && !gpu_prof) ++sub_prof_.combine_unprofiled;
                } else {
                    qo.wait_and_throw();
                }
                last_exchange_phase_ = ph;
                // Large direct exchanges already retain the map until the next
                // exchange invalidates last_exchange_owner_ before repacking.
                // Avoid copying up to 3072 hits just for last_gather_dev().
                if (!large) last_exchange_plan_ = plan;
                last_exchange_map_ = large ? host_map : nullptr;
                last_exchange_M_ = M;
                last_exchange_owner_ = owner_rank;
                last_exchange_topk_ = TopK;
                last_exchange_half_out_ = use_fp16_out && !use_mx;
                last_exchange_mx_scale_off_ = use_mx ? mx.scale_off : 0;
                last_gather_ready_ = false;
            } else {
                // Only the staged path reuses recv within this phase. Peer hit rows
                // remain immutable through the final owner combine fence.
                uint8_t* gather = own(owner_rank) + off_gather_[ph];
                if (static_cast<size_t>(plan.total_hits()) < slots) qo.memset(gather, 0, slots * row);
                for (int r = 0; r < kEpRanks; ++r) {
                    const auto& hits = plan.rank_hits[r];
                    if (hits.empty()) continue;
                    const bool use_recv = r != owner_rank && !peer_ok_[owner_rank][r];
                    const uint8_t* src;
                    if (use_recv) {
                        auto* recv = buf_[size_t(owner_rank)].recv + off_recv_[ph];
                        copy_staged(r, owner_rank, own(r) + off_hit_[ph], recv, hits.size() * row);
                        src = recv;
                    } else {
                        src = (r == owner_rank ? own(r) : peer(owner_rank, r)) + off_hit_[ph];
                    }
                    visit_ep6_gather_copies(hits, coalesce_gather_, [&](size_t j, size_t slot, size_t count) {
                        qo.memcpy(gather + slot * row, src + j * row, count * row);
                    }, TopK);
                    if (use_recv || !overlap_) qo.wait_and_throw();
                }
                const auto* slots = reinterpret_cast<const float*>(gather);
                if constexpr (TopK == kDsparkTopK)
                    launch_dspark_ep6_combine(qo, slots, owner_shexp_dev, owner_out_dev, M);
                else
                    launch_ep6_combine(qo, slots, owner_shexp_dev, owner_out_dev, M);
                qo.wait_and_throw();
                last_exchange_phase_ = ph;
                last_exchange_owner_ = owner_rank;
                last_gather_ready_ = true;
            }
            if (profile_ep_) {
                const double tp_end = now_s();
                ++sub_prof_.calls;
                sub_prof_.pre_wait_s += tp_disp0 - tp_pre0;
                sub_prof_.dispatch_enq_s += tp_wait0 - tp_disp0;
                sub_prof_.experts_wait_s += tp_comb0 - tp_wait0;
                if (deferred_combine_prof)
                    sub_prof_.combine_enq_s += tp_end - tp_comb0;
                else
                    sub_prof_.combine_s += tp_end - tp_comb0;
            }
        } catch (...) {
            // run() has joined both sides before rethrowing the original
            // exception. Drain every queue before the graph clears its plans.
            drain_pending_combines();
            for (int r = 0; r < kEpRanks; ++r) {
                try { q(r).wait_and_throw(); } catch (...) {}
            }
            throw;
        }
        account(kExchange, t0, plan.total_hits() * (use_mx ? EpMxRows::row_bytes(kEmbd)
                                                           : use_fp16_out ? kEmbd * sizeof(sycl::half) : row));
        return Ep6RoutePlanView(plan);
    }

    struct RankBuf {
        uint8_t* base = nullptr;
        uint8_t* recv = nullptr;  // local only, never exported
        bool ze_alloc = false;
    };

    EpP2pMode mode_;
    int max_M_, max_cand_, mirror_rows_;
    bool verbose_;
    const bool coalesce_gather_ = ep6_gather_runs_enabled(std::getenv("B70_DSV41_EP_GATHER_RUNS"));
    const bool share_cand_ = env_flag_on_default_true("B70_DSV41_CAND_SHARE");
    const bool overlap_ = env_flag_on_default_true("B70_DSV41_EP_OVERLAP");
    // The graph's hits histogram accumulates non-atomic phase totals across ranks.
    // EP profiling is separate and accumulated here on the caller after joining.
    bool parallel_dispatch_ = overlap_ && env_flag("B70_DSV41_EP6_PARALLEL_DISPATCH", false) &&
                              !env_flag("B70_DSV41_HITS_HIST", false);
    // Wave-29H: M >= 128 on the workers, each waiting for the owner's export alone (ep6_dispatch_mode). Default on.
    bool prefill_parallel_dispatch_ = overlap_ && env_flag_on_default_true("B70_DSV41_EP_PREFILL_PARALLEL_DISPATCH") &&
                                      !env_flag("B70_DSV41_HITS_HIST", false);
    // Wave-29I: tunable threshold for barrier-free prefill dispatch (default 128) and skipping owner queue drain
    // ahead of the combine when owner metadata + slot map are pinned (default on, exact-0 disables).
    int prefill_parallel_min_m_ = detail::env_int_clamped("B70_DSV41_EP_PREFILL_PARALLEL_DISPATCH_MIN_M", 128,
                                                          1, std::numeric_limits<int>::max());
    const bool skip_owner_wait_ = env_flag_on_default_true("B70_DSV41_EP_SKIP_OWNER_WAIT");
    EpRankWorkerPool rank_pool_;
    const bool prepack_meta_ = env_flag_on_default_true("B70_DSV41_EP_PREPACK_META");
    const bool early_slotmap_ = env_flag_on_default_true("B70_DSV41_EP_EARLY_SLOTMAP");
    // Wave-25J/29F: 97..192 slots ride the inline 192-slot map by default (exact-0 disables). Live 6x B70 s32
    // Wave-29F probe lifted shared_prefix C=32 435.3/456.2 -> 439.1/460.3 (+0.87%/+0.90%), 0-ULP, 0 faults.
    const bool slotmap192_ = env_flag_on_default_true("B70_DSV41_EP_SLOTMAP192");
    // Wave-20J 6x B70 ablation: peer_first=1 regressed decode -2.0% by delaying rank-0 shared_expert.
    const bool peer_first_ = env_flag("B70_DSV41_EP_PEER_FIRST", false);
    const bool prefill_peer_first_ = env_flag_on_default_true("B70_DSV41_EP_PREFILL_PEER_FIRST");
    const bool sort_dispatch_ = env_flag_on_default_true("B70_DSV41_EP_SORT_DISPATCH");
    const bool single_hop_handoff_ = env_flag_on_default_true("B70_DSV41_SINGLE_HOP_HANDOFF");
    const bool vec4_combine_ = env_flag_on_default_true("B70_DSV41_EP_VEC4_COMBINE");
    // Wave-29J: 16 B wire reads in the direct combine; the owner's shared experts ahead of its metadata pack.
    const bool vec8_combine_ = env_flag_on_default_true("B70_DSV41_EP_VEC8_COMBINE");
    const bool owner_ready_first_ = env_flag_on_default_true("B70_DSV41_EP_OWNER_READY_FIRST");
    const sycl::half* active_owner_x_hf_ = nullptr;
    const bool parallel_pull_ = env_flag_on_default_true("B70_DSV41_EP_PARALLEL_PULL");
    const bool large_direct_combine_ = env_flag_on_default_true("B70_DSV41_EP_LARGE_DIRECT_COMBINE");
    const bool direct_combine_ = env_flag_on_default_true("B70_DSV41_EP_DIRECT_COMBINE");
    const bool async_combine_ = env_flag_on_default_true("B70_DSV41_EP_ASYNC_COMBINE");
    const bool preexport_x_ = env_flag_on_default_true("B70_DSV41_EP_PREEXPORT_X");
    const bool preexport_half_ = env_flag_on_default_true("B70_DSV41_EP_PREEXPORT_HALF");
    const bool preexport_i8_ = env_flag_on_default_true("B70_DSV41_EP_PREEXPORT_I8");   // Wave-28Z, on top of the FP16 one
    const bool profile_ep_ = env_flag("B70_DSV41_EP_PROFILE", false);
    const bool gpu_route_ = env_flag_on_default_true("B70_DSV41_EP_GPU_ROUTE");
    const bool target_gpu_route_ = target_gpu_route_from_env(gpu_route_);
    const bool draft_gpu_route_ = env_flag_with_fallback("B70_DSV41_DRAFT_EP_GPU_ROUTE", gpu_route_);
    const bool target_activation_span_ = env_flag_on_default_true("B70_DSV41_EP_ACTIVATION_SPAN");
    const bool dspark_activation_span_ =
        ep6_dspark_activation_span_enabled(std::getenv("B70_DSV41_DRAFT_ACTIVATION_SPAN"));
    bool same_device_ = false;
    bool gpu_mailbox_supported_ = false;
    bool gpu_route_warmed_ = false;
    bool gpu_route_pending_ = false;
    bool gpu_route_failed_ = false;
    std::array<sycl::queue*, kEpRanks> q_{};
#if defined(B70_DSV41_EP_HAS_L0)
    // Declared before the import tables: the loader must outlive every zeMemCloseIpcHandle / zeMemFree call.
    ZeDynLoader ze_loader_;
    decltype(&zeDeviceCanAccessPeer) ze_can_peer_ = nullptr;
    decltype(&zeMemGetIpcHandle) ze_get_ipc_ = nullptr;
    decltype(&zeMemOpenIpcHandle) ze_open_ipc_ = nullptr;
    decltype(&zeMemCloseIpcHandle) ze_close_ipc_ = nullptr;
    decltype(&zeMemAllocDevice) ze_alloc_ = nullptr;
    decltype(&zeMemFree) ze_free_ = nullptr;
    std::array<ze_context_handle_t, kEpRanks> zctx_{};
    std::array<ze_device_handle_t, kEpRanks> zdev_{};
#endif
    std::array<RankBuf, kEpRanks> buf_{};
    // import_[dst][src]: src's exchange region mapped in dst's context (or src's own pointer on a shared context).
    std::array<std::array<uint8_t*, kEpRanks>, kEpRanks> import_{};
    std::array<std::array<bool, kEpRanks>, kEpRanks> imported_ipc_{};
    std::array<bool, kEpRanks> exported_ipc_{};
    bool peer_ok_[kEpRanks][kEpRanks] = {};
    std::array<std::array<std::string, kEpRanks>, kEpRanks> edge_why_{};
    std::array<PageAlignedBuffer<uint8_t>, kEpRanks> host_stage_{};
    PageAlignedBuffer<uint16_t> host_slot_map_{};
    // Wave-29H (B70_DSV41_EP_PINNED_META): the same map in pinned host memory of each owner's context, one per exchange
    // phase. Null (lever off or a failed allocation): the pageable map and its waits.
    std::array<std::array<uint16_t*, 2>, kEpRanks> host_slot_pin_{};
    std::array<std::array<sycl::event, 2>, kEpRanks> host_slot_pin_ev_{};
    std::array<std::array<bool, 2>, kEpRanks> host_slot_pin_ev_valid_{};
    size_t stage_bytes_ = 0;
    size_t region_bytes_ = 0, recv_bytes_ = 0;
    uint32_t tag_base_ = 0;
    int phase_ = 1;
    int ex_phase_ = 1;
    int last_exchange_phase_ = 0;
    Ep6RoutePlan scratch_plan_{};
    Ep6RoutePlan last_exchange_plan_{};  // Independent small-map snapshot for last_gather_dev().
    const uint16_t* last_exchange_map_ = nullptr;  // host copy of the last large direct combine's slot map, else null
    int last_exchange_owner_ = -1;
    int last_exchange_topk_ = kTopK;
    int last_exchange_M_ = 0;
    bool last_gather_ready_ = true;
    bool last_exchange_was_gpu_ = false;
    bool last_exchange_half_out_ = false;
    size_t last_exchange_mx_scale_off_ = 0;   // != 0: the hit rows of the last exchange are MXFP8
    uint32_t gpu_seq_ = 0;
    int prev_gpu_owner_ = -1;
    int preexported_phase_ = -1;
    int preexported_owner_ = -1;
    const float* preexported_src_ = nullptr;
    int preexported_M_ = 0;
    bool preexported_half_ = false;  // preexported_ev_ is a Dsv41EpPackXHalfKernel, not an FP32 copy
    uint64_t preexport_half_consumed_ = 0;
    bool preexported_i8_ = false;    // preexported_ev_ wrote token rows and, behind them, FP16 rows
    uint64_t preexport_i8_consumed_ = 0;
    sycl::event preexported_ev_{};
    std::array<sycl::event, 2> phase_combine_ev_{};
    std::array<bool, 2> phase_combine_valid_{false, false};
    std::array<bool, 2> phase_combine_profiled_{false, false};
    std::array<sycl::event, 2> handoff_read_ev_{};
    std::array<bool, 2> handoff_read_pending_{false, false};
    // Wave-30B: the scatter_source20_idx that waits for its allgather (phase -1: none).
    int dist_idx20_ph_ = -1;
    int dist_idx20_m1_ = 0, dist_idx20_m2_ = 0, dist_idx20_M_ = 0;
    double dist_idx20_t0_ = 0.0;
    size_t dist_idx20_bytes_ = 0;
    std::array<EpPrimitiveStats, 4> stats_{};
    EpSubProfile sub_prof_{};
    std::array<uint64_t, kEpRanks> profile_rank_hits_{};
    mutable bool profile_printed_ = false;

    // Per-phase region offsets inside each rank's exchange allocation (blueprint names: d_recv_embd,
    // d_recv_streams, d_recv_pre, d_recv_norm_x, d_local_hit_out, d_gather_slots, mirror rows / candidates).
    size_t off_mbox_ = 0;
    size_t off_embd_[2]{}, off_streams_[2]{}, off_pre_[2]{}, off_norm_x_[2]{}, off_hit_[2]{}, off_gather_[2]{},
        off_recv_[2]{}, off_rows_[2]{}, off_cand_[2]{}, off_gpu_owner_plan_[2]{}, off_gpu_rank_plan_[2]{};
    size_t cap_embd_ = 0, cap_streams_ = 0, cap_pre_ = 0, cap_rows_ = 0, cap_cand_ = 0, cap_hit_ = 0;
    static constexpr size_t kTagBytes = 256;
    static constexpr size_t kMaxStageBytes = size_t{16} << 20;

    sycl::queue& q(int r) const { return *q_[static_cast<size_t>(r)]; }
    uint8_t* own(int r) const { return buf_[static_cast<size_t>(r)].base; }
    const uint8_t* peer(int dst, int src) const { return import_[static_cast<size_t>(dst)][static_cast<size_t>(src)]; }
    uint8_t* stage(int r) { return host_stage_[static_cast<size_t>(r)].data(); }
    int flip() noexcept { return phase_ ^= 1; }
    // A deferred reader of this phase's owner-state slot must finish before the slot is written again.
    void wait_handoff_reader(int ph) {
        if (!handoff_read_pending_[size_t(ph)]) return;
        handoff_read_pending_[size_t(ph)] = false;
        std::exchange(handoff_read_ev_[size_t(ph)], sycl::event{}).wait_and_throw();
    }
    int flip_exchange() noexcept {
        reset_preexport_state();
        return ex_phase_ ^= 1;
    }
    void reset_preexport_state() noexcept {
        preexported_phase_ = -1;
        preexported_owner_ = -1;
        preexported_src_ = nullptr;
        preexported_M_ = 0;
        preexported_half_ = false;
        preexported_i8_ = false;
        preexported_ev_ = {};
    }
    static bool pack_x_half_aligned(const float* src, const sycl::half* dst, size_t n_elems) noexcept {
        return (reinterpret_cast<uintptr_t>(src) % 16u) == 0 && (reinterpret_cast<uintptr_t>(dst) % 16u) == 0 &&
               (n_elems % 4u) == 0;
    }
    // One launch shape for both the in-exchange pack and the pre-export, so the
    // two produce identical bits.
    static sycl::event enqueue_pack_x_half(sycl::queue& qo, const float* src, sycl::half* dst, size_t n_elems) {
        constexpr size_t kPackWg = 256u;
        const size_t groups = (n_elems / 4u + kPackWg - 1u) / kPackWg;
        return qo.parallel_for(sycl::nd_range<1>(groups * kPackWg, kPackWg),
                               gpu_route_detail::Dsv41EpPackXHalfKernel{src, dst, n_elems});
    }
    void wait_phase_combine(int ph) {
        if (ph >= 0 && ph < 2 && phase_combine_valid_[static_cast<size_t>(ph)]) {
            const size_t i = static_cast<size_t>(ph);
            sycl::event ev = std::move(phase_combine_ev_[i]);
            const bool want_prof = profile_ep_ && phase_combine_profiled_[i];
            phase_combine_valid_[i] = false;
            phase_combine_profiled_[i] = false;
            phase_combine_ev_[i] = {};
            ev.wait_and_throw();
            if (want_prof) {
                try {
                    const auto start = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                    const auto end = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                    if (end >= start) sub_prof_.combine_s += double(end - start) * 1e-9;
                } catch (...) {
                    // Profiling timestamps are optional backend information; completion above remains authoritative.
                }
            }
        }
    }
    void drain_pending_combines() noexcept {
        for (int ph = 0; ph < 2; ++ph) {
            if (phase_combine_valid_[static_cast<size_t>(ph)]) {
                try { wait_phase_combine(ph); } catch (...) {
                    const size_t i = static_cast<size_t>(ph);
                    phase_combine_valid_[i] = false;
                    phase_combine_profiled_[i] = false;
                    phase_combine_ev_[i] = {};
                }
            }
        }
    }
    uint32_t rank_tag(int r) const noexcept {
        return 0xE6000000u ^ ((tag_base_ + static_cast<uint32_t>(r)) * 0x9E3779B1u);
    }

    static void check_rank(int r, const char* who) {
        if (r < 0 || r >= kEpRanks) throw std::invalid_argument(std::string(who) + ": rank outside [0, 6)");
    }
    void check_M(int M, const char* who) const {
        if (M < 1 || M > max_M_) throw std::invalid_argument(std::string(who) + ": M outside [1, max_M]");
    }
    struct Idx20Span {
        int rank;
        const void* ptr;
        size_t bytes;
        bool written;
    };
    // Two buffers of which at least one is written must not overlap when their ranks share a device.
    void require_idx20_disjoint(std::initializer_list<Idx20Span> spans, const char* msg) const {
        for (auto x = spans.begin(); x != spans.end(); ++x)
            for (auto y = x + 1; y != spans.end(); ++y)
                if ((x->written || y->written) &&
                    (x->rank == y->rank || q(x->rank).get_device() == q(y->rank).get_device()))
                    detail::require(!detail::ranges_overlap(x->ptr, x->bytes, y->ptr, y->bytes), msg);
    }
    void check_idx20_split(int m1, int m2, int M, const char* msg) const {
        detail::require(M >= 3 && M <= max_M_ && m1 > 0 && m2 > m1 && m2 < M, msg);
    }
    void drain_idx20() noexcept {
        for (int r : {kSource20OwnerRank, kSource20MirrorRanks[0], kSource20MirrorRanks[1]}) {
            try { q(r).wait_and_throw(); } catch (...) {}
        }
    }
    void account(int p, double t0, size_t bytes) {
        auto& s = stats_[static_cast<size_t>(p)];
        ++s.calls;
        s.seconds += now_s() - t0;
        s.bytes += bytes;
    }

    void layout() {
        const size_t M = static_cast<size_t>(max_M_);
        const auto al = [](size_t v) { return (v + 255u) & ~size_t(255u); };
        cap_embd_ = M * kEmbd * sizeof(float);
        cap_streams_ = M * kStreamFloats * sizeof(float);
        cap_pre_ = M * kHcStreams * sizeof(float);
        cap_rows_ = static_cast<size_t>(mirror_rows_) * kCompRowHalfs * sizeof(sycl::half);
        cap_cand_ = std::max<size_t>(1, static_cast<size_t>(max_cand_)) * sizeof(int32_t);
        const size_t hit = cap_hit_ = static_cast<size_t>(kTopK) * M * kEmbd * sizeof(float);
        size_t o = kTagBytes;
        off_mbox_ = o;
        o = al(o + gpu_route_detail::kMboxBytes);
        for (int ph = 0; ph < 2; ++ph) {
            off_embd_[ph] = o; o = al(o + cap_embd_);
            off_streams_[ph] = o; o = al(o + cap_streams_);
            off_pre_[ph] = o; o = al(o + cap_pre_);
            off_norm_x_[ph] = o; o = al(o + cap_embd_);
            off_hit_[ph] = o; o = al(o + hit);
            off_gather_[ph] = o; o = al(o + hit);
            off_recv_[ph] = size_t(ph) * al(hit);  // relative to RankBuf::recv
            off_rows_[ph] = o; o = al(o + cap_rows_);
            off_cand_[ph] = o; o = al(o + cap_cand_);
            off_gpu_owner_plan_[ph] = o; o = al(o + sizeof(Dsv41Ep6GpuOwnerPlan36));
            off_gpu_rank_plan_[ph] = o; o = al(o + sizeof(Dsv41Ep6GpuRankPlan36));
        }
        region_bytes_ = o;
        stage_bytes_ = std::min(kMaxStageBytes, std::max({cap_streams_, cap_rows_, hit, cap_cand_}));
    }

    void log(const char* fmt, const std::string& a) const {
        if (verbose_) std::fprintf(stderr, fmt, a.c_str());
    }

    void allocate_and_connect() {
        // Even an all-to-one skew at max_M cannot grow the route vectors.
        // Large direct exchanges retain their map instead of copying a plan.
        const size_t slots = static_cast<size_t>(max_M_) * kTopK;
        host_slot_map_.resize(slots);
        if (env_flag_on_default_true("B70_DSV41_EP_PINNED_META"))
            for (int r = 0; r < kEpRanks; ++r) {
                auto& pair = host_slot_pin_[size_t(r)];
                try {
                    pair[0] = sycl::aligned_alloc_host<uint16_t>(64, slots, q(r));
                    if (pair[0]) pair[1] = sycl::aligned_alloc_host<uint16_t>(64, slots, q(r));
                } catch (const std::exception&) {}
                if (!pair[0] || !pair[1]) {
                    if (pair[0]) {
                        try { sycl::free(pair[0], q(r)); } catch (...) {}
                    }
                    if (pair[1]) {
                        try { sycl::free(pair[1], q(r)); } catch (...) {}
                    }
                    pair[0] = pair[1] = nullptr;
                }
            }
        for (auto& h : scratch_plan_.rank_hits) h.reserve(slots);
        for (auto& h : last_exchange_plan_.rank_hits)
            h.reserve(std::min<size_t>(slots, kDirectCombineMaxSlots192));
        for (auto& h : host_stage_) h.resize(stage_bytes_);
        // Which edges are candidates for IPC (different SYCL contexts, mode != Off)?
        bool want_ipc = false;
        for (int d = 0; d < kEpRanks; ++d) {
            for (int s = 0; s < kEpRanks; ++s) {
                if (s == d) continue;
                if (mode_ == EpP2pMode::Off) { edge_why_[d][s] = "B70_DSV41_EP_P2P=0"; continue; }
                if (q(s).get_context() == q(d).get_context()) continue;  // direct device copy below
                if (mode_ == EpP2pMode::Auto && q(s).get_device() == q(d).get_device()) {
                    edge_why_[d][s] = "same physical device (auto)";
                    continue;
                }
                want_ipc = true;
            }
        }
#if defined(B70_DSV41_EP_HAS_L0)
        bool ipc_api = false;
        if (want_ipc) {
            ze_can_peer_ = ze_loader_.symbol<decltype(&zeDeviceCanAccessPeer)>("zeDeviceCanAccessPeer");
            ze_get_ipc_ = ze_loader_.symbol<decltype(&zeMemGetIpcHandle)>("zeMemGetIpcHandle");
            ze_open_ipc_ = ze_loader_.symbol<decltype(&zeMemOpenIpcHandle)>("zeMemOpenIpcHandle");
            ze_close_ipc_ = ze_loader_.symbol<decltype(&zeMemCloseIpcHandle)>("zeMemCloseIpcHandle");
            ze_alloc_ = ze_loader_.symbol<decltype(&zeMemAllocDevice)>("zeMemAllocDevice");
            ze_free_ = ze_loader_.symbol<decltype(&zeMemFree)>("zeMemFree");
            ipc_api = ze_loader_ && ze_can_peer_ && ze_get_ipc_ && ze_open_ipc_ && ze_close_ipc_ && ze_alloc_ && ze_free_;
            for (int r = 0; ipc_api && r < kEpRanks; ++r) {
                if (q(r).get_backend() != sycl::backend::ext_oneapi_level_zero) { ipc_api = false; break; }
                zctx_[r] = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q(r).get_context());
                zdev_[r] = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q(r).get_device());
            }
            if (!ipc_api) log("[dsv41_ep] %s\n", std::string("Level Zero IPC unavailable; all cross-context edges staged"));
        }
#else
        if (want_ipc) log("[dsv41_ep] %s\n", std::string("built without Level Zero headers; cross-context edges staged"));
#endif
        // Allocate each rank's exchange region (dedicated BO when it may be exported).
        for (int r = 0; r < kEpRanks; ++r) {
            RankBuf& b = buf_[static_cast<size_t>(r)];
#if defined(B70_DSV41_EP_HAS_L0)
            if (ipc_api) {
                ze_device_mem_alloc_desc_t desc{};
                desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
                void* p = nullptr;
                if (ze_alloc_(zctx_[r], &desc, region_bytes_, 4096, zdev_[r], &p) != ZE_RESULT_SUCCESS || !p)
                    throw std::runtime_error("Dsv41Ep6Comm: zeMemAllocDevice failed on rank " + std::to_string(r));
                b.base = static_cast<uint8_t*>(p);
                b.ze_alloc = true;
                continue;
            }
#endif
            b.base = static_cast<uint8_t*>(sycl::malloc_device(region_bytes_, q(r)));
            if (!b.base) throw std::runtime_error("Dsv41Ep6Comm: malloc_device failed on rank " + std::to_string(r));
        }
        static std::atomic<uint32_t> next_ipc_tag{1};
        tag_base_ = next_ipc_tag.fetch_add(kEpRanks, std::memory_order_relaxed);
        for (int r = 0; r < kEpRanks; ++r) {
            q(r).memset(own(r), 0, region_bytes_);
            const uint32_t tag = rank_tag(r);
            q(r).memcpy(own(r), &tag, sizeof(tag));
            q(r).wait_and_throw();
        }
        for (int d = 0; d < kEpRanks; ++d) {
            for (int s = 0; s < kEpRanks; ++s) {
                import_[d][s] = (s == d) ? own(s) : nullptr;
                if (s == d || mode_ == EpP2pMode::Off) continue;
                if (q(s).get_context() == q(d).get_context()) {
                    import_[d][s] = own(s);
                    peer_ok_[d][s] = true;
                    edge_why_[d][s] = "shared context";
                }
            }
        }
#if defined(B70_DSV41_EP_HAS_L0)
        if (ipc_api) connect_ipc();
#endif
        // Verify every non-staged edge by reading the producer's tag through the reader's pointer.
        for (int d = 0; d < kEpRanks; ++d) {
            for (int s = 0; s < kEpRanks; ++s) {
                if (s == d || !peer_ok_[d][s]) continue;
                uint32_t got = 0;
                q(d).memcpy(&got, import_[d][s], sizeof(got));
                q(d).wait_and_throw();
                if (got != rank_tag(s)) {
                    peer_ok_[d][s] = false;
                    edge_why_[d][s] = "import tag mismatch";
                }
            }
        }
        // A failed import or tag check can turn any edge into a staged copy.
        // Defer both local receive phases until all directed edges are known.
        const bool all_p2p = p2p_edge_count() == kEpRanks * (kEpRanks - 1);
        if (mode_ == EpP2pMode::Require && !all_p2p) {
            if (verbose_) log_edges();
            throw std::runtime_error("Dsv41Ep6Comm: B70_DSV41_EP_P2P=require but some edges are staged");
        }
        if (!all_p2p) {
            recv_bytes_ = 2 * off_recv_[1];
            for (int r = 0; r < kEpRanks; ++r) {
                auto& b = buf_[size_t(r)];
                b.recv = sycl::malloc_device<uint8_t>(recv_bytes_, q(r));
                if (!b.recv) throw std::bad_alloc();
            }
        }
        gpu_mailbox_supported_ = !same_device_ && direct_combine_ && all_p2p;
        for (int r = 0; gpu_mailbox_supported_ && r < kEpRanks; ++r) {
            if (!device_supports_system_scope(q(r).get_device()) ||
                (reinterpret_cast<uintptr_t>(own(r)) & 255u) != 0u) {
                gpu_mailbox_supported_ = false;
            }
        }
        if (verbose_) log_edges();
    }

#if defined(B70_DSV41_EP_HAS_L0)
    void connect_ipc() {
        for (int s = 0; s < kEpRanks; ++s) {
            bool needed = false;
            for (int d = 0; d < kEpRanks; ++d)
                needed |= d != s && !peer_ok_[d][s] && edge_why_[d][s].empty();
            if (!needed) continue;
            ze_ipc_mem_handle_t h{};
            if (ze_get_ipc_(zctx_[s], own(s), &h) != ZE_RESULT_SUCCESS) {
                for (int d = 0; d < kEpRanks; ++d)
                    if (d != s && edge_why_[d][s].empty()) edge_why_[d][s] = "zeMemGetIpcHandle failed";
                continue;
            }
            exported_ipc_[static_cast<size_t>(s)] = true;
            for (int d = 0; d < kEpRanks; ++d) {
                if (d == s || peer_ok_[d][s] || !edge_why_[d][s].empty()) continue;
                ze_bool_t can = 0;
                if (ze_can_peer_(zdev_[d], zdev_[s], &can) != ZE_RESULT_SUCCESS || !can) {
                    edge_why_[d][s] = "zeDeviceCanAccessPeer=0";
                    continue;
                }
                void* mapped = nullptr;
                if (ze_open_ipc_(zctx_[d], zdev_[d], h, 0, &mapped) != ZE_RESULT_SUCCESS || !mapped) {
                    edge_why_[d][s] = "zeMemOpenIpcHandle failed";
                    continue;
                }
                if (static_cast<uint8_t*>(mapped) == own(d)) {
                    if (ze_close_ipc_) (void)ze_close_ipc_(zctx_[d], mapped);
                    edge_why_[d][s] = "IPC import aliased local buffer";
                    continue;
                }
                import_[d][s] = static_cast<uint8_t*>(mapped);
                imported_ipc_[d][s] = true;
                peer_ok_[d][s] = true;
                edge_why_[d][s] = "ipc";
            }
        }
    }
#endif

    void release() noexcept {
        rank_pool_.stop();  // Join before any queue, IPC handle or device allocation is torn down.
        gpu_route_pending_ = false;
        gpu_mailbox_supported_ = false;
        drain_pending_combines();
        std::array<bool, kEpRanks> drained{};
        for (int r = 0; r < kEpRanks; ++r) {
            if (q_[static_cast<size_t>(r)]) {
                try { q(r).wait_and_throw(); drained[size_t(r)] = true; } catch (...) {}
            }
        }
        for (int d = 0; d < kEpRanks; ++d) {
            for (int s = 0; s < kEpRanks; ++s) {
#if defined(B70_DSV41_EP_HAS_L0)
                if (imported_ipc_[d][s] && import_[d][s] && ze_close_ipc_) (void)ze_close_ipc_(zctx_[d], import_[d][s]);
#endif
                imported_ipc_[d][s] = false;
                import_[d][s] = nullptr;
                peer_ok_[d][s] = false;
            }
        }
        for (int r = 0; r < kEpRanks; ++r) {
            RankBuf& b = buf_[static_cast<size_t>(r)];
            if (b.recv) {
                try { sycl::free(b.recv, q(r)); } catch (...) {}
                b.recv = nullptr;
            }
            if (!b.base) {
                exported_ipc_[static_cast<size_t>(r)] = false;
                continue;
            }
#if defined(B70_DSV41_EP_HAS_L0)
            if (b.ze_alloc) {
                if (q_[static_cast<size_t>(r)]) {
                    try {
                        q(r).memset(b.base, 0, sizeof(uint32_t));
                        q(r).wait_and_throw();
                    } catch (...) {}
                }
                if (ze_free_) (void)ze_free_(zctx_[r], b.base);
#if defined(__linux__)
                if (exported_ipc_[static_cast<size_t>(r)]) {
                    static std::atomic<int> parked_ipc_fds{0};
                    if (parked_ipc_fds.fetch_add(1, std::memory_order_relaxed) < 128) {
                        (void)::open("/dev/null", O_RDONLY | O_CLOEXEC);
                    } else {
                        parked_ipc_fds.fetch_sub(1, std::memory_order_relaxed);
                    }
                }
#endif
                exported_ipc_[static_cast<size_t>(r)] = false;
                b.base = nullptr;
                b.ze_alloc = false;
                continue;
            }
#endif
            exported_ipc_[static_cast<size_t>(r)] = false;
            try { sycl::free(b.base, q(r)); } catch (...) {}
            b.base = nullptr;
        }
        last_exchange_map_ = nullptr;
        last_exchange_owner_ = -1;
        host_slot_map_.resize(0);
        for (int r = 0; r < kEpRanks; ++r)
            for (size_t ph = 0; ph < 2; ++ph) {
                auto*& p = host_slot_pin_[size_t(r)][ph];
                if (!p) continue;
                bool ok = drained[size_t(r)];
                if (!ok && host_slot_pin_ev_valid_[size_t(r)][ph]) {
                    try { host_slot_pin_ev_[size_t(r)][ph].wait_and_throw(); ok = true; } catch (...) {}
                }
                host_slot_pin_ev_valid_[size_t(r)][ph] = false;
                if (ok && q_[size_t(r)]) {
                    try { sycl::free(p, q(r)); } catch (...) {
                        std::fprintf(stderr, "[dsv41_ep] WARN: sycl::free(host_slot_pin_[%d][%zu]) failed\n", r, ph);
                    }
                } else {
                    std::fprintf(stderr, "[dsv41_ep] WARN: skipping free of host_slot_pin_[%d][%zu] after failed drain\n", r, ph);
                }
                p = nullptr;
            }
        for (auto& h : host_stage_) h.reset();
    }

    // Bounded pageable host staging: D2H wait, H2D wait, chunk by chunk.
    void copy_staged(int src, int dst, const void* src_dev, void* dst_dev, size_t bytes) {
        uint8_t* h = stage(src);
        const auto* s = static_cast<const uint8_t*>(src_dev);
        auto* d = static_cast<uint8_t*>(dst_dev);
        for (size_t off = 0; off < bytes; off += stage_bytes_) {
            const size_t n = std::min(stage_bytes_, bytes - off);
            q(src).memcpy(h, s + off, n);
            q(src).wait_and_throw();
            q(dst).memcpy(d + off, h, n);
            q(dst).wait_and_throw();
        }
    }

    // One directed edge: same rank -> local copy; p2p -> producer stages into its exchange region, reader pulls;
    // otherwise pageable staging. region_off/region_cap bound the chunk size on the p2p path.
    void copy_edge(int src, int dst, const void* src_dev, void* dst_dev, size_t bytes, size_t region_off,
                   size_t region_cap) {
        if (!bytes) return;
        if (src == dst) {
            q(src).memcpy(dst_dev, src_dev, bytes);
            q(src).wait_and_throw();
            return;
        }
        if (!peer_ok_[dst][src]) {
            copy_staged(src, dst, src_dev, dst_dev, bytes);
            return;
        }
        const auto* s = static_cast<const uint8_t*>(src_dev);
        auto* d = static_cast<uint8_t*>(dst_dev);
        for (size_t off = 0; off < bytes; off += region_cap) {
            const size_t n = std::min(region_cap, bytes - off);
            q(src).memcpy(own(src) + region_off, s + off, n);
            q(src).wait_and_throw();  // producer-ready
            q(dst).memcpy(d + off, peer(dst, src) + region_off, n);
            q(dst).wait_and_throw();  // reader-done
        }
    }

    // Rank 3 -> ranks 4 and 5, through rank 3's mirror-row region (double-buffered by chunk); a staged edge
    // shares one D2H per chunk between both mirrors.
    void mirror_rows_range(const sycl::half* src3, sycl::half* dst4, sycl::half* dst5, size_t byte_off, size_t bytes) {
        const int s = kSource20OwnerRank;
        const auto* sp = reinterpret_cast<const uint8_t*>(src3) + byte_off;
        std::array<uint8_t*, 2> dp = {reinterpret_cast<uint8_t*>(dst4) + byte_off, reinterpret_cast<uint8_t*>(dst5) + byte_off};
        const size_t chunk = std::min(cap_rows_, stage_bytes_);
        for (size_t off = 0; off < bytes; off += chunk) {
            const size_t n = std::min(chunk, bytes - off);
            const int ph = flip();
            bool exported = false, staged = false;
            for (int i = 0; i < 2; ++i) {
                const int d = kSource20MirrorRanks[static_cast<size_t>(i)];
                if (peer_ok_[d][s]) {
                    if (!exported) {
                        q(s).memcpy(own(s) + off_rows_[ph], sp + off, n);
                        q(s).wait_and_throw();
                        exported = true;
                    }
                    q(d).memcpy(dp[static_cast<size_t>(i)] + off, peer(d, s) + off_rows_[ph], n);
                    q(d).wait_and_throw();
                } else {
                    if (!staged) {
                        q(s).wait_and_throw();
                        q(s).memcpy(stage(s), sp + off, n);
                        q(s).wait_and_throw();
                        staged = true;
                    }
                    q(d).memcpy(dp[static_cast<size_t>(i)] + off, stage(s), n);
                    q(d).wait_and_throw();
                }
            }
        }
    }
};

// =====================================================================================================
// Part B2 — Dsv41EpComm: the four collective primitives for 1..8 ranks (Wave-22T Track A)
// =====================================================================================================
// Same transport rules as Dsv41Ep6Comm: the pull model through a dedicated exported exchange region per rank
// (zeMemAllocDevice when it may be exported), Level Zero IPC on directed edges per EpP2pMode, and ordinary
// 4096-byte aligned pageable host staging (ZERO malloc_host / mlock, every pageable copy waited) on any edge
// without P2P. Every primitive is synchronous (its queues are drained on return) and moves bytes only; the
// exchange folds each token's pre-weighted slots in global slot order 0..top_k-1 with the same combine kernels
// as the six-rank path. So every rank count, P2P or staged, gives the same bits as n_ranks == 1.
// n_ranks == 1 is the zero-IPC path: no exchange region, loader or host staging; handoffs and mirrors are a
// no-op for the same pointer and one device copy otherwise; the expert callback writes straight into the slot
// buffer, because a single rank's (token, slot)-ordered hits are exactly the global slots.
struct Dsv41KvMirrorDst {
    int rank = -1;
    sycl::half* rows_dev = nullptr;  // [rows, 640] FP16 on `rank`
    int32_t* cand_dev = nullptr;     // [cand_elems] on `rank`; may be null when cand_elems == 0
};
struct Dsv41KvPlaneDst {
    int rank = -1;
    uint8_t* dev = nullptr;          // a buffer of the source's Dsv41KvPlanes layout on `rank`
    int32_t* cand_dev = nullptr;
};

class Dsv41EpComm {
public:
    enum Primitive { kEmbdHandoff = 0, kOwnerState = 1, kMirror = 2, kExchange = 3 };
    static constexpr int kMaxM = 1 << 16;
    static constexpr int kMaxCand = 1 << 24;
    static constexpr int kMaxMirrorRows = 1 << 20;

    // exchange_moe / exchange_dspark callback (the Dsv41Ep6Comm contract):
    //   void(int rank, const EpRankHit* hits, int n_hits, const float* rank_norm_x_dev /*[M, 5120]*/,
    //        float* rank_hit_out_dev /*[n_hits, 5120]*/)
    // hits[j].local_expert is rank-local; the global expert is plan().target_exp_offset[rank] (DSpark:
    // dspark_exp_offset[rank]) + local_expert. Row j receives hits[j].weight * expert(token), enqueued on
    // queue(rank) (in-order) or finished before returning.
    Dsv41EpComm(const std::vector<sycl::queue*>& queues, const Dsv41PlacementPlan& plan, int max_M, int max_cand,
                int mirror_chunk_rows = 4096, EpP2pMode mode = ep_p2p_mode_from_env(), bool verbose = true)
        : plan_(plan), n_(plan.n_ranks), mode_(mode), max_M_(max_M), max_cand_(max_cand),
          mirror_rows_(mirror_chunk_rows), verbose_(verbose) {
        std::string err;
        if (!plan.validate(&err)) throw std::invalid_argument("Dsv41EpComm: invalid placement plan: " + err);
        if (queues.size() != static_cast<size_t>(n_))
            throw std::invalid_argument("Dsv41EpComm: " + std::to_string(queues.size()) + " queues for a " +
                                        std::to_string(n_) + "-rank plan");
        if (max_M < 1 || max_M > kMaxM || max_cand < 0 || max_cand > kMaxCand || mirror_chunk_rows < 1 ||
            mirror_chunk_rows > kMaxMirrorRows)
            throw std::invalid_argument("Dsv41EpComm: need 1 <= max_M <= 65536, 0 <= max_cand <= 2^24 and "
                                        "1 <= mirror_chunk_rows <= 2^20");
        for (int r = 0; r < n_; ++r) {
            sycl::queue* qp = queues[static_cast<size_t>(r)];
            if (!qp) throw std::invalid_argument("Dsv41EpComm: null queue for rank " + std::to_string(r));
            if (!qp->is_in_order()) throw std::invalid_argument("Dsv41EpComm: rank queue must be in-order");
            q_[static_cast<size_t>(r)] = qp;
        }
        same_device_ = true;
        for (int r = 1; r < n_; ++r) same_device_ &= q(r).get_device() == q(0).get_device();
        layout();
        try {
            allocate_and_connect();
        } catch (...) {
            release();
            throw;
        }
        // Wave-22V: one persistent worker per non-owner rank. Without threads the exchange stays sequential.
        if (n_ > 1 && parallel_ranks_) {
            try {
                rank_pool_.start(n_ - 1);
            } catch (const std::exception& e) {
                parallel_ranks_ = false;
                log(std::string("parallel rank workers unavailable (") + e.what() + "); ranks run sequentially");
            }
        }
        if (n_ > 1) log("parallel_ranks=" + std::to_string(int(parallel_ranks_enabled())) + " workers=" +
                        std::to_string(rank_pool_.size()) + " (B70_DSV41_EPN_PARALLEL_RANKS)");
        if (n_ > 1) log("epn_fast=" + std::to_string(int(epn_fast_)) + " epn_direct=" +
                        std::to_string(int(epn_direct_enabled())) + " (B70_DSV41_EPN_FAST)");
    }

    Dsv41EpComm(const Dsv41EpComm&) = delete;
    Dsv41EpComm& operator=(const Dsv41EpComm&) = delete;
    ~Dsv41EpComm() { release(); }

    int n_ranks() const noexcept { return n_; }
    const Dsv41PlacementPlan& plan() const noexcept { return plan_; }
    sycl::queue& queue(int r) const {
        check_rank(r, "queue");
        return q(r);
    }
    EpP2pMode mode() const noexcept { return mode_; }
    bool same_device() const noexcept { return same_device_; }
    bool edge_p2p(int src, int dst) const noexcept {
        return src >= 0 && dst >= 0 && src < n_ && dst < n_ && src != dst && peer_ok_[dst][src];
    }
    int edge_count() const noexcept { return n_ * (n_ - 1); }
    int p2p_edge_count() const noexcept {
        int n = 0;
        for (int d = 0; d < n_; ++d)
            for (int s = 0; s < n_; ++s) n += (s != d && peer_ok_[d][s]) ? 1 : 0;
        return n;
    }
    size_t per_rank_bytes() const noexcept { return region_bytes_ + recv_bytes_; }
    const EpPrimitiveStats& stats(int primitive) const { return stats_.at(static_cast<size_t>(primitive)); }
    bool parallel_ranks_enabled() const noexcept { return parallel_ranks_ && rank_pool_.size() > 0; }
    // Wave-23G: B70_DSV41_EPN_FAST (single-chunk non-blocking P2P x pull + direct P2P combine). epn_direct_enabled()
    // reports that every exchange qualifies for the direct combine on this topology (<= 6 ranks, all edges P2P);
    // each exchange still re-checks its own owner<-peer edges and the 13-bit hit index bound.
    bool epn_fast_enabled() const noexcept { return epn_fast_; }
    bool epn_direct_enabled() const noexcept {
        return epn_fast_ && n_ > 1 && n_ <= kEpRanks && p2p_edge_count() == edge_count();
    }
    // Wave-23G path counters (host only) for multi-rank exchanges with at least one active peer (x) and every
    // multi-rank combine: single-chunk non-blocking x pulls vs fanout(), direct combines (inline / uploaded map)
    // vs the gather + combine fallback.
    struct EpnFastStats {
        uint64_t fast_x = 0, fanout_x = 0, direct_inline = 0, direct_map = 0, gather = 0;
    };
    const EpnFastStats& epn_fast_stats() const noexcept { return epn_stats_; }

    void log_edges(FILE* f = stderr) const {
        std::fprintf(f, "[dsv41_epn] n=%d mode=%s same_device=%d p2p_edges=%d/%d %s\n", n_, ep_p2p_mode_name(mode_),
                     same_device_ ? 1 : 0, p2p_edge_count(), edge_count(), plan_.describe().c_str());
        for (int s = 0; s < n_; ++s)
            for (int d = 0; d < n_; ++d)
                if (s != d)
                    std::fprintf(f, "[dsv41_epn]   edge %d->%d %s%s%s\n", s, d, peer_ok_[d][s] ? "p2p" : "staged",
                                 edge_why_[d][s].empty() ? "" : " (",
                                 edge_why_[d][s].empty() ? "" : (edge_why_[d][s] + ")").c_str());
    }

    // 1. Embedding rows [M, 5120] FP32 (e.g. plan().embd_owner -> block_owner[0]).
    void handoff_embedding(int src_rank, int dst_rank, const float* src_dev, float* dst_dev, int M) {
        check_rank(src_rank, "handoff_embedding");
        check_rank(dst_rank, "handoff_embedding");
        check_M(M, "handoff_embedding");
        detail::require(src_dev && dst_dev, "handoff_embedding: null pointer");
        const size_t bytes = static_cast<size_t>(M) * kEmbd * sizeof(float);
        check_pair(src_rank, src_dev, dst_rank, dst_dev, bytes, "handoff_embedding: overlapping buffers");
        const double t0 = now_s();
        copy_edge(src_rank, dst_rank, src_dev, dst_dev, bytes, off_embd_, cap_embd_);
        account(kEmbdHandoff, t0, bytes);
    }

    // 2. Owner change: FP32 HC streams [M, 20480] plus optional lagged pre-mix weights [M, 4].
    void handoff_owner_state(int src_rank, int dst_rank, const float* src_streams_dev, const float* src_pre_dev,
                             float* dst_streams_dev, float* dst_pre_dev, int M) {
        check_rank(src_rank, "handoff_owner_state");
        check_rank(dst_rank, "handoff_owner_state");
        check_M(M, "handoff_owner_state");
        detail::require(src_streams_dev && dst_streams_dev, "handoff_owner_state: null stream pointer");
        detail::require(!src_pre_dev || dst_pre_dev, "handoff_owner_state: null dst_pre_dev with non-null src_pre_dev");
        const size_t sb = static_cast<size_t>(M) * kStreamFloats * sizeof(float);
        const size_t pb = static_cast<size_t>(M) * kHcStreams * sizeof(float);
        const bool with_pre = src_pre_dev != nullptr;
        check_pair(src_rank, src_streams_dev, dst_rank, dst_streams_dev, sb, "handoff_owner_state: overlapping streams");
        if (with_pre) {
            check_pair(src_rank, src_pre_dev, dst_rank, dst_pre_dev, pb, "handoff_owner_state: overlapping pre");
            detail::require(!ranges_overlap_bytes(dst_streams_dev, sb, dst_pre_dev, pb) &&
                                !ranges_overlap_bytes(src_streams_dev, sb, src_pre_dev, pb),
                            "handoff_owner_state: streams and pre overlap");
            if (same_dev(src_rank, dst_rank))
                detail::require(!ranges_overlap_bytes(src_streams_dev, sb, dst_pre_dev, pb) &&
                                    !ranges_overlap_bytes(src_pre_dev, pb, dst_streams_dev, sb),
                                "handoff_owner_state: source and destination overlap");
        }
        const double t0 = now_s();
        copy_edge(src_rank, dst_rank, src_streams_dev, dst_streams_dev, sb, off_streams_, cap_streams_);
        if (with_pre) copy_edge(src_rank, dst_rank, src_pre_dev, dst_pre_dev, pb, off_pre_, cap_pre_);
        account(kOwnerState, t0, sb + (with_pre ? pb : 0));
    }

    // 3. Compressed-KV mirror: rows [row_offset, row_offset + n_rows) x 640 FP16 plus cand_elems candidate IDs
    //    from src_rank to every destination (one producer export / one D2H per chunk, shared by all readers).
    //    For the model: src_rank = plan().kv_source20_owner(), destinations = plan().kv_mirror_ranks().
    //    A destination on src_rank holding the source pointer itself is a no-op.
    void mirror_kv_source(int src_rank, const sycl::half* src_rows_dev, const int32_t* src_cand_dev,
                          const std::vector<Dsv41KvMirrorDst>& dsts, int row_offset, int n_rows, int cand_elems) {
        check_rank(src_rank, "mirror_kv_source");
        detail::require(row_offset >= 0 && n_rows >= 0, "mirror_kv_source: negative row range");
        detail::require(cand_elems >= 0 && cand_elems <= max_cand_, "mirror_kv_source: cand_elems outside [0, max_cand]");
        detail::require(n_rows == 0 || src_rows_dev, "mirror_kv_source: null source rows");
        detail::require(cand_elems == 0 || src_cand_dev, "mirror_kv_source: null source candidates");
        constexpr size_t row_bytes = kCompRowHalfs * sizeof(sycl::half);
        const size_t byte_off = static_cast<size_t>(row_offset) * row_bytes;
        const size_t nbytes = static_cast<size_t>(n_rows) * row_bytes;
        const size_t cb = static_cast<size_t>(cand_elems) * sizeof(int32_t);
        const auto* src_rows = reinterpret_cast<const uint8_t*>(src_rows_dev) + (n_rows ? byte_off : 0);
        const auto* src_cand = reinterpret_cast<const uint8_t*>(src_cand_dev);
        std::vector<FanDst> rows, cands;
        uint32_t seen = 0;
        for (const auto& d : dsts) {
            check_rank(d.rank, "mirror_kv_source");
            detail::require(!((seen >> d.rank) & 1u), "mirror_kv_source: duplicate destination rank");
            seen |= 1u << d.rank;
            detail::require(n_rows == 0 || d.rows_dev, "mirror_kv_source: null destination rows");
            detail::require(cand_elems == 0 || d.cand_dev, "mirror_kv_source: null destination candidates");
            if (nbytes) rows.push_back({d.rank, reinterpret_cast<uint8_t*>(d.rows_dev) + byte_off});
            if (cb) cands.push_back({d.rank, reinterpret_cast<uint8_t*>(d.cand_dev)});
        }
        check_fanout(src_rank, src_rows, rows, nbytes, "mirror_kv_source: overlapping row buffers");
        check_fanout(src_rank, src_cand, cands, cb, "mirror_kv_source: overlapping candidate buffers");
        const double t0 = now_s();
        fanout(src_rank, src_rows, rows, nbytes, off_rows_, cap_rows_);
        fanout(src_rank, src_cand, cands, cb, off_cand_, cap_cand_);
        size_t moved = 0;
        for (const auto& d : rows) moved += (d.rank == src_rank && d.ptr == src_rows) ? 0 : nbytes;
        for (const auto& d : cands) moved += (d.rank == src_rank && d.ptr == src_cand) ? 0 : cb;
        account(kMirror, t0, moved);
    }

    // 3b. Wave-31: 3 for rows kept in planes, one bounded fan-out per plane.
    void mirror_kv_planes(int src_rank, const uint8_t* src_dev, const int32_t* src_cand_dev,
                          const std::vector<Dsv41KvPlaneDst>& dsts, const Dsv41KvPlanes& planes, int row_offset, int n_rows,
                          int cand_elems) {
        check_rank(src_rank, "mirror_kv_planes");
        detail::require(row_offset >= 0 && n_rows >= 0 && planes.n >= 1 && planes.n <= 4, "mirror_kv_planes: invalid rows or planes");
        detail::require(n_rows == 0 || src_dev, "mirror_kv_planes: null source");
        std::vector<FanDst> whole;
        std::vector<Dsv41KvMirrorDst> cands;
        uint32_t seen = 0;
        for (const auto& d : dsts) {
            check_rank(d.rank, "mirror_kv_planes");
            detail::require(!((seen >> d.rank) & 1u), "mirror_kv_planes: duplicate destination rank");
            seen |= 1u << d.rank;
            detail::require(n_rows == 0 || d.dev, "mirror_kv_planes: null destination");
            whole.push_back({d.rank, d.dev});
            cands.push_back({d.rank, nullptr, d.cand_dev});
        }
        if (n_rows) {
            check_fanout(src_rank, src_dev, whole, planes.extent(size_t(row_offset) + size_t(n_rows)),
                         "mirror_kv_planes: overlapping buffers");
            const double t0 = now_s();
            size_t moved = 0;
            for (int i = 0; i < planes.n; ++i) {
                const auto& pl = planes.p[size_t(i)];
                const size_t at = pl.off + size_t(row_offset) * pl.row_bytes, bytes = size_t(n_rows) * pl.row_bytes;
                std::vector<FanDst> part = whole;
                for (auto& d : part) d.ptr += at;
                fanout(src_rank, src_dev + at, part, bytes, off_rows_, cap_rows_);
                for (const auto& d : part) moved += (d.rank == src_rank && d.ptr == src_dev + at) ? 0 : bytes;
            }
            account(kMirror, t0, moved);
        }
        if (cand_elems) mirror_kv_source(src_rank, nullptr, src_cand_dev, cands, 0, 0, cand_elems);
    }

    // 4. Routed-expert dispatch + ordered combine. host_ids / host_weights are [M, 6] global target experts
    //    (exchange_moe) or [M, 3] global DSpark experts (exchange_dspark); owner_norm_x_dev and owner_shexp_dev
    //    (nullable) are [M, 5120] on owner_rank, owner_out_dev [M, 5120] on owner_rank. out[m] =
    //    ((slot0 + slot1) + ...) + shexp (or + 0.0f), exactly combine_ep6_slots_cpu / combine_dspark_ep6_slots_cpu.
    template <class Fn>
    EpNRoutePlan exchange_moe(int owner_rank, int M, const float* owner_norm_x_dev, const int32_t* host_ids,
                              const float* host_weights, Fn&& run_local_experts, const float* owner_shexp_dev,
                              float* owner_out_dev) {
        const auto no_owner_work = [] {};
        return exchange_impl<kTopK>(owner_rank, M, owner_norm_x_dev, host_ids, host_weights, run_local_experts,
                                    owner_shexp_dev, owner_out_dev, no_owner_work, true);
    }

    // Wave-22V: on_owner_after_fanout (e.g. the shared expert writing owner_shexp_dev) runs on the calling thread
    // after norm_x left the owner and before the owner's own routed experts, so it overlaps the peers' experts.
    // With allow_parallel (and B70_DSV41_EPN_PARALLEL_RANKS=1) every active peer rank's callback runs on a persistent
    // worker thread while the caller runs the owner's work; queue(owner) is touched only by the calling thread and
    // queue(r) only by rank r's worker. The callback must then be safe to run for different ranks concurrently;
    // the caller's VerifyScope / DrafterScope is mirrored onto the worker. Results are the same bits either way.
    template <class Fn, class SharedFn>
    EpNRoutePlan exchange_moe(int owner_rank, int M, const float* owner_norm_x_dev, const int32_t* host_ids,
                              const float* host_weights, Fn&& run_local_experts, const float* owner_shexp_dev,
                              float* owner_out_dev, SharedFn&& on_owner_after_fanout, bool allow_parallel = true) {
        return exchange_impl<kTopK>(owner_rank, M, owner_norm_x_dev, host_ids, host_weights, run_local_experts,
                                    owner_shexp_dev, owner_out_dev, on_owner_after_fanout, allow_parallel);
    }

    // The DSpark exchange keeps the sequential rank loop (its shared expert runs before the call).
    template <class Fn>
    EpNRoutePlan exchange_dspark(int owner_rank, int M, const float* owner_norm_x_dev, const int32_t* host_ids,
                                 const float* host_weights, Fn&& run_local_experts, const float* owner_shexp_dev,
                                 float* owner_out_dev) {
        const auto no_owner_work = [] {};
        return exchange_impl<kDsparkTopK>(owner_rank, M, owner_norm_x_dev, host_ids, host_weights, run_local_experts,
                                          owner_shexp_dev, owner_out_dev, no_owner_work, false);
    }

    // Wave-23G: the DSpark exchange with the exchange_moe overlap contract above. on_owner_after_fanout (the
    // drafter's shared expert writing owner_shexp_dev on queue(owner)) runs after norm_x left the owner, so it
    // overlaps the peers' routed experts; the combine on queue(owner) still reads it after it finished.
    template <class Fn, class SharedFn>
    EpNRoutePlan exchange_dspark(int owner_rank, int M, const float* owner_norm_x_dev, const int32_t* host_ids,
                                 const float* host_weights, Fn&& run_local_experts, const float* owner_shexp_dev,
                                 float* owner_out_dev, SharedFn&& on_owner_after_fanout, bool allow_parallel = true) {
        return exchange_impl<kDsparkTopK>(owner_rank, M, owner_norm_x_dev, host_ids, host_weights, run_local_experts,
                                          owner_shexp_dev, owner_out_dev, on_owner_after_fanout, allow_parallel);
    }

private:
    struct RankBuf {
        uint8_t* base = nullptr;
        uint8_t* recv = nullptr;  // local only, never exported
        bool ze_alloc = false;
    };
    struct FanDst {
        int rank;
        uint8_t* ptr;
    };

    Dsv41PlacementPlan plan_;
    int n_;
    EpP2pMode mode_;
    int max_M_, max_cand_, mirror_rows_;
    bool verbose_;
    bool same_device_ = false;
    bool parallel_ranks_ = env_flag_on_default_true("B70_DSV41_EPN_PARALLEL_RANKS");
    bool epn_fast_ = epn_fast_from_env();   // Wave-23G B70_DSV41_EPN_FAST
    std::vector<uint16_t> host_slot_map_;   // Wave-23G large direct-combine map (host only; no VRAM)
    EpnFastStats epn_stats_{};
    EpRankWorkerPool rank_pool_;   // n_ - 1 workers when parallel_ranks_; joined first in release()
    std::array<sycl::queue*, kMaxEpRanks> q_{};
#if defined(B70_DSV41_EP_HAS_L0)
    // Declared before the import tables: the loader must outlive every zeMemCloseIpcHandle / zeMemFree call.
    ZeDynLoader ze_loader_;
    decltype(&zeDeviceCanAccessPeer) ze_can_peer_ = nullptr;
    decltype(&zeMemGetIpcHandle) ze_get_ipc_ = nullptr;
    decltype(&zeMemOpenIpcHandle) ze_open_ipc_ = nullptr;
    decltype(&zeMemCloseIpcHandle) ze_close_ipc_ = nullptr;
    decltype(&zeMemAllocDevice) ze_alloc_ = nullptr;
    decltype(&zeMemFree) ze_free_ = nullptr;
    std::array<ze_context_handle_t, kMaxEpRanks> zctx_{};
    std::array<ze_device_handle_t, kMaxEpRanks> zdev_{};
#endif
    std::array<RankBuf, kMaxEpRanks> buf_{};
    // import_[dst][src]: src's exchange region as dst reads it (IPC import, or src's pointer on a shared context).
    std::array<std::array<uint8_t*, kMaxEpRanks>, kMaxEpRanks> import_{};
    std::array<std::array<bool, kMaxEpRanks>, kMaxEpRanks> imported_ipc_{};
    std::array<bool, kMaxEpRanks> exported_ipc_{};
    bool peer_ok_[kMaxEpRanks][kMaxEpRanks] = {};
    std::array<std::array<std::string, kMaxEpRanks>, kMaxEpRanks> edge_why_{};
    std::array<PageAlignedBuffer<uint8_t>, kMaxEpRanks> host_stage_{};
    size_t stage_bytes_ = 0;
    size_t region_bytes_ = 0, recv_bytes_ = 0;
    uint32_t tag_base_ = 0;
    std::array<EpPrimitiveStats, 4> stats_{};
    size_t off_embd_ = 0, off_streams_ = 0, off_pre_ = 0, off_x_ = 0, off_hit_ = 0, off_gather_ = 0, off_rows_ = 0,
           off_cand_ = 0;
    size_t cap_embd_ = 0, cap_streams_ = 0, cap_pre_ = 0, cap_hit_ = 0, cap_rows_ = 0, cap_cand_ = 0;
    static constexpr size_t kTagBytes = 256;
    static constexpr size_t kMaxStageBytes = size_t{16} << 20;

    sycl::queue& q(int r) const { return *q_[static_cast<size_t>(r)]; }
    uint8_t* own(int r) const { return buf_[static_cast<size_t>(r)].base; }
    const uint8_t* peer(int dst, int src) const { return import_[static_cast<size_t>(dst)][static_cast<size_t>(src)]; }
    uint8_t* stage(int r) { return host_stage_[static_cast<size_t>(r)].data(); }
    bool same_dev(int a, int b) const { return a == b || q(a).get_device() == q(b).get_device(); }
    uint32_t rank_tag(int r) const noexcept {
        return 0xE8000000u ^ ((tag_base_ + static_cast<uint32_t>(r)) * 0x9E3779B1u);
    }

    void check_rank(int r, const char* who) const {
        if (r < 0 || r >= n_)
            throw std::invalid_argument(std::string(who) + ": rank outside [0, " + std::to_string(n_) + ")");
    }
    void check_M(int M, const char* who) const {
        if (M < 1 || M > max_M_) throw std::invalid_argument(std::string(who) + ": M outside [1, max_M]");
    }
    // Same-pointer self copies are no-ops; anything else on one device must not overlap.
    void check_pair(int sr, const void* s, int dr, const void* d, size_t bytes, const char* msg) const {
        if (sr == dr && s == d) return;
        if (same_dev(sr, dr)) detail::require(!ranges_overlap_bytes(s, bytes, d, bytes), msg);
    }
    void check_fanout(int src, const uint8_t* sp, const std::vector<FanDst>& dsts, size_t bytes, const char* msg) const {
        for (size_t i = 0; i < dsts.size(); ++i) {
            check_pair(src, sp, dsts[i].rank, dsts[i].ptr, bytes, msg);
            for (size_t j = 0; j < i; ++j)
                if (same_dev(dsts[i].rank, dsts[j].rank))
                    detail::require(!ranges_overlap_bytes(dsts[i].ptr, bytes, dsts[j].ptr, bytes), msg);
        }
    }
    void account(int p, double t0, size_t bytes) {
        auto& s = stats_[static_cast<size_t>(p)];
        ++s.calls;
        s.seconds += now_s() - t0;
        s.bytes += bytes;
    }
    void log(const std::string& msg) const {
        if (verbose_) std::fprintf(stderr, "[dsv41_epn] %s\n", msg.c_str());
    }

    void layout() {
        const size_t M = static_cast<size_t>(max_M_);
        const auto al = [](size_t v) { return (v + 255u) & ~size_t(255u); };
        const size_t row = static_cast<size_t>(kEmbd) * sizeof(float);
        cap_embd_ = M * row;
        cap_streams_ = M * kStreamFloats * sizeof(float);
        cap_pre_ = M * kHcStreams * sizeof(float);
        cap_hit_ = static_cast<size_t>(kTopK) * M * row;
        cap_rows_ = static_cast<size_t>(mirror_rows_) * kCompRowHalfs * sizeof(sycl::half);
        cap_cand_ = std::max<size_t>(1, static_cast<size_t>(max_cand_)) * sizeof(int32_t);
        size_t o = kTagBytes;
        if (n_ == 1) {  // only the slot buffer the callback writes into
            off_gather_ = o;
            region_bytes_ = al(o + cap_hit_);
            return;
        }
        off_embd_ = o; o = al(o + cap_embd_);
        off_streams_ = o; o = al(o + cap_streams_);
        off_pre_ = o; o = al(o + cap_pre_);
        off_x_ = o; o = al(o + cap_embd_);
        off_hit_ = o; o = al(o + cap_hit_);
        off_gather_ = o; o = al(o + cap_hit_);
        off_rows_ = o; o = al(o + cap_rows_);
        off_cand_ = o; o = al(o + cap_cand_);
        region_bytes_ = o;
        stage_bytes_ = std::min(kMaxStageBytes, std::max({cap_embd_, cap_streams_, cap_hit_, cap_rows_, cap_cand_}));
    }

    void allocate_and_connect() {
        if (n_ == 1) {
            buf_[0].base = static_cast<uint8_t*>(sycl::malloc_device(region_bytes_, q(0)));
            if (!buf_[0].base) throw std::runtime_error("Dsv41EpComm: malloc_device failed on rank 0");
            if (verbose_) log_edges();
            return;
        }
        for (int r = 0; r < n_; ++r) host_stage_[static_cast<size_t>(r)].resize(stage_bytes_);
        bool want_ipc = false;
        for (int d = 0; d < n_; ++d) {
            for (int s = 0; s < n_; ++s) {
                if (s == d) continue;
                if (mode_ == EpP2pMode::Off) { edge_why_[d][s] = "B70_DSV41_EP_P2P=0"; continue; }
                if (q(s).get_context() == q(d).get_context()) continue;  // shared context below
                if (mode_ == EpP2pMode::Auto && q(s).get_device() == q(d).get_device()) {
                    edge_why_[d][s] = "same physical device (auto)";
                    continue;
                }
                want_ipc = true;
            }
        }
#if defined(B70_DSV41_EP_HAS_L0)
        bool ipc_api = false;
        if (want_ipc) {
            ze_can_peer_ = ze_loader_.symbol<decltype(&zeDeviceCanAccessPeer)>("zeDeviceCanAccessPeer");
            ze_get_ipc_ = ze_loader_.symbol<decltype(&zeMemGetIpcHandle)>("zeMemGetIpcHandle");
            ze_open_ipc_ = ze_loader_.symbol<decltype(&zeMemOpenIpcHandle)>("zeMemOpenIpcHandle");
            ze_close_ipc_ = ze_loader_.symbol<decltype(&zeMemCloseIpcHandle)>("zeMemCloseIpcHandle");
            ze_alloc_ = ze_loader_.symbol<decltype(&zeMemAllocDevice)>("zeMemAllocDevice");
            ze_free_ = ze_loader_.symbol<decltype(&zeMemFree)>("zeMemFree");
            ipc_api = ze_loader_ && ze_can_peer_ && ze_get_ipc_ && ze_open_ipc_ && ze_close_ipc_ && ze_alloc_ && ze_free_;
            for (int r = 0; ipc_api && r < n_; ++r) {
                if (q(r).get_backend() != sycl::backend::ext_oneapi_level_zero) { ipc_api = false; break; }
                zctx_[size_t(r)] = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q(r).get_context());
                zdev_[size_t(r)] = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q(r).get_device());
            }
            if (!ipc_api) log("Level Zero IPC unavailable; all cross-context edges staged");
        }
#else
        if (want_ipc) log("built without Level Zero headers; cross-context edges staged");
#endif
        for (int r = 0; r < n_; ++r) {
            RankBuf& b = buf_[static_cast<size_t>(r)];
#if defined(B70_DSV41_EP_HAS_L0)
            if (ipc_api) {
                ze_device_mem_alloc_desc_t desc{};
                desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
                void* p = nullptr;
                if (ze_alloc_(zctx_[size_t(r)], &desc, region_bytes_, 4096, zdev_[size_t(r)], &p) != ZE_RESULT_SUCCESS || !p)
                    throw std::runtime_error("Dsv41EpComm: zeMemAllocDevice failed on rank " + std::to_string(r));
                b.base = static_cast<uint8_t*>(p);
                b.ze_alloc = true;
                continue;
            }
#endif
            b.base = static_cast<uint8_t*>(sycl::malloc_device(region_bytes_, q(r)));
            if (!b.base) throw std::runtime_error("Dsv41EpComm: malloc_device failed on rank " + std::to_string(r));
        }
        static std::atomic<uint32_t> next_tag{1};
        tag_base_ = next_tag.fetch_add(kMaxEpRanks, std::memory_order_relaxed);
        for (int r = 0; r < n_; ++r) {
            const uint32_t tag = rank_tag(r);
            q(r).memset(own(r), 0, region_bytes_);
            q(r).memcpy(own(r), &tag, sizeof(tag));
            q(r).wait_and_throw();
        }
        for (int d = 0; d < n_; ++d) {
            for (int s = 0; s < n_; ++s) {
                import_[d][s] = (s == d) ? own(s) : nullptr;
                if (s == d || mode_ == EpP2pMode::Off) continue;
                if (q(s).get_context() == q(d).get_context()) {
                    import_[d][s] = own(s);
                    peer_ok_[d][s] = true;
                    edge_why_[d][s] = "shared context";
                }
            }
        }
#if defined(B70_DSV41_EP_HAS_L0)
        if (ipc_api) connect_ipc();
#endif
        // Verify every non-staged edge by reading the producer's tag through the reader's pointer.
        for (int d = 0; d < n_; ++d) {
            for (int s = 0; s < n_; ++s) {
                if (s == d || !peer_ok_[d][s]) continue;
                uint32_t got = 0;
                q(d).memcpy(&got, import_[d][s], sizeof(got));
                q(d).wait_and_throw();
                if (got != rank_tag(s)) {
                    peer_ok_[d][s] = false;
                    edge_why_[d][s] = "import tag mismatch";
                }
            }
        }
        if (mode_ == EpP2pMode::Require && p2p_edge_count() != edge_count()) {
            if (verbose_) log_edges();
            throw std::runtime_error("Dsv41EpComm: B70_DSV41_EP_P2P=require but " +
                                     std::to_string(edge_count() - p2p_edge_count()) + " edges are staged");
        }
        if (p2p_edge_count() != edge_count()) {
            recv_bytes_ = cap_hit_;
            for (int r = 0; r < n_; ++r) {
                auto& b = buf_[size_t(r)];
                b.recv = sycl::malloc_device<uint8_t>(recv_bytes_, q(r));
                if (!b.recv) throw std::runtime_error("Dsv41EpComm: receive allocation failed on rank " + std::to_string(r));
            }
        }
        if (verbose_) log_edges();
    }

#if defined(B70_DSV41_EP_HAS_L0)
    void connect_ipc() {
        for (int s = 0; s < n_; ++s) {
            bool needed = false;
            for (int d = 0; d < n_; ++d) needed |= d != s && !peer_ok_[d][s] && edge_why_[d][s].empty();
            if (!needed) continue;
            ze_ipc_mem_handle_t h{};
            if (ze_get_ipc_(zctx_[size_t(s)], own(s), &h) != ZE_RESULT_SUCCESS) {
                for (int d = 0; d < n_; ++d)
                    if (d != s && edge_why_[d][s].empty()) edge_why_[d][s] = "zeMemGetIpcHandle failed";
                continue;
            }
            exported_ipc_[static_cast<size_t>(s)] = true;
            for (int d = 0; d < n_; ++d) {
                if (d == s || peer_ok_[d][s] || !edge_why_[d][s].empty()) continue;
                ze_bool_t can = 0;
                if (ze_can_peer_(zdev_[size_t(d)], zdev_[size_t(s)], &can) != ZE_RESULT_SUCCESS || !can) {
                    edge_why_[d][s] = "zeDeviceCanAccessPeer=0";
                    continue;
                }
                void* mapped = nullptr;
                if (ze_open_ipc_(zctx_[size_t(d)], zdev_[size_t(d)], h, 0, &mapped) != ZE_RESULT_SUCCESS || !mapped) {
                    edge_why_[d][s] = "zeMemOpenIpcHandle failed";
                    continue;
                }
                if (static_cast<uint8_t*>(mapped) == own(d)) {
                    (void)ze_close_ipc_(zctx_[size_t(d)], mapped);
                    edge_why_[d][s] = "IPC import aliased local buffer";
                    continue;
                }
                import_[d][s] = static_cast<uint8_t*>(mapped);
                imported_ipc_[d][s] = true;
                peer_ok_[d][s] = true;
                edge_why_[d][s] = "ipc";
            }
        }
    }
#endif

    void release() noexcept {
        rank_pool_.stop();   // Wave-22V: no worker may hold a queue while queues and IPC handles are released
        for (int r = 0; r < n_ && r < kMaxEpRanks; ++r) {
            if (q_[static_cast<size_t>(r)]) {
                try { q(r).wait_and_throw(); } catch (...) {}
            }
        }
        for (int d = 0; d < kMaxEpRanks; ++d) {
            for (int s = 0; s < kMaxEpRanks; ++s) {
#if defined(B70_DSV41_EP_HAS_L0)
                if (imported_ipc_[d][s] && import_[d][s] && ze_close_ipc_) (void)ze_close_ipc_(zctx_[size_t(d)], import_[d][s]);
#endif
                imported_ipc_[d][s] = false;
                import_[d][s] = nullptr;
                peer_ok_[d][s] = false;
            }
        }
        for (int r = 0; r < kMaxEpRanks; ++r) {
            RankBuf& b = buf_[static_cast<size_t>(r)];
            if (b.recv) {
                try { sycl::free(b.recv, q(r)); } catch (...) {}
                b.recv = nullptr;
            }
            if (!b.base) {
                exported_ipc_[static_cast<size_t>(r)] = false;
                continue;
            }
#if defined(B70_DSV41_EP_HAS_L0)
            if (b.ze_alloc) {
                // Clear the tag first so a stale importer-cache mapping can never pass a later tag check.
                try {
                    q(r).memset(b.base, 0, sizeof(uint32_t));
                    q(r).wait_and_throw();
                } catch (...) {}
                if (ze_free_) (void)ze_free_(zctx_[size_t(r)], b.base);
#if defined(__linux__)
                // As in Dsv41Ep6Comm::release: park the retired dma-buf FD slot (capped at 128 per process).
                if (exported_ipc_[static_cast<size_t>(r)]) {
                    static std::atomic<int> parked_ipc_fds{0};
                    if (parked_ipc_fds.fetch_add(1, std::memory_order_relaxed) < 128)
                        (void)::open("/dev/null", O_RDONLY | O_CLOEXEC);
                    else
                        parked_ipc_fds.fetch_sub(1, std::memory_order_relaxed);
                }
#endif
                exported_ipc_[static_cast<size_t>(r)] = false;
                b.base = nullptr;
                b.ze_alloc = false;
                continue;
            }
#endif
            exported_ipc_[static_cast<size_t>(r)] = false;
            try { sycl::free(b.base, q(r)); } catch (...) {}
            b.base = nullptr;
        }
        for (auto& h : host_stage_) h.reset();
    }

    // Pageable host bounce: D2H wait, H2D wait, chunk by chunk.
    void copy_staged(int src, int dst, const uint8_t* s, uint8_t* d, size_t bytes) {
        uint8_t* h = stage(src);
        for (size_t off = 0; off < bytes; off += stage_bytes_) {
            const size_t n = std::min(stage_bytes_, bytes - off);
            q(src).memcpy(h, s + off, n);
            q(src).wait_and_throw();
            q(dst).memcpy(d + off, h, n);
            q(dst).wait_and_throw();
        }
    }

    // One source to several ranks. Local destinations: same pointer -> nothing, else one device copy. P2P
    // readers pull each region-sized chunk from the producer's export (producer-ready / reader-done waits);
    // staged readers share one D2H per staging chunk.
    void fanout(int src, const uint8_t* sp, const std::vector<FanDst>& dsts, size_t bytes, size_t region_off,
                size_t region_cap) {
        if (!bytes || dsts.empty()) return;
        bool local = false, p2p = false, staged = false;
        for (const auto& d : dsts) {
            if (d.rank == src) {
                if (d.ptr != sp) {
                    q(src).memcpy(d.ptr, sp, bytes);
                    local = true;
                }
            } else {
                (peer_ok_[d.rank][src] ? p2p : staged) = true;
            }
        }
        if (local) q(src).wait_and_throw();
        // Wave-22V: every reader's pull (or H2D) of a chunk is enqueued first and all of them are waited after,
        // so the readers' copies run concurrently. The export region / host stage is reused only after all waits.
        if (p2p) {
            for (size_t off = 0; off < bytes; off += region_cap) {
                const size_t n = std::min(region_cap, bytes - off);
                q(src).memcpy(own(src) + region_off, sp + off, n);
                q(src).wait_and_throw();
                for (const auto& d : dsts)
                    if (d.rank != src && peer_ok_[d.rank][src])
                        q(d.rank).memcpy(d.ptr + off, peer(d.rank, src) + region_off, n);
                for (const auto& d : dsts)
                    if (d.rank != src && peer_ok_[d.rank][src]) q(d.rank).wait_and_throw();
            }
        }
        if (staged) {
            if (!p2p && !local) q(src).wait_and_throw();   // NEO 26.44: drain producer before first staged D2H readback
            uint8_t* h = stage(src);
            for (size_t off = 0; off < bytes; off += stage_bytes_) {
                const size_t n = std::min(stage_bytes_, bytes - off);
                q(src).memcpy(h, sp + off, n);
                q(src).wait_and_throw();
                for (const auto& d : dsts)
                    if (d.rank != src && !peer_ok_[d.rank][src]) q(d.rank).memcpy(d.ptr + off, h, n);
                for (const auto& d : dsts)
                    if (d.rank != src && !peer_ok_[d.rank][src]) q(d.rank).wait_and_throw();
            }
        }
    }

    void copy_edge(int src, int dst, const void* s, void* d, size_t bytes, size_t region_off, size_t region_cap) {
        fanout(src, static_cast<const uint8_t*>(s), {FanDst{dst, static_cast<uint8_t*>(d)}}, bytes, region_off,
               region_cap);
    }

    template <int TopK, class Fn, class OwnerFn>
    EpNRoutePlan exchange_impl(int owner, int M, const float* x, const int32_t* ids, const float* w, Fn& run_local,
                               const float* shexp, float* out, OwnerFn& on_owner_after_fanout, bool allow_parallel) {
        static_assert(TopK == kTopK || TopK == kDsparkTopK);
        const char* name = TopK == kTopK ? "exchange_moe" : "exchange_dspark";
        check_rank(owner, name);
        check_M(M, name);
        detail::require(x && out && ids && w, "Dsv41EpComm exchange: null pointer");
        const size_t row = static_cast<size_t>(kEmbd) * sizeof(float);
        const size_t nb = static_cast<size_t>(M) * row;
        detail::require(!ranges_overlap_bytes(out, nb, x, nb) && !ranges_overlap_bytes(out, nb, shexp, shexp ? nb : 0),
                        "Dsv41EpComm exchange: output overlaps norm_x or shexp");
        EpNRoutePlan plan = build_epn_route_plan(plan_, ids, w, M, TopK == kDsparkTopK);
        const size_t slots = static_cast<size_t>(M) * TopK;
        const double t0 = now_s();
        auto& qo = q(owner);
        uint8_t* gather = own(owner) + off_gather_;  // [M, TopK, 5120] slot-major per token
        const auto active = [&](int r) { return !plan.rank_hits[size_t(r)].empty(); };
        bool direct = false;  // Wave-23G: the combine already ran from the ranks' hit exports
        try {
            if (n_ == 1) {
                // A single rank's hits are every slot in (token, slot) order: hit j IS slot j.
                const auto& hits = plan.rank_hits[0];
                detail::require(hits.size() == slots, "Dsv41EpComm exchange: single-rank plan lost a slot");
                on_owner_after_fanout();
                run_local(0, hits.data(), static_cast<int>(hits.size()), x, reinterpret_cast<float*>(gather));
            } else {
                std::array<int, kMaxEpRanks> peers{};
                int n_peers = 0;
                for (int r = 0; r < n_; ++r)
                    if (r != owner && active(r)) peers[size_t(n_peers++)] = r;
                // Wave-23G fast fanout: one producer export (owner copy + wait), then every active peer's P2P pull
                // is enqueued on its in-order q(r) without a wait, before any rank work. Each peer's routed experts
                // queue behind its own pull, so all pulls run concurrently with the owner's shared/routed work and
                // the peers' host-side prep. q(r) is touched here before rank_pool_.run hands rank r to its worker
                // (request publication orders the two). The export region is reused only after the q(r) drains below.
                bool fast_x = epn_fast_ && nb <= cap_embd_;
                for (int i = 0; fast_x && i < n_peers; ++i) fast_x = peer_ok_[peers[size_t(i)]][owner];
                if (n_peers > 0) ++(fast_x ? epn_stats_.fast_x : epn_stats_.fanout_x);
                if (fast_x) {
                    if (n_peers > 0) {
                        qo.memcpy(own(owner) + off_x_, x, nb);
                        qo.wait_and_throw();
                        for (int i = 0; i < n_peers; ++i) {
                            const int r = peers[size_t(i)];
                            q(r).memcpy(own(r) + off_x_, peer(r, owner) + off_x_, nb);
                        }
                    }
                } else {
                    std::vector<FanDst> xd;
                    for (int r = 0; r < n_; ++r)
                        if (r != owner && active(r)) xd.push_back({r, own(r) + off_x_});
                    fanout(owner, reinterpret_cast<const uint8_t*>(x), xd, nb, off_x_, cap_embd_);
                }
                const auto run_rank = [&](int r) {
                    const auto& hits = plan.rank_hits[size_t(r)];
                    const float* xr = r == owner ? x : reinterpret_cast<const float*>(own(r) + off_x_);
                    run_local(r, hits.data(), static_cast<int>(hits.size()), xr,
                              reinterpret_cast<float*>(own(r) + off_hit_));
                };
                const auto owner_work = [&] {
                    on_owner_after_fanout();
                    if (active(owner)) run_rank(owner);
                };
                if (allow_parallel && n_peers > 0 && parallel_ranks_enabled() && n_peers <= rank_pool_.size()) {
                    // Peers on the persistent workers, the owner's shared + routed work here: q(owner) stays on
                    // this thread, q(r) on rank r's worker. The pool rethrows after every rank returned.
                    const detail::ThreadModes modes{};
                    auto peer_work = [&](int r) {
                        const detail::ThreadModeScope scope(modes);
                        run_rank(r);
                    };
                    rank_pool_.run(peers.data(), n_peers, peer_work, owner_work);
                } else {
                    owner_work();
                    for (int i = 0; i < n_peers; ++i) run_rank(peers[size_t(i)]);
                }
                for (int r = 0; r < n_; ++r)
                    if (active(r)) q(r).wait_and_throw();
                // Wave-23G direct P2P combine: the owner reads each active rank's hit rows in place (own export or
                // IPC import) in the same left-to-right slot order as the gather + combine below, so the result is
                // the same bits with no gather copies. The hit regions are immutable until the final qo drain.
                direct = epn_fast_ && epn_direct_combine_ok(plan, n_, owner, peer_ok_[owner]);
                if (direct) {
                    const float* ptrs[kEpRanks]{};
                    for (int r = 0; r < n_; ++r)
                        if (active(r))
                            ptrs[r] = reinterpret_cast<const float*>((r == owner ? own(owner) : peer(owner, r)) +
                                                                     off_hit_);
                    ++(epn_direct_inline_map(slots) ? epn_stats_.direct_inline : epn_stats_.direct_map);
                    if (epn_direct_inline_map(slots)) {
                        const EpDirectSlotMap96 slot_map = build_direct_slot_map96<TopK>(plan, slots);
                        launch_direct_combine<TopK, false>(qo, ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5],
                                                           shexp, out, slot_map, M, kEmbd);
                    } else {
                        if (host_slot_map_.size() < slots) host_slot_map_.resize(slots);
                        build_direct_slot_map<TopK>(plan, slots, host_slot_map_.data());
                        // NEO 26.44: enter the pageable H2D with qo drained (a hitless owner may still run its shared
                        // expert) and finish it before host_slot_map_ is reused. The idle gather region holds the map.
                        if (!active(owner)) qo.wait_and_throw();
                        auto* d_map = reinterpret_cast<uint16_t*>(gather);
                        qo.memcpy(d_map, host_slot_map_.data(), slots * sizeof(uint16_t));
                        qo.wait_and_throw();
                        launch_direct_combine_ptr<TopK, false>(qo, ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4],
                                                               ptrs[5], shexp, out, d_map, host_slot_map_.data(), M,
                                                               kEmbd, max_M_);
                    }
                } else {
                    ++epn_stats_.gather;
                    if (plan.total_hits() < slots) qo.memset(gather, 0, slots * row);
                    // Direct P2P and local sources are enqueued on the in-order owner queue without intermediate
                    // waits; only a staged source drains qo before the next one reuses buf_[owner].recv.
                    for (int r = 0; r < n_; ++r) {
                        if (!active(r)) continue;
                        const auto& hits = plan.rank_hits[size_t(r)];
                        const uint8_t* src = own(owner) + off_hit_;
                        const bool staged_src = r != owner && !peer_ok_[owner][r];
                        if (r != owner && peer_ok_[owner][r]) {
                            src = peer(owner, r) + off_hit_;
                        } else if (staged_src) {
                            uint8_t* recv = buf_[size_t(owner)].recv;
                            copy_staged(r, owner, own(r) + off_hit_, recv, hits.size() * row);
                            src = recv;
                        }
                        visit_ep6_gather_copies(hits, true, [&](size_t j, size_t slot, size_t count) {
                            qo.memcpy(gather + slot * row, src + j * row, count * row);
                        }, TopK);
                        if (staged_src) qo.wait_and_throw();
                    }
                }
            }
            if (!direct) {
                const auto* slot_rows = reinterpret_cast<const float*>(gather);
                if constexpr (TopK == kDsparkTopK)
                    launch_dspark_ep6_combine(qo, slot_rows, shexp, out, M);
                else
                    launch_ep6_combine(qo, slot_rows, shexp, out, M);
            }
            qo.wait_and_throw();
        } catch (...) {
            for (int r = 0; r < n_; ++r) {
                try { q(r).wait_and_throw(); } catch (...) {}
            }
            throw;
        }
        account(kExchange, t0, plan.total_hits() * row);
        return plan;
    }
};

#endif  // B70_SHARED_HOST_ONLY

}  // namespace b70::dsv41_ep
