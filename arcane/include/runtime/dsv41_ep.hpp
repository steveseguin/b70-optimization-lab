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
//
// Transport (B70_DSV41_EP_P2P):
//   auto (default) Level Zero IPC peer reads on directed edges between distinct physical devices where
//                  zeDeviceCanAccessPeer + zeMemOpenIpcHandle + an import tag readback succeed; staged elsewhere.
//   1              try IPC on every cross-context edge (also same physical device), fall back edge by edge.
//   0              pageable host staging everywhere.
//   B70_DSV41_EP_GATHER_RUNS=0 restores one owner gather copy per hit.
//   B70_DSV41_CAND_SHARE=0 restores independent candidate exports for the two mirrors.
//   B70_DSV41_EP_OVERLAP=0 restores waited dispatch and per-rank gather fences.
//   B70_DSV41_EP_PREPACK_META=0 prepares peer metadata after the phase and activation waits.
//   B70_DSV41_EP_EARLY_SLOTMAP=0 uploads large direct slot maps after the experts.
//   B70_DSV41_EP_PARALLEL_PULL=0 pairs each pull with its local expert submission.
//   B70_DSV41_EP_BCS=1 opts into copy-only engines on all 30 verified IPC edges.
//   Suffixes _HANDOFF, _PULL and _MIRROR independently disable paths with 0.
//   B70_DSV41_EP_PREFILL_PEER_FIRST=0 disables peer-first prepared dispatch at M >= 128
//   unless B70_DSV41_EP_PEER_FIRST=1 explicitly requests it at every M.
//   B70_DSV41_EP_VEC4_COMBINE=0 forces scalar loads in the device slot-table combine.
//   B70_DSV41_EP_LARGE_DIRECT_COMBINE=0 restores the gather above 96 slots.
//   Queues sharing one SYCL context (the --single-card 6-queue test) use direct device copies unless mode 0.
//   Pull model: the producer stages into its OWN exported exchange region (dedicated zeMemAllocDevice BO, so
//   exporting never exports a SYCL USM pool), waits (producer-ready), then the reader copies from its IPC import
//   and waits (reader-done) before the phase is reused.
//
// Memory rules: host staging is ordinary 4096-byte aligned pageable RAM (b70::PageAlignedBuffer) only. ZERO
// sycl::malloc_host, ZERO mlock. Every pageable copy is followed by its own wait (NEO 26.44 event-chained
// pageable copies can hang). IPC export handles are never put, and since zeMemFree closes NEO's internal
// dma-buf FD without evicting NEO's FD-keyed importer cache, release() parks retired FD slots on /dev/null
// (capped at 128 FDs/process) while allocate_and_connect() verifies a per-instance monotonic atomic tag.

#include "platform.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifndef B70_SHARED_HOST_ONLY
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

#include "dsv41_ep_bcs_pipe.hpp"

namespace b70::dsv41_ep {

// =====================================================================================================
// Part A — host-only core
// =====================================================================================================
inline constexpr int kEpRanks = 6;
static_assert(kEpRanks == bcs::pipe_ranks);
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

template <class Queue>
void read_ep6_router_packet(Queue& q, const std::byte* device, std::byte* pageable,
                            int32_t* ids, float* weights, size_t slots) {
    if constexpr (requires { q.is_in_order(); }) {
        if (!q.is_in_order()) throw std::invalid_argument("read_ep6_router_packet: queue must be in-order");
    }
    if (!slots || slots > SIZE_MAX / (sizeof(int32_t) + sizeof(float)) ||
        !device || !pageable || !ids || !weights)
        throw std::invalid_argument("read_ep6_router_packet: invalid slot count or null pointer");
    const size_t ids_bytes = ep6_router_id_bytes(slots);
    const size_t w_bytes = slots * sizeof(float);
    const size_t packet_bytes = ids_bytes + w_bytes;
    if (ranges_overlap_bytes(pageable, packet_bytes, ids, ids_bytes) ||
        ranges_overlap_bytes(pageable, packet_bytes, weights, w_bytes) ||
        ranges_overlap_bytes(ids, ids_bytes, weights, w_bytes))
        throw std::invalid_argument("read_ep6_router_packet: overlapping host destination buffers");
    q.memcpy(pageable, device, packet_bytes);
    q.wait_and_throw();
    std::memcpy(ids, pageable, ids_bytes);
    std::memcpy(weights, pageable + ids_bytes, w_bytes);
}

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

// expert_ids / weights are [M, kTopK] row-major. Hits keep (m, k) iteration order inside each rank, so
// duplicate experts and several hits of one token on one rank are preserved as separate slots.
inline Ep6RoutePlan build_ep6_route_plan(const int32_t* expert_ids, const float* weights, int M,
                                         const Ep6BlockPlacement* place = nullptr) {
    if (M < 1) throw std::invalid_argument("build_ep6_route_plan: M must be >= 1");
    if (!expert_ids || !weights) throw std::invalid_argument("build_ep6_route_plan: null ids or weights");
    Ep6RoutePlan plan;
    plan.M = M;
    // Estimate prefill skew from a small prefix instead of a full counting
    // pass. Reserve with 50% headroom, capped at the entire batch per rank.
    // This is only a capacity hint. The ordered loop validates every ID and
    // grows any underestimated rank, including ranks absent from the prefix.
    if (M >= 128) {
        constexpr size_t sample = 16 * kTopK;
        std::array<size_t, kEpRanks> counts{};
        for (size_t i = 0; i < sample; ++i) {
            const int32_t id = expert_ids[i];
            if (id < 0 || id >= kTotalExperts) break;
            ++counts[place ? place->rank_of[id] : id / kExpertsPerRank];
        }
        const size_t slots = size_t(M) * kTopK;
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
            const int rank = place ? place->rank_of[id] : id / kExpertsPerRank;
            const int local = place ? place->local_of[id] : id % kExpertsPerRank;
            plan.rank_hits[static_cast<size_t>(rank)].push_back(EpRankHit{m, k, local, weights[i]});
        }
    }
    return plan;
}

inline Ep6RoutePlan build_dspark_ep6_route_plan(const int32_t* expert_ids, const float* weights, int M) {
    if (M < 1 || !expert_ids || !weights)
        throw std::invalid_argument("build_dspark_ep6_route_plan: null input or empty shape");
    Ep6RoutePlan plan;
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
    return plan;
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

enum class EpP2pMode { Auto, On, Off };

inline EpP2pMode parse_ep_p2p_mode(const char* v) {
    if (!v || !*v || std::strcmp(v, "auto") == 0) return EpP2pMode::Auto;
    if (std::strcmp(v, "1") == 0) return EpP2pMode::On;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0) return EpP2pMode::Off;
    throw std::invalid_argument(std::string("B70_DSV41_EP_P2P must be auto, 1, 0 or off (got '") + v + "')");
}

inline EpP2pMode ep_p2p_mode_from_env() { return parse_ep_p2p_mode(std::getenv("B70_DSV41_EP_P2P")); }

inline const char* ep_p2p_mode_name(EpP2pMode m) noexcept {
    return m == EpP2pMode::Auto ? "auto" : m == EpP2pMode::On ? "1" : "0";
}

// Pure-scalar bit-packed slot table (zero C arrays -> private_size == 0) holding up to 96
// (rank, hit_idx) entries encoded as (rank & 7u) | (hit_idx << 3).
inline constexpr int kDirectCombineMaxSlots = 96;
inline constexpr int kGpuRouteMaxSlots = 36;

// The low three bits select a rank. The remaining 13 bits address hits 0..8191.
inline bool ep6_direct_hits_readable(const Ep6RoutePlan& plan, int owner, const bool* peer_ok) noexcept {
    for (int r = 0; r < kEpRanks; ++r) {
        const size_t n = plan.rank_hits[r].size();
        if (n > 8192 || (r != owner && n && !peer_ok[r])) return false;
    }
    return true;
}

// Both the inline map and the large pageable map use the same rank-local hit order.
// ep6_direct_hits_readable bounds the hit index to 13 bits before packing.
template <int TopK, class Set>
inline void pack_ep6_direct_slots(const Ep6RoutePlan& plan, Set set) {
    static_assert(TopK == kTopK || TopK == kDsparkTopK);
    for (int r = 0; r < kEpRanks; ++r) {
        const auto& hits = plan.rank_hits[r];
        for (size_t j = 0; j < hits.size(); ++j) {
            const int slot = hits[j].token_idx * TopK + hits[j].slot_idx;
            set(slot, uint16_t((uint16_t(r) & 7u) | (uint16_t(j) << 3)));
        }
    }
}

namespace detail {
// Diagnostic gathers need only token/slot coordinates. Host routing appends
// hits in slot order, so replaying the large map recovers their rank-local order.
inline Ep6RoutePlan ep6_gather_plan_from_slots(const uint16_t* map, int M, int top_k) {
    Ep6RoutePlan plan;
    plan.M = M;
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < top_k; ++k) {
            const uint16_t e = map[size_t(m) * top_k + k];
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
                                 int D, size_t bytes, bool allow_vec4) {
    std::array<size_t, kEpRanks> rows{};
    for (size_t s = 0; s < slots; ++s) {
        const uint16_t e = map[s];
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
            ranges_overlap_bytes(ptrs[r], span, device_map, slots * sizeof(uint16_t)))
            throw std::invalid_argument("EP6 pointer combine: missing or overlapping active rank buffer");
        vec4 &= aligned16(ptrs[r]);
    }
    return vec4;
}
}  // namespace detail

struct EpDirectSlotMap96 {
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
    using WireValue = std::conditional_t<Vec4, sycl::vec<Wire, 4>, Wire>;
    const WireValue v = reinterpret_cast<const WireValue*>(p)[i];
    if constexpr (std::is_same_v<Wire, float>) return v;
    else if constexpr (Vec4) return v.template convert<float>();
    else return static_cast<float>(v);
}
}  // namespace detail

// Direct P2P EP6 combine: reads pre-weighted hit rows straight from each rank's IPC import/local
// hit buffer and reduces in exact left-to-right FP32 order, eliminating owner-queue gather memcpys.
template <int TopK, bool HasShexp, bool Vec4, bool HalfWire = false>
struct Dsv41EpDirectCombineKernel {
    using Wire = detail::EpWire<HalfWire>;
    const Wire *p0, *p1, *p2, *p3, *p4, *p5;
    const float* shexp;
    float* out;
    EpDirectSlotMap96 slot_map;
    size_t n_items;
    int D;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        using Value = std::conditional_t<Vec4, sycl::float4, float>;
        const size_t i = it.get_global_id(0);
        if (i >= n_items) return;
        const size_t stride = Vec4 ? size_t(D >> 2) : size_t(D);
        const size_t m = i / stride, d = i - m * stride;
        const size_t base = m * TopK;
        const auto load = [&](size_t slot_idx) -> Value {
            const uint16_t e = slot_map.get(static_cast<int>(slot_idx));
            const int r = int(e & 7u);
            const Wire* pr = r == 0 ? p0 : r == 1 ? p1 : r == 2 ? p2 : r == 3 ? p3 : r == 4 ? p4 : p5;
            return detail::load_ep_hit<Vec4>(pr, size_t(e >> 3) * stride + d);
        };
        Value acc = load(base);
        #pragma unroll
        for (int k = 1; k < TopK; ++k) acc = acc + load(base + k);
        if constexpr (HasShexp) acc = acc + reinterpret_cast<const Value*>(shexp)[i];
        else acc = acc + Value(0.0f);
        reinterpret_cast<Value*>(out)[i] = acc;
    }
};

template <int TopK, bool HalfWire = false>
inline sycl::event launch_direct_combine(
    sycl::queue& q, const detail::EpWire<HalfWire>* p0, const detail::EpWire<HalfWire>* p1,
    const detail::EpWire<HalfWire>* p2, const detail::EpWire<HalfWire>* p3,
    const detail::EpWire<HalfWire>* p4, const detail::EpWire<HalfWire>* p5, const float* shexp,
    float* out, const EpDirectSlotMap96& slot_map, int M, int D) {
    static_assert(TopK == kTopK || TopK == kDsparkTopK);
    detail::require(q.is_in_order(), "EP6 direct combine: queue must be in-order");
    detail::require(M >= 1 && M <= kDirectCombineMaxSlots / TopK && D >= 1 && out,
                    "EP6 direct combine: invalid shape or null out");
    const size_t total = checked_mul(static_cast<size_t>(M), static_cast<size_t>(D), "EP6 direct combine overflow");
    const size_t bytes = checked_mul(total, sizeof(float), "EP6 direct combine byte overflow");
    detail::require(!ranges_overlap_bytes(shexp, shexp ? bytes : 0, out, bytes),
                    "EP6 direct combine: shexp overlaps out");
    const detail::EpWire<HalfWire>* rank_ptrs[kEpRanks] = {p0, p1, p2, p3, p4, p5};
    auto aligned16 = [](const void* p) noexcept { return !p || (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    bool vec4 = (D % 4 == 0) && aligned16(shexp) && aligned16(out);
    const int n_slots = M * TopK;
    for (int s = 0; s < n_slots; ++s) {
        const uint16_t e = slot_map.get(s);
        const int r = int(e & 7u);
        detail::require(r >= 0 && r < kEpRanks, "EP6 direct combine: rank outside [0, 6)");
        const auto* pr = rank_ptrs[r];
        const size_t h = size_t(e >> 3);
        detail::require(pr != nullptr, "EP6 direct combine: null active rank pointer");
        // Verify the referenced row (at least through h+1 rows) does not overlap out.
        const size_t row_bytes = checked_mul(static_cast<size_t>(D), sizeof(*pr), "EP6 direct combine row overflow");
        const size_t need_bytes = checked_mul(h + 1, row_bytes, "EP6 direct combine span overflow");
        detail::require(!ranges_overlap_bytes(pr, need_bytes, out, bytes),
                        "EP6 direct combine: active rank buffer overlaps out");
        vec4 &= (reinterpret_cast<uintptr_t>(pr) & (4 * sizeof(*pr) - 1)) == 0;
    }
    const size_t n_items = vec4 ? (total >> 2) : total;
    constexpr size_t wg = 256;
    detail::require(n_items <= SIZE_MAX - (wg - 1), "EP6 direct combine: grid overflow");
    const sycl::nd_range<1> range{sycl::range<1>{(n_items + wg - 1) / wg * wg}, sycl::range<1>{wg}};
    auto launch = [&]<bool HasShexp, bool Vec4>() -> sycl::event {
        return q.parallel_for(range, Dsv41EpDirectCombineKernel<TopK, HasShexp, Vec4, HalfWire>{
            p0, p1, p2, p3, p4, p5, shexp, out, slot_map, n_items, D});
    };
    if (shexp && vec4) return launch.template operator()<true, true>();
    else if (shexp) return launch.template operator()<true, false>();
    else if (vec4) return launch.template operator()<false, true>();
    else return launch.template operator()<false, false>();
}

// Full chunks use the idle gather region for a device slot table. Keep the inline
// map kernel above independent so decode and verify never need an upload.
template <int TopK, bool HasShexp, bool Vec4, bool HalfWire = false>
struct Dsv41EpDirectCombinePtrKernel {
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
        using Value = std::conditional_t<Vec4, sycl::float4, float>;
        const size_t i = it.get_global_id(0);
        if (i >= n_items) return;
        const size_t stride = Vec4 ? size_t(D >> 2) : size_t(D);
        const size_t m = i / stride, d = i - m * stride;
        const size_t base = m * TopK;
        const auto load = [&](size_t slot_idx) -> Value {
            const uint16_t e = slot_map[slot_idx];
            const int r = int(e & 7u);
            const Wire* pr = r == 0 ? p0 : r == 1 ? p1 : r == 2 ? p2 : r == 3 ? p3 : r == 4 ? p4 : p5;
            return detail::load_ep_hit<Vec4>(pr, size_t(e >> 3) * stride + d);
        };
        Value acc = load(base);
        #pragma unroll
        for (int k = 1; k < TopK; ++k) acc = acc + load(base + k);
        if constexpr (HasShexp) acc = acc + reinterpret_cast<const Value*>(shexp)[i];
        else acc = acc + Value(0.0f);
        reinterpret_cast<Value*>(out)[i] = acc;
    }
};

template <int TopK, bool HalfWire = false>
inline sycl::event launch_direct_combine_ptr(
    sycl::queue& q, const detail::EpWire<HalfWire>* p0, const detail::EpWire<HalfWire>* p1,
    const detail::EpWire<HalfWire>* p2, const detail::EpWire<HalfWire>* p3,
    const detail::EpWire<HalfWire>* p4, const detail::EpWire<HalfWire>* p5, const float* shexp,
    float* out, const uint16_t* d_slot_map, const uint16_t* host_slot_map,
    int M, int D, int max_M, bool allow_vec4 = env_flag_on_default_true("B70_DSV41_EP_VEC4_COMBINE")) {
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
    const bool vec4 = detail::check_ep6_ptr_inputs(rank_ptrs, host_slot_map, slots, d_slot_map,
                                                   shexp, out, D, bytes, allow_vec4);
    const size_t n_items = bytes / sizeof(float) / (vec4 ? 4 : 1);
    constexpr size_t wg = 256;
    detail::require(n_items <= SIZE_MAX - (wg - 1), "EP6 pointer combine: grid overflow");
    const sycl::nd_range<1> range{sycl::range<1>{(n_items + wg - 1) / wg * wg}, sycl::range<1>{wg}};
    auto launch = [&]<bool HasShexp, bool Vec4>() -> sycl::event {
        return q.parallel_for(range, Dsv41EpDirectCombinePtrKernel<TopK, HasShexp, Vec4, HalfWire>{
            p0, p1, p2, p3, p4, p5, shexp, out, d_slot_map, n_items, D});
    };
    if (shexp && vec4) return launch.template operator()<true, true>();
    if (shexp) return launch.template operator()<true, false>();
    if (vec4) return launch.template operator()<false, true>();
    return launch.template operator()<false, false>();
}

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
            const auto* src4 = reinterpret_cast<const sycl::float4*>(owner_norm_x_src);
            auto* dst4 = reinterpret_cast<sycl::float4*>(own_norm_x_dst);
            for (size_t i = static_cast<size_t>(tid); i < n4; i += kBuildWg) dst4[i] = src4[i];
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
            const auto* src4 = reinterpret_cast<const sycl::float4*>(peer_owner_norm_x + first_elem);
            auto* dst4 = reinterpret_cast<sycl::float4*>(own_norm_x + first_elem);
            for (size_t i = static_cast<size_t>(tid); i < n4; i += kBuildWg) dst4[i] = src4[i];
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
                return reinterpret_cast<const sycl::float4*>(pr)[h * st + d];
            };
            sycl::float4 acc = load4(base);
            #pragma unroll
            for (int k = 1; k < TopK; ++k) acc = acc + load4(base + k);
            if constexpr (HasShexp) acc = acc + reinterpret_cast<const sycl::float4*>(shexp)[i];
            else acc = acc + sycl::float4(0.0f);
            reinterpret_cast<sycl::float4*>(out)[i] = acc;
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
        const auto v = *reinterpret_cast<const sycl::float4*>(x + idx);
        sycl::vec<sycl::half, 4> h;
        h[0] = static_cast<sycl::half>(sycl::fmin(sycl::fmax(v[0], -65504.0f), 65504.0f));
        h[1] = static_cast<sycl::half>(sycl::fmin(sycl::fmax(v[1], -65504.0f), 65504.0f));
        h[2] = static_cast<sycl::half>(sycl::fmin(sycl::fmax(v[2], -65504.0f), 65504.0f));
        h[3] = static_cast<sycl::half>(sycl::fmin(sycl::fmax(v[3], -65504.0f), 65504.0f));
        *reinterpret_cast<sycl::vec<sycl::half, 4>*>(x_hf + idx) = h;
    }
};

}  // namespace gpu_route_detail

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
            q_[static_cast<size_t>(r)] = q;
        }
        same_device_ = true;
        for (int r = 1; r < kEpRanks; ++r) same_device_ &= q(r).get_device() == q(0).get_device();
        layout();
        try {
            allocate_and_connect();
#if defined(B70_DSV41_EP_BCS_L0)
            if (bcs_config_.enabled() &&
                !bcs_pipe_.init(true, same_device_, p2p_edge_count(), ze_loader_, q_) && verbose_)
                std::fprintf(stderr, "[dsv41_ep] BCS unavailable, using SYCL transport\n");
#endif
        } catch (...) {
            release();
            throw;
        }
    }

    Dsv41Ep6Comm(const Dsv41Ep6Comm&) = delete;
    Dsv41Ep6Comm& operator=(const Dsv41Ep6Comm&) = delete;
    ~Dsv41Ep6Comm() { release(); }

    sycl::queue& queue(int r) const { return q(r); }
    bool overlap_enabled() const noexcept { return overlap_; }
    bool bcs_pipe_active() const noexcept { return bcs_pipe_.ready(); }
    bool bcs_handoff_active() const noexcept { return bcs_pipe_active() && bcs_config_.handoff; }
    bool bcs_pull_active() const noexcept { return bcs_pipe_active() && bcs_config_.pull; }
    bool bcs_mirror_active() const noexcept { return bcs_pipe_active() && bcs_config_.mirror; }
    bool prepack_meta_enabled() const noexcept { return prepack_meta_; }
    bool early_slotmap_enabled() const noexcept { return early_slotmap_; }
    // Borrowed only while on_owner_ready submits work on the in-order owner queue.
    const sycl::half* active_owner_x_hf() const noexcept { return active_owner_x_hf_; }
    bool parallel_pull_enabled() const noexcept { return parallel_pull_; }
    bool prefill_peer_first_enabled() const noexcept { return prefill_peer_first_; }
    bool vec4_combine_enabled() const noexcept { return vec4_combine_; }
    bool large_direct_combine_enabled() const noexcept { return large_direct_combine_; }
    bool direct_combine_enabled() const noexcept { return direct_combine_; }
    bool async_combine_enabled() const noexcept { return async_combine_; }
    bool preexport_x_enabled() const noexcept { return preexport_x_; }
    bool preexport_half_enabled() const noexcept { return preexport_half_; }
    // Exchanges that consumed an FP16 pre-export instead of packing x again.
    uint64_t preexport_half_consumed() const noexcept { return preexport_half_consumed_; }
    bool profile_ep_enabled() const noexcept { return profile_ep_; }
    bool gpu_route_enabled() const noexcept { return gpu_route_; }
    bool target_gpu_route_enabled() const noexcept { return target_gpu_route_; }
    bool draft_gpu_route_enabled() const noexcept { return draft_gpu_route_; }
    bool gpu_mailbox_ready() const noexcept { return gpu_mailbox_supported_; }
    bool same_device() const noexcept { return same_device_; }
    EpP2pMode mode() const noexcept { return mode_; }
    bool edge_p2p(int src, int dst) const noexcept { return peer_ok_[dst][src]; }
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

    // 2. Owner change: four FP32 HC streams [M, 20480] plus lagged pre-mix weights [M, 4] (pre is optional).
    void handoff_owner_state(int src_rank, int dst_rank, const float* src_streams_dev, const float* src_pre_dev,
                             float* dst_streams_dev, float* dst_pre_dev, int M) {
        bcs_pipe_.check_idle();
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
        const int ph = flip();
        // Push to the destination export, never to a foreign private graph pointer.
        if (!same_dev && bcs_handoff_active() && sb <= cap_streams_ && (!with_pre || pb <= cap_pre_) &&
            bcs_pipe_.push(src_rank, {src_streams_dev, sb, off_streams_[ph]},
                           receiver(src_rank, dst_rank, dst_streams_dev), {},
                           {src_pre_dev, with_pre ? pb : 0, off_pre_[ph]}, dst_pre_dev)) {
            account(kOwnerState, t0, sb + (with_pre ? pb : 0));
            return;
        }
        if (src_rank != dst_rank && peer_ok_[dst_rank][src_rank] && with_pre &&
            sb <= cap_streams_ && pb <= cap_pre_) {
            q(src_rank).memcpy(own(src_rank) + off_streams_[ph], src_streams_dev, sb);
            q(src_rank).memcpy(own(src_rank) + off_pre_[ph], src_pre_dev, pb);
            q(src_rank).wait_and_throw();
            q(dst_rank).memcpy(dst_streams_dev, peer(dst_rank, src_rank) + off_streams_[ph], sb);
            q(dst_rank).memcpy(dst_pre_dev, peer(dst_rank, src_rank) + off_pre_[ph], pb);
            q(dst_rank).wait_and_throw();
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
        bcs_pipe_.check_idle();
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
            if (direct && bcs_mirror_active() &&
                push_mirrors(src3_cand_dev, dst4_cand_dev, dst5_cand_dev, cb, off_cand_[ph])) {
                account(kMirror, t0, 2 * (nbytes + cb));
                return;
            }
            if (share_cand_ && (direct || staged)) {
                // #355: one immutable producer buffer until both readers have finished.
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

    // 3b. After a snapshot restore on rank 3, rewrite rows [0, total_rows) of both mirrors.
    void refill_source20_mirrors(const sycl::half* src3_rows_dev, sycl::half* dst4_rows_dev, sycl::half* dst5_rows_dev,
                                 int total_rows) {
        bcs_pipe_.check_idle();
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

    // 4. EP6 dispatch + ordered combine. host_ids/host_weights are [M, 6] (target) or [M, 3] (DSpark); owner_norm_x_dev and
    //    owner_shexp_dev (nullable) are [M, 5120] on owner_rank; owner_out_dev [M, 5120] on owner_rank.
    // With B70_DSV41_EP_ACTIVATION_SPAN=1, a direct peer callback must not read x rows outside its hit span.
    // With B70_DSV41_EP_ASYNC_COMBINE=1, direct combine is enqueued in-order on queue(owner_rank) without
    // host-waiting on return: device kernels on queue(owner_rank) are serialized automatically, while pageable
    // D2H callers of owner_out_dev must wait queue(owner_rank) or call wait_pending_combines() first (and
    // sub_prof_.combine_s records launch time, with any N-2 phase wait counted in pre_wait_s).
    // on_owner_ready may enqueue formation of owner_shexp_dev on the owner queue,
    // even if that rank has no routed hits. All callbacks finish before return.
    void wait_pending_combines() {
        wait_gpu_route_pending();
        wait_phase_combine(0);
        wait_phase_combine(1);
    }

    void reset_gpu_route_state() {
        if (!bcs_pipe_.drain()) throw std::runtime_error("EP BCS drain failed before route reset");
        drain_pending_combines();
        reset_preexport_state();
        for (int r = 0; r < kEpRanks; ++r) q(r).wait_and_throw();
        for (int r = 0; r < kEpRanks; ++r) {
            q(r).memset(own(r) + off_mbox_, 0, gpu_route_detail::kMboxBytes);
        }
        for (int r = 0; r < kEpRanks; ++r) q(r).wait_and_throw();
        gpu_seq_ = 0;
        prev_gpu_owner_ = -1;
        gpu_route_pending_ = false;
        gpu_route_failed_ = false;
        gpu_route_warmed_ = true;
        last_exchange_was_gpu_ = false;
        last_exchange_half_out_ = false;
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

    // A seven-argument callback also receives x_hf and out_hf. Exactly one
    // output is non-null. Staged exchanges always require FP32 hit rows.
    // Peer preparation may precede the phase fence. It may use the host hits
    // and rank-local metadata only, never activation or hit buffers.
    // Prepared peers may run before on_owner_ready and cannot depend on shared
    // output. The graph's rk.cur, Q5_K scratch and rk.sh_out are separate from
    // the communication allocation. shared() may only READ active_owner_x_hf()
    // while peers pull that same phase's off_norm_x_ into their own storage.
    template <class Fn, class OnOwnerReady, class PrepareRank>
    Ep6RoutePlan exchange_moe_ep6_prepared(int owner_rank, int M, const float* owner_norm_x_dev, const int32_t* host_ids,
                                           const float* host_weights, Fn&& run_local_experts, const float* owner_shexp_dev,
                                           float* owner_out_dev, OnOwnerReady&& on_owner_ready,
                                           PrepareRank&& prepare_local_experts, const Ep6BlockPlacement* place = nullptr,
                                           bool fp16_x_pull = false, bool fp16_out_combine = false) {
        return exchange_impl<kTopK, true>(owner_rank, M, owner_norm_x_dev, host_ids, host_weights, run_local_experts,
                                    owner_shexp_dev, owner_out_dev, on_owner_ready, prepare_local_experts, place,
                                    fp16_x_pull, fp16_out_combine);
    }

    // With B70_DSV41_DRAFT_ACTIVATION_SPAN=1 / B70_DSV41_EP_ACTIVATION_SPAN=1, a direct peer callback must not read x rows
    // outside its hit span.
    template <class Fn, class OnOwnerReady = void (*)()>
    Ep6RoutePlan exchange_dspark_ep6(int owner_rank, int M, const float* owner_norm_x_dev, const int32_t* host_ids,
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
        bcs_pipe_.check_idle();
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
        bcs_pipe_.check_idle();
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
            } else if (size_t(last_exchange_M_) * last_exchange_topk_ > kDirectCombineMaxSlots) {
                last_exchange_plan_ = detail::ep6_gather_plan_from_slots(
                    host_slot_map_.data(), last_exchange_M_, last_exchange_topk_);
            }
            const size_t row = static_cast<size_t>(kEmbd) * sizeof(float);
            auto& qo = q(owner_rank);
            for (int r = 0; r < kEpRanks; ++r) {
                const auto& hits = last_exchange_plan_.rank_hits[r];
                if (hits.empty()) continue;
                const uint8_t* src = (r == owner_rank ? own(r) : peer(owner_rank, r)) + off_hit_[last_exchange_phase_];
                visit_ep6_gather_copies(hits, coalesce_gather_, [&](size_t j, size_t slot, size_t count) {
                    if (last_exchange_half_out_) {
                        static_assert(kEmbd % 256 == 0);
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
        bcs_pipe_.check_idle();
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
    Ep6RoutePlan exchange_impl(int owner_rank, int M, const float* owner_norm_x_dev, const int32_t* host_ids,
                               const float* host_weights, Fn& run_local_experts, const float* owner_shexp_dev,
                               float* owner_out_dev, OnOwnerReady& on_owner_ready,
                               PrepareRank& prepare_local_experts,
                               const Ep6BlockPlacement* place = nullptr,
                               bool fp16_x_pull = false, bool fp16_out_combine = false) {
        static_assert(TopK == kTopK || TopK == kDsparkTopK);
        wait_gpu_route_pending();
        const bool pre_match = overlap_ && preexport_x_ && (preexported_phase_ == (ex_phase_ ^ 1)) &&
                               (preexported_owner_ == owner_rank) && (preexported_src_ == owner_norm_x_dev) &&
                               (preexported_M_ == M);
        // A pre-export is consumed only when its wire matches this exchange. On a
        // mismatch the in-order owner queue overwrites the slot before any reader.
        const bool was_preexported_fp32 = pre_match && !preexported_half_ && !fp16_x_pull;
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
        Ep6RoutePlan plan = TopK == kDsparkTopK ? build_dspark_ep6_route_plan(host_ids, host_weights, M)
                                                : build_ep6_route_plan(host_ids, host_weights, M, place);
        const size_t slots = static_cast<size_t>(M) * TopK;
        const bool large = slots > kDirectCombineMaxSlots;
        const bool can_direct = direct_combine_ && (!large || large_direct_combine_) &&
                                ep6_direct_hits_readable(plan, owner_rank, peer_ok_[owner_rank]);
        const bool use_fp16_out = fp16_out_combine && can_direct;
        constexpr bool accepts_half_out = std::is_invocable_v<Fn&, int, const EpRankHit*, int, const float*,
                                                               float*, const sycl::half*, sycl::half*>;
        if constexpr (!accepts_half_out)
            detail::require(!use_fp16_out, "EP6 exchange: fp16_out_combine requires 7-arg local expert callback");
        const double t0 = now_s();
        const int ph = flip_exchange();
        last_exchange_owner_ = -1;
        last_gather_ready_ = true;
        last_exchange_was_gpu_ = false;
        last_exchange_half_out_ = false;
        auto& qo = q(owner_rank);
        const size_t x_off = off_norm_x_[ph];
        uint8_t* host_x = stage(owner_rank);
        // FP16 pre-export wrote own(owner_rank) + x_off directly, like the FP32 copy.
        bool exported = was_preexported_fp32 || was_preexported_half, staged = false;
        const auto owner_ready = [&] {
            struct ClearView {
                const sycl::half*& view;
                ~ClearView() { view = nullptr; }
            } clear{active_owner_x_hf_};
            if (fp16_x_pull)
                active_owner_x_hf_ = reinterpret_cast<const sycl::half*>(own(owner_rank) + x_off);
            on_owner_ready();
        };
        const auto active = [&](int r) { return !plan.rank_hits[r].empty(); };
        const auto remote_x = [&](int r) { return own(r) + x_off; };
        const bool bcs_pull = bcs_pull_active();
        const bool early_bcs = bcs_pull && overlap_ && parallel_pull_;
        const auto pack_half = [&] {
            const size_t n_elems = static_cast<size_t>(M) * static_cast<size_t>(kEmbd);
            auto* dst_hf = reinterpret_cast<sycl::half*>(own(owner_rank) + x_off);
            detail::require(pack_x_half_aligned(owner_norm_x_dev, dst_hf, n_elems),
                            "EP6 fp16_x_pull: unaligned activation buffer");
            enqueue_pack_x_half(qo, owner_norm_x_dev, dst_hf, n_elems);
        };
        const auto prepare = [&](int r) {
            if (peer_ok_[r][owner_rank]) {
                detail::ensure_ep6_export(qo, exported, fp16_x_pull, own(owner_rank) + x_off, owner_norm_x_dev, nb);
            } else if (nb_x > stage_bytes_) {
                // Complete oversized transfers and drain any prior pageable upload on q(r) before staged copy.
                q(r).wait_and_throw();
                const void* src_ptr = fp16_x_pull ? static_cast<const void*>(own(owner_rank) + x_off)
                                                  : static_cast<const void*>(owner_norm_x_dev);
                copy_staged(owner_rank, r, src_ptr, remote_x(r), nb_x);
            } else if (!staged) {
                const void* src_ptr = fp16_x_pull ? static_cast<const void*>(own(owner_rank) + x_off)
                                                  : static_cast<const void*>(owner_norm_x_dev);
                qo.memcpy(host_x, src_ptr, nb_x);
                qo.wait_and_throw();
                staged = true;
            }
        };
        const auto pull = [&](int r) {
            if (peer_ok_[r][owner_rank]) {
                Ep6ActivationSpan span{0, M};
                if constexpr (TopK == kDsparkTopK)
                    span = ep6_dspark_activation_span(plan.rank_hits[r], M, dspark_activation_span_);
                else
                    span = ep6_activation_span(plan.rank_hits[r], M, target_activation_span_);
                const size_t offset = static_cast<size_t>(span.first) * row_x;
                const size_t bytes = static_cast<size_t>(span.count) * row_x;
                const auto* src = peer(r, owner_rank) + x_off + offset;
                if (bcs_pull) {
                    if (!early_bcs) {
                        // Serial ablations may have pageable metadata pending.
                        // Never inherit those H2D dependencies on an immediate list.
                        qo.wait_and_throw();
                        q(r).wait_and_throw();
                    }
                    bcs_pipe_.pull(owner_rank, r, remote_x(r) + offset, src, bytes);
                    if (!overlap_) bcs_pipe_.join_pull(r);
                } else {
                    q(r).memcpy(remote_x(r) + offset, src, bytes);
                }
                if (!overlap_) q(r).wait_and_throw();
            } else if (nb_x <= stage_bytes_) {
                q(r).wait_and_throw();  // Never chain host_x pageable H2D behind async d_meta H2D on NEO 26.44.
                q(r).memcpy(remote_x(r), host_x, nb_x);
                q(r).wait_and_throw();
            }
        };
        const auto run = [&](int r) {
            if (bcs_pull && overlap_ && r != owner_rank) bcs_pipe_.join_pull(r);
            const auto& hits = plan.rank_hits[r];
            const float* x = fp16_x_pull
                ? (r == owner_rank ? owner_norm_x_dev : nullptr)
                : (r == owner_rank ? owner_norm_x_dev : reinterpret_cast<const float*>(remote_x(r)));
            auto* hit = own(r) + off_hit_[ph];
            float* out = use_fp16_out ? nullptr : reinterpret_cast<float*>(hit);
            const int n = static_cast<int>(hits.size());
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
        const auto prepare_peers = [&] {
            for (int r = 0; r < kEpRanks; ++r) {
                if (r != owner_rank && active(r))
                    prepare_local_experts(r, plan.rank_hits[r].data(), static_cast<int>(plan.rank_hits[r].size()));
            }
        };
        const bool needs_map = can_direct && large;
        const bool early_map = early_slotmap_ && needs_map;
        auto* d_slot_map = reinterpret_cast<uint16_t*>(own(owner_rank) + off_gather_[ph]);
        const auto pack_host_map = [&] {
            pack_ep6_direct_slots<TopK>(plan, [&](int slot, uint16_t e) { host_slot_map_[size_t(slot)] = e; });
        };
        const auto upload_map = [&] {
            // NEO 26.44: enter with qo drained, and finish this pageable copy
            // before reusing host_slot_map_ or submitting another pageable copy.
            qo.memcpy(d_slot_map, host_slot_map_.data(), slots * sizeof(uint16_t));
            qo.wait_and_throw();
        };
        try {
            const double tp_pre0 = profile_ep_ ? now_s() : 0.0;
            double early_dispatch_s = 0.0;
            if (early_bcs) {
                // All edges are IPC. The export (not on_owner_ready's shared
                // expert) publishes x. Capture each queue BEFORE uploading
                // pageable metadata so DMA and preparation can run together.
                wait_phase_combine(ph);
                const double begin = profile_ep_ ? now_s() : 0.0;
                if (!exported && fp16_x_pull) pack_half();
                bool need_copy = !exported && !fp16_x_pull;
                for (int r = 0; r < kEpRanks; ++r) {
                    if (r == owner_rank || !active(r)) continue;
                    if (need_copy) {
                        qo.memcpy(own(owner_rank) + x_off, owner_norm_x_dev, nb);
                        need_copy = false;
                    }
                    pull(r);
                }
                if (profile_ep_) early_dispatch_s = now_s() - begin;
            }
            // Previous experts have drained (including any GPU route). Pending
            // combines read device hits and maps, never peer metadata or the host map.
            if (prepack_meta_) prepare_peers();
            if (early_map) pack_host_map();
            if (!early_bcs) wait_phase_combine(ph);
            // The phase fence releases off_gather_[ph]. For an early upload,
            // drain even work submitted after the pre-export on the in-order qo.
            if (exported && !early_map) pre_ev.wait_and_throw();
            else qo.wait_and_throw();
            if (early_map) upload_map();
            if (fp16_x_pull && was_preexported_half) {
                ++preexport_half_consumed_;  // pre_ev (the same pack) already completed above
            } else if (fp16_x_pull && !early_bcs) {
                pack_half();
            }
            if (!overlap_) owner_ready();
            if (!prepack_meta_) prepare_peers();
            // Keep owner metadata after prepare(r) so peers never wait on its H2D.
            const double tp_disp0 = profile_ep_ ? now_s() : 0.0;
            for (int r = 0; r < kEpRanks; ++r) {
                if (r == owner_rank || !active(r)) continue;
                if (!early_bcs) prepare(r);
                if (!overlap_) pull(r);
            }
            if (active(owner_rank)) {
                prepare_local_experts(owner_rank, plan.rank_hits[owner_rank].data(),
                                      static_cast<int>(plan.rank_hits[owner_rank].size()));
            }
            if (overlap_) {
                // Legacy target and DSpark callbacks expect owner-ready before
                // any local run. Prepared peers need only read-only activations.
                const bool peers_first = detail::ep6_peers_first(Prepared, M, peer_first_, prefill_peer_first_);
                if (!peers_first) owner_ready();
                // A local expert can wait for pageable metadata on its in-order
                // queue. Start every direct DMA before the first such wait.
                if (parallel_pull_ && !early_bcs) {
                    for (int r = 0; r < kEpRanks; ++r)
                        if (r != owner_rank && active(r) && peer_ok_[r][owner_rank]) pull(r);
                }
                for (bool direct : {true, false}) {
                    for (int r = 0; r < kEpRanks; ++r) {
                        if (r == owner_rank || !active(r) || peer_ok_[r][owner_rank] != direct) continue;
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
            const double tp_wait0 = profile_ep_ ? now_s() : 0.0;
            // A synchronous combine drains qo on return. An async return must
            // still release the owner's host metadata for the next exchange,
            // where this rank may be prepared as a peer. Profiling times all experts.
            if (!early_map || async_combine_ || profile_ep_) qo.wait_and_throw();
            if (needs_map && !early_map) upload_map();
            for (int r = 0; r < kEpRanks; ++r)
                if (r != owner_rank && active(r)) q(r).wait_and_throw();
            if (bcs_pull) bcs_pipe_.finish_pulls();
            const double tp_comb0 = profile_ep_ ? now_s() : 0.0;

            if (can_direct) {
                const auto launch = [&]<bool HalfWire>() -> sycl::event {
                    using Wire = detail::EpWire<HalfWire>;
                    const auto ptr_for = [&](int r) {
                        const auto* base = (r == owner_rank || !active(r)) ? own(owner_rank) : peer(owner_rank, r);
                        return reinterpret_cast<const Wire*>(base + off_hit_[ph]);
                    };
                    if (!large) {
                        EpDirectSlotMap96 slot_map{};
                        pack_ep6_direct_slots<TopK>(plan, [&](int slot, uint16_t e) { slot_map.set(slot, e); });
                        return launch_direct_combine<TopK, HalfWire>(
                            qo, ptr_for(0), ptr_for(1), ptr_for(2), ptr_for(3), ptr_for(4), ptr_for(5),
                            owner_shexp_dev, owner_out_dev, slot_map, M, kEmbd);
                    }
                    return launch_direct_combine_ptr<TopK, HalfWire>(
                        qo, ptr_for(0), ptr_for(1), ptr_for(2), ptr_for(3), ptr_for(4), ptr_for(5),
                        owner_shexp_dev, owner_out_dev, d_slot_map, host_slot_map_.data(), M, kEmbd, max_M_,
                        vec4_combine_);
                };
                const sycl::event cev = use_fp16_out ? launch.template operator()<true>()
                                                    : launch.template operator()<false>();
                if (async_combine_) {
                    phase_combine_ev_[static_cast<size_t>(ph)] = cev;
                    phase_combine_valid_[static_cast<size_t>(ph)] = true;
                } else {
                    qo.wait_and_throw();
                }
                last_exchange_phase_ = ph;
                // Large direct exchanges already retain the map until the next
                // exchange invalidates last_exchange_owner_ before repacking.
                // Avoid copying up to 3072 hits just for last_gather_dev().
                if (!large) last_exchange_plan_ = plan;
                last_exchange_M_ = M;
                last_exchange_owner_ = owner_rank;
                last_exchange_topk_ = TopK;
                last_exchange_half_out_ = use_fp16_out;
                last_gather_ready_ = false;
            } else {
                // Only the staged path reuses recv within this phase. Peer hit rows
                // remain immutable through the final owner combine fence.
                uint8_t* gather = own(owner_rank) + off_gather_[ph];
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
                sub_prof_.pre_wait_s += tp_disp0 - tp_pre0 - early_dispatch_s;
                sub_prof_.dispatch_enq_s += tp_wait0 - tp_disp0 + early_dispatch_s;
                sub_prof_.experts_wait_s += tp_comb0 - tp_wait0;
                sub_prof_.combine_s += tp_end - tp_comb0;
            }
        } catch (...) {
            // Also drain a hitless owner and any outstanding IPC readers / async combines.
            if (bcs_pull && !bcs_pipe_.drain()) throw;
            drain_pending_combines();
            for (int r = 0; r < kEpRanks; ++r) {
                if (r != owner_rank && !active(r)) continue;
                try { q(r).wait_and_throw(); } catch (...) {}
            }
            throw;
        }
        account(kExchange, t0, plan.total_hits() * (use_fp16_out ? kEmbd * sizeof(sycl::half) : row));
        return plan;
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
    const bool prepack_meta_ = env_flag_on_default_true("B70_DSV41_EP_PREPACK_META");
    const bool early_slotmap_ = env_flag_on_default_true("B70_DSV41_EP_EARLY_SLOTMAP");
    // Wave-20J 6x B70 ablation: peer_first=1 regressed decode -2.0% by delaying rank-0 shared_expert.
    const bool peer_first_ = env_flag("B70_DSV41_EP_PEER_FIRST", false);
    const bool prefill_peer_first_ = env_flag_on_default_true("B70_DSV41_EP_PREFILL_PEER_FIRST");
    const bool vec4_combine_ = env_flag_on_default_true("B70_DSV41_EP_VEC4_COMBINE");
    const sycl::half* active_owner_x_hf_ = nullptr;
    const bool parallel_pull_ = env_flag_on_default_true("B70_DSV41_EP_PARALLEL_PULL");
    const bool large_direct_combine_ = env_flag_on_default_true("B70_DSV41_EP_LARGE_DIRECT_COMBINE");
    const bool direct_combine_ = env_flag_on_default_true("B70_DSV41_EP_DIRECT_COMBINE");
    const bool async_combine_ = env_flag_on_default_true("B70_DSV41_EP_ASYNC_COMBINE");
    const bool preexport_x_ = env_flag_on_default_true("B70_DSV41_EP_PREEXPORT_X");
    const bool preexport_half_ = env_flag_on_default_true("B70_DSV41_EP_PREEXPORT_HALF");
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
    const bcs::PipeConfig bcs_config_ = bcs::PipeConfig::from_env();
    Dsv41EpBcsPipe bcs_pipe_;  // dies before ze_loader_ and before any IPC imports close
    std::array<RankBuf, kEpRanks> buf_{};
    // import_[dst][src]: src's exchange region mapped in dst's context (or src's own pointer on a shared context).
    std::array<std::array<uint8_t*, kEpRanks>, kEpRanks> import_{};
    std::array<std::array<bool, kEpRanks>, kEpRanks> imported_ipc_{};
    std::array<bool, kEpRanks> exported_ipc_{};
    bool peer_ok_[kEpRanks][kEpRanks] = {};
    std::array<std::array<std::string, kEpRanks>, kEpRanks> edge_why_{};
    std::array<PageAlignedBuffer<uint8_t>, kEpRanks> host_stage_{};
    PageAlignedBuffer<uint16_t> host_slot_map_{};
    size_t stage_bytes_ = 0;
    size_t region_bytes_ = 0, recv_bytes_ = 0;
    uint32_t tag_base_ = 0;
    int phase_ = 1;
    int ex_phase_ = 1;
    int last_exchange_phase_ = 0;
    Ep6RoutePlan last_exchange_plan_{};
    int last_exchange_owner_ = -1;
    int last_exchange_topk_ = kTopK;
    int last_exchange_M_ = 0;
    bool last_gather_ready_ = true;
    bool last_exchange_was_gpu_ = false;
    bool last_exchange_half_out_ = false;
    uint32_t gpu_seq_ = 0;
    int prev_gpu_owner_ = -1;
    int preexported_phase_ = -1;
    int preexported_owner_ = -1;
    const float* preexported_src_ = nullptr;
    int preexported_M_ = 0;
    bool preexported_half_ = false;  // preexported_ev_ is a Dsv41EpPackXHalfKernel, not an FP32 copy
    uint64_t preexport_half_consumed_ = 0;
    sycl::event preexported_ev_{};
    std::array<sycl::event, 2> phase_combine_ev_{};
    std::array<bool, 2> phase_combine_valid_{false, false};
    std::array<EpPrimitiveStats, 4> stats_{};
    EpSubProfile sub_prof_{};

    // Per-phase region offsets inside each rank's exchange allocation (blueprint names: d_recv_embd,
    // d_recv_streams, d_recv_pre, d_recv_norm_x, d_local_hit_out, d_gather_slots, mirror rows / candidates).
    size_t off_mbox_ = 0;
    size_t off_embd_[2]{}, off_streams_[2]{}, off_pre_[2]{}, off_norm_x_[2]{}, off_hit_[2]{}, off_gather_[2]{},
        off_recv_[2]{}, off_rows_[2]{}, off_cand_[2]{}, off_gpu_owner_plan_[2]{}, off_gpu_rank_plan_[2]{};
    size_t cap_embd_ = 0, cap_streams_ = 0, cap_pre_ = 0, cap_rows_ = 0, cap_cand_ = 0;
    static constexpr size_t kTagBytes = 256;
    static constexpr size_t kMaxStageBytes = size_t{16} << 20;

    sycl::queue& q(int r) const { return *q_[static_cast<size_t>(r)]; }
    uint8_t* own(int r) const { return buf_[static_cast<size_t>(r)].base; }
    const uint8_t* peer(int dst, int src) const { return import_[static_cast<size_t>(dst)][static_cast<size_t>(src)]; }
    bcs::Receiver receiver(int src, int dst, void* output) const {
        return {dst, import_[static_cast<size_t>(src)][static_cast<size_t>(dst)], own(dst), output};
    }
    bool push_mirrors(const void* src, void* dst4, void* dst5, size_t bytes, size_t off) {
        constexpr int s = kSource20OwnerRank;
        const auto [a, b] = kSource20MirrorRanks;
        return bcs_pipe_.push(s, {src, bytes, off}, receiver(s, a, dst4), receiver(s, b, dst5));
    }
    uint8_t* stage(int r) { return host_stage_[static_cast<size_t>(r)].data(); }
    int flip() noexcept { return phase_ ^= 1; }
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
            phase_combine_ev_[static_cast<size_t>(ph)].wait_and_throw();
            phase_combine_valid_[static_cast<size_t>(ph)] = false;
            phase_combine_ev_[static_cast<size_t>(ph)] = {};
        }
    }
    void drain_pending_combines() noexcept {
        for (int ph = 0; ph < 2; ++ph) {
            if (phase_combine_valid_[static_cast<size_t>(ph)]) {
                try { phase_combine_ev_[static_cast<size_t>(ph)].wait_and_throw(); } catch (...) {}
                phase_combine_valid_[static_cast<size_t>(ph)] = false;
                phase_combine_ev_[static_cast<size_t>(ph)] = {};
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
        const size_t hit = static_cast<size_t>(kTopK) * M * kEmbd * sizeof(float);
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
        host_slot_map_.resize(static_cast<size_t>(max_M_) * kTopK);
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
        gpu_route_pending_ = false;
        gpu_mailbox_supported_ = false;
        if (!bcs_pipe_.release()) {
            std::fprintf(stderr, "[dsv41_ep] BCS drain failed, retaining live IPC mappings\n");
            return;
        }
        drain_pending_combines();
        for (int r = 0; r < kEpRanks; ++r) {
            if (q_[static_cast<size_t>(r)]) {
                try { q(r).wait_and_throw(); } catch (...) {}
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
        host_slot_map_.resize(0);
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
            if (bcs_mirror_active() &&
                push_mirrors(sp + off, dp[0] + off, dp[1] + off, n, off_rows_[ph])) continue;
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

#endif  // B70_SHARED_HOST_ONLY

}  // namespace b70::dsv41_ep

// The standalone #453 probe also includes this header. Its group selector
// is used only by the instantiated BCS pipe, after both headers are complete.
#include "dsv41_ep_bcs.hpp"
