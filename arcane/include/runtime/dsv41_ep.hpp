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
//   ordered combine kernel, which is the same kernel on both transports.
//
// Transport (B70_DSV41_EP_P2P):
//   auto (default) Level Zero IPC peer reads on directed edges between distinct physical devices where
//                  zeDeviceCanAccessPeer + zeMemOpenIpcHandle + an import tag readback succeed; staged elsewhere.
//   1              try IPC on every cross-context edge (also same physical device), fall back edge by edge.
//   0              pageable host staging everywhere.
//   B70_DSV41_EP_GATHER_RUNS=0 restores one owner gather copy per hit.
//   B70_DSV41_CAND_SHARE=0 restores independent candidate exports for the two mirrors.
//   B70_DSV41_EP_OVERLAP=0 restores waited dispatch and per-rank gather fences.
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
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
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
inline Ep6RoutePlan build_ep6_route_plan(const int32_t* expert_ids, const float* weights, int M) {
    if (M < 1) throw std::invalid_argument("build_ep6_route_plan: M must be >= 1");
    if (!expert_ids || !weights) throw std::invalid_argument("build_ep6_route_plan: null ids or weights");
    Ep6RoutePlan plan;
    plan.M = M;
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < kTopK; ++k) {
            const size_t i = static_cast<size_t>(m) * kTopK + static_cast<size_t>(k);
            const int32_t id = expert_ids[i];
            if (id < 0 || id >= kTotalExperts)
                throw std::invalid_argument("build_ep6_route_plan: expert id " + std::to_string(id) +
                                            " outside [0, 384) at token " + std::to_string(m));
            const int rank = id / kExpertsPerRank;
            plan.rank_hits[static_cast<size_t>(rank)].push_back(
                EpRankHit{m, k, id % kExpertsPerRank, weights[i]});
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
inline Ep6ActivationSpan ep6_dspark_activation_span(const std::vector<EpRankHit>& hits, int M, bool trim) noexcept {
    if (hits.empty()) return {0, 0};
    if (!trim || M < 2 || M > kDsparkPullSpanMaxM) return {0, M};
    const int first = hits.front().token_idx;
    return {first, hits.back().token_idx - first + 1};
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

namespace detail {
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
            const float sh = shexp_down ? shexp_down[static_cast<size_t>(m) * D + d] : 0.0f;
            dst[static_cast<size_t>(m) * D + d] = acc + sh;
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
    if (std::strcmp(v, "0") == 0) return EpP2pMode::Off;
    throw std::invalid_argument(std::string("B70_DSV41_EP_P2P must be auto, 1 or 0 (got '") + v + "')");
}

inline EpP2pMode ep_p2p_mode_from_env() { return parse_ep_p2p_mode(std::getenv("B70_DSV41_EP_P2P")); }

inline const char* ep_p2p_mode_name(EpP2pMode m) noexcept {
    return m == EpP2pMode::Auto ? "auto" : m == EpP2pMode::On ? "1" : "0";
}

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
}  // namespace detail

inline void launch_ep6_combine(sycl::queue& q, const float* gather, const float* shexp, float* out, int M,
                               int D = kEmbd) {
    detail::launch_combine<Dsv41EpCombineKernel>(q, gather, shexp, out, M, D, kTopK);
}

inline void launch_dspark_ep6_combine(sycl::queue& q, const float* gather, const float* shexp, float* out, int M,
                                      int D = kEmbd) {
    detail::launch_combine<Dsv41DsparkEpCombineKernel>(q, gather, shexp, out, M, D, kDsparkTopK);
}

struct EpPrimitiveStats {
    uint64_t calls = 0;
    double seconds = 0.0;
    uint64_t bytes = 0;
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
    bool same_device() const noexcept { return same_device_; }
    EpP2pMode mode() const noexcept { return mode_; }
    bool edge_p2p(int src, int dst) const noexcept { return peer_ok_[dst][src]; }
    int p2p_edge_count() const noexcept {
        int n = 0;
        for (int d = 0; d < kEpRanks; ++d)
            for (int s = 0; s < kEpRanks; ++s) n += (s != d && peer_ok_[d][s]) ? 1 : 0;
        return n;
    }
    size_t total_exchange_bytes() const noexcept { return region_bytes_ * static_cast<size_t>(kEpRanks); }
    const EpPrimitiveStats& stats(int primitive) const { return stats_.at(static_cast<size_t>(primitive)); }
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
        copy_edge(src_rank, dst_rank, src_streams_dev, dst_streams_dev, sb, off_streams_[ph], cap_streams_);
        if (with_pre) copy_edge(src_rank, dst_rank, src_pre_dev, dst_pre_dev, pb, off_pre_[ph], cap_pre_);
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
    // on_owner_ready may enqueue formation of owner_shexp_dev on the owner queue,
    // even if that rank has no routed hits. All callbacks finish before return.
    template <class Fn, class OnOwnerReady = void (*)()>
    Ep6RoutePlan exchange_moe_ep6(int owner_rank, int M, const float* owner_norm_x_dev, const int32_t* host_ids,
                                  const float* host_weights, Fn&& run_local_experts, const float* owner_shexp_dev,
                                  float* owner_out_dev, OnOwnerReady&& on_owner_ready = []() {}) {
        return exchange_impl<kTopK>(owner_rank, M, owner_norm_x_dev, host_ids, host_weights, run_local_experts,
                                    owner_shexp_dev, owner_out_dev, on_owner_ready);
    }

    // With B70_DSV41_DRAFT_ACTIVATION_SPAN=1, a direct peer callback must not read x rows outside its hit span.
    template <class Fn, class OnOwnerReady = void (*)()>
    Ep6RoutePlan exchange_dspark_ep6(int owner_rank, int M, const float* owner_norm_x_dev, const int32_t* host_ids,
                                     const float* host_weights, Fn&& run_local_experts, const float* owner_shexp_dev,
                                     float* owner_out_dev, OnOwnerReady&& on_owner_ready = []() {}) {
        return exchange_impl<kDsparkTopK>(owner_rank, M, owner_norm_x_dev, host_ids, host_weights, run_local_experts,
                                          owner_shexp_dev, owner_out_dev, on_owner_ready);
    }

    // Owner-side view of the last gather, packed [M, TopK, 5120] FP32.
    const float* last_gather_dev(int owner_rank) const {
        check_rank(owner_rank, "last_gather_dev");
        return reinterpret_cast<const float*>(own(owner_rank) + off_gather_[last_exchange_phase_]);
    }

private:
    template <int TopK, class Fn, class OnOwnerReady>
    Ep6RoutePlan exchange_impl(int owner_rank, int M, const float* owner_norm_x_dev, const int32_t* host_ids,
                              const float* host_weights, Fn& run_local_experts, const float* owner_shexp_dev,
                              float* owner_out_dev, OnOwnerReady& on_owner_ready) {
        static_assert(TopK == kTopK || TopK == kDsparkTopK);
        const char* name = TopK == kTopK ? "exchange_moe_ep6" : "exchange_dspark_ep6";
        check_rank(owner_rank, name);
        check_M(M, name);
        detail::require(owner_norm_x_dev && owner_out_dev && host_ids && host_weights, "EP6 exchange: null pointer");
        const size_t row = static_cast<size_t>(kEmbd) * sizeof(float);
        const size_t nb = static_cast<size_t>(M) * row;
        detail::require(!detail::ranges_overlap(owner_out_dev, nb, owner_norm_x_dev, nb) &&
                            !detail::ranges_overlap(owner_out_dev, nb, owner_shexp_dev, owner_shexp_dev ? nb : 0),
                        "EP6 exchange: output overlaps norm_x or shexp");
        Ep6RoutePlan plan = TopK == kDsparkTopK ? build_dspark_ep6_route_plan(host_ids, host_weights, M)
                                                : build_ep6_route_plan(host_ids, host_weights, M);
        const double t0 = now_s();
        const int ph = flip();
        last_exchange_phase_ = ph;
        auto& qo = q(owner_rank);
        const size_t x_off = off_norm_x_[ph];
        uint8_t* host_x = stage(owner_rank);
        bool exported = false, staged = false;
        const auto active = [&](int r) { return !plan.rank_hits[r].empty(); };
        const auto remote_x = [&](int r) { return own(r) + x_off; };
        const auto prepare = [&](int r) {
            if (peer_ok_[r][owner_rank]) {
                if (exported) return;
                qo.memcpy(own(owner_rank) + x_off, owner_norm_x_dev, nb);
                qo.wait_and_throw();
                exported = true;
            } else if (nb > stage_bytes_) {
                // Complete oversized transfers before launching shared work on qo.
                copy_staged(owner_rank, r, owner_norm_x_dev, remote_x(r), nb);
            } else if (!staged) {
                qo.memcpy(host_x, owner_norm_x_dev, nb);
                qo.wait_and_throw();
                staged = true;
            }
        };
        const auto pull = [&](int r) {
            if (peer_ok_[r][owner_rank]) {
                Ep6ActivationSpan span{0, M};
                if constexpr (TopK == kDsparkTopK)
                    span = ep6_dspark_activation_span(plan.rank_hits[r], M, dspark_activation_span_);
                const size_t offset = static_cast<size_t>(span.first) * row;
                q(r).memcpy(remote_x(r) + offset, peer(r, owner_rank) + x_off + offset,
                            static_cast<size_t>(span.count) * row);
                if (!overlap_) q(r).wait_and_throw();
            } else if (nb <= stage_bytes_) {
                q(r).memcpy(remote_x(r), host_x, nb);
                q(r).wait_and_throw();
            }
        };
        const auto run = [&](int r) {
            const auto& hits = plan.rank_hits[r];
            const float* x = r == owner_rank ? owner_norm_x_dev : reinterpret_cast<const float*>(remote_x(r));
            run_local_experts(r, hits.data(), static_cast<int>(hits.size()), x,
                              reinterpret_cast<float*>(own(r) + off_hit_[ph]));
        };
        try {
            if (!overlap_) on_owner_ready();
            qo.wait_and_throw();  // norm_x ready, and any precomputed shared result
            for (int r = 0; r < kEpRanks; ++r) {
                if (r == owner_rank || !active(r)) continue;
                prepare(r);
                if (!overlap_) pull(r);
            }
            if (overlap_) {
                on_owner_ready();
                // Each in-order peer queue consumes its own pull immediately. Leave
                // the waited pageable uploads until all peer work is in flight.
                for (bool direct : {true, false}) {
                    for (int r = 0; r < kEpRanks; ++r) {
                        if (r == owner_rank || !active(r) || peer_ok_[r][owner_rank] != direct) continue;
                        pull(r);
                        run(r);
                    }
                }
                if (active(owner_rank)) run(owner_rank);
            } else {
                for (int r = 0; r < kEpRanks; ++r)
                    if (active(r)) run(r);
            }
            for (int r = 0; r < kEpRanks; ++r)
                if (r == owner_rank || active(r)) q(r).wait_and_throw();

            // Only the staged path reuses recv within this phase. Peer hit rows
            // remain immutable through the final owner combine fence.
            uint8_t* gather = own(owner_rank) + off_gather_[ph];
            uint8_t* recv = own(owner_rank) + off_recv_[ph];
            for (int r = 0; r < kEpRanks; ++r) {
                const auto& hits = plan.rank_hits[r];
                if (hits.empty()) continue;
                const bool use_recv = r != owner_rank && !peer_ok_[owner_rank][r];
                const uint8_t* src;
                if (use_recv) {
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
        } catch (...) {
            // Also drain a hitless owner and any outstanding IPC readers.
            for (int r = 0; r < kEpRanks; ++r) {
                if (r != owner_rank && !active(r)) continue;
                try { q(r).wait_and_throw(); } catch (...) {}
            }
            throw;
        }
        account(kExchange, t0, plan.total_hits() * row);
        return plan;
    }

    struct RankBuf {
        uint8_t* base = nullptr;
        bool ze_alloc = false;
    };

    EpP2pMode mode_;
    int max_M_, max_cand_, mirror_rows_;
    bool verbose_;
    const bool coalesce_gather_ = ep6_gather_runs_enabled(std::getenv("B70_DSV41_EP_GATHER_RUNS"));
    const bool share_cand_ = env_flag_on_default_true("B70_DSV41_CAND_SHARE");
    const bool overlap_ = env_flag_on_default_true("B70_DSV41_EP_OVERLAP");
    const bool dspark_activation_span_ =
        ep6_dspark_activation_span_enabled(std::getenv("B70_DSV41_DRAFT_ACTIVATION_SPAN"));
    bool same_device_ = false;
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
    size_t stage_bytes_ = 0;
    size_t region_bytes_ = 0;
    uint32_t tag_base_ = 0;
    int phase_ = 1;
    int last_exchange_phase_ = 0;
    std::array<EpPrimitiveStats, 4> stats_{};

    // Per-phase region offsets inside each rank's exchange allocation (blueprint names: d_recv_embd,
    // d_recv_streams, d_recv_pre, d_recv_norm_x, d_local_hit_out, d_gather_slots, mirror rows / candidates).
    size_t off_embd_[2]{}, off_streams_[2]{}, off_pre_[2]{}, off_norm_x_[2]{}, off_hit_[2]{}, off_gather_[2]{},
        off_recv_[2]{}, off_rows_[2]{}, off_cand_[2]{};
    size_t cap_embd_ = 0, cap_streams_ = 0, cap_pre_ = 0, cap_rows_ = 0, cap_cand_ = 0;
    static constexpr size_t kTagBytes = 256;
    static constexpr size_t kMaxStageBytes = size_t{16} << 20;

    sycl::queue& q(int r) const { return *q_[static_cast<size_t>(r)]; }
    uint8_t* own(int r) const { return buf_[static_cast<size_t>(r)].base; }
    const uint8_t* peer(int dst, int src) const { return import_[static_cast<size_t>(dst)][static_cast<size_t>(src)]; }
    uint8_t* stage(int r) { return host_stage_[static_cast<size_t>(r)].data(); }
    int flip() noexcept { return phase_ ^= 1; }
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
        for (int ph = 0; ph < 2; ++ph) {
            off_embd_[ph] = o; o = al(o + cap_embd_);
            off_streams_[ph] = o; o = al(o + cap_streams_);
            off_pre_[ph] = o; o = al(o + cap_pre_);
            off_norm_x_[ph] = o; o = al(o + cap_embd_);
            off_hit_[ph] = o; o = al(o + hit);
            off_gather_[ph] = o; o = al(o + hit);
            off_recv_[ph] = o; o = al(o + hit);
            off_rows_[ph] = o; o = al(o + cap_rows_);
            off_cand_[ph] = o; o = al(o + cap_cand_);
        }
        region_bytes_ = o;
        stage_bytes_ = std::min(kMaxStageBytes, std::max({cap_streams_, cap_rows_, hit, cap_cand_}));
    }

    void log(const char* fmt, const std::string& a) const {
        if (verbose_) std::fprintf(stderr, fmt, a.c_str());
    }

    void allocate_and_connect() {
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
