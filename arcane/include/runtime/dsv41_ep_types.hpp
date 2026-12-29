// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/dsv41_ep_types.hpp — Env-free, SYCL-free Part-A constants, types, and overflow/overlap helpers
// shared by DeepSeek-V4.1 kernel headers (xe2_dsv41_mxfp4.hpp, xe2_dsv41_iquant_moe_dpas.hpp) and dsv41_ep.hpp.

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace b70::dsv41_ep {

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

inline constexpr int kDirectCombineMaxSlots = 96;
inline constexpr int kDirectCombineMaxSlots192 = 192;
inline constexpr int kGpuRouteMaxSlots = 36;
inline constexpr uint16_t kEmptyDirectSlot = 0xFFFFu;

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

struct EpRankHit {
    int token_idx;
    int slot_idx;
    int local_expert;
    float weight;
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

struct EpMxRows {
    uint8_t* data = nullptr;
    size_t scale_off = 0;
    static constexpr int kGroup = 32, kMinM = 128;   // decode widths lose: 0.877x at M = 6
    static constexpr size_t row_bytes(int D) noexcept { return size_t(D) + size_t(D) / kGroup; }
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
} // namespace detail

} // namespace b70::dsv41_ep
