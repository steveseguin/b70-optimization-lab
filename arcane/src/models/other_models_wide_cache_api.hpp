#pragma once
// Wave-P2A: what the CLI needs of a Dense or Gemma 4 graph with --slots N beyond ModelGraphBase (serve `FK`), and the SYCL-free
// half of the slot fork (argument checks and the copy plan). The kernel is in dense_graph.hpp. Any other graph supports neither,
// nor does any graph on Xe-LPG, on more than one card or behind the pack ABI.
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

class ModelGraphBase;

// Serve `FK`: copy the K/V rows [0, n_pos) of src_slot to each of n_dst (1..fork_kv::kMaxDst) other slots, bit for bit. Each of them
// then continues at n_pos, like a slot that was fed the same tokens. src_slot is only read.
// False: not supported, and nothing has changed. std::invalid_argument: refused, and no slot has changed.
// Any other exception: the destination slots are empty or unchanged.
// copy_swa_tail: sliding-window layers copy only the rows a step at n_pos or later can read. Such a slot restarts at 0, but does not
// rewind below n_pos.
bool other_supports_fork_slot_kv(const ModelGraphBase* g) noexcept;
bool other_fork_slot_kv(ModelGraphBase* g, int src_slot, int n_pos, const int* dst_slots, int n_dst, bool copy_swa_tail = true);

namespace fork_kv {

inline constexpr int kMaxDst = 16;
// One work-group copies kGroupItems * kItemReads elements: 16 KiB of uint4, or 2 KiB of uint16_t.
inline constexpr uint32_t kGroupItems = 256, kLanes = 16, kItemReads = 4;
inline constexpr uint32_t kWideBytes = 16, kNarrowBytes = 2;

// One K, V or Q8_0 scale plane: [slot][position][row_bytes]. The fork copies rows [row0, row0 + n_rows).
struct ForkPlane {
    void* base;
    uint32_t row_bytes;
    uint64_t slot_stride_bytes;
    uint32_t row0;
    uint32_t n_rows;
};
static_assert(sizeof(ForkPlane) == 32);

// What the kernel reads of a plane, from device memory. The rows of one slot are contiguous, so a plane is one span per slot.
struct ForkSpan {
    uint8_t* base;          // row0 in slot 0
    uint64_t slot_stride;
    uint64_t bytes;
    uint64_t first_group;   // of this plane in its launch
};
static_assert(sizeof(ForkSpan) == 32);

struct ForkPlan {
    std::vector<ForkSpan> spans;   // n_wide spans of uint4 elements, then n_narrow of uint16_t
    uint32_t n_wide = 0, n_narrow = 0;
    uint64_t wide_groups = 0, narrow_groups = 0;
    size_t span_bytes() const noexcept { return spans.size() * sizeof(ForkSpan); }
};

inline void check_args(int src, int n_pos, const int* dst, int n_dst, int slots, int ctx, const int* slot_len) {
    auto refuse = [](const std::string& why) { throw std::invalid_argument("slot fork: " + why); };
    if (!dst || n_dst < 1 || n_dst > kMaxDst) refuse("1.." + std::to_string(kMaxDst) + " destination slots required");
    if (src < 0 || src >= slots) refuse("source slot " + std::to_string(src) + " is out of range");
    for (int i = 0; i < n_dst; ++i) {
        if (dst[i] < 0 || dst[i] >= slots) refuse("destination slot " + std::to_string(dst[i]) + " is out of range");
        if (dst[i] == src) refuse("slot " + std::to_string(src) + " is both source and destination");
        if (std::find(dst, dst + i, dst[i]) != dst + i) refuse("duplicate destination slot " + std::to_string(dst[i]));
    }
    if (n_pos < 1 || n_pos > ctx) refuse("1.." + std::to_string(ctx) + " positions required");
    if (n_pos > slot_len[src])
        refuse("slot " + std::to_string(src) + " holds " + std::to_string(slot_len[src]) + " positions, not " + std::to_string(n_pos));
}

// uint4 where both ends of every copy are 16-byte aligned: all K/V, and the scales of common widths. A narrow scale row, such as 20 or
// 12 bytes, goes by uint16_t, so no access is misaligned and no byte outside the rows is written.
inline ForkPlan make_plan(const std::vector<ForkPlane>& planes) {
    ForkPlan plan;
    plan.spans.reserve(planes.size());
    for (const bool wide : {true, false}) {
        const uint64_t elem = wide ? kWideBytes : kNarrowBytes;
        const uint64_t per_group = uint64_t(kGroupItems) * kItemReads * elem;
        // SYCL ids fit in int by default (-fsycl-id-queries-fit-in-int).
        constexpr uint64_t kMaxGroups = uint64_t(INT_MAX) / kGroupItems;
        uint64_t groups = 0;
        for (const ForkPlane& p : planes) {
            ForkSpan s{};
            s.slot_stride = p.slot_stride_bytes;
            s.bytes = uint64_t(p.n_rows) * p.row_bytes;
            if (!p.base || !p.row_bytes || !p.n_rows ||
                uint64_t(p.row0) > s.slot_stride / p.row_bytes ||
                s.bytes > s.slot_stride - uint64_t(p.row0) * p.row_bytes)
                throw std::logic_error("slot fork: invalid K/V plane");
            s.base = static_cast<uint8_t*>(p.base) + uint64_t(p.row0) * p.row_bytes;
            const uint64_t bits = reinterpret_cast<uintptr_t>(s.base) | s.slot_stride | s.bytes;
            if (bits % kNarrowBytes) throw std::logic_error("slot fork: odd K/V plane");
            if ((bits % kWideBytes == 0) != wide) continue;
            const uint64_t need = (s.bytes - 1) / per_group + 1;
            if (need > kMaxGroups || groups > kMaxGroups - need)
                throw std::length_error("slot fork: too many rows for one launch");
            s.first_group = groups;
            groups += need;
            plan.spans.push_back(s);
            ++(wide ? plan.n_wide : plan.n_narrow);
        }
        (wide ? plan.wide_groups : plan.narrow_groups) = groups;
    }
    return plan;
}

// The span that owns a work-group: the last one with first_group <= group. Every span has at least one group.
inline uint32_t find_span(const ForkSpan* spans, uint32_t n, uint64_t group) {
    uint32_t lo = 0, hi = n;
    while (hi - lo > 1) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (spans[mid].first_group <= group) lo = mid;
        else hi = mid;
    }
    return lo;
}

// Byte offset of a work-item's first element in its span. Its other reads follow kLanes elements apart, so 16 neighbouring items read
// one contiguous KiB (uint4). One to one over (group, item, read), whichever way the items form sub-groups.
inline uint64_t item_offset(uint64_t span_group, uint32_t item, uint32_t elem) {
    return (span_group * (kGroupItems * kItemReads) + (item / kLanes) * (kLanes * kItemReads) + item % kLanes) * elem;
}

} // namespace fork_kv
} // namespace b70
