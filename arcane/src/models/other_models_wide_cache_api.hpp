#pragma once
// What the CLI needs of a Dense or Gemma 4 graph beyond ModelGraphBase, and the SYCL-free half of each:
//   Wave-P2A  serve `FK`: the slot fork (argument checks and the copy plan). The kernel is in dense_graph.hpp.
//   Wave-H1B  serve `WR`: restore the saved prefix of a prompt into one slot (token histories and checkpoints per slot).
//   Wave-10B  serve `WCS` / `WCA`: a prompt chunk of one slot in slices of layers, with decode steps of other slots in between (Gemma 4).
//   Wave-H1B  serve `PARK` / `UNPARK`: the weights of a Dense model wait in anonymous RAM while the card is empty (blob plan, checksums).
// Any other graph supports none of them, nor does any graph on Xe-LPG, on more than one card or behind the pack ABI.
// Host C++20 only: nothing here may include SYCL.
#include "../../include/runtime/platform.hpp"
#include "../../include/runtime/ram_integrity.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace b70 {

class ModelGraphBase;
enum class QualityMode : int;   // dispatch_m.hpp

// Serve `FK`: copy the K/V rows [0, n_pos) of src_slot to each of n_dst (1..fork_kv::kMaxDst) other slots, bit for bit. Each of them
// then continues at n_pos, like a slot that was fed the same tokens. src_slot is only read.
// False: not supported, and nothing has changed. std::invalid_argument: refused, and no slot has changed.
// Any other exception: the destination slots are empty or unchanged.
// copy_swa_tail: sliding-window layers copy only the rows a step at n_pos or later can read. Such a slot restarts at 0, but does not
// rewind below n_pos.
bool other_supports_fork_slot_kv(const ModelGraphBase* g) noexcept;
bool other_fork_slot_kv(ModelGraphBase* g, int src_slot, int n_pos, const int* dst_slots, int n_dst, bool copy_swa_tail = true);

// Serve `WR`, as muse_restore_wide_slot_prefix(): loads the longest saved prefix of the prompt into the slot, always leaving at least one
// row for WC. out_restored: its rows, 0 for a miss (the slot is then as before). out_lcp_target: WC should end a chunk there, so that
// the prefix shared with other prompts can be saved; 0 for none. Every snapshot is checked against its XXH64 before it goes to the card.
// False: not supported (also with the host cache off), and nothing has changed.
bool other_supports_wide_prefix_cache(const ModelGraphBase* g) noexcept;
bool other_restore_wide_slot_prefix(ModelGraphBase* g, int slot, const int32_t* tokens, int n,
                                    int lcp_hint, int& out_restored, int& out_lcp_target);

// Serve `WCS` / `WCA` (K1 phase 2, Gemma 4 with B70_PREFILL_LAYER_SLICE=N): prefill_slot_chunk() in steps of N layers. Each call runs the
// next slice and waits for it, so the caller can run W / WN / WM on other slots before the next one. Every call of a chunk repeats the same
// slot, pos0, M and compute_logits; tokens may be null from the second call on, otherwise they must be the same too. The slot has its new
// rows once out.done is set, and keeps pos0 rows until then. The K/V and the next token are those of prefill_slot_chunk().
struct PrefillSliceStepResult {
    bool done = false;
    int32_t next_token = -1;   // done and compute_logits only
    int next_layer = 0;        // layers run so far
    int total_layers = 0;      // layers this chunk runs: without logits, the shared K/V suffix is left out
};
// A request refused because of the slice protocol, before anything changed: the session goes on, and so does an active slice. Kernel
// launchers throw a plain std::invalid_argument as well, in the middle of a pass, hence a type of its own.
struct PrefillSliceRefused : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};
bool other_supports_prefill_slice(const ModelGraphBase* g) noexcept;
// False: not supported, and nothing has changed. PrefillSliceRefused: see above. Any other exception: the chunk is dropped and the slot
// holds pos0 rows.
bool other_prefill_slot_slice_step(ModelGraphBase* g, int slot, int pos0, const int32_t* tokens, int M,
                                   bool compute_logits, PrefillSliceStepResult& out);
// Drops the chunk that is under way: its slot holds pos0 rows. False: there was none.
bool other_abort_prefill_slot_slice(ModelGraphBase* g) noexcept;
// A chunk is under way in some slot: the serial path refuses to run until it is done or dropped.
bool other_has_active_prefill_slice(const ModelGraphBase* g) noexcept;

// Serve `PARK` / `UNPARK`: DenseGraph on one card, without an image encoder or disk checkpoints. B70_OTHER_PARK=0 turns it off.
// The handle holds a copy of every weight buffer in private anonymous memory, with an XXH64 per 16 MiB. It does not hold sequences, K/V
// or the host prefix cache: the caller has dropped those once it destroys the graph.
struct ParkedDenseHandle;
bool other_supports_park(const ModelGraphBase* g);
// Copies the weights and leaves the graph as it is: the caller destroys it, which empties the card. False: not supported. If it throws,
// there is no handle and the graph is unchanged. out_bytes: the anonymous memory of the handle, in whole pages.
bool other_park_dense_weights(ModelGraphBase* g, ParkedDenseHandle** out_handle, size_t* out_bytes);
// A new graph from the handle, without any disk access. All of the handle is verified before the card is touched: a changed bit is a
// std::runtime_error. The caller owns the handle before and after, also when this throws, and may try again.
std::unique_ptr<ModelGraphBase> other_unpark_dense_graph(ParkedDenseHandle* h, const std::vector<int>& cards, int max_ctx, bool q8_kv,
                                                         int slots, QualityMode mode);
void other_park_destroy(ParkedDenseHandle* h) noexcept;   // null is fine

// ---- The host half of `WR` ----
namespace wide_prefix {

inline constexpr size_t kMinGainTokens = 64;   // PrefixLcpTracker::kMinGainTokens, whose header only the graphs include

// What the saved prefixes need to know of one wide slot.
struct SlotState {
    std::vector<int32_t> ids;   // the tokens behind rows [0, ids.size()), as long as ok
    bool ok = true;             // false: unknown until the slot restarts at 0
    int lcp_target = 0;         // save a checkpoint when the slot holds as many tokens. 0: none
    size_t lcp_saved = 0;       // rows that the last WR restored
    bool lcp_armed = false;     // a WR, and no chunk since

    // Rows [pos, pos + n) hold these tokens now, and nothing after them counts. Without memory the slot only loses its snapshots.
    void write(int pos, const int32_t* tokens, int n) noexcept {
        if (pos == 0) {
            ids.clear();
            ok = true;
        }
        if (!ok) return;
        if (pos < 0 || n < 0 || size_t(pos) > ids.size() || (n > 0 && !tokens)) return forget();
        try {
            ids.resize(size_t(pos));
            if (n > 0) ids.insert(ids.end(), tokens, tokens + n);
        } catch (...) {
            forget();
        }
    }
    // The slot now holds the first n rows of another one.
    void copy_from(const SlotState& src, int n) noexcept {
        clear_lcp();
        if (!src.holds(n)) return forget();
        try {
            ids.assign(src.ids.begin(), src.ids.begin() + n);
            ok = true;
        } catch (...) {
            forget();
        }
    }
    void forget() noexcept {
        ids.clear();
        ok = false;
    }
    void clear_lcp() noexcept {
        lcp_target = 0;
        lcp_saved = 0;
        lcp_armed = false;
    }
    void reset() noexcept {
        ids.clear();
        ok = true;
        clear_lcp();
    }
    bool holds(int n) const noexcept { return ok && n > 0 && size_t(n) <= ids.size(); }
};

// Rows after which WC has to stop for a checkpoint, 0 for none. At least one row of the prompt stays behind it. As in Muse.
inline int lcp_target(size_t planned, size_t restored, int n, size_t minimum, int hint, int ctx, bool enabled) noexcept {
    if (!enabled || n < 2 || ctx < 2 || restored > std::numeric_limits<size_t>::max() - kMinGainTokens) return 0;
    const size_t lo = std::max(minimum, restored + kMinGainTokens);
    const size_t hi = size_t(std::min(n, ctx) - 1);
    if (lo > hi) return 0;
    if (hint > 0) planned = std::max(planned, std::clamp(size_t(hint), lo, hi));
    return planned >= lo && planned <= hi ? int(planned) : 0;
}
// A chunk at 0 keeps the target of a WR just before it that restored nothing. Anything else restarts the slot.
inline constexpr bool clear_lcp_on_pos0(bool armed, size_t saved) noexcept { return !armed || saved > 0; }
// Length of the longest saved prefix of a prompt, itself excluded: the snapshot of the whole prompt must not evict it.
template <class Cache, class Key>
size_t shared_prefix(Cache& cache, const Key& key, const std::vector<int32_t>& ids) {
    if (ids.size() < 2) return 0;
    const auto* hit = cache.find_longest_prefix(key, ids.data(), ids.size() - 1, /*touch=*/false, /*allow_exact_without_next=*/true);
    return hit ? hit->tokens.size() : 0;
}

// The drivers of WR and of the end of WC, for DenseGraph and Gemma4Graph. G has hc (hc_glue::GraphHostCache), hc_key(), hc_wide_slots(),
// hc_max_ctx(), slot_prefix_ (a SlotState per slot), prefix_lcp_ (PrefixLcpTracker), slot_rows(slot), and
//   checked_hc_hit(hit): the hit, or null for a miss or a snapshot that changed in memory;
//   load_slot_snapshot(slot, entry): its rows into the slot. If that throws, the slot is empty;
//   save_slot_rows(slot, ids, next_tok, protect): the rows of the slot into the cache, with their digests. False: not saved.

// Saves what the slot holds. protect: length of a saved prefix of it that must not make room for it.
template <class G>
bool save_slot(G& g, int slot, int32_t next_tok, size_t protect) {
    const SlotState& st = g.slot_prefix_[static_cast<size_t>(slot)];
    const int rows = g.slot_rows(slot);
    return st.holds(rows) && st.ids.size() == static_cast<size_t>(rows) && g.save_slot_rows(slot, st.ids, next_tok, protect);
}

// The caller has checked the arguments.
template <class G>
void restore(G& g, int slot, const int32_t* tokens, int n, int lcp_hint, bool lcp_on, int& out_restored, int& out_lcp_target) {
    auto& cache = g.hc.cache;
    int restored = 0;
    // Never the whole prompt: WC needs a row to score.
    if (const auto* hit = g.checked_hc_hit(cache.find_longest_prefix(g.hc_key(), tokens, static_cast<size_t>(n - 1), /*touch=*/true,
                                                                     /*allow_exact_without_next=*/true))) {
        g.load_slot_snapshot(slot, *hit);
        restored = static_cast<int>(hit->tokens.size());
        g.slot_prefix_[static_cast<size_t>(slot)].write(0, hit->tokens.data(), restored);
    }
    const size_t minimum = cache.min_tokens();
    const size_t planned = g.prefix_lcp_.plan_checkpoint(tokens, static_cast<size_t>(n), static_cast<size_t>(restored), minimum, lcp_on);
    SlotState& st = g.slot_prefix_[static_cast<size_t>(slot)];
    st.lcp_target = lcp_target(planned, static_cast<size_t>(restored), n, minimum, lcp_hint, g.hc_max_ctx(), lcp_on);
    st.lcp_saved = static_cast<size_t>(restored);
    st.lcp_armed = true;
    out_restored = restored;
    out_lcp_target = st.lcp_target;
    // Last, and optional: without memory for it, only later prompts miss a checkpoint.
    if (lcp_on) {
        try { g.prefix_lcp_.record(tokens, static_cast<size_t>(n)); }
        catch (const std::bad_alloc&) {}
    }
}

// Before and after the pass of prefill_slot_chunk().
template <class G>
void begin_chunk(G& g, int slot, int pos0) noexcept {
    SlotState& st = g.slot_prefix_[static_cast<size_t>(slot)];
    if (pos0 == 0 && clear_lcp_on_pos0(st.lcp_armed, st.lcp_saved)) st.clear_lcp();
    st.lcp_armed = false;
}
template <class G>
void end_chunk(G& g, int slot, int pos0, const int32_t* tokens, int M, bool scored, int32_t next_tok) {
    SlotState& st = g.slot_prefix_[static_cast<size_t>(slot)];
    st.write(pos0, tokens, M);
    const int rows = pos0 + M;
    if (st.lcp_target > 0 && rows >= st.lcp_target) {
        if (rows == st.lcp_target && !scored && save_slot(g, slot, -1, 0)) st.lcp_saved = static_cast<size_t>(rows);
        st.lcp_target = 0;
    }
    if (!scored) return;
    if (g.hc.active(g.hc_wide_slots())) save_slot(g, slot, next_tok, shared_prefix(g.hc.cache, g.hc_key(), st.ids));
    st.clear_lcp();
}

} // namespace wide_prefix

// ---- The host half of `PARK` ----
namespace park {

inline constexpr size_t kSlabBytes = size_t(16) << 20;
inline constexpr uint32_t kNoBlob = UINT32_MAX;
inline constexpr size_t kMinRamLeft = size_t(2) << 30;   // PARK refuses rather than to push the machine into swap

struct BufferRef {
    const void* ptr = nullptr;   // null: this model has no such weight
    size_t bytes = 0;
};
// Each buffer once, however many weights use it: a tied lm_head is token_embd.
struct BlobPlan {
    std::vector<uint32_t> blob_of;   // one per reference: its blob, or kNoBlob
    std::vector<BufferRef> blobs;    // in order of first use
    size_t payload_bytes = 0;
};
inline BlobPlan plan_blobs(const std::vector<BufferRef>& refs) {
    BlobPlan plan;
    plan.blob_of.reserve(refs.size());
    std::unordered_map<const void*, uint32_t> seen;
    for (const BufferRef& r : refs) {
        if (!r.ptr) {
            plan.blob_of.push_back(kNoBlob);
            continue;
        }
        if (r.bytes == 0) throw std::logic_error("park: a weight without bytes");
        if (seen.find(r.ptr) == seen.end() && plan.blobs.size() >= kNoBlob)
            throw std::length_error("park: too many buffers");
        const auto [it, fresh] = seen.try_emplace(r.ptr, uint32_t(plan.blobs.size()));
        if (fresh) {
            if (r.bytes > std::numeric_limits<size_t>::max() - plan.payload_bytes) throw std::length_error("park: too many bytes");
            plan.blobs.push_back(r);
            plan.payload_bytes += r.bytes;
        } else if (plan.blobs[it->second].bytes != r.bytes) {
            throw std::logic_error("park: two weights share a buffer but not its size");
        }
        plan.blob_of.push_back(it->second);
    }
    // A weight inside the buffer of another would come back as a copy of its own. No graph does that today: refuse, do not guess.
    std::vector<BufferRef> sorted = plan.blobs;
    std::sort(sorted.begin(), sorted.end(), [](const BufferRef& a, const BufferRef& b) { return std::less<const void*>{}(a.ptr, b.ptr); });
    for (size_t i = 1; i < sorted.size(); ++i)
        if (reinterpret_cast<uintptr_t>(sorted[i].ptr) - reinterpret_cast<uintptr_t>(sorted[i - 1].ptr) < sorted[i - 1].bytes)
            throw std::logic_error("park: two weight buffers overlap");
    return plan;
}

// One weight buffer in ordinary pageable memory: never a mapped file.
struct Slab {
    PageAlignedBuffer<uint8_t> data;
    ram_integrity::SlabDigestTable digests;

    void seal() { digests.compute(data.data(), data.count, kSlabBytes); }
    ram_integrity::SlabMismatch check() const { return digests.verify_all(data.data(), data.count, kSlabBytes); }
};
inline size_t page_padded(size_t bytes) noexcept {
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    if (bytes > kMax - (PAGE_ALIGN_BYTES - 1)) return kMax;
    return (bytes + PAGE_ALIGN_BYTES - 1) & ~(PAGE_ALIGN_BYTES - 1);
}
inline size_t anonymous_bytes(const std::vector<BufferRef>& blobs) noexcept {
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    size_t total = 0;
    for (const BufferRef& b : blobs) {
        const size_t p = page_padded(b.bytes);
        if (p > kMax - total) return kMax;
        total += p;
    }
    return total;
}
// Throws unless every byte is as it was when the slab was sealed.
inline void verify_slabs(const std::vector<Slab>& slabs) {
    for (size_t i = 0; i < slabs.size(); ++i)
        if (const auto bad = slabs[i].check(); !bad.ok)
            throw std::runtime_error("PARKED-WEIGHTS MISMATCH buffer " + std::to_string(i) + " of " + std::to_string(slabs.size()) + ": " +
                                     ram_integrity::format_mismatch(bad) + "; load the model from disk again");
}

// Memory the machine can give without swapping. 0: unknown.
inline size_t mem_available_bytes(const char* path = "/proc/meminfo") noexcept {
    if (!path) return 0;
    std::FILE* f = std::fopen(path, "r");
    if (!f) return 0;
    char line[256];
    unsigned long long kib = 0;
    while (std::fgets(line, sizeof(line), f))
        if (std::sscanf(line, "MemAvailable: %llu kB", &kib) == 1) break;
    std::fclose(f);
    constexpr size_t kMaxKib = std::numeric_limits<size_t>::max() >> 10;
    return kib > kMaxKib ? std::numeric_limits<size_t>::max() : (size_t(kib) << 10);
}
inline bool ram_fits(size_t need, size_t available) noexcept {
    return available == 0 || (available > kMinRamLeft && need <= available - kMinRamLeft);
}

} // namespace park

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
