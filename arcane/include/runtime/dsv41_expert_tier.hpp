#pragma once
// Wave-22T — host-side placement and exact gate/up/down streaming. No device runtime dependency.
// A rank owns one pool. Divide the host-wide RAM allowance among ranks before constructing them.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>

namespace b70::dsv41_tier {

inline constexpr uint64_t kGiB = 1ULL << 30;

struct MemInfoSnapshot {
    uint64_t total_bytes = 0, available_bytes = 0;

    static MemInfoSnapshot read(const char* path = "/proc/meminfo") {
        std::ifstream in(path);
        MemInfoSnapshot mem;
        bool total = false, available = false;
        std::string key, unit, rest;
        while (in >> key) {
            if (key == "MemTotal:" || key == "MemAvailable:") {
                uint64_t kb;
                if (!(in >> kb >> unit) || unit != "kB" || kb > UINT64_MAX / 1024)
                    throw std::runtime_error("invalid meminfo value");
                if (key == "MemTotal:") {
                    mem.total_bytes = kb * 1024;
                    total = true;
                } else {
                    mem.available_bytes = kb * 1024;
                    available = true;
                }
                if (total && available) return mem;
            }
            std::getline(in, rest);
        }
        throw std::runtime_error("missing MemTotal or MemAvailable");
    }
};

namespace detail {
inline uint64_t parse_uint(std::string_view s, uint64_t limit, const char* error) {
    if (s.empty()) throw std::invalid_argument(error);
    uint64_t n;
    auto result = std::from_chars(s.data(), s.data() + s.size(), n);
    if (result.ec != std::errc{} || result.ptr != s.data() + s.size() || n > limit)
        throw std::invalid_argument(error);
    return n;
}
}  // namespace detail

// For callers without an option parser. The value borrows argv's lifetime.
inline const char* moe_host_gb_arg(std::span<const char* const> argv) {
    constexpr std::string_view option = "--moe-host-gb";
    const char* value = nullptr;
    for (size_t i = 0; i < argv.size(); ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--") break;
        if (arg == option) {
            if (++i == argv.size()) throw std::invalid_argument("missing --moe-host-gb value");
            value = argv[i];
        } else if (arg.starts_with("--moe-host-gb=")) {
            value = argv[i] + option.size() + 1;
        }
    }
    return value;
}

// Pass the value of --moe-host-gb, or nullptr for environment/default. Explicit GiB bypass auto caps.
inline uint64_t plan_tier1_host_bytes(uint64_t needed_offload_bytes, MemInfoSnapshot mem,
                                      const char* cli_value = nullptr) {
    const char* config = cli_value ? cli_value : std::getenv("B70_MOE_HOST_GB");
    if (config && std::string_view(config) != "auto") {
        uint64_t gb = detail::parse_uint(config, UINT64_MAX / kGiB, "--moe-host-gb expects auto or unsigned GiB");
        return std::min(needed_offload_bytes, gb * kGiB);
    }
    const bool small = mem.total_bytes <= 24 * kGiB;
    const uint64_t reserve = (small ? 4 : 16) * kGiB;
    const uint64_t avail = std::min(mem.available_bytes, mem.total_bytes);
    if (avail <= reserve) return 0;
    const uint64_t free = avail - reserve;
    return std::min(needed_offload_bytes, small ? std::min(2 * kGiB, free * 2 / 5) : free);
}

inline uint64_t plan_tier1_host_bytes(uint64_t needed_offload_bytes, const char* cli_value = nullptr) {
    return plan_tier1_host_bytes(needed_offload_bytes, MemInfoSnapshot::read(), cli_value);
}

enum class TierKind { Tier0Vram, Tier1HostRam, Tier2Nvme };

struct WeightSlice {
    size_t shard_idx;
    uint64_t file_offset;
    size_t byte_len;
};

inline constexpr bool is_sector_aligned(const WeightSlice& s) noexcept {
    return s.byte_len && (s.file_offset | s.byte_len) % 512 == 0;
}

// Wave-23F. GGUF expert slices are 32-byte aligned, almost never 512-byte aligned. A framed read
// covers [file_offset - head, round_up(file_offset + byte_len)) at 4 KiB granularity, which also
// satisfies 512-byte sector devices. The payload starts at frame + head. Bytes past EOF are not read.
inline constexpr size_t kDirectAlign = 4096;

inline constexpr size_t frame_head(const WeightSlice& s) noexcept {
    return static_cast<size_t>(s.file_offset % kDirectAlign);
}

// Callers validate the extent first (ExpertDesc::bytes bounds it below off_t's maximum).
inline constexpr size_t framed_len(const WeightSlice& s) noexcept {
    return (frame_head(s) + s.byte_len + kDirectAlign - 1) / kDirectAlign * kDirectAlign;
}

// Sector-aligned slices keep their exact-offset direct path. Any other slice of at least one page
// is framed. A misaligned sub-page slice stays buffered: its framed read costs a whole page or two
// for less than one page of payload, which the page cache serves at least as well.
inline constexpr bool prefers_direct(const WeightSlice& s) noexcept {
    return is_sector_aligned(s) || s.byte_len >= kDirectAlign;
}

// B70_DSV41_TIER2_DIRECT=1 (default) allows O_DIRECT. 0 opens no direct descriptor anywhere in the
// pool (Tier 1 load and Tier 2 streaming), so every read is buffered + POSIX_FADV_DONTNEED for A/B.
inline bool tier2_direct_enabled() {
    const char* v = std::getenv("B70_DSV41_TIER2_DIRECT");
    return !v || detail::parse_uint(v, 1, "B70_DSV41_TIER2_DIRECT expects 0 or 1") == 1;
}

// Wave-23H. B70_DSV41_TIER2_SLICE_PAR=1 (default) lets the caller stream Tier 2 per gate/up/down slice
// (fetch_tier2_batch_slices: three work items per expert, double-buffered slots per worker). 0 keeps the
// whole-expert span path. The pool honours both; the flag only tells the caller which one to use.
inline bool tier2_slice_par_enabled() {
    const char* v = std::getenv("B70_DSV41_TIER2_SLICE_PAR");
    return !v || detail::parse_uint(v, 1, "B70_DSV41_TIER2_SLICE_PAR expects 0 or 1") == 1;
}

// Pool-wide read counters, one per pread that returned data. *_bytes count bytes transferred,
// so direct_bytes includes frame padding. fallback_events counts direct reads finished buffered:
// an EINVAL/EOPNOTSUPP rejection (which also disables direct reads on that shard) or a short
// direct read that made no progress past the bytes already held.
struct Tier2Stats {
    uint64_t direct_reads = 0, buffered_reads = 0, direct_bytes = 0, buffered_bytes = 0, fallback_events = 0;
};

struct ExpertDesc {
    uint32_t layer, global_expert_id;
    WeightSlice gate, up, down;
    uint32_t hotness = 0;

    size_t bytes() const {
        size_t total = 0;
        for (auto s : {gate, up, down}) {
            constexpr uint64_t end = std::numeric_limits<off_t>::max();
            if (!s.byte_len || s.file_offset > end || s.byte_len > end - s.file_offset ||
                s.byte_len > SIZE_MAX - total)
                throw std::invalid_argument("invalid expert slice extent");
            total += s.byte_len;
        }
        return total;
    }
};

struct Placement {
    TierKind tier = TierKind::Tier2Nvme;
    size_t byte_offset = 0;  // packed offset within permanent VRAM or host storage
};

struct TierPlan {
    std::vector<Placement> placement;  // indexed in caller descriptor order
    size_t total_expert_bytes = 0, max_expert_bytes = 0;
    size_t tier0_bytes = 0, tier1_bytes = 0, tier2_experts = 0;
    size_t probation_slots = 0;  // reserved after permanent Tier 0
};

inline TierPlan plan_tiers(std::span<const ExpertDesc> experts, size_t vram_expert_budget_bytes,
                           size_t host_budget_bytes, size_t probation_slots) {
    TierPlan p;
    p.placement.resize(experts.size());
    std::vector<size_t> order(experts.size());
    std::iota(order.begin(), order.end(), size_t{0});
    auto key = [&](size_t i) { return std::pair{experts[i].layer, experts[i].global_expert_id}; };
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return key(a) < key(b); });
    for (size_t j = 0; j < order.size(); ++j) {
        if (j && key(order[j - 1]) == key(order[j])) throw std::invalid_argument("duplicate expert");
        size_t n = experts[order[j]].bytes();
        if (n > SIZE_MAX - p.total_expert_bytes) throw std::invalid_argument("expert size overflow");
        p.total_expert_bytes += n;
        p.max_expert_bytes = std::max(p.max_expert_bytes, n);
    }
    if (p.total_expert_bytes > vram_expert_budget_bytes) {
        if (probation_slots > vram_expert_budget_bytes / p.max_expert_bytes)
            throw std::invalid_argument("probation exceeds VRAM budget");
        p.probation_slots = probation_slots;
        vram_expert_budget_bytes -= probation_slots * p.max_expert_bytes;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return experts[a].hotness > experts[b].hotness;
        });
    }
    for (size_t i : order) {
        size_t n = experts[i].bytes();
        if (n <= vram_expert_budget_bytes - p.tier0_bytes) {
            p.placement[i] = {TierKind::Tier0Vram, p.tier0_bytes};
            p.tier0_bytes += n;
        } else if (n <= host_budget_bytes - p.tier1_bytes) {
            p.placement[i] = {TierKind::Tier1HostRam, p.tier1_bytes};
            p.tier1_bytes += n;
        } else {
            ++p.tier2_experts;
        }
    }
    return p;
}

namespace detail {
using Buffer = std::unique_ptr<uint8_t, decltype(&std::free)>;

inline Buffer allocate(size_t alignment, size_t bytes) {
    void* p = nullptr;
    if (::posix_memalign(&p, alignment, bytes) != 0) throw std::bad_alloc();
    return Buffer(static_cast<uint8_t*>(p), &std::free);
}

struct Shard {
    int buffered = -1, direct = -1;
    std::atomic<bool> use_direct{false};
    Shard() = default;
    Shard(const Shard&) = delete;
    Shard& operator=(const Shard&) = delete;
    ~Shard() {
        if (direct >= 0) ::close(direct);
        if (buffered >= 0) ::close(buffered);
    }

    // Keep both descriptors alive through worker shutdown. A filesystem may accept O_DIRECT
    // but reject sector-aligned requests at pread time, including after a short read.
    void open(const std::string& path, bool want_direct) {
        do { buffered = ::open(path.c_str(), O_RDONLY | O_CLOEXEC); } while (buffered < 0 && errno == EINTR);
        if (buffered < 0) throw std::runtime_error("cannot open expert shard " + path);
        (void)::posix_fadvise(buffered, 0, 0, POSIX_FADV_RANDOM);
#ifdef O_DIRECT
        if (want_direct) {
            do { direct = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT); }
            while (direct < 0 && errno == EINTR);
            if (direct >= 0) {
                struct stat st_b{}, st_d{};
                if (::fstat(buffered, &st_b) != 0 || ::fstat(direct, &st_d) != 0 ||
                    st_b.st_dev != st_d.st_dev || st_b.st_ino != st_d.st_ino) {
                    ::close(direct);
                    direct = -1;
                    ::close(buffered);
                    buffered = -1;
                    use_direct = false;
                    throw std::runtime_error("expert shard changed during open: " + path);
                }
                use_direct = true;
            }
        }
#else
        (void)want_direct;
#endif
    }
};

inline size_t checked_add(size_t a, size_t b) {
    if (b > SIZE_MAX - a) throw std::invalid_argument("expert frame size overflow");
    return a + b;
}

struct ExpertReadFrame {
    size_t total = 0, largest = 0;

    void add(const WeightSlice& slice) {
        const size_t bytes = framed_len(slice);
        total = checked_add(total, bytes);
        largest = std::max(largest, bytes);
    }
};

struct Tier2ReadFrames {
    size_t whole = 0, slice = 0;

    void include(const ExpertReadFrame& frame) {
        whole = std::max(whole, frame.total);
        slice = std::max(slice, frame.largest);
    }

    // Span reads need a whole expert; per-slice reads use two slots per worker.
    size_t per_worker() const { return std::max(whole, checked_add(slice, slice)); }
};
}  // namespace detail

// Sizing for a validated placement; shares the pool's worker-buffer calculation and does no I/O.
inline size_t planned_tier2_worker_bytes(std::span<const ExpertDesc> experts, const TierPlan& plan) {
    if (!plan.tier2_experts) return 0;
    detail::Tier2ReadFrames frames;
    for (size_t i = 0; i < experts.size(); ++i) {
        if (plan.placement[i].tier != TierKind::Tier2Nvme) continue;
        const auto& e = experts[i];
        detail::ExpertReadFrame frame;
        for (const auto s : {e.gate, e.up, e.down}) frame.add(s);
        frames.include(frame);
    }
    return frames.per_worker();
}

// consume must finish using the bytes before returning. It can copy to a caller-owned buffer or
// perform a waited device transfer. Batch callbacks can run concurrently and in any order.
// Return zero for success, otherwise an errno value. A permanent VRAM hit needs no callback.
// The legacy request receives gate|up|down contiguously from a 4 KiB-aligned address.
struct FetchRequest {
    size_t expert_index;
    void* context;
    int (*consume)(void*, size_t, std::span<const uint8_t>) noexcept;
};

// Zero-copy form: each span points into the worker's read frame, so the three spans are neither
// contiguous nor aligned (data() % 4096 == file_offset % 4096 for a streamed slice).
struct ExpertSpans {
    std::span<const uint8_t> gate, up, down;
};

struct FetchRequest3 {
    size_t expert_index = 0;
    void* context = nullptr;
    int (*consume)(void* context, size_t expert_index, ExpertSpans data) noexcept = nullptr;
};

// Wave-23H per-slice form. part: 0 gate, 1 up, 2 down. data points into slot `slot` (0 or 1) of worker
// `worker_id`'s bounce buffer (data() % 4096 == file_offset % 4096 for a streamed slice). Without a
// wait_slot callback consume_slice must finish with the bytes before returning. With one, it may only
// queue an asynchronous copy: the pool calls wait_slot(worker_id, slot) before it overwrites that slot
// and before the worker leaves the batch, on success and on error alike.
//
// Wave-24E: consume_chunk (optional, takes precedence over consume_slice) also receives the byte offset of data
// inside the matrix. With a nonzero chunk size (set_slice_chunk_bytes / B70_DSV41_TIER2_CHUNK_KB) the pool cuts
// each slice at chunk-size multiples of the 4 KiB-aligned file frame, so every chunk after the first starts on a
// 4 KiB file boundary and the chunks tile [0, byte_len) exactly once. Chunk size 0 delivers whole slices (offset 0).
struct FetchSliceRequest {
    size_t expert_index = 0;
    void* context = nullptr;
    int (*consume_slice)(void* context, size_t expert_index, int part, size_t worker_id, size_t slot,
                         std::span<const uint8_t> data) noexcept = nullptr;
    int (*consume_chunk)(void* context, size_t expert_index, int part, size_t offset, size_t worker_id, size_t slot,
                         std::span<const uint8_t> data) noexcept = nullptr;
};

// Wave-24E. B70_DSV41_TIER2_CHUNK_KB: default chunk size for consume_chunk requests, 0 (whole slices, the
// default) or a multiple of 4 KiB of at least 8 KiB. Delivered bytes are identical at every size.
inline constexpr size_t kMinTier2Chunk = 2 * kDirectAlign;

inline bool valid_tier2_chunk_bytes(size_t bytes) noexcept {
    return !bytes || (bytes >= kMinTier2Chunk && bytes % kDirectAlign == 0 && bytes <= (size_t{1} << 30));
}

inline size_t tier2_chunk_bytes_env() {
    const char* v = std::getenv("B70_DSV41_TIER2_CHUNK_KB");
    if (!v || !*v) return 0;
    const size_t bytes =
        size_t(detail::parse_uint(v, size_t{1} << 20, "B70_DSV41_TIER2_CHUNK_KB expects 0..1048576 (KiB)")) * 1024;
    if (!valid_tier2_chunk_bytes(bytes))
        throw std::invalid_argument("B70_DSV41_TIER2_CHUNK_KB must be 0 or a multiple of 4 that is at least 8");
    return bytes;
}

// Cut points sit at chunk_bytes multiples of the slice's framed coordinates (frame_head(s) + byte offset), so
// every chunk after the first starts on a 4 KiB file boundary. With chunk_bytes >= 8 KiB the first chunk is longer
// than a page; a tail shorter than a page is folded into the previous chunk. Either way every chunk of a slice of
// at least one page keeps prefers_direct(), so chunking never turns a direct read into a buffered one.
inline size_t tier2_chunk_count(const WeightSlice& s, size_t chunk_bytes) noexcept {
    if (!chunk_bytes || s.byte_len <= chunk_bytes) return 1;
    const size_t framed_end = frame_head(s) + s.byte_len;
    size_t n = (framed_end + chunk_bytes - 1) / chunk_bytes;
    if (n > 1 && framed_end - (n - 1) * chunk_bytes < kDirectAlign) --n;
    return n;
}

// Chunk k (k < tier2_chunk_count) as {byte offset inside the slice, length}.
inline std::pair<size_t, size_t> tier2_chunk(const WeightSlice& s, size_t chunk_bytes, size_t k) noexcept {
    const size_t n = tier2_chunk_count(s, chunk_bytes);
    if (n == 1) return {0, s.byte_len};
    const size_t head = frame_head(s);
    const size_t begin = k ? k * chunk_bytes - head : 0;
    const size_t end = k + 1 == n ? s.byte_len : (k + 1) * chunk_bytes - head;
    return {begin, end - begin};
}

// One missing expert. Each callback receives a non-overlapping part of gate,
// up or down at the original byte offset within that matrix. It must finish
// using the bytes before it returns, including on failure.
struct FetchQuarterRequest {
    size_t expert_index;
    void* context;
    int (*consume)(void* context, int part, size_t offset, std::span<const uint8_t> data) noexcept;
    std::array<size_t, 3> lengths;
};

class Dsv41TieredExpertPool {
public:
    // Injected readers follow pread's contract (no exceptions, errors via -1 and errno).
    using ReadFn = ssize_t (*)(int, void*, size_t, off_t);

    Dsv41TieredExpertPool(std::span<const ExpertDesc> experts, std::span<const std::string> paths,
                          size_t vram_budget, size_t host_budget, size_t probation_slots,
                          size_t workers = 2, ReadFn read_fn = ::pread)
        : plan_(plan_tiers(experts, vram_budget, host_budget, probation_slots)), read_(read_fn) {
        if (!plan_.tier1_bytes && !plan_.tier2_experts) return;
        if (!read_ || (plan_.tier2_experts && !workers)) throw std::invalid_argument("invalid expert reader");
        const bool allow_direct = tier2_direct_enabled();
        experts_.assign(experts.begin(), experts.end());
        shards_ = std::make_unique<detail::Shard[]>(paths.size());
        std::vector<bool> used(paths.size()), direct(paths.size());
        size_t tier1_frame = 0;
        detail::Tier2ReadFrames tier2_frames;
        for (size_t i = 0; i < experts.size(); ++i) {
            const TierKind tier = plan_.placement[i].tier;
            if (tier == TierKind::Tier0Vram) continue;
            const auto& e = experts[i];
            detail::ExpertReadFrame frame;
            for (auto s : {e.gate, e.up, e.down}) {
                if (s.shard_idx >= paths.size()) throw std::invalid_argument("unknown expert shard");
                used[s.shard_idx] = true;
                const bool want = allow_direct && prefers_direct(s);
                if (want) direct[s.shard_idx] = true;
                if (want && tier == TierKind::Tier1HostRam && !is_sector_aligned(s))
                    tier1_frame = std::max(tier1_frame, framed_len(s));
                frame.add(s);
            }
            if (tier == TierKind::Tier2Nvme) tier2_frames.include(frame);
        }
        // Keep separate accessors for the whole-expert span and the actual double-slot allocation.
        bounce_bytes_ = tier2_frames.whole;
        max_slice_frame_ = tier2_frames.slice;
        bounce_alloc_bytes_ = tier2_frames.per_worker();
        for (size_t i = 0; i < paths.size(); ++i)
            if (used[i]) shards_[i].open(paths[i], direct[i]);

        if (plan_.tier1_bytes) load_tier1(tier1_frame);
        if (!plan_.tier2_experts) {
            shards_.reset();  // RAM covers the entire offload. No more file I/O for this rank.
            return;
        }
        for (size_t i = 0; i < workers; ++i)
            bounce_.push_back(detail::allocate(kDirectAlign, bounce_alloc_bytes_));
        // The submitting thread is worker 0. All other workers live for the lifetime of the pool.
        try {
            for (size_t i = 1; i < workers; ++i) threads_.emplace_back([this, i] { worker(i); });
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~Dsv41TieredExpertPool() { shutdown(); }
    const TierPlan& plan() const noexcept { return plan_; }
    size_t buffer_count() const noexcept { return bounce_.size(); }
    size_t bounce_bytes() const noexcept { return bounce_bytes_; }
    size_t bounce_alloc_bytes() const noexcept { return bounce_alloc_bytes_; }
    size_t max_slice_frame() const noexcept { return max_slice_frame_; }
    size_t slice_chunk_bytes() const noexcept { return chunk_bytes_.load(std::memory_order_acquire); }
    bool external_bounce() const noexcept { return !external_bounce_.empty(); }
    const uint8_t* bounce_buffer(size_t worker_id) const noexcept {
        return worker_id < bounce_.size() ? bounce_at(worker_id) : nullptr;
    }

    // Wave-24E. Chunk size for consume_chunk slice requests (see FetchSliceRequest); 0 delivers whole slices.
    // Waits for any batch in flight. Throws std::invalid_argument for a size valid_tier2_chunk_bytes rejects.
    void set_slice_chunk_bytes(size_t bytes) {
        if (!valid_tier2_chunk_bytes(bytes)) throw std::invalid_argument("invalid Tier 2 chunk size");
        std::lock_guard lock(submit_);
        chunk_bytes_.store(bytes, std::memory_order_release);
    }

    // Wave-24E. Replace the pool's own worker bounce buffers by caller-owned ones (e.g. pinned USM host memory,
    // so the caller's device copy needs no pageable staging and can run asynchronously with wait_slot). One
    // buffer per worker, 4 KiB aligned, at least bounce_alloc_bytes() each, pairwise disjoint; they must stay
    // valid until the pool is destroyed. The pool's own buffers are freed, so the host footprint does not grow.
    // Waits for any batch in flight. Throws std::invalid_argument (pool unchanged) on any violation.
    void use_external_bounce(std::span<uint8_t* const> buffers, size_t bytes_each) {
        std::lock_guard lock(submit_);
        if (!plan_.tier2_experts || buffers.size() != bounce_.size() || bytes_each < bounce_alloc_bytes_)
            throw std::invalid_argument("external bounce: wrong count or size");
        for (size_t i = 0; i < buffers.size(); ++i) {
            const auto a = reinterpret_cast<uintptr_t>(buffers[i]);
            if (!buffers[i] || a % kDirectAlign || a > UINTPTR_MAX - bytes_each)
                throw std::invalid_argument("external bounce: null, misaligned or wrapping buffer");
            for (size_t j = 0; j < i; ++j) {
                const auto b = reinterpret_cast<uintptr_t>(buffers[j]);
                if (a < b + bytes_each && b < a + bytes_each)
                    throw std::invalid_argument("external bounce: overlapping buffers");
            }
        }
        external_bounce_.assign(buffers.begin(), buffers.end());
        for (auto& b : bounce_) b.reset();
    }

    Tier2Stats tier2_stats() const noexcept {
        constexpr auto relaxed = std::memory_order_relaxed;
        return {stats_.direct_reads.load(relaxed), stats_.buffered_reads.load(relaxed),
                stats_.direct_bytes.load(relaxed), stats_.buffered_bytes.load(relaxed),
                stats_.fallback_events.load(relaxed)};
    }

    int fetch_expert_sync(const FetchRequest& req) {
        if (req.expert_index >= plan_.placement.size()) return EINVAL;
        const auto& p = plan_.placement[req.expert_index];
        if (p.tier == TierKind::Tier0Vram) return 0;
        if (!req.consume) return EINVAL;
        if (p.tier == TierKind::Tier1HostRam)
            return deliver(req, host_.get() + p.byte_offset);
        std::lock_guard lock(submit_);
        return stream(req, 0);
    }

    // Tier 1 hits are packed: the spans are contiguous in host RAM.
    int fetch_expert_sync_spans(const FetchRequest3& req) {
        if (req.expert_index >= plan_.placement.size()) return EINVAL;
        const auto& p = plan_.placement[req.expert_index];
        if (p.tier == TierKind::Tier0Vram) return 0;
        if (!req.consume) return EINVAL;
        if (p.tier == TierKind::Tier1HostRam) {
            const auto& e = experts_[req.expert_index];
            const uint8_t* g = host_.get() + p.byte_offset;
            const uint8_t* u = g + e.gate.byte_len;
            const uint8_t* d = u + e.up.byte_len;
            return req.consume(req.context, req.expert_index,
                               {{g, e.gate.byte_len}, {u, e.up.byte_len}, {d, e.down.byte_len}});
        }
        std::lock_guard lock(submit_);
        return stream_spans(req, 0);
    }

    // Serialized submissions, parallel reads. Callbacks must not re-enter the pool.
    // On error, drain all workers before returning the first error. Discard that batch's output.
    int fetch_tier2_batch(std::span<const FetchRequest> batch) { return submit_batch(batch); }

    // Same workers and lock. No payload byte is copied or moved inside the pool.
    int fetch_tier2_batch_spans(std::span<const FetchRequest3> batch) { return submit_batch(batch); }

    // Wave-23H: 3 * batch.size() slice items (expert-major, gate/up/down) taken dynamically by every
    // worker (the caller is worker 0). Each worker alternates two slots of its bounce buffer when
    // wait_slot is given, so slice i + 1 is read while the caller's copy of slice i is in flight.
    // The first error stops new items; every worker still waits its busy slots before the call returns.
    int fetch_tier2_batch_slices(std::span<const FetchSliceRequest> batch, void* wait_ctx = nullptr,
                                 int (*wait_slot)(void* wait_ctx, size_t worker_id, size_t slot) noexcept = nullptr) {
        return submit_batch(batch, wait_ctx, wait_slot);
    }

    // A single full gate/up/down read leaves one of four workers idle and
    // delays the first copy. Four page-aligned pieces per matrix give all
    // workers work without rereading any page. Keep the original bounce buffers.
    int fetch_tier2_quarters(const FetchQuarterRequest& request) {
        if (request.expert_index >= experts_.size()) return EINVAL;
        const auto& e = experts_[request.expert_index];
        const std::array<size_t, 3> lengths{e.gate.byte_len, e.up.byte_len, e.down.byte_len};
        if (request.lengths != lengths || *std::min_element(lengths.begin(), lengths.end()) < 8 * kDirectAlign)
            return EINVAL;
        return submit_batch(std::span<const FetchQuarterRequest>(&request, 1));
    }

private:
    static constexpr size_t kMaxRead = size_t{1} << 30;  // a multiple of kDirectAlign

    struct Counters {
        std::atomic<uint64_t> direct_reads{0}, buffered_reads{0}, direct_bytes{0}, buffered_bytes{0},
            fallback_events{0};
    };

    TierPlan plan_;
    ReadFn read_;
    std::vector<ExpertDesc> experts_;
    std::unique_ptr<detail::Shard[]> shards_;
    detail::Buffer host_{nullptr, &std::free};
    std::vector<detail::Buffer> bounce_;
    std::vector<uint8_t*> external_bounce_;   // Wave-24E: caller-owned, replaces bounce_ when not empty
    std::atomic<size_t> chunk_bytes_{tier2_chunk_bytes_env()};
    size_t slice_items_ = 0;                  // items of the slice batch in flight (chunks over all slices)
    size_t bounce_bytes_ = 0;
    std::vector<std::thread> threads_;
    std::mutex submit_, mutex_;
    std::condition_variable ready_, done_;
    std::span<const FetchRequest> batch_;
    std::span<const FetchRequest3> spans_batch_;
    std::span<const FetchSliceRequest> slices_batch_;
    const FetchQuarterRequest* quarters_ = nullptr;
    void* wait_ctx_ = nullptr;
    int (*wait_slot_)(void*, size_t, size_t) noexcept = nullptr;
    std::atomic<size_t> next_item_{0};
    size_t max_slice_frame_ = 0, bounce_alloc_bytes_ = 0;
    std::atomic<int> error_{0};
    size_t generation_ = 0, pending_ = 0;
    bool stopping_ = false;
    mutable Counters stats_;

    uint8_t* bounce_at(size_t id) const noexcept {
        return external_bounce_.empty() ? bounce_[id].get() : external_bounce_[id];
    }

    static WeightSlice part_slice(const ExpertDesc& e, int part) noexcept {
        return part == 0 ? e.gate : part == 1 ? e.up : e.down;
    }

    size_t slice_chunks(const FetchSliceRequest& req, int part) const noexcept {
        return req.consume_chunk ? tier2_chunk_count(part_slice(experts_[req.expert_index], part), chunk_bytes_) : 1;
    }

    void load_tier1(size_t frame_bytes) {
        host_ = detail::allocate(2u << 20, plan_.tier1_bytes);
#ifdef MADV_HUGEPAGE
        (void)::madvise(host_.get(), plan_.tier1_bytes, MADV_HUGEPAGE);
#endif
        // One transient frame serves every misaligned Tier 1 slice. Freed before streaming starts.
        detail::Buffer frame{nullptr, &std::free};
        if (frame_bytes) frame = detail::allocate(kDirectAlign, frame_bytes);
        for (size_t i = 0; i < plan_.placement.size(); ++i) {
            const auto& p = plan_.placement[i];
            if (p.tier == TierKind::Tier1HostRam && load_expert(i, host_.get() + p.byte_offset, frame.get()))
                throw std::runtime_error("cannot load Tier 1 expert " + std::to_string(i));
        }
    }

    void disable_direct(detail::Shard& shard) const noexcept {
        shard.use_direct = false;
        stats_.fallback_events.fetch_add(1, std::memory_order_relaxed);
    }

    void account(detail::Shard& shard, bool direct, off_t off, size_t got) const noexcept {
        constexpr auto relaxed = std::memory_order_relaxed;
        if (direct) {
            stats_.direct_reads.fetch_add(1, relaxed);
            stats_.direct_bytes.fetch_add(got, relaxed);
            return;
        }
        stats_.buffered_reads.fetch_add(1, relaxed);
        stats_.buffered_bytes.fetch_add(got, relaxed);
        // Linux ignores partial pages for DONTNEED. Cover both edges even for
        // sub-page weights or a short read. Xe hosts use 4 KiB base pages.
        constexpr off_t page = 4096;
        const off_t start = off - off % page;
        const off_t span = (off - start + static_cast<off_t>(got) + page - 1) / page * page;
        (void)::posix_fadvise(shard.buffered, start, span, POSIX_FADV_DONTNEED);
    }

    // Exact-offset read into dst: direct only while (offset, length, dst) stay sector aligned.
    int read_exact(WeightSlice s, uint8_t* dst) const noexcept {
        auto& shard = shards_[s.shard_idx];
        while (s.byte_len) {
            const bool direct = shard.use_direct && is_sector_aligned(s) &&
                                reinterpret_cast<uintptr_t>(dst) % 512 == 0;
            const size_t n = std::min(s.byte_len, kMaxRead);
            const auto off = static_cast<off_t>(s.file_offset);
            const ssize_t got = read_(direct ? shard.direct : shard.buffered, dst, n, off);
            if (got < 0) {
                const int err = errno;
                if (err == EINTR) continue;
                if (direct && (err == EINVAL || err == EOPNOTSUPP || err == EFAULT)) {
                    disable_direct(shard);
                    continue;
                }
                return err ? err : EIO;
            }
            if (!got || static_cast<size_t>(got) > n) return EIO;
            account(shard, direct, off, static_cast<size_t>(got));
            s.file_offset += got;
            s.byte_len -= got;
            dst += got;
        }
        return 0;
    }

    // Reads s into frame; the payload lands at frame + frame_head(s). Direct reads always start on
    // a 4 KiB boundary: after a short read they restart at the last whole page held, and if that
    // makes no progress the rest is read buffered. A read ending at EOF past the payload is complete.
    int read_framed(WeightSlice s, uint8_t* frame) const noexcept {
        auto& shard = shards_[s.shard_idx];
        const size_t head = frame_head(s), want = head + s.byte_len, frame_len = framed_len(s);
        const uint64_t base = s.file_offset - head;
        bool direct = shard.use_direct && prefers_direct(s) &&
                      reinterpret_cast<uintptr_t>(frame) % kDirectAlign == 0;
        size_t have = direct ? 0 : head;
        while (have < want) {
            const size_t pos = direct ? have / kDirectAlign * kDirectAlign : have;
            const size_t n = std::min((direct ? frame_len : want) - pos, kMaxRead);
            const auto off = static_cast<off_t>(base + pos);
            const ssize_t got = read_(direct ? shard.direct : shard.buffered, frame + pos, n, off);
            if (got < 0) {
                const int err = errno;
                if (err == EINTR) continue;
                if (direct && (err == EINVAL || err == EOPNOTSUPP || err == EFAULT)) {
                    disable_direct(shard);
                    direct = false;
                    have = std::max(have, head);
                    continue;
                }
                return err ? err : EIO;
            }
            if (!got || static_cast<size_t>(got) > n) return EIO;
            account(shard, direct, off, static_cast<size_t>(got));
            if (pos + static_cast<size_t>(got) <= have) {  // short direct read inside held bytes
                stats_.fallback_events.fetch_add(1, std::memory_order_relaxed);
                direct = false;
                have = std::max(have, head);
                continue;
            }
            have = pos + static_cast<size_t>(got);
        }
        return 0;
    }

    int load_expert(size_t i, uint8_t* dst, uint8_t* frame) const noexcept {
        const auto& e = experts_[i];
        for (auto s : {e.gate, e.up, e.down}) {
            const bool framed = frame && !is_sector_aligned(s) && prefers_direct(s) &&
                                shards_[s.shard_idx].use_direct;
            const int rc = framed ? read_framed(s, frame) : read_exact(s, dst);
            if (rc) return rc;
            if (framed) std::memcpy(dst, frame + frame_head(s), s.byte_len);
            dst += s.byte_len;
        }
        return 0;
    }

    int deliver(const FetchRequest& req, const uint8_t* data) const noexcept {
        return req.consume(req.context, req.expert_index, {data, experts_[req.expert_index].bytes()});
    }

    // Contiguous gate|up|down at the bounce base. Slice k is framed at the first page boundary past
    // the compacted prefix, then slid down; frames never overlap bytes already placed, and
    // round_up(sum of earlier lengths) + framed_len(k) <= sum of framed lengths up to k.
    int stream(const FetchRequest& req, size_t worker_id) const noexcept {
        uint8_t* const base = bounce_at(worker_id);
        const auto& e = experts_[req.expert_index];
        size_t cursor = 0;
        for (auto s : {e.gate, e.up, e.down}) {
            const bool framed = shards_[s.shard_idx].use_direct && prefers_direct(s);
            const size_t at = (cursor + kDirectAlign - 1) / kDirectAlign * kDirectAlign;
            const int rc = framed ? read_framed(s, base + at) : read_exact(s, base + cursor);
            if (rc) return rc;
            if (framed && at + frame_head(s) != cursor)
                std::memmove(base + cursor, base + at + frame_head(s), s.byte_len);
            cursor += s.byte_len;
        }
        return deliver(req, base);
    }

    // Frames are packed back to back; each span points at its payload inside its frame.
    int stream_spans(const FetchRequest3& req, size_t worker_id) const noexcept {
        uint8_t* const base = bounce_at(worker_id);
        const auto& e = experts_[req.expert_index];
        std::array<std::span<const uint8_t>, 3> out{};
        size_t at = 0, k = 0;
        for (auto s : {e.gate, e.up, e.down}) {
            if (int rc = read_framed(s, base + at)) return rc;
            out[k++] = {base + at + frame_head(s), s.byte_len};
            at += framed_len(s);
        }
        return req.consume(req.context, req.expert_index, {out[0], out[1], out[2]});
    }

    template <class Request>
    int submit_batch(std::span<const Request> batch, void* wait_ctx = nullptr,
                     int (*wait_slot)(void*, size_t, size_t) noexcept = nullptr) {
        if (batch.empty()) return 0;
        for (const auto& req : batch) {
            bool has_consumer;
            if constexpr (std::is_same_v<Request, FetchSliceRequest>)
                has_consumer = req.consume_slice != nullptr || req.consume_chunk != nullptr;
            else has_consumer = req.consume != nullptr;
            if (!has_consumer || req.expert_index >= plan_.placement.size() ||
                plan_.placement[req.expert_index].tier != TierKind::Tier2Nvme) return EINVAL;
        }
        std::lock_guard submit(submit_);
        {
            std::lock_guard lock(mutex_);
            if constexpr (std::is_same_v<Request, FetchRequest3>) spans_batch_ = batch;
            else if constexpr (std::is_same_v<Request, FetchSliceRequest>) {
                slices_batch_ = batch;
                slice_items_ = 0;
                for (const auto& req : batch)
                    for (int part = 0; part < 3; ++part) slice_items_ += slice_chunks(req, part);
            }
            else if constexpr (std::is_same_v<Request, FetchQuarterRequest>) quarters_ = &batch.front();
            else batch_ = batch;
            wait_ctx_ = wait_ctx;
            wait_slot_ = wait_slot;
            next_item_.store(0, std::memory_order_relaxed);
            error_ = 0;
            pending_ = threads_.size();
            ++generation_;
        }
        ready_.notify_all();
        run_batch(0);
        std::unique_lock lock(mutex_);
        done_.wait(lock, [&] { return pending_ == 0; });
        batch_ = {};
        spans_batch_ = {};
        slices_batch_ = {};
        slice_items_ = 0;
        quarters_ = nullptr;
        wait_ctx_ = nullptr;
        wait_slot_ = nullptr;
        return error_;
    }

    void record_error(int rc) noexcept {
        int expected = 0;
        error_.compare_exchange_strong(expected, rc);
    }

    // Items are expert-major, then gate/up/down, then chunk. Mapping an item walks at most 8 x 3 slices.
    void run_slices(size_t id) noexcept {
        const size_t total = slice_items_;
        uint8_t* const base = bounce_at(id);
        size_t slot = 0;
        bool slot_busy[2]{};
        size_t cursor_item = 0, cursor_req = 0;   // first item of slice (cursor_req / 3, cursor_req % 3)
        for (;;) {
            if (error_.load(std::memory_order_relaxed)) break;
            const size_t item = next_item_.fetch_add(1, std::memory_order_relaxed);
            if (item >= total) break;
            if (slot_busy[slot]) {
                slot_busy[slot] = false;
                if (const int rc = wait_slot_(wait_ctx_, id, slot)) {
                    record_error(rc);
                    break;
                }
            }
            // Items only grow per worker, so the slice cursor moves forward.
            for (;;) {
                const size_t n = slice_chunks(slices_batch_[cursor_req / 3], int(cursor_req % 3));
                if (item < cursor_item + n) break;
                cursor_item += n;
                ++cursor_req;
            }
            const FetchSliceRequest& req = slices_batch_[cursor_req / 3];
            const int part = int(cursor_req % 3);
            const WeightSlice whole = part_slice(experts_[req.expert_index], part);
            WeightSlice s = whole;
            size_t offset = 0;
            if (req.consume_chunk) {
                const auto [begin, len] = tier2_chunk(whole, chunk_bytes_, item - cursor_item);
                offset = begin;
                s.file_offset += begin;
                s.byte_len = len;
            }
            uint8_t* const frame = base + slot * max_slice_frame_;
            if (const int rc = read_framed(s, frame)) {
                record_error(rc);
                break;
            }
            if (wait_slot_) slot_busy[slot] = true;
            const std::span<const uint8_t> data{frame + frame_head(s), s.byte_len};
            const int rc = req.consume_chunk
                               ? req.consume_chunk(req.context, req.expert_index, part, offset, id, slot, data)
                               : req.consume_slice(req.context, req.expert_index, part, id, slot, data);
            if (rc) {
                record_error(rc);
                break;
            }
            if (wait_slot_) slot ^= 1;
        }
        for (size_t k = 0; k < 2; ++k)
            if (slot_busy[k]) {
                slot_busy[k] = false;
                if (const int rc = wait_slot_(wait_ctx_, id, k)) record_error(rc);
            }
    }

    void run_quarters(size_t id) noexcept {
        const auto& request = *quarters_;
        const auto& e = experts_[request.expert_index];
        uint8_t* const frame = bounce_at(id);
        while (!error_.load(std::memory_order_relaxed)) {
            const size_t item = next_item_.fetch_add(1, std::memory_order_relaxed);
            if (item >= 12) break;
            const size_t quarter = item / 3;
            const int part = int(item % 3);
            WeightSlice s = part == 0 ? e.gate : part == 1 ? e.up : e.down;
            const auto cut = [&](size_t i) -> size_t {
                if (!i) return 0;
                if (i == 4) return s.byte_len;
                const size_t head = frame_head(s);
                const size_t split = (s.byte_len / 4) * i + (s.byte_len % 4) * i / 4;
                return (head + split) / kDirectAlign * kDirectAlign - head;
            };
            const size_t offset = cut(quarter);
            s.byte_len = cut(quarter + 1) - offset;
            s.file_offset += offset;
            int rc = read_framed(s, frame);
            if (!rc) rc = request.consume(request.context, part, offset, {frame + frame_head(s), s.byte_len});
            if (rc) record_error(rc);
        }
    }

    void run_batch(size_t id) noexcept {
        if (quarters_) return run_quarters(id);
        if (!slices_batch_.empty()) return run_slices(id);
        const size_t n = batch_.size() + spans_batch_.size();  // one of the two is empty
        for (size_t i = id; i < n; i += bounce_.size()) {
            const int rc = batch_.empty() ? stream_spans(spans_batch_[i], id) : stream(batch_[i], id);
            if (rc) record_error(rc);
        }
    }

    void worker(size_t id) {
        size_t seen = 0;
        std::unique_lock lock(mutex_);
        for (;;) {
            ready_.wait(lock, [&] { return stopping_ || generation_ != seen; });
            if (stopping_) return;
            seen = generation_;
            lock.unlock();
            run_batch(id);
            lock.lock();
            if (--pending_ == 0) done_.notify_one();
        }
    }

    void shutdown() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto& thread : threads_) thread.join();
    }
};

// XEH1 on Intel hosts: little-endian u32 magic/version/layers/experts, u64 model hash,
// layer-major u32 hit scores, then a u32 FNV-1a checksum of all preceding bytes.
struct XehProfile {
    uint32_t n_layers, n_experts;
    uint64_t model_id_hash;
    std::vector<uint32_t> scores;

    XehProfile(uint32_t layers, uint32_t experts, uint64_t model_hash)
        : n_layers(layers), n_experts(experts), model_id_hash(model_hash),
          scores(checked_count(layers, experts)) {}

    size_t index(uint32_t layer, uint32_t expert) const {
        if (layer >= n_layers || expert >= n_experts) throw std::out_of_range("XEH expert index");
        return size_t(layer) * n_experts + expert;
    }

    uint32_t score(uint32_t layer, uint32_t expert) const { return scores.at(index(layer, expert)); }

    void save(const std::string& path) const {
        if (checked_count(n_layers, n_experts) != scores.size()) throw std::invalid_argument("XEH score count");
        const Header header{kMagic, 1, n_layers, n_experts, uint32_t(model_id_hash), uint32_t(model_id_hash >> 32)};
        const uint32_t sum = checksum(header);
        std::string tmp = path + ".tmp.XXXXXX";
        int fd = ::mkostemp(tmp.data(), O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("cannot create temporary XEH");
        std::FILE* out = ::fdopen(fd, "wb");
        bool ok = out && std::fwrite(header.data(), sizeof(header), 1, out) == 1 &&
                  std::fwrite(scores.data(), sizeof(uint32_t), scores.size(), out) == scores.size() &&
                  std::fwrite(&sum, sizeof(sum), 1, out) == 1 && std::fflush(out) == 0 && ::fsync(fd) == 0;
        if ((out ? std::fclose(out) : ::close(fd)) != 0) ok = false;
        if (!ok || ::rename(tmp.c_str(), path.c_str()) != 0) {
            ::unlink(tmp.c_str());
            throw std::runtime_error("cannot commit XEH");
        }
    }

    static XehProfile load(const std::string& path, std::optional<uint64_t> expected_model = std::nullopt) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        const auto length = in.tellg();
        Header h{};
        if (!in.seekg(0) || !in.read(reinterpret_cast<char*>(h.data()), sizeof(h)) ||
            h[0] != kMagic || h[1] != 1)
            throw std::runtime_error("bad XEH header");
        const uint64_t model = (uint64_t(h[5]) << 32) | h[4];
        if (expected_model && model != *expected_model) throw std::runtime_error("XEH model mismatch");
        const size_t bytes = checked_count(h[2], h[3]) * sizeof(uint32_t);
        if (length != std::streamoff(sizeof(h) + bytes + sizeof(uint32_t)))
            throw std::runtime_error("bad XEH length");
        XehProfile profile(h[2], h[3], model);
        uint32_t sum;
        if (!in.read(reinterpret_cast<char*>(profile.scores.data()), bytes) ||
            !in.read(reinterpret_cast<char*>(&sum), sizeof(sum)) || sum != profile.checksum(h))
            throw std::runtime_error("corrupt XEH");
        return profile;
    }

private:
    static_assert(std::endian::native == std::endian::little);
    static constexpr uint32_t kMagic = 0x31484558;  // "XEH1"
    using Header = std::array<uint32_t, 6>;

    static size_t checked_count(uint32_t layers, uint32_t experts) {
        // Bound even a sparse file before allocating. DSV4.1 needs only 40 * 384 scores.
        uint64_t count = uint64_t(layers) * experts;
        if (!count || count > (1ULL << 24)) throw std::invalid_argument("invalid XEH dimensions");
        return size_t(count);
    }

    uint32_t checksum(const Header& header) const noexcept {
        uint32_t sum = 2166136261u;
        auto fold = [&](std::span<const uint32_t> words) {
            for (std::byte b : std::as_bytes(words)) sum = (sum ^ uint32_t(b)) * 16777619u;
        };
        fold(header);
        fold(scores);
        return sum;
    }
};

// Decayed hits a staged expert needs before it takes a probation slot. Default 1 (Wave-23J, was 4): the first
// staged hit promotes into the LRU slot; B70_MOE_DEC_PROMOTE overrides.
inline uint32_t dec_promote_threshold() {
    const char* v = std::getenv("B70_MOE_DEC_PROMOTE");
    return v ? uint32_t(detail::parse_uint(v, UINT32_MAX, "invalid B70_MOE_DEC_PROMOTE")) : 1u;
}

// Owned by the decode scheduler. Call decay_half() at its chosen epoch boundary.
// Probation is a transient cache over the exclusive backing placement. The caller owns all VRAM.
class DecayedLfuTracker {
public:
    static constexpr size_t no_slot = SIZE_MAX;

    DecayedLfuTracker(uint32_t layers, uint32_t experts, size_t probation_slots,
                      uint32_t promote_threshold = dec_promote_threshold())
        : hits_(layers, experts, 0), threshold_(promote_threshold),
          resident_(hits_.scores.size(), no_slot), slots_(probation_slots) {}

    void observe_hits(uint32_t layer, uint32_t expert, uint32_t count = 1) {
        const size_t i = hits_.index(layer, expert);
        auto& n = hits_.scores[i];
        n += std::min(count, UINT32_MAX - n);
        if (count && resident_[i] != no_slot) slots_[resident_[i]].last_use = ++clock_;
    }

    void decay_half() noexcept {
        for (auto& n : hits_.scores) n /= 2;
    }

    uint32_t score(uint32_t layer, uint32_t expert) const { return hits_.score(layer, expert); }

    // Cold path for the next launch's placement. Probation indices are local to this pool.
    XehProfile snapshot(uint64_t model_id_hash) const {
        XehProfile profile = hits_;
        profile.model_id_hash = model_id_hash;
        return profile;
    }

    size_t slot_for(uint32_t layer, uint32_t expert) const { return resident_[hits_.index(layer, expert)]; }

    bool should_promote(uint32_t layer, uint32_t expert, TierKind tier) const {
        return tier != TierKind::Tier0Vram && !slots_.empty() && slot_for(layer, expert) == no_slot &&
               score(layer, expert) >= threshold_;
    }

    size_t victim_slot() const noexcept {
        if (slots_.empty()) return no_slot;
        size_t victim = 0;
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].index == no_slot) return i;
            if (slots_[i].last_use < slots_[victim].last_use) victim = i;
        }
        return victim;
    }

    // Reserve before the synchronous transfer. Invalidate on transfer failure.
    size_t assign_slot(uint32_t layer, uint32_t expert) {
        const size_t i = hits_.index(layer, expert);
        size_t slot = resident_[i];
        if (slot == no_slot) {
            slot = victim_slot();
            if (slot == no_slot) return no_slot;
            invalidate(slot);
            resident_[i] = slot;
        }
        slots_[slot] = {i, ++clock_};
        return slot;
    }

    void invalidate(size_t slot) {
        auto& old = slots_.at(slot);
        if (old.index != no_slot) resident_[old.index] = no_slot;
        old = {};
    }

private:
    struct Slot {
        size_t index = no_slot;
        uint64_t last_use = 0;
    };
    XehProfile hits_;
    uint32_t threshold_;
    std::vector<size_t> resident_;
    std::vector<Slot> slots_;
    uint64_t clock_ = 0;
};

}  // namespace b70::dsv41_tier
