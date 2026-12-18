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
    void open(const std::string& path, bool aligned) {
        do { buffered = ::open(path.c_str(), O_RDONLY | O_CLOEXEC); } while (buffered < 0 && errno == EINTR);
        if (buffered < 0) throw std::runtime_error("cannot open expert shard " + path);
        (void)::posix_fadvise(buffered, 0, 0, POSIX_FADV_RANDOM);
#ifdef O_DIRECT
        if (aligned) {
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
        (void)aligned;
#endif
    }
};
}  // namespace detail

// consume must finish using the bytes before returning. It can copy to a caller-owned buffer or
// perform a waited device transfer. Batch callbacks can run concurrently and in any order.
// Return zero for success, otherwise an errno value. A permanent VRAM hit needs no callback.
struct FetchRequest {
    size_t expert_index;
    void* context;
    int (*consume)(void*, size_t, std::span<const uint8_t>) noexcept;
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
        experts_.assign(experts.begin(), experts.end());
        shards_ = std::make_unique<detail::Shard[]>(paths.size());
        std::vector<bool> used(paths.size()), aligned(paths.size(), true);
        for (size_t i = 0; i < experts.size(); ++i) {
            if (plan_.placement[i].tier == TierKind::Tier0Vram) continue;
            const auto& e = experts[i];
            for (auto s : {e.gate, e.up, e.down}) {
                if (s.shard_idx >= paths.size()) throw std::invalid_argument("unknown expert shard");
                used[s.shard_idx] = true;
                if (!is_sector_aligned(s)) aligned[s.shard_idx] = false;
            }
        }
        for (size_t i = 0; i < paths.size(); ++i)
            if (used[i]) shards_[i].open(paths[i], aligned[i]);

        if (plan_.tier1_bytes) {
            host_ = detail::allocate(2u << 20, plan_.tier1_bytes);
#ifdef MADV_HUGEPAGE
            (void)::madvise(host_.get(), plan_.tier1_bytes, MADV_HUGEPAGE);
#endif
            for (size_t i = 0; i < experts.size(); ++i) {
                const auto& p = plan_.placement[i];
                if (p.tier == TierKind::Tier1HostRam && read_expert(i, host_.get() + p.byte_offset))
                    throw std::runtime_error("cannot load Tier 1 expert " + std::to_string(i));
            }
        }
        if (!plan_.tier2_experts) {
            shards_.reset();  // RAM covers the entire offload. No more file I/O for this rank.
            return;
        }
        for (size_t i = 0; i < workers; ++i)
            bounce_.push_back(detail::allocate(4096, plan_.max_expert_bytes));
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

    // Serialized submissions, parallel reads. Callbacks must not re-enter the pool.
    // On error, drain all workers before returning the first error. Discard that batch's output.
    int fetch_tier2_batch(std::span<const FetchRequest> batch) {
        if (batch.empty()) return 0;
        for (const auto& req : batch)
            if (!req.consume || req.expert_index >= plan_.placement.size() ||
                plan_.placement[req.expert_index].tier != TierKind::Tier2Nvme) return EINVAL;
        std::lock_guard submit(submit_);
        {
            std::lock_guard lock(mutex_);
            batch_ = batch;
            error_ = 0;
            pending_ = threads_.size();
            ++generation_;
        }
        ready_.notify_all();
        run_batch(0);
        std::unique_lock lock(mutex_);
        done_.wait(lock, [&] { return pending_ == 0; });
        batch_ = {};
        return error_;
    }

private:
    TierPlan plan_;
    ReadFn read_;
    std::vector<ExpertDesc> experts_;
    std::unique_ptr<detail::Shard[]> shards_;
    detail::Buffer host_{nullptr, &std::free};
    std::vector<detail::Buffer> bounce_;
    std::vector<std::thread> threads_;
    std::mutex submit_, mutex_;
    std::condition_variable ready_, done_;
    std::span<const FetchRequest> batch_;
    std::atomic<int> error_{0};
    size_t generation_ = 0, pending_ = 0;
    bool stopping_ = false;

    int read_slice(WeightSlice s, uint8_t* dst) const noexcept {
        auto& shard = shards_[s.shard_idx];
        while (s.byte_len) {
            const bool direct = shard.use_direct && is_sector_aligned(s) &&
                                reinterpret_cast<uintptr_t>(dst) % 512 == 0;
            const size_t n = std::min(s.byte_len, size_t{1} << 30);
            const auto off = static_cast<off_t>(s.file_offset);
            ssize_t got = read_(direct ? shard.direct : shard.buffered, dst, n, off);
            if (got < 0) {
                if (errno == EINTR) continue;
                if (direct && (errno == EINVAL || errno == EOPNOTSUPP)) {
                    shard.use_direct = false;
                    continue;
                }
                return errno ? errno : EIO;
            }
            if (!got || static_cast<size_t>(got) > n) return EIO;
            if (!direct) {
                // Linux ignores partial pages for DONTNEED. Cover both edges even for
                // sub-page weights or a short read. Xe hosts use 4 KiB base pages.
                constexpr off_t page = 4096;
                const off_t start = off - off % page;
                const off_t span = (off - start + got + page - 1) / page * page;
                (void)::posix_fadvise(shard.buffered, start, span, POSIX_FADV_DONTNEED);
            }
            s.file_offset += got;
            s.byte_len -= got;
            dst += got;
        }
        return 0;
    }

    int read_expert(size_t i, uint8_t* dst) const noexcept {
        const auto& e = experts_[i];
        for (auto s : {e.gate, e.up, e.down}) {
            if (int rc = read_slice(s, dst)) return rc;
            dst += s.byte_len;
        }
        return 0;
    }

    int deliver(const FetchRequest& req, const uint8_t* data) const noexcept {
        return req.consume(req.context, req.expert_index, {data, experts_[req.expert_index].bytes()});
    }

    int stream(const FetchRequest& req, size_t worker_id) const noexcept {
        auto* dst = bounce_[worker_id].get();
        if (int rc = read_expert(req.expert_index, dst)) return rc;
        return deliver(req, dst);
    }

    void run_batch(size_t id) noexcept {
        for (size_t i = id; i < batch_.size(); i += bounce_.size()) {
            if (int rc = stream(batch_[i], id)) {
                int expected = 0;
                error_.compare_exchange_strong(expected, rc);
            }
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

inline uint32_t dec_promote_threshold() {
    const char* v = std::getenv("B70_MOE_DEC_PROMOTE");
    return v ? uint32_t(detail::parse_uint(v, UINT32_MAX, "invalid B70_MOE_DEC_PROMOTE")) : 4u;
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
