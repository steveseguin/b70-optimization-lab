#pragma once
// ram_integrity.hpp — checksums for model data that stays in host RAM without ECC (Wave-H1A). Host C++20 only.
//
// What it can tell: that bytes changed after their digest was taken. It cannot tell that they were already wrong by then, for
// example because the read from disk landed in a bad cell that has held the wrong value ever since.
//
// XXH64 is written from the public specification (github.com/Cyan4973/xxHash, doc/xxhash_spec.md). It finds accidents, not attacks.
// The header reads no environment and keeps no global state: its users own the switches and the objects.

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace b70::ram_integrity {

// ---- XXH64 -----------------------------------------------------------------------------------------------------------

namespace detail {
inline constexpr uint64_t kP1 = 0x9E3779B185EBCA87ull, kP2 = 0xC2B2AE3D27D4EB4Full, kP3 = 0x165667B19E3779F9ull,
                          kP4 = 0x85EBCA77C2B2AE63ull, kP5 = 0x27D4EB2F165667C5ull;

// Little-endian load from any address.
template <class T>
inline T load_le(const unsigned char* p) noexcept {
    static_assert(std::is_unsigned_v<T>);
    T v;
    std::memcpy(&v, p, sizeof(v));
    if constexpr (std::endian::native == std::endian::big) {
        T r = 0;
        for (size_t i = 0; i < sizeof(T); ++i) r = static_cast<T>((r << 8) | ((v >> (8 * i)) & 0xFFu));
        v = r;
    }
    return v;
}
inline constexpr uint64_t xxh_round(uint64_t acc, uint64_t lane) noexcept { return std::rotl(acc + lane * kP2, 31) * kP1; }
inline constexpr uint64_t xxh_merge(uint64_t h, uint64_t acc) noexcept { return (h ^ xxh_round(0, acc)) * kP1 + kP4; }
} // namespace detail

inline uint64_t xxh64(const void* data, size_t len, uint64_t seed = 0) noexcept {
    using namespace detail;
    const unsigned char* p = static_cast<const unsigned char*>(data);
    size_t left = len;
    uint64_t h;
    if (left >= 32) {
        uint64_t a = seed + kP1 + kP2, b = seed + kP2, c = seed, d = seed - kP1;
        for (; left >= 32; left -= 32, p += 32) {
            a = xxh_round(a, load_le<uint64_t>(p));
            b = xxh_round(b, load_le<uint64_t>(p + 8));
            c = xxh_round(c, load_le<uint64_t>(p + 16));
            d = xxh_round(d, load_le<uint64_t>(p + 24));
        }
        h = std::rotl(a, 1) + std::rotl(b, 7) + std::rotl(c, 12) + std::rotl(d, 18);
        h = xxh_merge(xxh_merge(xxh_merge(xxh_merge(h, a), b), c), d);
    } else {
        h = seed + kP5;
    }
    h += static_cast<uint64_t>(len);
    for (; left >= 8; left -= 8, p += 8) h = std::rotl(h ^ xxh_round(0, load_le<uint64_t>(p)), 27) * kP1 + kP4;
    if (left >= 4) {
        h = std::rotl(h ^ (uint64_t(load_le<uint32_t>(p)) * kP1), 23) * kP2 + kP3;
        left -= 4;
        p += 4;
    }
    for (; left > 0; --left, ++p) h = std::rotl(h ^ (uint64_t(*p) * kP5), 11) * kP1;
    h = (h ^ (h >> 33)) * kP2;
    h = (h ^ (h >> 29)) * kP3;
    return h ^ (h >> 32);
}

// ---- Many chunks at once ---------------------------------------------------------------------------------------------

inline constexpr size_t kMaxHashThreads = 16;

inline constexpr size_t chunk_count(size_t total_bytes, size_t chunk_bytes) noexcept {
    return chunk_bytes == 0 ? 0 : total_bytes / chunk_bytes + (total_bytes % chunk_bytes != 0);
}

// max_threads 0: as many as the machine has. Never more than kMaxHashThreads or than there are chunks.
inline size_t hash_thread_count(size_t chunks, size_t max_threads) noexcept {
    const size_t want = max_threads ? max_threads : std::max<size_t>(1, std::thread::hardware_concurrency());
    return std::min({kMaxHashThreads, want, chunks});
}

// out_digests[i] = XXH64 of [i * chunk_bytes, min(total_bytes, (i + 1) * chunk_bytes)). The calling thread is one of the workers. Each
// worker has a range of chunks of its own and writes no digest of another.
inline void hash_chunks_parallel(const void* ptr, size_t total_bytes, size_t chunk_bytes, std::vector<uint64_t>& out_digests,
                                 size_t max_threads = 0, uint64_t seed = 0) {
    if (chunk_bytes == 0) throw std::invalid_argument("ram_integrity: chunk_bytes must not be 0");
    if (!ptr && total_bytes != 0) throw std::invalid_argument("ram_integrity: null data");
    const size_t chunks = chunk_count(total_bytes, chunk_bytes);
    out_digests.assign(chunks, 0);
    if (chunks == 0) return;

    const unsigned char* const base = static_cast<const unsigned char*>(ptr);
    uint64_t* const out = out_digests.data();
    const size_t n_threads = hash_thread_count(chunks, max_threads);
    const auto work = [=](size_t t) noexcept {
        const size_t each = chunks / n_threads, extra = chunks % n_threads;
        const size_t begin = t * each + std::min(t, extra), end = begin + each + (t < extra);
        for (size_t i = begin; i < end; ++i) {
            const size_t at = i * chunk_bytes;
            out[i] = xxh64(base + at, std::min(chunk_bytes, total_bytes - at), seed);
        }
    };
    struct Joined {
        std::vector<std::thread> threads;
        ~Joined() { for (auto& t : threads) t.join(); }
    } pool;
    pool.threads.reserve(n_threads - 1);
    for (size_t t = 1; t < n_threads; ++t) {
        try {
            pool.threads.emplace_back(work, t);
        } catch (const std::system_error&) {   // no more threads to be had: slower, not wrong
            work(t);
        }
    }
    work(0);
}

// ---- One buffer in slabs ---------------------------------------------------------------------------------------------

// The first thing found wrong. Default: nothing.
struct SlabMismatch {
    enum class Kind : uint8_t { Digest, Shape };   // Shape: expected and actual are byte or slab counts, not digests
    bool ok = true;
    size_t slab_idx = 0;
    size_t byte_offset = 0;   // of the slab in the buffer, or of the blob in its entry
    uint64_t expected = 0;
    uint64_t actual = 0;
    Kind kind = Kind::Digest;
};

inline std::string format_mismatch(const SlabMismatch& m) {
    if (m.ok) return "ok";
    char text[192];
    if (m.kind == SlabMismatch::Kind::Shape)
        std::snprintf(text, sizeof(text), "slab %zu at byte %zu: size or count is %llu, expected %llu", m.slab_idx, m.byte_offset,
                      static_cast<unsigned long long>(m.actual), static_cast<unsigned long long>(m.expected));
    else
        std::snprintf(text, sizeof(text), "slab %zu at byte %zu: xxh64 is %016llx, expected %016llx", m.slab_idx, m.byte_offset,
                      static_cast<unsigned long long>(m.actual), static_cast<unsigned long long>(m.expected));
    return text;
}

struct SlabDigestTable {
    std::vector<uint64_t> digests;
    size_t total_bytes = 0;
    size_t slab_bytes = 0;
    uint64_t seed = 0;

    bool empty() const noexcept { return digests.empty(); }
    size_t slab_count() const noexcept { return digests.size(); }
    bool consistent() const noexcept {
        return slab_bytes > 0 ? digests.size() == chunk_count(total_bytes, slab_bytes) : (total_bytes == 0 && digests.empty());
    }
    size_t slab_len(size_t idx) const noexcept {
        if (!consistent() || idx >= digests.size()) return 0;
        return std::min(slab_bytes, total_bytes - idx * slab_bytes);
    }

    // If it throws, the table is as before.
    void compute(const void* ptr, size_t total, size_t slab, size_t max_threads = 0, uint64_t with_seed = 0) {
        std::vector<uint64_t> fresh;
        hash_chunks_parallel(ptr, total, slab, fresh, max_threads, with_seed);
        digests = std::move(fresh);
        total_bytes = total;
        slab_bytes = slab;
        seed = with_seed;
    }

    // ptr: the slab itself, not the buffer. Safe from several threads.
    SlabMismatch verify_slab(size_t idx, const void* ptr, size_t len) const noexcept {
        if (!consistent()) {
            const size_t expected = slab_bytes > 0 ? chunk_count(total_bytes, slab_bytes) : (digests.size() ^ 1u);
            return {false, idx, 0, expected, digests.size(), SlabMismatch::Kind::Shape};
        }
        if (idx >= digests.size()) {
            const size_t reported = (idx == digests.size() && idx != std::numeric_limits<size_t>::max()) ? (idx + 1) : idx;
            return {false, idx, 0, digests.size(), (reported == digests.size() ? digests.size() ^ 1u : reported), SlabMismatch::Kind::Shape};
        }
        const size_t at = idx * slab_bytes;
        const size_t want_len = slab_len(idx);
        if (!ptr || len != want_len) return {false, idx, at, want_len, ptr ? len : 0, SlabMismatch::Kind::Shape};
        const uint64_t now = xxh64(ptr, len, seed);
        return {now == digests[idx], idx, at, digests[idx], now};
    }

    // The bad slab with the lowest index, whatever the threads did.
    SlabMismatch verify_all(const void* ptr, size_t total, size_t slab, size_t max_threads = 0) const {
        if (total != total_bytes) return {false, 0, 0, total_bytes, total, SlabMismatch::Kind::Shape};
        if (slab != slab_bytes) return {false, 0, 0, slab_bytes, slab, SlabMismatch::Kind::Shape};
        if (!consistent()) {
            const size_t expected = slab_bytes > 0 ? chunk_count(total_bytes, slab_bytes) : (digests.size() ^ 1u);
            return {false, 0, 0, expected, digests.size(), SlabMismatch::Kind::Shape};
        }
        if (total == 0) return {};
        std::vector<uint64_t> now;
        hash_chunks_parallel(ptr, total, slab, now, max_threads, seed);
        if (now.size() != digests.size()) return {false, 0, 0, digests.size(), now.size(), SlabMismatch::Kind::Shape};
        const auto [want, got] = std::mismatch(digests.begin(), digests.end(), now.begin(), now.end());
        if (want == digests.end()) return {};
        const size_t idx = static_cast<size_t>(want - digests.begin());
        return {false, idx, idx * slab_bytes, *want, *got};
    }
};

// ---- Digests of saved K/V snapshots ----------------------------------------------------------------------------------

// Names a snapshot by what it is, not by where it lies: its memory is reused after an eviction. Compared in full, so two snapshots
// never share an entry; the fingerprint only makes the search fast.
struct HostKvEntryKey {
    std::string meta;
    std::vector<int32_t> ids;
    uint64_t fingerprint = 0;

    HostKvEntryKey() = default;
    HostKvEntryKey(std::string m, std::vector<int32_t> t)
        : meta(std::move(m)), ids(std::move(t)),
          fingerprint(xxh64(ids.data(), ids.size() * sizeof(int32_t), xxh64(meta.data(), meta.size()))) {}
    size_t bytes() const noexcept { return meta.size() + ids.size() * sizeof(int32_t); }
    bool operator==(const HostKvEntryKey& o) const noexcept {
        return fingerprint == o.fingerprint && ids == o.ids && meta == o.meta;
    }
};

// The key of a b70::HostCacheKey, which this header does not include. A field added there does not compile here until it is added too.
template <class CacheKey>
HostKvEntryKey host_kv_key(const CacheKey& key, const std::vector<int32_t>& tokens) {
    const auto& [quality, q8, top_k, df2, mtp, hc_up, xebit4, bf16, wire] = key;
    std::string meta;
    for (const long long v : {static_cast<long long>(quality), static_cast<long long>(q8), static_cast<long long>(top_k),
                              static_cast<long long>(df2), static_cast<long long>(mtp), static_cast<long long>(hc_up),
                              static_cast<long long>(xebit4), static_cast<long long>(bf16), static_cast<long long>(wire)})
        meta += std::to_string(v) + ';';
    return {std::move(meta), tokens};
}

// Digest of restore-critical HostCacheEntry metadata fields (so flipped next_tok, df2 ring bounds, or payload_bytes fail verification).
template <class CacheEntry>
uint64_t host_kv_meta_digest(const CacheEntry& entry, uint64_t payload_bytes_override, bool use_override) noexcept {
    const uint64_t words[5] = {
        static_cast<uint64_t>(static_cast<int64_t>(entry.next_tok)),
        static_cast<uint64_t>(static_cast<int64_t>(entry.df2_valid_from)),
        static_cast<uint64_t>(static_cast<int64_t>(entry.df2_ring_lo)),
        static_cast<uint64_t>(static_cast<int64_t>(entry.df2_ring_hi)),
        use_override ? payload_bytes_override : static_cast<uint64_t>(entry.payload_bytes),
    };
    return xxh64(words, sizeof(words));
}

template <class CacheEntry>
uint64_t host_kv_meta_digest(const CacheEntry& entry) noexcept {
    return host_kv_meta_digest(entry, 0, false);
}

// Blobs: a range whose elements have data() and either size() or, as PageAlignedBuffer<uint8_t>, count.
class HostKvChecksumSidecar {
public:
    static constexpr size_t kDefaultMaxEntries = 4096, kDefaultMaxKeyBytes = size_t(64) << 20;

    // The cache drops snapshots without telling, so entries go by age. Tokens count too: 4096 long prompts would hold gigabytes.
    // Single-entry oversize exception: the newest entry is always retained even if key.bytes() > max_key_bytes_, so one very long
    // prompt can still be verified under fail-closed missing-digest semantics.
    explicit HostKvChecksumSidecar(size_t max_entries = kDefaultMaxEntries, size_t max_key_bytes = kDefaultMaxKeyBytes)
        : max_entries_(std::max<size_t>(1, max_entries)), max_key_bytes_(max_key_bytes) {}

    struct Blob { size_t len = 0; uint64_t xxh64 = 0; };
    struct Entry { HostKvEntryKey key; std::vector<Blob> blobs; uint64_t meta_digest = 0; };
    struct SavedEntry {
        bool valid = false;
        std::vector<std::pair<size_t, uint64_t>> blobs;
        uint64_t meta_digest = 0;
    };

    template <class Blobs>
    static std::vector<Blob> compute_blobs(const Blobs& blobs) {
        std::vector<Blob> out;
        for (const auto& b : blobs) {
            const size_t n = byte_len(b);
            if (n != 0 && !b.data()) throw std::invalid_argument("ram_integrity: null non-empty blob in HostKvChecksumSidecar::record");
            out.push_back({n, n ? xxh64(b.data(), n) : 0});
        }
        return out;
    }

    // Preallocates the list node + digest vector before cache.insert() so commit_node() is strictly noexcept / allocation-free.
    struct PreparedNode {
        std::list<Entry> node;
    };

    template <class Blobs>
    static PreparedNode prepare_node(const HostKvEntryKey& key, const Blobs& blobs, uint64_t meta_digest = 0) {
        PreparedNode pn;
        pn.node.push_back({key, compute_blobs(blobs), meta_digest});
        return pn;
    }

    template <class Blobs>
    SavedEntry record(const HostKvEntryKey& key, const Blobs& blobs, uint64_t meta_digest = 0) {
        auto pn = prepare_node(key, blobs, meta_digest);
        SavedEntry prev;
        const std::lock_guard lock(mu_);
        if (const auto old = find(key); old != lru_.end()) {
            prev.valid = true;
            prev.meta_digest = old->meta_digest;
            prev.blobs.reserve(old->blobs.size());
            for (const auto& b : old->blobs) prev.blobs.emplace_back(b.len, b.xxh64);
            drop(old);
        }
        key_bytes_ += key.bytes();
        lru_.splice(lru_.begin(), pn.node);
        while (lru_.size() > 1 && (lru_.size() > max_entries_ || key_bytes_ > max_key_bytes_)) drop(std::prev(lru_.end()));
        return prev;
    }

    void commit_node(PreparedNode&& pn) noexcept {
        if (pn.node.empty()) return;
        const HostKvEntryKey& key = pn.node.front().key;
        const std::lock_guard lock(mu_);
        if (const auto old = find(key); old != lru_.end()) drop(old);
        key_bytes_ += key.bytes();
        lru_.splice(lru_.begin(), pn.node);
        while (lru_.size() > 1 && (lru_.size() > max_entries_ || key_bytes_ > max_key_bytes_)) drop(std::prev(lru_.end()));
    }

    // Restores a prior entry saved by record() when a cache insert is rejected without replacing an existing live entry.
    void restore_saved(const HostKvEntryKey& key, const SavedEntry& prev) {
        if (!prev.valid) {
            erase(key);
            return;
        }
        std::list<Entry> fresh;
        fresh.push_back({key, {}, prev.meta_digest});
        fresh.back().blobs.reserve(prev.blobs.size());
        for (const auto& [len, h] : prev.blobs) fresh.back().blobs.push_back({len, h});
        const std::lock_guard lock(mu_);
        if (const auto old = find(key); old != lru_.end()) drop(old);
        key_bytes_ += key.bytes();
        lru_.splice(lru_.begin(), fresh);
        while (lru_.size() > 1 && (lru_.size() > max_entries_ || key_bytes_ > max_key_bytes_)) drop(std::prev(lru_.end()));
    }

    // Metadata digest, number of blobs, their lengths, then the digest of every blob that is not empty. Without an entry there is
    // nothing to compare: ok, and *found says so (callers in hit_is_intact fail closed on !*found).
    template <class Blobs>
    SlabMismatch verify(const HostKvEntryKey& key, const Blobs& blobs, bool* found = nullptr, uint64_t meta_digest = 0) {
        std::vector<Blob> want;
        uint64_t want_meta = 0;
        {
            const std::lock_guard lock(mu_);
            const auto it = find(key);
            if (found) *found = it != lru_.end();
            if (it == lru_.end()) return {};
            want = it->blobs;
            want_meta = it->meta_digest;
            lru_.splice(lru_.begin(), lru_, it);
        }
        if (meta_digest != want_meta) return {false, 0, 0, want_meta, meta_digest, SlabMismatch::Kind::Digest};
        const size_t n = static_cast<size_t>(std::distance(std::begin(blobs), std::end(blobs)));
        if (n != want.size()) return {false, 0, 0, want.size(), n, SlabMismatch::Kind::Shape};
        size_t i = 0, at = 0;
        for (const auto& b : blobs) {   // all the lengths first: they cost nothing
            if (byte_len(b) != want[i].len || (want[i].len && !b.data()))
                return {false, i, at, want[i].len, b.data() ? byte_len(b) : 0, SlabMismatch::Kind::Shape};
            at += want[i++].len;
        }
        i = at = 0;
        for (const auto& b : blobs) {
            if (const uint64_t now = digest(b); now != want[i].xxh64) return {false, i, at, want[i].xxh64, now};
            at += want[i++].len;
        }
        return {};
    }

    bool erase(const HostKvEntryKey& key) {
        const std::lock_guard lock(mu_);
        const auto it = find(key);
        if (it == lru_.end()) return false;
        drop(it);
        return true;
    }
    void clear() {
        const std::lock_guard lock(mu_);
        lru_.clear();
        key_bytes_ = 0;
    }
    size_t size() const {
        const std::lock_guard lock(mu_);
        return lru_.size();
    }
    size_t key_bytes() const {
        const std::lock_guard lock(mu_);
        return key_bytes_;
    }

private:
    template <class B>
    static size_t byte_len(const B& b) noexcept {
        static_assert(sizeof(*b.data()) == 1, "blobs of bytes only");
        if constexpr (requires { b.count; }) return b.count;
        else return b.size();
    }
    template <class B>
    static uint64_t digest(const B& b) noexcept { return byte_len(b) ? xxh64(b.data(), byte_len(b)) : 0; }

    std::list<Entry>::iterator find(const HostKvEntryKey& key) {
        return std::find_if(lru_.begin(), lru_.end(), [&](const Entry& e) { return e.key == key; });
    }
    void drop(std::list<Entry>::iterator it) {
        key_bytes_ -= it->key.bytes();
        lru_.erase(it);
    }

    mutable std::mutex mu_;
    std::list<Entry> lru_;   // the last recorded or verified first
    size_t max_entries_, max_key_bytes_, key_bytes_ = 0;
};

// cache.insert() with the digests of the snapshot beside it. Cache and Entry: b70::HostPrefixCache and HostCacheEntry.
// Digests are computed before moving into cache, and committed to sidecar ONLY after cache.insert() returns true — so a rejected or
// throwing insert never overwrites a live entry's digest or evicts unrelated sidecar entries.
template <class Cache, class Entry>
bool insert_with_digests(HostKvChecksumSidecar& sidecar, Cache& cache, Entry&& entry, size_t protected_prefix_len = 0) {
    static_assert(!std::is_reference_v<Entry>, "the cache takes the entry over: std::move() it");
    const HostKvEntryKey key = host_kv_key(entry.key, entry.tokens);
    // HostPrefixCache::insert() sets entry.payload_bytes = sum(rank_blobs[i].count) before storing.
    uint64_t total_payload = 0;
    bool overflow = false;
    for (const auto& b : entry.rank_blobs) {
        const size_t n = [&]() noexcept -> size_t {
            if constexpr (requires { b.count; }) return b.count;
            else return b.size();
        }();
        if (n > std::numeric_limits<uint64_t>::max() - total_payload) { overflow = true; break; }
        total_payload += n;
    }
    const uint64_t meta = host_kv_meta_digest(entry, total_payload, !overflow);
    auto pn = HostKvChecksumSidecar::prepare_node(key, entry.rank_blobs, meta);
    if (!cache.insert(std::move(entry), protected_prefix_len)) return false;
    sidecar.commit_node(std::move(pn));
    return true;
}

// Whether a hit may go to the card. If its bytes/metadata changed OR its digest is missing: logs, drops the snapshot, and throws if strict.
// `hit` dangles after false. Without the drop, the cache would keep the bad snapshot and refuse the good one of the same tokens.
// If hit.payload_bytes no longer matches sum(rank_blobs), clears both structures so prepare_slot() cannot corrupt cache.used_bytes_.
template <class Cache, class Entry>
bool hit_is_intact(HostKvChecksumSidecar& sidecar, Cache& cache, const Entry& hit, const char* tag, bool strict) {
    const HostKvEntryKey key = host_kv_key(hit.key, hit.tokens);
    const uint64_t meta = host_kv_meta_digest(hit);
    uint64_t actual_payload = 0;
    bool payload_overflow = false;
    for (const auto& b : hit.rank_blobs) {
        const size_t n = [&]() noexcept -> size_t {
            if constexpr (requires { b.count; }) return b.count;
            else return b.size();
        }();
        if (n > std::numeric_limits<uint64_t>::max() - actual_payload) { payload_overflow = true; break; }
        actual_payload += n;
    }
    const bool payload_ok = !payload_overflow && actual_payload == static_cast<uint64_t>(hit.payload_bytes);
    bool found = false;
    const SlabMismatch bad = sidecar.verify(key, hit.rank_blobs, &found, meta);
    if (bad.ok && found && payload_ok) return true;
    const std::string what = !payload_ok
        ? "HOST-KV PAYLOAD_BYTES MISMATCH tokens=" + std::to_string(key.ids.size())
        : (!found
            ? "HOST-KV DIGEST MISSING tokens=" + std::to_string(key.ids.size()) + " (evicted or unrecorded)"
            : "HOST-KV MISMATCH tokens=" + std::to_string(key.ids.size()) + " (one slab a rank): " + format_mismatch(bad));
    std::fprintf(stderr, "[%s] ram_integrity: %s; %s\n", tag, what.c_str(),
                 strict ? "B70_RAM_INTEGRITY_STRICT=1 fails the request" : "not restored, the prompt is computed again");
    // The cache has no erase(). prepare_slot() with another next token drops exactly this entry when payload_bytes is trustworthy;
    // when payload_bytes itself is corrupt, clear both structures so used_bytes_ accounting stays exact.
    const auto cache_key = hit.key;
    const int32_t other_next = hit.next_tok == 0 ? 1 : 0;
    sidecar.erase(key);
    if (!payload_ok || !cache.prepare_slot(cache_key, key.ids.data(), key.ids.size(), 1, other_next)) {
        cache.clear();
        sidecar.clear();
    }
    if (strict) throw std::runtime_error(std::string(tag) + " ram_integrity: " + what);
    return false;
}

// ---- Memory blocks that Linux has taken offline ----------------------------------------------------------------------

struct OfflineMemBlocksReport {
    bool available = false;   // false: no sysfs, or not readable. The other fields are then empty
    size_t block_size_bytes = 0;
    size_t online_blocks = 0;
    size_t going_offline_blocks = 0;
    std::vector<size_t> offline_blocks;   // ascending block numbers
    size_t offline_mib = 0;
    bool cmdline_has_badram_persistence = false;   // strict memmap=<size>$<start> or badram=0x... hex pairs
};

inline std::string format_blocks(const std::vector<size_t>& blocks) {
    std::string text;
    for (const size_t b : blocks) text += (text.empty() ? "" : ",") + std::to_string(b);
    return text.empty() ? "none" : text;
}

inline bool is_hex_str(std::string_view s) noexcept {
    if (s.empty()) return false;
    for (const unsigned char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
    }
    return true;
}

inline bool is_cmdline_size_or_addr(std::string_view s, bool allow_suffix) noexcept {
    if (s.empty()) return false;
    if (s.starts_with("0x") || s.starts_with("0X")) return is_hex_str(s.substr(2));
    if (allow_suffix) {
        const char last = s.back();
        if (last == 'K' || last == 'k' || last == 'M' || last == 'm' || last == 'G' || last == 'g' || last == 'T' || last == 't')
            s.remove_suffix(1);
    }
    if (s.empty()) return false;
    for (const unsigned char c : s) {
        if (c < '0' || c > '9') return false;
    }
    return true;
}

// Matches Linux reserved fencing syntax only: badram=0xaddr,0xmask[,...] or memmap=<size>$<start>.
inline bool is_persistent_badram_token(std::string_view arg) noexcept {
    if (arg.starts_with("badram=")) {
        std::string_view rest = arg.substr(7);
        if (rest.empty()) return false;
        size_t count = 0;
        while (!rest.empty()) {
            const size_t comma = rest.find(',');
            const std::string_view part = comma == std::string_view::npos ? rest : rest.substr(0, comma);
            if (!part.starts_with("0x") && !part.starts_with("0X")) return false;
            if (!is_hex_str(part.substr(2))) return false;
            ++count;
            if (comma == std::string_view::npos) break;
            rest.remove_prefix(comma + 1);
            if (rest.empty()) return false;
        }
        return count >= 2 && (count % 2) == 0;
    }
    if (arg.starts_with("memmap=")) {
        const std::string_view rest = arg.substr(7);
        const size_t dollar = rest.find('$');
        if (dollar == std::string_view::npos || rest.find('$', dollar + 1) != std::string_view::npos) return false;
        return is_cmdline_size_or_addr(rest.substr(0, dollar), true) && is_cmdline_size_or_addr(rest.substr(dollar + 1), false);
    }
    return false;
}

inline OfflineMemBlocksReport probe_linux_offline_memory_blocks(const std::string& sysfs_mem_root = "/sys/devices/system/memory",
                                                                const std::string& cmdline_path = "/proc/cmdline") noexcept {
    namespace fs = std::filesystem;
    try {
        OfflineMemBlocksReport r;
        const auto trimmed_file = [](const fs::path& p, bool& ok) {
            ok = false;
            std::ifstream f(p);
            if (!f.is_open()) return std::string{};
            std::string s(65537, '\0');
            f.read(s.data(), 65536);
            const std::streamsize got = f.gcount();
            if (got >= 65536) return std::string{};
            s.resize(static_cast<size_t>(got));
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) s.pop_back();
            size_t b = 0;
            while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\n' || s[b] == '\r')) ++b;
            s.erase(0, b);
            ok = !s.empty() && s.find_first_of(" \t\r\n") == std::string::npos;
            return ok ? s : std::string{};
        };
        const auto number = [](std::string_view s, int base, size_t& n) {
            const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n, base);
            return !s.empty() && ec == std::errc{} && end == s.data() + s.size();
        };
        const fs::path root(sysfs_mem_root);
        bool ok = false;
        const std::string size_text = trimmed_file(root / "block_size_bytes", ok);
        if (!ok) return {};
        std::string_view size_hex = size_text;
        if (size_hex.starts_with("0x") || size_hex.starts_with("0X")) size_hex.remove_prefix(2);
        if (!number(size_hex, 16, r.block_size_bytes) || r.block_size_bytes == 0) return {};

        std::error_code ec;
        for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            const std::string name = it->path().filename().string();
            size_t block = 0;
            if (!name.starts_with("memory") || !number(std::string_view(name).substr(6), 10, block)) continue;
            bool state_ok = false;
            const std::string state = trimmed_file(it->path() / "state", state_ok);
            if (!state_ok) return {};
            if (state == "offline") r.offline_blocks.push_back(block);
            else if (state == "going-offline") { ++r.going_offline_blocks; ++r.online_blocks; }
            else if (state == "online" || state == "online_movable" || state == "online_kernel") ++r.online_blocks;
            else return {};
        }
        if (ec || (r.online_blocks == 0 && r.offline_blocks.empty())) return {};
        std::sort(r.offline_blocks.begin(), r.offline_blocks.end());
        constexpr uint64_t kMiB = uint64_t(1) << 20;
        const uint64_t cnt = static_cast<uint64_t>(r.offline_blocks.size());
        if (cnt > 0 && r.block_size_bytes > std::numeric_limits<uint64_t>::max() / cnt) return {};
        const uint64_t total_off = cnt * static_cast<uint64_t>(r.block_size_bytes);
        r.offline_mib = cnt > 0 ? static_cast<size_t>((total_off / kMiB) + ((total_off % kMiB) != 0 ? 1 : 0)) : 0;

        std::ifstream cmdline(cmdline_path);
        for (std::string arg; cmdline >> arg;) {
            if (is_persistent_badram_token(arg)) r.cmdline_has_badram_persistence = true;
        }
        r.available = true;
        return r;
    } catch (...) {
        return {};
    }
}

} // namespace b70::ram_integrity
