// arcane/tests/test_dsv41_radix_prefix_cache_v212_cpu.cpp
// Wave DW: Standalone C++20 CPU reference oracle for DeepSeek-V4.1 per-session
// block-radix prefix cache, exact MLA KV (f16 vs fp4) byte-budget accounting,
// cryptographic SHA-256 prefix chaining, layout/mode domain isolation, bounded
// VRAM/host-RAM LRU eviction, and slot-affinity routing (v2.12 blueprint).
//
// Zero SYCL or third-party dependencies. Builds cleanly with:
//   MSVC : cl /std:c++20 /O2 /EHsc /W4 /WX test_dsv41_radix_prefix_cache_v212_cpu.cpp
//   GCC  : g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined ...
//   Clang: clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined ...

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

// ---------------------------------------------------------------------------
// 1. Exact FIPS 180-4 SHA-256 (software bit-exact mirror of SHA-NI)
// ---------------------------------------------------------------------------

struct Sha256Digest {
    std::array<uint8_t, 32> bytes{};

    bool operator==(const Sha256Digest&) const = default;
};

struct Sha256DigestHash {
    size_t operator()(const Sha256Digest& d) const noexcept {
        uint64_t h = 0;
        std::memcpy(&h, d.bytes.data(), sizeof(h));
        return static_cast<size_t>(h);
    }
};

class Sha256 {
public:
    Sha256() { reset(); }

    void reset() noexcept {
        state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                  0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        bit_len_ = 0;
        buf_len_ = 0;
    }

    void update(const void* data, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        while (len > 0) {
            const size_t take = std::min(len, size_t(64) - buf_len_);
            std::memcpy(buf_.data() + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            bit_len_ += uint64_t(take) * 8u;
            if (buf_len_ == 64) {
                compress(buf_.data());
                buf_len_ = 0;
            }
        }
    }

    void update_u32_le(uint32_t v) noexcept {
        const uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xFFu),
            static_cast<uint8_t>((v >> 8) & 0xFFu),
            static_cast<uint8_t>((v >> 16) & 0xFFu),
            static_cast<uint8_t>((v >> 24) & 0xFFu),
        };
        update(b, 4);
    }

    void update_u64_le(uint64_t v) noexcept {
        update_u32_le(static_cast<uint32_t>(v & 0xFFFFFFFFu));
        update_u32_le(static_cast<uint32_t>(v >> 32));
    }

    Sha256Digest finish() noexcept {
        const uint64_t total_bits = bit_len_;
        const uint8_t pad_one = 0x80u;
        update(&pad_one, 1);
        const uint8_t zero = 0x00u;
        while (buf_len_ != 56) update(&zero, 1);
        uint8_t len_be[8]{};
        for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xFFu);
        update(len_be, 8);
        Sha256Digest out{};
        for (size_t i = 0; i < 8; ++i) {
            out.bytes[i * 4 + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xFFu);
            out.bytes[i * 4 + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFu);
            out.bytes[i * 4 + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFu);
            out.bytes[i * 4 + 3] = static_cast<uint8_t>(state_[i] & 0xFFu);
        }
        return out;
    }

private:
    static constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr std::array<uint32_t, 64> kK = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64]{};
        for (size_t i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i * 4 + 0]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
        }
        for (size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (size_t i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + s1 + ch + kK[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<uint32_t, 8> state_{};
    std::array<uint8_t, 64> buf_{};
    uint64_t bit_len_ = 0;
    size_t buf_len_ = 0;
};

std::string to_hex(const Sha256Digest& d) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2 + 0] = kHex[(d.bytes[i] >> 4) & 0xFu];
        out[i * 2 + 1] = kHex[d.bytes[i] & 0xFu];
    }
    return out;
}

// ---------------------------------------------------------------------------
// 2. Exact DeepSeek-V4.1 MLA Compressed KV Geometry & Byte Accounting
// ---------------------------------------------------------------------------

enum class KvLayout : uint8_t { F16 = 0, Fp4 = 1 };
enum class QualityTier : uint8_t { Lossless = 0, Balanced = 1, Speed = 2 };

struct Dsv41KvGeometry {
    static constexpr size_t kLayers = 40;
    static constexpr size_t kSwaWindow = 128;
    static constexpr size_t kHeadDim = 512;
    static constexpr size_t kIdxDim = 128;
    static constexpr size_t kCompRowHalfs = kHeadDim + kIdxDim;  // 640
    static constexpr size_t kF16RowBytes = kCompRowHalfs * 2;    // 1,280 B
    static constexpr size_t kFp4RowBytes = 256 + 32 + 64 + 4;    // 356 B (xe2_dsv41_kv_fp4.hpp)
    static constexpr size_t kSwaRingBytesPerSnapshot = kLayers * kSwaWindow * kHeadDim * 2;  // 5,242,880 B (5.00 MiB)
    static constexpr size_t kBlockTokens = 256;                  // even-aligned for ratio=2 MLA sources

    static constexpr size_t row_bytes(KvLayout layout) noexcept {
        return layout == KvLayout::Fp4 ? kFp4RowBytes : kF16RowBytes;
    }

    // Compressed rows for `tokens` across the 4 primary MLA sources (ratios 1, 2, 2, 2)
    // plus `mirror_copies` source-20 mirrors (0 = mirror-deduplicated host RAM, 1 = EP4, 2 = EP6).
    static constexpr size_t compressed_rows_for_tokens(size_t tokens, size_t mirror_copies) noexcept {
        const size_t primary = tokens + 3u * (tokens / 2u);
        const size_t mirrors = mirror_copies * (tokens / 2u);
        return primary + mirrors;
    }

    static constexpr size_t compressed_kv_bytes(size_t tokens, KvLayout layout, size_t mirror_copies) noexcept {
        return compressed_rows_for_tokens(tokens, mirror_copies) * row_bytes(layout);
    }

    static constexpr size_t block_payload_bytes(KvLayout layout, size_t mirror_copies = 0) noexcept {
        return compressed_kv_bytes(kBlockTokens, layout, mirror_copies);
    }
};

static_assert(Dsv41KvGeometry::kF16RowBytes == 1280);
static_assert(Dsv41KvGeometry::kFp4RowBytes == 356);
static_assert(Dsv41KvGeometry::kSwaRingBytesPerSnapshot == 5u * 1024u * 1024u);
static_assert(Dsv41KvGeometry::block_payload_bytes(KvLayout::Fp4, 0) == 256u * 890u);
static_assert(Dsv41KvGeometry::block_payload_bytes(KvLayout::F16, 0) == 256u * 3200u);
static_assert(Dsv41KvGeometry::block_payload_bytes(KvLayout::Fp4, 2) == 256u * 1246u);
static_assert(Dsv41KvGeometry::block_payload_bytes(KvLayout::F16, 2) == 256u * 4480u);

// ---------------------------------------------------------------------------
// 3. Domain-Separated Cryptographic Block-Radix Prefix Cache & Slot-Affinity
// ---------------------------------------------------------------------------

struct DomainKey {
    KvLayout kv_layout = KvLayout::Fp4;
    QualityTier quality = QualityTier::Balanced;
    uint8_t ep_ranks = 6;
    uint32_t kernel_flags = 0;
    uint64_t model_digest = 0xD541F1A54ULL;

    bool operator==(const DomainKey&) const = default;
};

struct RadixNode {
    uint64_t node_id = 0;
    uint64_t parent_id = 0;  // 0 = root sentinel
    DomainKey domain{};
    Sha256Digest block_hash{};
    std::vector<int32_t> block_tokens;  // exact 256 tokens for collision-proof verification
    size_t depth_blocks = 0;
    size_t block_bytes = 0;
    bool has_leaf_swa_ring = false;
    size_t swa_ring_bytes = 0;
    uint64_t lru_tick = 0;
    uint32_t pin_count = 0;
    std::vector<uint64_t> children;
};

class Dsv41RadixPrefixCache {
public:
    static constexpr size_t kBlockTokens = Dsv41KvGeometry::kBlockTokens;

    explicit Dsv41RadixPrefixCache(size_t max_host_bytes, size_t mirror_copies_in_host = 0)
        : max_host_bytes_(max_host_bytes), mirror_copies_in_host_(mirror_copies_in_host) {}

    // Hook for adversarial collision testing: force all hashes to collide onto one bucket
    // while verifying exact token equality STILL rejects cross-session contamination.
    void set_force_hash_collision_for_test(bool force) noexcept { force_collision_ = force; }

    struct LookupResult {
        uint64_t leaf_node_id = 0;
        size_t matched_blocks = 0;
        size_t restored_tokens = 0;
    };

    Sha256Digest compute_block_hash(const DomainKey& domain, const Sha256Digest& parent_hash,
                                    const int32_t* tokens, size_t count) const noexcept {
        if (force_collision_) {
            Sha256Digest fixed{};
            fixed.bytes[0] = static_cast<uint8_t>(domain.kv_layout);
            fixed.bytes[1] = static_cast<uint8_t>(domain.quality);
            fixed.bytes[2] = domain.ep_ranks;
            return fixed;
        }
        Sha256 h;
        const char tag[8] = {'D', 'S', 'V', '4', '1', 'R', 'A', 'D'};
        h.update(tag, sizeof(tag));
        h.update_u32_le(static_cast<uint32_t>(domain.kv_layout));
        h.update_u32_le(static_cast<uint32_t>(domain.quality));
        h.update_u32_le(static_cast<uint32_t>(domain.ep_ranks));
        h.update_u32_le(domain.kernel_flags);
        h.update_u64_le(domain.model_digest);
        h.update(parent_hash.bytes.data(), parent_hash.bytes.size());
        h.update_u64_le(static_cast<uint64_t>(count));
        for (size_t i = 0; i < count; ++i) h.update_u32_le(static_cast<uint32_t>(tokens[i]));
        return h.finish();
    }

    LookupResult find_longest_prefix(const DomainKey& domain, const std::vector<int32_t>& prompt_tokens) {
        LookupResult res{};
        // Always leave at least 1 token to evaluate (matches DeepSeek41 WR contract).
        if (prompt_tokens.size() <= kBlockTokens) return res;
        const size_t max_blocks = (prompt_tokens.size() - 1u) / kBlockTokens;
        uint64_t cur_parent = 0;
        Sha256Digest parent_hash{};
        uint64_t best_leaf_with_ring = 0;
        size_t best_blocks_with_ring = 0;

        for (size_t b = 0; b < max_blocks; ++b) {
            const int32_t* seg = prompt_tokens.data() + b * kBlockTokens;
            const Sha256Digest h = compute_block_hash(domain, parent_hash, seg, kBlockTokens);
            const uint64_t matched = find_exact_child(cur_parent, domain, h, seg, kBlockTokens);
            if (matched == 0) break;
            RadixNode& node = *nodes_.at(matched);
            node.lru_tick = ++tick_;
            cur_parent = matched;
            parent_hash = h;
            if (node.has_leaf_swa_ring) {
                best_leaf_with_ring = matched;
                best_blocks_with_ring = b + 1u;
            }
        }
        // Only a node carrying a valid SWA ring snapshot can serve as a causally complete restore point.
        res.leaf_node_id = best_leaf_with_ring;
        res.matched_blocks = best_blocks_with_ring;
        res.restored_tokens = best_blocks_with_ring * kBlockTokens;
        return res;
    }

    // Insert all complete 256-token blocks of `tokens` into the radix tree and attach a 5 MiB SWA ring
    // at the leaf boundary. Returns the leaf node_id (or 0 if skipped fail-closed due to budget).
    uint64_t insert_prefix(const DomainKey& domain, const std::vector<int32_t>& tokens) {
        const size_t n_blocks = tokens.size() / kBlockTokens;
        if (n_blocks == 0) return 0;

        // First walk existing prefix to determine exact incremental bytes needed.
        uint64_t cur_parent = 0;
        Sha256Digest parent_hash{};
        size_t existing_blocks = 0;
        std::vector<uint64_t> walked_chain;
        walked_chain.reserve(n_blocks);

        for (size_t b = 0; b < n_blocks; ++b) {
            const int32_t* seg = tokens.data() + b * kBlockTokens;
            const Sha256Digest h = compute_block_hash(domain, parent_hash, seg, kBlockTokens);
            const uint64_t matched = find_exact_child(cur_parent, domain, h, seg, kBlockTokens);
            if (matched == 0) break;
            walked_chain.push_back(matched);
            cur_parent = matched;
            parent_hash = h;
            ++existing_blocks;
        }

        const size_t new_blocks = n_blocks - existing_blocks;
        const size_t per_block_bytes = Dsv41KvGeometry::block_payload_bytes(domain.kv_layout, mirror_copies_in_host_);
        const bool need_ring = (existing_blocks < n_blocks) || !nodes_.at(cur_parent)->has_leaf_swa_ring;
        const size_t ring_bytes = need_ring ? Dsv41KvGeometry::kSwaRingBytesPerSnapshot : 0u;
        const size_t needed_bytes = new_blocks * per_block_bytes + ring_bytes;

        if (needed_bytes > max_host_bytes_) return 0;  // fail-closed oversize refusal

        // Protect walked ancestors from being evicted while we make room for their new descendants!
        for (uint64_t id : walked_chain) ++nodes_.at(id)->pin_count;
        const bool room_ok = ensure_capacity(needed_bytes);
        for (uint64_t id : walked_chain) --nodes_.at(id)->pin_count;
        if (!room_ok) return 0;  // all existing entries pinned -> fail-closed without exceeding ceiling

        for (uint64_t id : walked_chain) nodes_.at(id)->lru_tick = ++tick_;

        for (size_t b = existing_blocks; b < n_blocks; ++b) {
            const int32_t* seg = tokens.data() + b * kBlockTokens;
            const Sha256Digest h = compute_block_hash(domain, parent_hash, seg, kBlockTokens);
            auto node = std::make_unique<RadixNode>();
            node->node_id = next_node_id_++;
            node->parent_id = cur_parent;
            node->domain = domain;
            node->block_hash = h;
            node->block_tokens.assign(seg, seg + kBlockTokens);
            node->depth_blocks = b + 1u;
            node->block_bytes = per_block_bytes;
            node->lru_tick = ++tick_;
            const uint64_t nid = node->node_id;
            used_bytes_ += per_block_bytes;
            if (cur_parent == 0) {
                root_children_.push_back(nid);
            } else {
                nodes_.at(cur_parent)->children.push_back(nid);
            }
            bucket_index_[h].push_back(nid);
            nodes_.emplace(nid, std::move(node));
            cur_parent = nid;
            parent_hash = h;
        }

        RadixNode& leaf = *nodes_.at(cur_parent);
        if (!leaf.has_leaf_swa_ring) {
            leaf.has_leaf_swa_ring = true;
            leaf.swa_ring_bytes = Dsv41KvGeometry::kSwaRingBytesPerSnapshot;
            used_bytes_ += leaf.swa_ring_bytes;
        }
        leaf.lru_tick = ++tick_;
        return cur_parent;
    }

    // Pin/unpin an entire root-to-leaf path for an active slot so live state is never evicted.
    void pin_path(uint64_t leaf_id) {
        for (uint64_t cur = leaf_id; cur != 0;) {
            auto it = nodes_.find(cur);
            if (it == nodes_.end()) break;
            ++it->second->pin_count;
            it->second->lru_tick = ++tick_;
            cur = it->second->parent_id;
        }
    }

    void unpin_path(uint64_t leaf_id) {
        for (uint64_t cur = leaf_id; cur != 0;) {
            auto it = nodes_.find(cur);
            if (it == nodes_.end()) break;
            if (it->second->pin_count > 0) --it->second->pin_count;
            cur = it->second->parent_id;
        }
    }

    size_t used_bytes() const noexcept { return used_bytes_; }
    size_t max_bytes() const noexcept { return max_host_bytes_; }
    size_t node_count() const noexcept { return nodes_.size(); }
    uint64_t evictions() const noexcept { return evictions_; }

    // Recompute exact bytes from scratch to verify accounting invariant!
    size_t audit_exact_bytes() const noexcept {
        size_t total = 0;
        for (const auto& kv : nodes_) {
            total += kv.second->block_bytes + kv.second->swa_ring_bytes;
        }
        return total;
    }

    bool node_exists(uint64_t id) const noexcept { return nodes_.find(id) != nodes_.end(); }

private:
    uint64_t find_exact_child(uint64_t parent_id, const DomainKey& domain, const Sha256Digest& h,
                              const int32_t* seg, size_t count) const noexcept {
        auto bit = bucket_index_.find(h);
        if (bit == bucket_index_.end()) return 0;
        for (uint64_t nid : bit->second) {
            auto nit = nodes_.find(nid);
            if (nit == nodes_.end()) continue;
            const RadixNode& n = *nit->second;
            if (n.parent_id == parent_id && n.domain == domain && n.block_tokens.size() == count &&
                std::memcmp(n.block_tokens.data(), seg, count * sizeof(int32_t)) == 0) {
                return nid;
            }
        }
        return 0;
    }

    bool ensure_capacity(size_t needed_bytes) {
        while (used_bytes_ + needed_bytes > max_host_bytes_) {
            // Pick least-recently-used evictable leaf (pin_count == 0 && children.empty()).
            uint64_t victim = 0;
            uint64_t best_tick = std::numeric_limits<uint64_t>::max();
            for (const auto& kv : nodes_) {
                const RadixNode& n = *kv.second;
                if (n.pin_count == 0 && n.children.empty() && n.lru_tick < best_tick) {
                    best_tick = n.lru_tick;
                    victim = n.node_id;
                }
            }
            if (victim == 0) return false;
            evict_leaf(victim);
        }
        return true;
    }

    void evict_leaf(uint64_t nid) {
        auto it = nodes_.find(nid);
        if (it == nodes_.end()) return;
        const uint64_t parent = it->second->parent_id;
        const Sha256Digest h = it->second->block_hash;
        const size_t freed = it->second->block_bytes + it->second->swa_ring_bytes;
        used_bytes_ -= freed;

        if (parent == 0) {
            root_children_.erase(std::remove(root_children_.begin(), root_children_.end(), nid), root_children_.end());
        } else if (auto pit = nodes_.find(parent); pit != nodes_.end()) {
            auto& ch = pit->second->children;
            ch.erase(std::remove(ch.begin(), ch.end(), nid), ch.end());
        }
        if (auto bit = bucket_index_.find(h); bit != bucket_index_.end()) {
            auto& v = bit->second;
            v.erase(std::remove(v.begin(), v.end(), nid), v.end());
            if (v.empty()) bucket_index_.erase(bit);
        }
        nodes_.erase(it);
        ++evictions_;
    }

    size_t max_host_bytes_ = 0;
    size_t mirror_copies_in_host_ = 0;
    size_t used_bytes_ = 0;
    uint64_t next_node_id_ = 1;
    uint64_t tick_ = 0;
    uint64_t evictions_ = 0;
    bool force_collision_ = false;
    std::vector<uint64_t> root_children_;
    std::unordered_map<uint64_t, std::unique_ptr<RadixNode>> nodes_;
    std::unordered_map<Sha256Digest, std::vector<uint64_t>, Sha256DigestHash> bucket_index_;
};

// ---------------------------------------------------------------------------
// 4. Slot-Affinity Wide Scheduler Simulator
// ---------------------------------------------------------------------------

struct WideSlotState {
    int slot_id = 0;
    bool busy = false;
    DomainKey resident_domain{};
    uint64_t resident_leaf_id = 0;
    std::vector<int32_t> resident_tokens;
    uint64_t last_used_tick = 0;
};

struct DispatchDecision {
    int slot_id = -1;
    bool vram_zero_copy_hit = false;
    size_t restored_tokens = 0;
    uint64_t pinned_leaf_id = 0;
};

class SlotAffinityScheduler {
public:
    SlotAffinityScheduler(int num_slots, Dsv41RadixPrefixCache& cache) : cache_(cache) {
        slots_.resize(static_cast<size_t>(num_slots));
        for (int i = 0; i < num_slots; ++i) slots_[static_cast<size_t>(i)].slot_id = i;
    }

    DispatchDecision acquire_slot(const DomainKey& domain, const std::vector<int32_t>& prompt_tokens) {
        DispatchDecision dec{};
        const size_t max_restore = prompt_tokens.size() > 1 ? (prompt_tokens.size() - 1u) : 0u;
        const size_t max_aligned = (max_restore / Dsv41RadixPrefixCache::kBlockTokens) * Dsv41RadixPrefixCache::kBlockTokens;

        // 1. Prefer a FREE slot whose live VRAM tokens already match the longest block-aligned prefix (0 H2D bytes!).
        int best_vram_slot = -1;
        size_t best_vram_tokens = 0;
        for (const auto& s : slots_) {
            if (s.busy || s.resident_domain != domain || s.resident_tokens.empty()) continue;
            const size_t lim = std::min(s.resident_tokens.size(), max_aligned);
            size_t lcp = 0;
            while (lcp < lim && s.resident_tokens[lcp] == prompt_tokens[lcp]) ++lcp;
            const size_t aligned = (lcp / Dsv41RadixPrefixCache::kBlockTokens) * Dsv41RadixPrefixCache::kBlockTokens;
            if (aligned > best_vram_tokens) {
                best_vram_tokens = aligned;
                best_vram_slot = s.slot_id;
            }
        }

        // Also check host-RAM radix cache for an even longer prefix.
        const auto host_hit = cache_.find_longest_prefix(domain, prompt_tokens);

        if (best_vram_slot >= 0 && best_vram_tokens >= host_hit.restored_tokens && best_vram_tokens > 0) {
            auto& s = slots_[static_cast<size_t>(best_vram_slot)];
            s.busy = true;
            s.last_used_tick = ++tick_;
            dec.slot_id = best_vram_slot;
            dec.vram_zero_copy_hit = true;
            dec.restored_tokens = best_vram_tokens;
            dec.pinned_leaf_id = s.resident_leaf_id;
            if (dec.pinned_leaf_id != 0) cache_.pin_path(dec.pinned_leaf_id);
            return dec;
        }

        // 2. Pick LRU free slot and restore from host-RAM radix cache (if any).
        int lru_slot = -1;
        uint64_t best_tick = std::numeric_limits<uint64_t>::max();
        for (const auto& s : slots_) {
            if (!s.busy && s.last_used_tick < best_tick) {
                best_tick = s.last_used_tick;
                lru_slot = s.slot_id;
            }
        }
        if (lru_slot < 0) return dec;  // all slots busy

        auto& s = slots_[static_cast<size_t>(lru_slot)];
        s.busy = true;
        s.last_used_tick = ++tick_;
        s.resident_domain = domain;
        s.resident_leaf_id = host_hit.leaf_node_id;
        if (host_hit.restored_tokens > 0) {
            s.resident_tokens.assign(prompt_tokens.begin(),
                                     prompt_tokens.begin() + static_cast<std::ptrdiff_t>(host_hit.restored_tokens));
            cache_.pin_path(host_hit.leaf_node_id);
        } else {
            s.resident_tokens.clear();
        }
        dec.slot_id = lru_slot;
        dec.vram_zero_copy_hit = false;
        dec.restored_tokens = host_hit.restored_tokens;
        dec.pinned_leaf_id = host_hit.leaf_node_id;
        return dec;
    }

    // Complete a request (post-decode turn-end checkpoint): save the full conversation prefix (prompt + assistant reply)
    // into the host radix cache, update the slot's resident VRAM tokens, unpin, and mark the slot free.
    uint64_t complete_slot(const DispatchDecision& dec, const DomainKey& domain,
                           const std::vector<int32_t>& full_turn_tokens) {
        if (dec.pinned_leaf_id != 0) cache_.unpin_path(dec.pinned_leaf_id);
        const uint64_t new_leaf = cache_.insert_prefix(domain, full_turn_tokens);
        auto& s = slots_[static_cast<size_t>(dec.slot_id)];
        s.resident_domain = domain;
        s.resident_leaf_id = new_leaf;
        s.resident_tokens = full_turn_tokens;
        s.last_used_tick = ++tick_;
        s.busy = false;
        return new_leaf;
    }

private:
    Dsv41RadixPrefixCache& cache_;
    std::vector<WideSlotState> slots_;
    uint64_t tick_ = 0;
};

// Deterministic synthetic token sequence helper
std::vector<int32_t> make_tokens(uint32_t seed, size_t n) {
    std::vector<int32_t> out(n);
    uint64_t s = uint64_t(seed) * 0x9E3779B97F4A7C15ULL + 1u;
    for (size_t i = 0; i < n; ++i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        out[i] = static_cast<int32_t>((s * 0x2545F4914F6CDD1DULL) % 129280u);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Test 1: SHA-256 NIST Vectors & Chain / Domain Avalanche
// ---------------------------------------------------------------------------
void test_sha256_nist_vectors_and_chain_sensitivity() {
    {
        Sha256 h;
        CHECK(to_hex(h.finish()) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    }
    {
        Sha256 h;
        h.update("abc", 3);
        CHECK(to_hex(h.finish()) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }
    Dsv41RadixPrefixCache cache(64u * 1024u * 1024u);
    const DomainKey dom_fp4{KvLayout::Fp4, QualityTier::Balanced, 6, 0x101u, 0xAAA1u};
    const DomainKey dom_f16{KvLayout::F16, QualityTier::Balanced, 6, 0x101u, 0xAAA1u};
    const auto blk = make_tokens(42, 256);
    auto blk_flip = blk;
    blk_flip[255] ^= 1;
    const Sha256Digest zero{};
    const auto h1 = cache.compute_block_hash(dom_fp4, zero, blk.data(), blk.size());
    const auto h2 = cache.compute_block_hash(dom_fp4, zero, blk_flip.data(), blk_flip.size());
    const auto h3 = cache.compute_block_hash(dom_f16, zero, blk.data(), blk.size());
    CHECK(!(h1 == h2));
    CHECK(!(h1 == h3));
    CHECK(!(h2 == h3));
}

// ---------------------------------------------------------------------------
// Test 2: Exact MLA KV Byte Accounting (f16 vs fp4, EP6 vs EP4, 15 GiB Ceiling)
// ---------------------------------------------------------------------------
void test_mla_kv_byte_accounting_ep6_and_ep4_15gib_ceiling() {
    constexpr size_t kMiB = 1024u * 1024u;
    constexpr size_t kHostCap1GiB = 1024u * kMiB;

    // 8K (8,192 tokens) exact compressed bytes:
    CHECK(Dsv41KvGeometry::compressed_kv_bytes(8192, KvLayout::Fp4, 0) == 8192u * 890u);
    CHECK(Dsv41KvGeometry::compressed_kv_bytes(8192, KvLayout::Fp4, 1) == 8192u * 1068u);
    CHECK(Dsv41KvGeometry::compressed_kv_bytes(8192, KvLayout::Fp4, 2) == 8192u * 1246u);
    CHECK(Dsv41KvGeometry::compressed_kv_bytes(8192, KvLayout::F16, 0) == 8192u * 3200u);
    CHECK(Dsv41KvGeometry::compressed_kv_bytes(8192, KvLayout::F16, 1) == 8192u * 3840u);
    CHECK(Dsv41KvGeometry::compressed_kv_bytes(8192, KvLayout::F16, 2) == 8192u * 4480u);

    // FP4 saves >72% compressed KV bytes vs F16 (356 vs 1280 B/row = 3.5955x compression).
    const double ratio = double(Dsv41KvGeometry::kF16RowBytes) / double(Dsv41KvGeometry::kFp4RowBytes);
    CHECK(ratio > 3.59 && ratio < 3.60);

    // 8 concurrent 24K sessions sharing 1,536-tok prefix + 23,040 unique each + 8 leaf SWA rings:
    const size_t fp4_8x24k = Dsv41KvGeometry::compressed_kv_bytes(1536, KvLayout::Fp4, 0) +
                             8u * Dsv41KvGeometry::compressed_kv_bytes(23040, KvLayout::Fp4, 0) +
                             8u * Dsv41KvGeometry::kSwaRingBytesPerSnapshot;
    const size_t f16_8x24k = Dsv41KvGeometry::compressed_kv_bytes(1536, KvLayout::F16, 0) +
                             8u * Dsv41KvGeometry::compressed_kv_bytes(23040, KvLayout::F16, 0) +
                             8u * Dsv41KvGeometry::kSwaRingBytesPerSnapshot;
    CHECK(fp4_8x24k < 210u * kMiB);
    CHECK(f16_8x24k < 650u * kMiB);
    CHECK(fp4_8x24k < kHostCap1GiB);
    CHECK(f16_8x24k < kHostCap1GiB);
}

// ---------------------------------------------------------------------------
// Test 3: TurinD8 8x3 Multi-Turn (8K -> 16K -> 24K) >90% T2/T3 Per-Session Restore
// ---------------------------------------------------------------------------
void test_multiturn_8x3_per_session_restore_exceeds_90pct() {
    constexpr size_t kHostCap1GiB = 1024u * 1024u * 1024u;
    Dsv41RadixPrefixCache cache(kHostCap1GiB, /*mirror_copies_in_host=*/0);
    SlotAffinityScheduler sched(/*num_slots=*/16, cache);
    const DomainKey dom{KvLayout::Fp4, QualityTier::Balanced, 6, 0x212u, 0xD541u};

    // Shared global system+tools prefix (1,398 tokens, matching TurinD8 51c27a07ec).
    const auto sys_prefix = make_tokens(1000, 1398);
    // Warm up shared global prefix via a small seed prompt (matches TurinD8).
    {
        auto seed = sys_prefix;
        auto tail = make_tokens(1001, 200);
        seed.insert(seed.end(), tail.begin(), tail.end());
        auto d = sched.acquire_slot(dom, seed);
        CHECK(d.slot_id >= 0);
        sched.complete_slot(d, dom, seed);
    }

    // 8 independent users x 3 turns: ~8K -> ~16K -> ~24K.
    std::array<std::vector<int32_t>, 8> histories;
    for (size_t u = 0; u < 8; ++u) histories[u] = sys_prefix;

    size_t t2_prompt_total = 0, t2_restored_total = 0;
    size_t t3_prompt_total = 0, t3_restored_total = 0;
    size_t vram_hits_t23 = 0;

    for (int turn = 1; turn <= 3; ++turn) {
        std::array<DispatchDecision, 8> active{};
        std::array<std::vector<int32_t>, 8> turn_prompts{};
        for (size_t u = 0; u < 8; ++u) {
            // Each turn appends ~7,680 unique user tokens.
            const auto user_msg = make_tokens(static_cast<uint32_t>(2000 + turn * 100 + u), 7680);
            histories[u].insert(histories[u].end(), user_msg.begin(), user_msg.end());
            turn_prompts[u] = histories[u];
        }
        // Issue all 8 concurrent turn requests simultaneously!
        for (size_t u = 0; u < 8; ++u) {
            active[u] = sched.acquire_slot(dom, turn_prompts[u]);
            CHECK(active[u].slot_id >= 0);
            if (turn == 2) {
                t2_prompt_total += turn_prompts[u].size();
                t2_restored_total += active[u].restored_tokens;
                if (active[u].vram_zero_copy_hit) ++vram_hits_t23;
            } else if (turn == 3) {
                t3_prompt_total += turn_prompts[u].size();
                t3_restored_total += active[u].restored_tokens;
                if (active[u].vram_zero_copy_hit) ++vram_hits_t23;
            }
        }
        // Complete all 8 requests (appending 64 unique assistant tokens each) with post-decode checkpoint.
        for (size_t u = 0; u < 8; ++u) {
            const auto reply = make_tokens(static_cast<uint32_t>(9000 + turn * 100 + u), 64);
            histories[u].insert(histories[u].end(), reply.begin(), reply.end());
            const uint64_t leaf = sched.complete_slot(active[u], dom, histories[u]);
            CHECK(leaf != 0);
        }
    }

    // Turn 2: ~8K of prior history out of ~16.8K prompt -> must restore >90% of Turn-1 history (>52% of full T2 prompt),
    // and Turn 3: ~16K of prior history out of ~24.5K prompt -> must restore >95% of Turn-2 history (>66% of full T3 prompt)!
    // Specifically verify per-session history restore rate (restored / prior_turn_len) > 95%!
    const size_t t1_end_len = 1398 + 7680 + 64;   // 9,142 tok/user
    const size_t t2_end_len = t1_end_len + 7680 + 64;  // 16,886 tok/user
    const double t2_history_hit = double(t2_restored_total) / double(8u * t1_end_len);
    const double t3_history_hit = double(t3_restored_total) / double(8u * t2_end_len);
    CHECK(t2_history_hit > 0.97);
    CHECK(t3_history_hit > 0.98);
    CHECK(vram_hits_t23 == 16u);  // all 8 sessions reused their own warm resident VRAM slot on T2 & T3!
    CHECK(t2_prompt_total > 130000u && t3_prompt_total > 190000u);
    CHECK(cache.used_bytes() == cache.audit_exact_bytes());
    CHECK(cache.used_bytes() < 320u * 1024u * 1024u);  // comfortably < 320 MiB on a 15 GiB host!
}

// ---------------------------------------------------------------------------
// Test 4: Simultaneous 16-User Shared-Prefix + Divergent-Suffix Tree Branching
// ---------------------------------------------------------------------------
void test_16_user_shared_prefix_tree_branching_and_dedup() {
    constexpr size_t kHostCap1GiB = 1024u * 1024u * 1024u;
    Dsv41RadixPrefixCache cache(kHostCap1GiB, 0);
    const DomainKey dom{KvLayout::Fp4, QualityTier::Balanced, 6, 0x212u, 0xD541u};

    // 30,720-token (120 blocks) shared repo prefix + 4 team branches (4,096 tok = 16 blocks each)
    // + 16 divergent user leaves (2,048 tok = 8 blocks each).
    const auto repo_prefix = make_tokens(5000, 30720);
    std::array<std::vector<int32_t>, 4> team_branches;
    for (size_t g = 0; g < 4; ++g) {
        team_branches[g] = repo_prefix;
        auto b = make_tokens(static_cast<uint32_t>(5100 + g), 4096);
        team_branches[g].insert(team_branches[g].end(), b.begin(), b.end());
    }

    // Seed 1 repo prefix + 4 team branch leaders, then verify all 16 users hit their exact team branch!
    CHECK(cache.insert_prefix(dom, repo_prefix) != 0);
    for (size_t g = 0; g < 4; ++g) CHECK(cache.insert_prefix(dom, team_branches[g]) != 0);

    size_t total_restored = 0;
    size_t total_prompt = 0;
    for (size_t u = 0; u < 16; ++u) {
        auto prompt = team_branches[u / 4u];
        auto leaf = make_tokens(static_cast<uint32_t>(5200 + u), 2048);
        prompt.insert(prompt.end(), leaf.begin(), leaf.end());
        const auto hit = cache.find_longest_prefix(dom, prompt);
        CHECK(hit.restored_tokens == 30720u + 4096u);  // exact match to team branch, zero cross-team bleed!
        total_restored += hit.restored_tokens;
        total_prompt += prompt.size();
        CHECK(cache.insert_prefix(dom, prompt) != 0);
    }

    // Shared 120 blocks stored ONCE + 4*16 branch blocks + 16*8 leaf blocks = 120 + 64 + 128 = 312 nodes!
    CHECK(cache.node_count() == 120u + 64u + 128u);
    CHECK(double(total_restored) / double(total_prompt) > 0.94);
    CHECK(cache.used_bytes() == cache.audit_exact_bytes());
    CHECK(cache.used_bytes() < 200u * 1024u * 1024u);
}

// ---------------------------------------------------------------------------
// Test 5: Adversarial Forced Hash-Collision & Zero Cross-Session Bleed
// ---------------------------------------------------------------------------
void test_adversarial_collision_and_zero_cross_session_bleed() {
    Dsv41RadixPrefixCache cache(128u * 1024u * 1024u, 0);
    cache.set_force_hash_collision_for_test(true);  // force ALL blocks in same domain into 1 hash bucket!
    const DomainKey dom{KvLayout::Fp4, QualityTier::Balanced, 6, 0, 1};

    const auto shared = make_tokens(7000, 512);
    auto sess_a = shared;
    auto tail_a = make_tokens(7001, 512);
    sess_a.insert(sess_a.end(), tail_a.begin(), tail_a.end());

    auto sess_b = shared;
    auto tail_b = tail_a;
    tail_b[511] ^= 1;  // flip ONLY the very last token of block 3!
    sess_b.insert(sess_b.end(), tail_b.begin(), tail_b.end());

    CHECK(cache.insert_prefix(dom, sess_a) != 0);

    // Query with sess_b + 1 eval token: MUST NOT match block 3 (tail_a != tail_b) even with colliding hash!
    // Block 0..2 match (768 tokens), block 3 diverges, and only leaf (block 3) has SWA ring -> 0 restore unless
    // shared prefix itself has a checkpoint!
    auto query_b = sess_b;
    query_b.push_back(42);
    const auto hit_before_shared_ckpt = cache.find_longest_prefix(dom, query_b);
    CHECK(hit_before_shared_ckpt.restored_tokens == 0u);  // zero bleed from sess_a's divergent leaf!

    // Now checkpoint `shared` (512 tokens): query_b restores EXACTLY 512 tokens, never 1,024!
    CHECK(cache.insert_prefix(dom, shared) != 0);
    const auto hit_after_shared_ckpt = cache.find_longest_prefix(dom, query_b);
    CHECK(hit_after_shared_ckpt.restored_tokens == 512u);

    // Exact sess_a + 1 eval token restores full 1,024 tokens!
    auto query_a = sess_a;
    query_a.push_back(99);
    const auto hit_a = cache.find_longest_prefix(dom, query_a);
    CHECK(hit_a.restored_tokens == 1024u);
}

// ---------------------------------------------------------------------------
// Test 6: Bounded Host-RAM Eviction, Active-Slot Pin Protection & Fail-Closed Oversize
// ---------------------------------------------------------------------------
void test_bounded_eviction_and_pin_protection() {
    // Tight 64 MiB cap: each 8K fp4 session = 6.95 MiB blocks + 5.00 MiB ring = 11.95 MiB (~5 sessions fit).
    constexpr size_t kCap64MiB = 64u * 1024u * 1024u;
    Dsv41RadixPrefixCache cache(kCap64MiB, 0);
    const DomainKey dom{KvLayout::Fp4, QualityTier::Balanced, 6, 0, 1};

    // Pin session 0 so it MUST survive a storm of 30 distinct 8K sessions!
    const auto sess0 = make_tokens(8000, 8192);
    const uint64_t leaf0 = cache.insert_prefix(dom, sess0);
    CHECK(leaf0 != 0);
    cache.pin_path(leaf0);

    for (uint32_t i = 1; i <= 30; ++i) {
        const auto s = make_tokens(8000 + i, 8192);
        const uint64_t leaf = cache.insert_prefix(dom, s);
        CHECK(leaf != 0);
        CHECK(cache.used_bytes() <= kCap64MiB);
        CHECK(cache.used_bytes() == cache.audit_exact_bytes());
        CHECK(cache.node_exists(leaf0));  // pinned active session NEVER evicted!
    }
    CHECK(cache.evictions() > 0u);

    // Oversize single prompt (> 64 MiB) fails closed without evicting or corrupting pinned leaf0!
    const auto huge = make_tokens(9999, 80u * 1024u);  // ~69.5 MiB + 5 MiB > 64 MiB
    CHECK(cache.insert_prefix(dom, huge) == 0u);
    CHECK(cache.used_bytes() <= kCap64MiB);
    CHECK(cache.used_bytes() == cache.audit_exact_bytes());
    CHECK(cache.node_exists(leaf0));

    cache.unpin_path(leaf0);
}

// ---------------------------------------------------------------------------
// Test 7: Strict FP4 vs F16 Layout / Mode / EP Isolation & Slot-Affinity Fallback
// ---------------------------------------------------------------------------
void test_layout_mode_isolation_and_slot_affinity_fallback() {
    Dsv41RadixPrefixCache cache(256u * 1024u * 1024u, 0);
    SlotAffinityScheduler sched(/*num_slots=*/2, cache);

    const DomainKey fp4_bal_ep6{KvLayout::Fp4, QualityTier::Balanced, 6, 0x1u, 0xD541u};
    const DomainKey f16_bal_ep6{KvLayout::F16, QualityTier::Balanced, 6, 0x1u, 0xD541u};
    const DomainKey f16_ll_ep6{KvLayout::F16, QualityTier::Lossless, 6, 0x1u, 0xD541u};
    const DomainKey fp4_bal_ep4{KvLayout::Fp4, QualityTier::Balanced, 4, 0x1u, 0xD541u};
    const DomainKey fp4_bal_altk{KvLayout::Fp4, QualityTier::Balanced, 6, 0x2u, 0xD541u};

    const auto prompt = make_tokens(6000, 2048);
    auto query = prompt;
    query.push_back(7);

    // Seed under fp4_bal_ep6 on slot 0.
    const auto d0 = sched.acquire_slot(fp4_bal_ep6, prompt);
    CHECK(d0.slot_id == 0);
    sched.complete_slot(d0, fp4_bal_ep6, prompt);

    // Cross-layout / cross-mode / cross-EP / cross-kernel MUST return 0 restored tokens!
    for (const DomainKey& other : {f16_bal_ep6, f16_ll_ep6, fp4_bal_ep4, fp4_bal_altk}) {
        const auto miss = cache.find_longest_prefix(other, query);
        CHECK(miss.restored_tokens == 0u);
    }

    // Same domain re-acquires warm slot 0 with zero-copy VRAM hit!
    const auto d1 = sched.acquire_slot(fp4_bal_ep6, query);
    CHECK(d1.slot_id == 0);
    CHECK(d1.vram_zero_copy_hit);
    CHECK(d1.restored_tokens == 2048u);

    // While slot 0 is BUSY, a concurrent sibling sharing the same prefix routes cleanly to slot 1
    // via H2D host-RAM radix restore (no preemption of busy slot 0!).
    const auto d2 = sched.acquire_slot(fp4_bal_ep6, query);
    CHECK(d2.slot_id == 1);
    CHECK(!d2.vram_zero_copy_hit);
    CHECK(d2.restored_tokens == 2048u);

    // While both slots 0 and 1 are busy, a 3rd caller gets slot_id == -1 cleanly.
    const auto d3 = sched.acquire_slot(fp4_bal_ep6, query);
    CHECK(d3.slot_id == -1);

    sched.complete_slot(d1, fp4_bal_ep6, query);
    sched.complete_slot(d2, fp4_bal_ep6, query);
}

}  // namespace

int main() {
    test_sha256_nist_vectors_and_chain_sensitivity();
    test_mla_kv_byte_accounting_ep6_and_ep4_15gib_ceiling();
    test_multiturn_8x3_per_session_restore_exceeds_90pct();
    test_16_user_shared_prefix_tree_branching_and_dedup();
    test_adversarial_collision_and_zero_cross_session_bleed();
    test_bounded_eviction_and_pin_protection();
    test_layout_mode_isolation_and_slot_affinity_fallback();

    std::printf("test_dsv41_radix_prefix_cache_v212_cpu: checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
