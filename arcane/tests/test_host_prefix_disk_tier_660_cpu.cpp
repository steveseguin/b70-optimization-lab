// Issue #660: CPU-first bounded opt-in disk tier architecture & COW/RSS ASan+UBSan+TSan stress gate
// for HostPrefixCache (arcane/include/runtime/host_prefix_disk_tier.hpp).
// Pure C++20 host test — zero SYCL, zero GPU, zero model file required.
//
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -pthread -fsanitize=address,undefined
//       -fno-sanitize-recover=all -Iarcane/include -Iarcane/include/runtime
//       arcane/tests/test_host_prefix_disk_tier_660_cpu.cpp -o /tmp/test_host_prefix_disk_tier_660_cpu
//   /tmp/test_host_prefix_disk_tier_660_cpu

#include "runtime/host_prefix_disk_tier.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace b70;

std::atomic<int> g_checks{0};
std::atomic<int> g_failures{0};

#define CHECK(expr)                                                           \
    do {                                                                      \
        g_checks.fetch_add(1, std::memory_order_relaxed);                     \
        if (!(expr)) {                                                        \
            g_failures.fetch_add(1, std::memory_order_relaxed);               \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr);      \
        }                                                                     \
    } while (0)

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(const char* tag) {
        const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() /
               ("b70_disk_tier_660_" + std::string(tag) + "_" +
                std::to_string(disk_tier_detail::current_pid()) + "_" + std::to_string(now_ns));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

size_t count_all_entries_recursive(const fs::path& root) {
    std::error_code ec;
    if (!fs::is_directory(root, ec)) return 0;
    size_t n = 0;
    for (auto it = fs::recursive_directory_iterator(root, ec); !ec && it != fs::recursive_directory_iterator(); ++it) {
        ++n;
    }
    return n;
}

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value && *value) ::setenv(name, value, 1);
    else ::unsetenv(name);
#endif
}

std::shared_ptr<const std::vector<uint8_t>> make_block(size_t bytes, uint64_t seed) {
    auto v = std::make_shared<std::vector<uint8_t>>(bytes);
    uint64_t x = seed * 0x9E3779B185EBCA87ull + 0xBF58476D1CE4E5B9ull;
    for (size_t i = 0; i < bytes; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        (*v)[i] = static_cast<uint8_t>((x * 0x2545F4914F6CDD1Dull) >> 56);
    }
    return v;
}

HostCacheKey sample_key(int quality = 0) {
    HostCacheKey k{};
    k.quality_mode = quality;
    k.q8_kv = true;
    k.moe_top_k = 8;
    k.has_df2 = true;
    k.esimd_hc_up = true;
    k.decode_wire_req = 1;
    return k;
}

DiskTierIdentity sample_identity(const char* artifact = "sha256:model-a",
                                 const char* model = "qwen4-35b-a3b-q4",
                                 const char* session = "sess-001",
                                 uint32_t rank_count = 0,
                                 uint64_t layout_hash = 0x1122334455667788ull) {
    DiskTierIdentity id{};
    id.artifact_id = artifact;
    id.model_id = model;
    id.session_id = session;
    id.rank_count = rank_count;
    id.layout_hash = layout_hash;
    return id;
}

std::vector<int32_t> make_tokens(size_t len, int32_t base = 100) {
    std::vector<int32_t> t(len);
    for (size_t i = 0; i < len; ++i) t[i] = base + static_cast<int32_t>(i);
    return t;
}

HostCacheEntry materialize_ram_entry(const CowSnapshotRef& ref) {
    HostCacheEntry e{};
    e.key = ref.key;
    e.tokens = ref.tokens;
    e.next_tok = ref.next_tok;
    e.df2_valid_from = ref.df2_valid_from;
    e.df2_ring_lo = ref.df2_ring_lo;
    e.df2_ring_hi = ref.df2_ring_hi;
    e.rank_blobs.resize(ref.ranks.size());
    size_t total = 0;
    for (size_t r = 0; r < ref.ranks.size(); ++r) {
        uint64_t rb = 0;
        ref.ranks[r].checked_total_bytes(rb);
        e.rank_blobs[r].resize(static_cast<size_t>(rb));
        size_t off = 0;
        for (const auto& c : ref.ranks[r].chunks) {
            if (c.length > 0) {
                std::memcpy(e.rank_blobs[r].data() + off, c.data(), c.length);
                off += c.length;
            }
        }
        total += static_cast<size_t>(rb);
    }
    e.payload_bytes = total;
    return e;
}

bool entries_equal_byte_for_byte(const HostCacheEntry& a, const HostCacheEntry& b) {
    if (!(a.key == b.key)) return false;
    if (a.tokens != b.tokens) return false;
    if (a.next_tok != b.next_tok) return false;
    if (a.df2_valid_from != b.df2_valid_from) return false;
    if (a.df2_ring_lo != b.df2_ring_lo) return false;
    if (a.df2_ring_hi != b.df2_ring_hi) return false;
    if (a.payload_bytes != b.payload_bytes) return false;
    if (a.rank_blobs.size() != b.rank_blobs.size()) return false;
    for (size_t r = 0; r < a.rank_blobs.size(); ++r) {
        if (a.rank_blobs[r].count != b.rank_blobs[r].count) return false;
        if (a.rank_blobs[r].count > 0 &&
            std::memcmp(a.rank_blobs[r].data(), b.rank_blobs[r].data(), a.rank_blobs[r].count) != 0) {
            return false;
        }
    }
    return true;
}

CowSnapshotRef make_simple_snapshot(const HostCacheKey& key,
                                    std::vector<int32_t> tokens,
                                    size_t rank0_bytes,
                                    size_t rank1_bytes,
                                    uint64_t seed,
                                    int32_t next_tok = 999,
                                    bool explicit_protected = false,
                                    DiskTierIdentity identity = {}) {
    CowSnapshotRef snap{};
    snap.key = key;
    snap.identity = std::move(identity);
    snap.tokens = std::move(tokens);
    snap.next_tok = next_tok;
    snap.df2_valid_from = 7;
    snap.df2_ring_lo = 1;
    snap.df2_ring_hi = 15;
    snap.explicit_protected = explicit_protected;
    CowRankBlob r0{};
    r0.chunks.push_back(CowChunk{make_block(rank0_bytes, seed), 0, rank0_bytes});
    snap.ranks.push_back(std::move(r0));
    if (rank1_bytes > 0) {
        CowRankBlob r1{};
        r1.chunks.push_back(CowChunk{make_block(rank1_bytes, seed + 17), 0, rank1_bytes});
        snap.ranks.push_back(std::move(r1));
    }
    return snap;
}

void test_default_off_opt_in_and_env_contract() {
    HostPrefixCache ram_cache;
    CHECK(!ram_cache.enabled());
    CHECK(ram_cache.max_bytes() == 0);

    HostPrefixDiskTier tier;
    CHECK(!tier.enabled());
    const auto snap = make_simple_snapshot(sample_key(), make_tokens(16), 8192, 0, 1);
    CHECK(tier.spill_sync(snap) == DiskTierSpillStatus::Disabled);
    CHECK(tier.enqueue_spill(snap) == DiskTierSpillStatus::Disabled);
    const auto r = tier.restore_longest_prefix(snap.key, snap.tokens.data(), snap.tokens.size());
    CHECK(r.status == DiskTierRestoreStatus::Disabled);
    CHECK(!r.entry.has_value());

    set_env_var("B70_HOST_CACHE_DISK", nullptr);
    set_env_var("B70_HOST_CACHE_DISK_DIR", nullptr);
    set_env_var("B70_HOST_CACHE_DISK_MB", nullptr);
    set_env_var("B70_HOST_CACHE_DISK_STAGING_MB", nullptr);
    set_env_var("B70_HOST_CACHE_DISK_RESTORE_MB", nullptr);
    CHECK(!parse_host_prefix_disk_tier_env().config.enabled);

    set_env_var("B70_HOST_CACHE_DISK", "1");
    CHECK(!parse_host_prefix_disk_tier_env().config.enabled);

    TempDirGuard td("env");
    const std::string dir_str = td.path.string();
    set_env_var("B70_HOST_CACHE_DISK_DIR", dir_str.c_str());
    set_env_var("B70_HOST_CACHE_DISK_MB", "0");
    const auto bad_mb = parse_host_prefix_disk_tier_env();
    CHECK(!bad_mb.config.enabled);
    CHECK(bad_mb.invalid_mb);

    set_env_var("B70_HOST_CACHE_DISK_MB", "16");
    set_env_var("B70_HOST_CACHE_DISK_STAGING_MB", "2");
    set_env_var("B70_HOST_CACHE_DISK_RESTORE_MB", "8");
    const auto ok_env = parse_host_prefix_disk_tier_env();
    CHECK(ok_env.config.enabled);
    CHECK(ok_env.config.max_disk_bytes == uint64_t(16) * 1024 * 1024);
    CHECK(ok_env.config.max_staging_bytes == size_t(2) * 1024 * 1024);
    CHECK(ok_env.config.max_restore_bytes == size_t(8) * 1024 * 1024);

    set_env_var("B70_HOST_CACHE_DISK", "0");
    CHECK(!parse_host_prefix_disk_tier_env().config.enabled);

    set_env_var("B70_HOST_CACHE_DISK", nullptr);
    set_env_var("B70_HOST_CACHE_DISK_DIR", nullptr);
    set_env_var("B70_HOST_CACHE_DISK_MB", nullptr);
    set_env_var("B70_HOST_CACHE_DISK_STAGING_MB", nullptr);
    set_env_var("B70_HOST_CACHE_DISK_RESTORE_MB", nullptr);
}

void test_exact_byte_arithmetic_and_overflow_rejection() {
    CHECK(!compute_exact_disk_layout(0, {4096}, 4096, 65536).has_value());
    CHECK(!compute_exact_disk_layout(16, {0}, 4096, 65536).has_value());
    CHECK(!compute_exact_disk_layout(16, {std::numeric_limits<uint64_t>::max(), 1}, 4096, 65536).has_value());
    CHECK(!compute_exact_disk_layout(16, {4096}, 4096, 64).has_value());

    TempDirGuard td("exact");
    HostPrefixDiskTierConfig cfg{};
    cfg.enabled = true;
    cfg.dir = td.path;
    cfg.max_disk_bytes = 256u * 1024u;
    cfg.max_staging_bytes = 32u * 1024u;
    cfg.chunk_bytes = 8192u;
    cfg.start_background_worker = false;

    const auto id = sample_identity();
    HostPrefixDiskTier tier(cfg);
    CHECK(tier.enabled());
    const auto snap = make_simple_snapshot(sample_key(), make_tokens(21), 11111, 7777, 42, 999, false, id);
    const auto layout = compute_exact_disk_layout(
        21, {11111, 7777}, cfg.chunk_bytes, cfg.max_staging_bytes, id.serialized_bytes());
    CHECK(layout.has_value());
    CHECK(tier.spill_sync(snap) == DiskTierSpillStatus::Committed);

    const auto fpath = tier.file_path_for(snap.key, snap.tokens, id);
    CHECK(fpath.has_value());
    CHECK(fs::file_size(*fpath) == layout->total_file_bytes);
    const auto st = tier.stats();
    CHECK(st.committed_disk_bytes == layout->total_file_bytes);
    CHECK(st.reserved_disk_bytes == 0);
    CHECK(st.peak_staging_bytes <= cfg.max_staging_bytes);
    CHECK(st.peak_staging_leases == 1);

    tier.shutdown();
    CHECK(count_all_entries_recursive(td.path) == 0);
}

void test_dedup_quota_reservation_before_flattening() {
    TempDirGuard td("precheck");
    HostPrefixDiskTierConfig cfg{};
    cfg.enabled = true;
    cfg.dir = td.path;
    cfg.max_disk_bytes = 64u * 1024u;
    cfg.max_staging_bytes = 16u * 1024u;
    cfg.chunk_bytes = 8192u;
    cfg.start_background_worker = false;

    HostPrefixDiskTier tier(cfg);

    const auto huge = make_simple_snapshot(sample_key(), make_tokens(16), 80u * 1024u, 0, 10);
    CHECK(tier.spill_sync(huge) == DiskTierSpillStatus::OversizeSkipped);
    {
        const auto s = tier.stats();
        CHECK(s.spills_oversize_skipped == 1);
        CHECK(s.payload_bytes_read == 0);
        CHECK(s.peak_staging_bytes == 0);
        CHECK(s.peak_staging_leases == 0);
        CHECK(s.reserved_disk_bytes == 0);
    }

    const auto prot = make_simple_snapshot(sample_key(), make_tokens(16, 100), 40u * 1024u, 0, 11, 555, true);
    CHECK(tier.spill_sync(prot) == DiskTierSpillStatus::Committed);
    const uint64_t read_after_prot = tier.stats().payload_bytes_read;
    CHECK(read_after_prot == 40u * 1024u);

    CHECK(tier.spill_sync(prot) == DiskTierSpillStatus::DuplicateSkipped);
    {
        const auto s = tier.stats();
        CHECK(s.spills_dedup_skipped == 1);
        CHECK(s.payload_bytes_read == read_after_prot);
        CHECK(s.reserved_disk_bytes == 0);
    }

    const auto cant_fit = make_simple_snapshot(sample_key(), make_tokens(16, 500), 40u * 1024u, 0, 12);
    CHECK(tier.spill_sync(cant_fit) == DiskTierSpillStatus::QuotaFullSkipped);
    {
        const auto s = tier.stats();
        CHECK(s.spills_quota_skipped == 1);
        CHECK(s.payload_bytes_read == read_after_prot);
        CHECK(s.reserved_disk_bytes == 0);
        CHECK(s.active_staging_leases == 0);
        CHECK(tier.count_process_temp_files() == 0);
    }

    tier.shutdown();
    CHECK(count_all_entries_recursive(td.path) == 0);
}

void test_fault_injection_and_cancellation_rollback() {
    TempDirGuard td("fault");
    HostPrefixDiskTierConfig cfg{};
    cfg.enabled = true;
    cfg.dir = td.path;
    cfg.max_disk_bytes = 256u * 1024u;
    cfg.max_staging_bytes = 32u * 1024u;
    cfg.chunk_bytes = 4096u;
    cfg.start_background_worker = false;

    HostPrefixDiskTier tier(cfg);
    const auto snap = make_simple_snapshot(sample_key(), make_tokens(20), 24u * 1024u, 8u * 1024u, 77);

    tier.set_fault_injector([](size_t chunk_idx, const fs::path&) { return chunk_idx != 2; });
    CHECK(tier.spill_sync(snap) == DiskTierSpillStatus::IoError);
    {
        const auto s = tier.stats();
        CHECK(s.spills_io_error == 1);
        CHECK(s.rollbacks == 1);
        CHECK(s.reserved_disk_bytes == 0);
        CHECK(s.committed_disk_bytes == 0);
        CHECK(s.active_staging_leases == 0);
        CHECK(s.current_staging_bytes == 0);
        CHECK(tier.count_process_temp_files() == 0);
    }

    tier.set_fault_injector([](size_t chunk_idx, const fs::path&) {
        return chunk_idx != std::numeric_limits<size_t>::max();
    });
    CHECK(tier.spill_sync(snap) == DiskTierSpillStatus::IoError);
    {
        const auto s = tier.stats();
        CHECK(s.spills_io_error == 2);
        CHECK(s.rollbacks == 2);
        CHECK(s.reserved_disk_bytes == 0);
        CHECK(s.committed_disk_bytes == 0);
        CHECK(tier.count_process_temp_files() == 0);
    }

    tier.set_fault_injector([&](size_t chunk_idx, const fs::path&) {
        if (chunk_idx == 1) tier.request_cancel_pending();
        return true;
    });
    CHECK(tier.spill_sync(snap) == DiskTierSpillStatus::Cancelled);
    {
        const auto s = tier.stats();
        CHECK(s.spills_cancelled == 1);
        CHECK(s.rollbacks == 3);
        CHECK(s.reserved_disk_bytes == 0);
        CHECK(s.committed_disk_bytes == 0);
        CHECK(tier.count_process_temp_files() == 0);
    }

    tier.clear_cancel();
    tier.set_fault_injector({});
    CHECK(tier.spill_sync(snap) == DiskTierSpillStatus::Committed);
    CHECK(tier.stats().committed_disk_bytes > 0);
    CHECK(tier.stats().reserved_disk_bytes == 0);
    CHECK(tier.count_process_temp_files() == 0);

    tier.shutdown();
    CHECK(count_all_entries_recursive(td.path) == 0);
}

void test_live_request_pause_resume_and_zero_idle_churn() {
    TempDirGuard td("worker");
    HostPrefixDiskTierConfig cfg{};
    cfg.enabled = true;
    cfg.dir = td.path;
    cfg.max_disk_bytes = 256u * 1024u;
    cfg.max_staging_bytes = 32u * 1024u;
    cfg.chunk_bytes = 4096u;
    cfg.start_background_worker = true;

    HostPrefixDiskTier tier(cfg);

    std::atomic<bool> entered_chunk1{false};
    std::atomic<bool> release_hook{false};
    std::atomic<int> hook_fires{0};

    tier.set_fault_injector([&](size_t chunk_idx, const fs::path&) {
        if (chunk_idx == 1 && hook_fires.fetch_add(1) == 0) {
            entered_chunk1.store(true, std::memory_order_release);
            while (!release_hook.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        return true;
    });

    const auto snap = make_simple_snapshot(sample_key(), make_tokens(24), 24u * 1024u, 8u * 1024u, 91);
    CHECK(tier.enqueue_spill(snap) == DiskTierSpillStatus::Queued);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!entered_chunk1.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(entered_chunk1.load(std::memory_order_acquire));

    {
        HostPrefixDiskTier::LiveRequestGuard live_guard(tier);
        release_hook.store(true, std::memory_order_release);
        CHECK(tier.wait_until_idle(std::chrono::milliseconds(5000)));
        const auto paused_s = tier.stats();
        CHECK(paused_s.spills_paused_live >= 1);
        CHECK(paused_s.spills_committed == 0);
        CHECK(paused_s.reserved_disk_bytes == 0);
        CHECK(paused_s.active_staging_leases == 0);
        CHECK(paused_s.queued_count == 1);
        CHECK(tier.count_process_temp_files() == 0);

        const uint64_t wakes_before = paused_s.worker_wakeups;
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
        CHECK(tier.stats().worker_wakeups == wakes_before);
    }

    CHECK(tier.wait_until_idle(std::chrono::milliseconds(5000)));
    const auto done_s = tier.stats();
    CHECK(done_s.spills_committed == 1);
    CHECK(done_s.queued_count == 0);
    CHECK(done_s.reserved_disk_bytes == 0);
    CHECK(tier.count_process_temp_files() == 0);

    const auto restored = tier.restore_longest_prefix(snap.key, snap.tokens.data(), snap.tokens.size());
    CHECK(restored.status == DiskTierRestoreStatus::Ok);
    CHECK(restored.entry.has_value());
    CHECK(entries_equal_byte_for_byte(*restored.entry, materialize_ram_entry(snap)));

    const uint64_t wakes_idle_start = tier.stats().worker_wakeups;
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    const auto after_idle = tier.stats();
    CHECK(after_idle.worker_wakeups == wakes_idle_start);
    CHECK(after_idle.worker_noop_wakes == 0);

    // Zero idle CPU churn when disk quota is FULL (protected resident entry prevents eviction) and unchanged.
    TempDirGuard td_full("worker_full");
    HostPrefixDiskTierConfig full_cfg{};
    full_cfg.enabled = true;
    full_cfg.dir = td_full.path;
    full_cfg.max_disk_bytes = 64u * 1024u;
    full_cfg.max_staging_bytes = 16u * 1024u;
    full_cfg.chunk_bytes = 8192u;
    full_cfg.start_background_worker = true;

    HostPrefixDiskTier full_tier(full_cfg);
    const auto prot = make_simple_snapshot(sample_key(), make_tokens(16, 100), 40u * 1024u, 0, 92, 777, true);
    CHECK(full_tier.enqueue_spill(prot) == DiskTierSpillStatus::Queued);
    CHECK(full_tier.wait_until_idle(std::chrono::milliseconds(5000)));
    CHECK(full_tier.stats().spills_committed == 1);

    const auto blocked = make_simple_snapshot(sample_key(), make_tokens(16, 200), 40u * 1024u, 0, 93);
    CHECK(full_tier.enqueue_spill(blocked) == DiskTierSpillStatus::Queued);
    CHECK(full_tier.wait_until_idle(std::chrono::milliseconds(5000)));
    const auto full_s1 = full_tier.stats();
    CHECK(full_s1.spills_quota_skipped == 1);
    CHECK(full_s1.queued_count == 0);
    CHECK(full_s1.reserved_disk_bytes == 0);

    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    const auto full_s2 = full_tier.stats();
    CHECK(full_s2.worker_wakeups == full_s1.worker_wakeups);
    CHECK(full_s2.worker_noop_wakes == 0);

    tier.shutdown();
    full_tier.shutdown();
    CHECK(count_all_entries_recursive(td.path) == 0);
    CHECK(count_all_entries_recursive(td_full.path) == 0);
}

void test_divergent_branch_and_hot_shared_prefix_protection() {
    TempDirGuard td("prune");
    HostPrefixDiskTierConfig cfg{};
    cfg.enabled = true;
    cfg.dir = td.path;
    cfg.max_disk_bytes = 2u * 1024u * 1024u;
    cfg.max_staging_bytes = 64u * 1024u;
    cfg.chunk_bytes = 8192u;
    cfg.ancestor_prune_min_hits = 3;
    cfg.start_background_worker = false;

    HostPrefixDiskTier tier(cfg);
    const HostCacheKey k = sample_key();

    const auto t0 = make_tokens(16, 1000);
    auto t1 = t0;
    for (int i = 0; i < 16; ++i) t1.push_back(2000 + i);
    auto t2 = t1;
    for (int i = 0; i < 16; ++i) t2.push_back(3000 + i);

    const auto p0 = make_simple_snapshot(k, t0, 8192, 0, 201);
    const auto p1 = make_simple_snapshot(k, t1, 8192, 0, 202);
    const auto p2 = make_simple_snapshot(k, t2, 8192, 0, 203);

    CHECK(tier.spill_sync(p0) == DiskTierSpillStatus::Committed);
    for (int h = 0; h < 3; ++h) {
        CHECK(tier.restore_longest_prefix(k, t0.data(), t0.size()).status == DiskTierRestoreStatus::Ok);
    }
    CHECK(tier.spill_sync(p1) == DiskTierSpillStatus::Committed);
    CHECK(tier.contains_exact(k, t0));
    CHECK(tier.contains_exact(k, t1));

    CHECK(tier.spill_sync(p2) == DiskTierSpillStatus::Committed);
    CHECK(tier.contains_exact(k, t0));
    CHECK(!tier.contains_exact(k, t1));
    CHECK(tier.contains_exact(k, t2));
    CHECK(tier.stats().ancestors_pruned == 1);
    CHECK(tier.stats().protected_skips >= 2);

    const auto b1_toks = make_tokens(20, 5000);
    auto b2_left_toks = b1_toks;
    b2_left_toks.push_back(7001);
    for (int i = 1; i < 16; ++i) b2_left_toks.push_back(7100 + i);
    auto b2_right_toks = b1_toks;
    b2_right_toks.push_back(7002);
    for (int i = 1; i < 16; ++i) b2_right_toks.push_back(7200 + i);

    const auto b1 = make_simple_snapshot(k, b1_toks, 8192, 0, 301);
    const auto b2_left = make_simple_snapshot(k, b2_left_toks, 8192, 0, 302);
    const auto b2_right = make_simple_snapshot(k, b2_right_toks, 8192, 0, 303);

    CHECK(tier.spill_sync(b1) == DiskTierSpillStatus::Committed);
    CHECK(tier.restore_longest_prefix(k, b2_left_toks.data(), b2_left_toks.size()).status == DiskTierRestoreStatus::Ok);
    CHECK(tier.restore_longest_prefix(k, b2_right_toks.data(), b2_right_toks.size()).status == DiskTierRestoreStatus::Ok);

    CHECK(tier.spill_sync(b2_left) == DiskTierSpillStatus::Committed);
    CHECK(tier.contains_exact(k, b1_toks));
    CHECK(tier.spill_sync(b2_right) == DiskTierSpillStatus::Committed);
    CHECK(tier.contains_exact(k, b1_toks));
    CHECK(tier.contains_exact(k, b2_left_toks));
    CHECK(tier.contains_exact(k, b2_right_toks));

    tier.shutdown();
    CHECK(count_all_entries_recursive(td.path) == 0);
}

void test_checksum_tamper_detection_and_ram_parity() {
    TempDirGuard td("checksum");
    HostPrefixDiskTierConfig cfg{};
    cfg.enabled = true;
    cfg.dir = td.path;
    cfg.max_disk_bytes = 1u * 1024u * 1024u;
    cfg.max_staging_bytes = 32u * 1024u;
    cfg.chunk_bytes = 4096u;
    cfg.start_background_worker = false;

    HostPrefixDiskTier tier(cfg);
    HostPrefixCache ram_cache(true, 4u * 1024u * 1024u, 16);

    const auto snap = make_simple_snapshot(sample_key(1), make_tokens(33, 900), 13579, 9871, 505, 1234);
    HostCacheEntry ram_entry = materialize_ram_entry(snap);
    CHECK(ram_cache.insert(std::move(ram_entry)));
    CHECK(tier.spill_sync(snap) == DiskTierSpillStatus::Committed);

    const HostCacheEntry* ram_hit = ram_cache.find_longest_prefix(snap.key, snap.tokens.data(), snap.tokens.size());
    const auto disk_hit = tier.restore_longest_prefix(snap.key, snap.tokens.data(), snap.tokens.size());
    CHECK(ram_hit != nullptr);
    CHECK(disk_hit.status == DiskTierRestoreStatus::Ok && disk_hit.entry.has_value());
    CHECK(entries_equal_byte_for_byte(*ram_hit, *disk_hit.entry));

    // Tamper 1: flip 1 byte in middle of payload -> caught by per-chunk XXH64.
    {
        const auto fp = tier.file_path_for(snap.key, snap.tokens);
        CHECK(fp.has_value());
        std::fstream f(*fp, std::ios::in | std::ios::out | std::ios::binary);
        CHECK(static_cast<bool>(f));
        const std::streamoff pos = static_cast<std::streamoff>(fs::file_size(*fp) / 2);
        f.seekg(pos);
        char b = 0;
        f.read(&b, 1);
        b ^= 0x40;
        f.seekp(pos);
        f.write(&b, 1);
        f.close();

        const auto bad = tier.restore_longest_prefix(snap.key, snap.tokens.data(), snap.tokens.size());
        CHECK(bad.status == DiskTierRestoreStatus::Corrupt);
        CHECK(!bad.entry.has_value());
        CHECK(!fs::exists(*fp));
    }

    // Tamper 2: flip 1 byte in header -> caught by metadata XXH64 / key.
    CHECK(tier.spill_sync(snap) == DiskTierSpillStatus::Committed);
    {
        const auto fp = tier.file_path_for(snap.key, snap.tokens);
        CHECK(fp.has_value());
        std::fstream f(*fp, std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(20);
        char b = 0;
        f.read(&b, 1);
        b ^= 0x01;
        f.seekp(20);
        f.write(&b, 1);
        f.close();

        const auto bad = tier.restore_longest_prefix(snap.key, snap.tokens.data(), snap.tokens.size());
        CHECK(bad.status == DiskTierRestoreStatus::Corrupt);
    }

    // Tamper 3: append 1 trailing byte -> caught by exact file size check.
    CHECK(tier.spill_sync(snap) == DiskTierSpillStatus::Committed);
    {
        const auto fp = tier.file_path_for(snap.key, snap.tokens);
        CHECK(fp.has_value());
        std::ofstream f(*fp, std::ios::binary | std::ios::app);
        const char extra = 0x5A;
        f.write(&extra, 1);
        f.close();

        const auto bad = tier.restore_longest_prefix(snap.key, snap.tokens.data(), snap.tokens.size());
        CHECK(bad.status == DiskTierRestoreStatus::Corrupt);
        CHECK(tier.stats().restores_corrupt == 3);
    }

    tier.shutdown();
    CHECK(count_all_entries_recursive(td.path) == 0);
}

void test_many_turn_cow_stress_bounded_peak_and_parity() {
    TempDirGuard td("cow_stress");

    constexpr size_t kBlockBytes = 4096u;
    constexpr size_t kBaseBlocks = 16u;
    constexpr size_t kNumTurns = 64u;
    std::vector<std::shared_ptr<const std::vector<uint8_t>>> shared_base;
    shared_base.reserve(kBaseBlocks);
    for (size_t i = 0; i < kBaseBlocks; ++i) {
        shared_base.push_back(make_block(kBlockBytes, 10000 + i));
    }

    HostPrefixDiskTierConfig cfg{};
    cfg.enabled = true;
    cfg.dir = td.path;
    cfg.max_disk_bytes = 1536u * 1024u;
    cfg.max_staging_bytes = 32u * 1024u;
    cfg.max_restore_bytes = 512u * 1024u;
    cfg.chunk_bytes = 16u * 1024u;
    cfg.max_queue_depth = 128u;
    cfg.ancestor_prune_min_hits = 2u;
    cfg.start_background_worker = true;

    HostPrefixDiskTier tier(cfg);
    CHECK(tier.enabled());

    const HostCacheKey k = sample_key(0);
    const DiskTierIdentity id = sample_identity("sha256:cow-stress", "muse-1.5", "sess-cow", 2, 0xABCD);
    std::vector<CowSnapshotRef> snapshots;
    snapshots.reserve(kNumTurns);

    for (size_t turn = 0; turn < kNumTurns; ++turn) {
        const size_t conv = turn / 16u;
        const size_t step = turn % 16u;
        std::vector<int32_t> toks;
        toks.reserve(24u + step * 4u);
        for (size_t i = 0; i < 24u; ++i) toks.push_back(static_cast<int32_t>(conv * 100000 + i));
        for (size_t s = 0; s < step; ++s) {
            for (size_t j = 0; j < 4u; ++j) toks.push_back(static_cast<int32_t>(conv * 100000 + 500 + s * 10 + j));
        }

        CowSnapshotRef snap{};
        snap.key = k;
        snap.identity = id;
        snap.tokens = std::move(toks);
        snap.next_tok = static_cast<int32_t>(50000 + turn);
        snap.df2_valid_from = static_cast<int>(step);
        snap.df2_ring_lo = 0;
        snap.df2_ring_hi = 16;

        for (size_t r = 0; r < 2; ++r) {
            CowRankBlob rb{};
            rb.chunks.reserve(33);
            for (size_t b = 0; b < 32; ++b) {
                rb.chunks.push_back(CowChunk{shared_base[(b + r * 7 + conv) % kBaseBlocks], 0, kBlockBytes});
            }
            rb.chunks.push_back(CowChunk{make_block(kBlockBytes, 70000 + turn * 10 + r), 0, kBlockBytes});
            snap.ranks.push_back(std::move(rb));
        }
        snapshots.push_back(snap);
        CHECK(tier.enqueue_spill(std::move(snap)) == DiskTierSpillStatus::Queued);
    }

    CHECK(tier.wait_until_idle(std::chrono::milliseconds(15000)));

    const auto s = tier.stats();
    CHECK(s.spills_committed == kNumTurns);
    CHECK(s.peak_staging_leases <= 1);
    CHECK(s.peak_staging_bytes > 0 && s.peak_staging_bytes <= cfg.max_staging_bytes);
    CHECK(s.committed_disk_bytes + s.reserved_disk_bytes <= cfg.max_disk_bytes);
    CHECK(s.reserved_disk_bytes == 0);
    CHECK(s.ancestors_pruned > 0);
    CHECK(s.rollbacks == 0);
    CHECK(tier.count_process_temp_files() == 0);

    const uint64_t wakes_before = s.worker_wakeups;
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    const auto s_idle = tier.stats();
    CHECK(s_idle.worker_wakeups == wakes_before);
    CHECK(s_idle.worker_noop_wakes == 0);

    HostPrefixCache ram_ref(true, 4u * 1024u * 1024u, 16);
    size_t verified_terminals = 0;
    for (size_t conv = 0; conv < 4; ++conv) {
        const size_t idx = conv * 16u + 15u;
        if (!tier.contains_exact(k, snapshots[idx].tokens, id)) continue;
        HostCacheEntry expected = materialize_ram_entry(snapshots[idx]);
        CHECK(ram_ref.insert(std::move(expected)));
        const HostCacheEntry* ram_hit = ram_ref.find_longest_prefix(
            k, snapshots[idx].tokens.data(), snapshots[idx].tokens.size());
        const auto disk_hit = tier.restore_longest_prefix(
            k, snapshots[idx].tokens.data(), snapshots[idx].tokens.size(), true, false, id);
        CHECK(ram_hit != nullptr);
        CHECK(disk_hit.status == DiskTierRestoreStatus::Ok && disk_hit.entry.has_value());
        if (ram_hit && disk_hit.entry.has_value()) {
            CHECK(entries_equal_byte_for_byte(*ram_hit, *disk_hit.entry));
            ++verified_terminals;
        }
    }
    CHECK(verified_terminals == 4);
    CHECK(tier.stats().peak_restore_bytes <= cfg.max_restore_bytes);
    CHECK(tier.stats().active_restore_bytes == 0);

    const fs::path owned_dir = tier.instance_dir();
    CHECK(fs::is_directory(owned_dir));
    tier.shutdown();
    CHECK(!tier.enabled());
    CHECK(!fs::exists(owned_dir));
    CHECK(count_all_entries_recursive(td.path) == 0);
}

// ---- Wave AO Adversarial Tests (explicitly verifying disk state WITHOUT relying on TempDirGuard) ----

void test_adversarial_concurrent_instances_and_unrelated_root_files() {
    TempDirGuard td("concurrent_root");
    const fs::path sentinel = td.path / "unrelated_user_file.txt";
    {
        std::ofstream f(sentinel, std::ios::binary);
        f << "DO_NOT_TOUCH_12345";
    }

    HostPrefixDiskTierConfig cfg{};
    cfg.enabled = true;
    cfg.dir = td.path;
    cfg.max_disk_bytes = 512u * 1024u;
    cfg.max_staging_bytes = 32u * 1024u;
    cfg.chunk_bytes = 8192u;
    cfg.start_background_worker = true;

    HostPrefixDiskTier tier1(cfg);
    HostPrefixDiskTier tier2(cfg);
    CHECK(tier1.enabled() && tier2.enabled());
    const fs::path dir1 = tier1.instance_dir();
    const fs::path dir2 = tier2.instance_dir();
    CHECK(!dir1.empty() && !dir2.empty() && dir1 != dir2);
    CHECK(fs::is_directory(dir1) && fs::is_directory(dir2));

    const auto key = sample_key();
    const auto toks = make_tokens(20, 420);
    const auto id1 = sample_identity("art1", "mod1", "sess1", 1, 1);
    const auto id2 = sample_identity("art2", "mod2", "sess2", 1, 2);
    const auto snap1 = make_simple_snapshot(key, toks, 12u * 1024u, 0, 1001, 111, false, id1);
    const auto snap2 = make_simple_snapshot(key, toks, 12u * 1024u, 0, 2002, 222, false, id2);

    // Concurrent enqueue & drain on both instances sharing the exact same root directory.
    std::thread th1([&] {
        CHECK(tier1.enqueue_spill(snap1) == DiskTierSpillStatus::Queued);
        CHECK(tier1.wait_until_idle(std::chrono::milliseconds(5000)));
    });
    std::thread th2([&] {
        CHECK(tier2.enqueue_spill(snap2) == DiskTierSpillStatus::Queued);
        CHECK(tier2.wait_until_idle(std::chrono::milliseconds(5000)));
    });
    th1.join();
    th2.join();

    // Verify zero cross-contamination between the two instances.
    const auto r1 = tier1.restore_longest_prefix(key, toks.data(), toks.size(), true, false, id1);
    const auto r2 = tier2.restore_longest_prefix(key, toks.data(), toks.size(), true, false, id2);
    CHECK(r1.status == DiskTierRestoreStatus::Ok && r1.entry.has_value());
    CHECK(r2.status == DiskTierRestoreStatus::Ok && r2.entry.has_value());
    CHECK(entries_equal_byte_for_byte(*r1.entry, materialize_ram_entry(snap1)));
    CHECK(entries_equal_byte_for_byte(*r2.entry, materialize_ram_entry(snap2)));

    // Shutting down tier1 removes ONLY dir1, leaving tier2 and sentinel completely intact!
    tier1.shutdown();
    CHECK(!fs::exists(dir1));
    CHECK(fs::is_directory(dir2));
    const auto r2_after = tier2.restore_longest_prefix(key, toks.data(), toks.size(), true, false, id2);
    CHECK(r2_after.status == DiskTierRestoreStatus::Ok && r2_after.entry.has_value());
    CHECK(entries_equal_byte_for_byte(*r2_after.entry, materialize_ram_entry(snap2)));

    // Shutting down tier2 removes dir2, leaving ONLY the unrelated sentinel file in root!
    tier2.shutdown();
    CHECK(!fs::exists(dir2));
    CHECK(fs::is_regular_file(sentinel));
    CHECK(count_all_entries_recursive(td.path) == 1);
    {
        std::ifstream f(sentinel, std::ios::binary);
        std::string content;
        f >> content;
        CHECK(content == "DO_NOT_TOUCH_12345");
    }
}

void test_adversarial_reconfigure_restart_and_reader_drain() {
    TempDirGuard td_a("reconf_a");
    TempDirGuard td_b("reconf_b");

    HostPrefixDiskTierConfig cfg_a{};
    cfg_a.enabled = true;
    cfg_a.dir = td_a.path;
    cfg_a.max_disk_bytes = 512u * 1024u;
    cfg_a.max_staging_bytes = 32u * 1024u;
    cfg_a.chunk_bytes = 8192u;
    cfg_a.start_background_worker = true;

    const auto key = sample_key();
    const auto id = sample_identity("art-r", "mod-r", "sess-r", 1, 77);
    const auto snap_a1 = make_simple_snapshot(key, make_tokens(18, 10), 16u * 1024u, 0, 31, 101, false, id);
    const auto snap_a2 = make_simple_snapshot(key, make_tokens(18, 50), 16u * 1024u, 0, 32, 102, false, id);

    HostPrefixDiskTier tier(cfg_a);
    const fs::path inst_a = tier.instance_dir();
    CHECK(tier.spill_sync(snap_a1) == DiskTierSpillStatus::Committed);
    CHECK(tier.spill_sync(snap_a2) == DiskTierSpillStatus::Committed);
    CHECK(fs::is_directory(inst_a));

    // Reconfigure across directories (dirA -> dirB): MUST drain, unlink all owned files, and remove inst_a!
    HostPrefixDiskTierConfig cfg_b = cfg_a;
    cfg_b.dir = td_b.path;
    CHECK(tier.configure(cfg_b));
    const fs::path inst_b = tier.instance_dir();
    CHECK(!fs::exists(inst_a));
    CHECK(count_all_entries_recursive(td_a.path) == 0); // explicitly 0 leftover committed/temp files!
    CHECK(tier.stats().entry_count == 0);
    CHECK(tier.stats().committed_disk_bytes == 0);
    CHECK(fs::is_directory(inst_b));

    // Commit in dirB, then test teardown draining an ACTIVE concurrent reader!
    CHECK(tier.spill_sync(snap_a1) == DiskTierSpillStatus::Committed);
    std::atomic<bool> reader_entered{false};
    std::atomic<bool> allow_reader_finish{false};
    tier.set_restore_hook([&](const fs::path&) {
        reader_entered.store(true, std::memory_order_release);
        while (!allow_reader_finish.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });

    DiskTierRestoreResult reader_res{};
    std::thread reader_th([&] {
        reader_res = tier.restore_longest_prefix(key, snap_a1.tokens.data(), snap_a1.tokens.size(), true, false, id);
    });
    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!reader_entered.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < dl) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(reader_entered.load(std::memory_order_acquire));

    std::atomic<bool> shutdown_done{false};
    std::thread shut_th([&] {
        tier.shutdown();
        shutdown_done.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    // shutdown() MUST still be waiting for the active reader before unlinking files!
    CHECK(!shutdown_done.load(std::memory_order_acquire));
    CHECK(fs::is_directory(inst_b));

    allow_reader_finish.store(true, std::memory_order_release);
    reader_th.join();
    shut_th.join();

    CHECK(shutdown_done.load(std::memory_order_acquire));
    CHECK(reader_res.status == DiskTierRestoreStatus::Ok && reader_res.entry.has_value());
    CHECK(entries_equal_byte_for_byte(*reader_res.entry, materialize_ram_entry(snap_a1)));
    CHECK(!fs::exists(inst_b));
    CHECK(count_all_entries_recursive(td_b.path) == 0); // 0 leftover files after drained teardown!

    // Restart in same root (td_b): starts clean with 0 recovered entries and cleans up on destructor.
    {
        HostPrefixDiskTier restarted(cfg_b);
        CHECK(restarted.enabled());
        CHECK(restarted.stats().entry_count == 0);
        const auto miss = restarted.restore_longest_prefix(
            key, snap_a1.tokens.data(), snap_a1.tokens.size(), true, false, id);
        CHECK(miss.status == DiskTierRestoreStatus::Miss);
        CHECK(restarted.spill_sync(snap_a2) == DiskTierSpillStatus::Committed);
    }
    CHECK(count_all_entries_recursive(td_b.path) == 0); // destructor removed everything cleanly!
}

void test_adversarial_fail_closed_unlink_accounting() {
    TempDirGuard td("unlink_fail");
    HostPrefixDiskTierConfig cfg{};
    cfg.enabled = true;
    cfg.dir = td.path;
    cfg.max_disk_bytes = 96u * 1024u;
    cfg.max_staging_bytes = 32u * 1024u;
    cfg.chunk_bytes = 8192u;
    cfg.start_background_worker = false;

    HostPrefixDiskTier tier(cfg);
    const auto key = sample_key();
    const auto s1 = make_simple_snapshot(key, make_tokens(16, 100), 40u * 1024u, 0, 41);
    const auto s2 = make_simple_snapshot(key, make_tokens(16, 200), 40u * 1024u, 0, 42);
    const auto s3 = make_simple_snapshot(key, make_tokens(16, 300), 40u * 1024u, 0, 43);

    CHECK(tier.spill_sync(s1) == DiskTierSpillStatus::Committed);
    CHECK(tier.spill_sync(s2) == DiskTierSpillStatus::Committed);
    const uint64_t bytes_before = tier.stats().committed_disk_bytes;
    CHECK(bytes_before > 80u * 1024u && bytes_before <= cfg.max_disk_bytes);

    // Simulate OS unlink failure: eviction MUST NOT subtract bytes (fail-closed quota!).
    tier.set_unlink_fault_injector([](const fs::path&) { return false; });
    CHECK(tier.spill_sync(s3) == DiskTierSpillStatus::QuotaFullSkipped);
    {
        const auto st = tier.stats();
        CHECK(st.unlink_failures >= 2);
        CHECK(st.evictions == 0);
        CHECK(st.committed_disk_bytes == bytes_before); // fail-closed: NEVER undercounted!
        CHECK(st.reserved_disk_bytes == 0);
        CHECK(st.entry_count == 2);
    }

    // Also test fail-closed unlink during superseded-ancestor pruning!
    TempDirGuard td_p("unlink_prune");
    HostPrefixDiskTierConfig pcfg = cfg;
    pcfg.dir = td_p.path;
    pcfg.max_disk_bytes = 256u * 1024u;
    HostPrefixDiskTier ptier(pcfg);
    const auto pt0 = make_tokens(16, 900);
    auto pt1 = pt0;
    for (int i = 0; i < 16; ++i) pt1.push_back(950 + i);
    const auto ps0 = make_simple_snapshot(key, pt0, 16u * 1024u, 0, 51);
    const auto ps1 = make_simple_snapshot(key, pt1, 16u * 1024u, 0, 52);
    CHECK(ptier.spill_sync(ps0) == DiskTierSpillStatus::Committed);
    const uint64_t b0 = ptier.stats().committed_disk_bytes;
    ptier.set_unlink_fault_injector([](const fs::path&) { return false; });
    CHECK(ptier.spill_sync(ps1) == DiskTierSpillStatus::Committed);
    {
        const auto st = ptier.stats();
        CHECK(st.unlink_failures >= 1);
        CHECK(st.ancestors_pruned == 0);
        CHECK(st.committed_disk_bytes > b0 * 2u - 1024u); // BOTH ps0 and ps1 stay accounted!
        CHECK(ptier.contains_exact(key, pt0));
    }

    // Clear unlink fault -> eviction & teardown now reclaim cleanly!
    tier.set_unlink_fault_injector({});
    CHECK(tier.spill_sync(s3) == DiskTierSpillStatus::Committed);
    CHECK(tier.stats().evictions >= 1);
    CHECK(tier.stats().committed_disk_bytes <= cfg.max_disk_bytes);

    ptier.set_unlink_fault_injector({});
    tier.shutdown();
    ptier.shutdown();
    CHECK(count_all_entries_recursive(td.path) == 0);
    CHECK(count_all_entries_recursive(td_p.path) == 0);
}

void test_adversarial_bounded_restore_memory_cap() {
    TempDirGuard td("restore_cap");
    HostPrefixDiskTierConfig cfg{};
    cfg.enabled = true;
    cfg.dir = td.path;
    cfg.max_disk_bytes = 256u * 1024u;
    cfg.max_staging_bytes = 16u * 1024u;
    cfg.max_restore_bytes = 24u * 1024u; // tight cap: admits one 12 KiB (+4 KiB read buf = 16 KiB), rejects 32 KiB or 2x16 KiB!
    cfg.chunk_bytes = 4096u;
    cfg.start_background_worker = false;

    HostPrefixDiskTier tier(cfg);
    const auto key = sample_key();
    const auto small = make_simple_snapshot(key, make_tokens(16, 10), 12u * 1024u, 0, 61);
    const auto big = make_simple_snapshot(key, make_tokens(16, 80), 32u * 1024u, 0, 62);
    CHECK(tier.spill_sync(small) == DiskTierSpillStatus::Committed);
    CHECK(tier.spill_sync(big) == DiskTierSpillStatus::Committed);

    // 1. Single restore exceeding max_restore_bytes rejected BEFORE allocating rank blobs!
    const auto rej1 = tier.restore_longest_prefix(key, big.tokens.data(), big.tokens.size());
    CHECK(rej1.status == DiskTierRestoreStatus::RestoreBudgetExceeded);
    CHECK(!rej1.entry.has_value());
    CHECK(tier.stats().restores_budget_rejected == 1);
    CHECK(tier.stats().peak_restore_bytes == 0);

    // 2. Concurrent restore admission: 1st small restore holds 16 KiB; 2nd simultaneous restore needs 32 KiB > 24 KiB!
    std::atomic<bool> in_hook{false};
    std::atomic<bool> release{false};
    tier.set_restore_hook([&](const fs::path&) {
        in_hook.store(true, std::memory_order_release);
        while (!release.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });

    DiskTierRestoreResult r_ok{};
    std::thread t1([&] {
        r_ok = tier.restore_longest_prefix(key, small.tokens.data(), small.tokens.size());
    });
    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!in_hook.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < dl) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(in_hook.load(std::memory_order_acquire));

    const auto rej2 = tier.restore_longest_prefix(key, small.tokens.data(), small.tokens.size());
    CHECK(rej2.status == DiskTierRestoreStatus::RestoreBudgetExceeded);
    CHECK(!rej2.entry.has_value());
    CHECK(tier.stats().restores_budget_rejected == 2);
    CHECK(tier.stats().peak_restore_bytes <= cfg.max_restore_bytes);

    release.store(true, std::memory_order_release);
    t1.join();
    CHECK(r_ok.status == DiskTierRestoreStatus::Ok && r_ok.entry.has_value());
    CHECK(tier.stats().active_restore_bytes == 0);
    CHECK(tier.stats().peak_restore_bytes == 16u * 1024u);

    tier.shutdown();
    CHECK(count_all_entries_recursive(td.path) == 0);
}

void test_adversarial_identity_validation_and_file_swap() {
    TempDirGuard td("identity");
    HostPrefixDiskTierConfig cfg{};
    cfg.enabled = true;
    cfg.dir = td.path;
    cfg.max_disk_bytes = 512u * 1024u;
    cfg.max_staging_bytes = 32u * 1024u;
    cfg.chunk_bytes = 4096u;
    cfg.start_background_worker = false;

    HostPrefixDiskTier tier(cfg);
    const auto key = sample_key();
    const auto toks = make_tokens(20, 700);
    const auto id_good = sample_identity("sha256:art-A", "qwen4-35b", "sess-A", 2, 0xCAFEBABEull);
    const auto snap_good = make_simple_snapshot(key, toks, 8192, 4096, 81, 333, false, id_good);

    // Invalid rank_count mismatch on spill rejected cleanly.
    auto bad_spill = snap_good;
    bad_spill.identity.rank_count = 1; // ranks.size() == 2
    CHECK(tier.spill_sync(bad_spill) == DiskTierSpillStatus::InvalidInput);

    CHECK(tier.spill_sync(snap_good) == DiskTierSpillStatus::Committed);

    // 1. Index-level identity checks: wrong artifact, model, session, rank_count, or layout_hash all reject!
    auto wrong_art = id_good; wrong_art.artifact_id = "sha256:art-B";
    auto wrong_mod = id_good; wrong_mod.model_id = "muse-1.5";
    auto wrong_ses = id_good; wrong_ses.session_id = "sess-B";
    auto wrong_rnk = id_good; wrong_rnk.rank_count = 1;
    auto wrong_lay = id_good; wrong_lay.layout_hash = 0xDEADBEEFull;

    for (const auto& bad_id : {wrong_art, wrong_mod, wrong_ses, wrong_rnk, wrong_lay}) {
        const auto rr = tier.restore_longest_prefix(key, toks.data(), toks.size(), true, false, bad_id);
        CHECK(rr.status == DiskTierRestoreStatus::IdentityMismatch);
        CHECK(!rr.entry.has_value());
    }
    CHECK(tier.stats().restores_identity_mismatch == 5);

    // Exact identity succeeds with byte-for-byte parity.
    const auto ok = tier.restore_longest_prefix(key, toks.data(), toks.size(), true, false, id_good);
    CHECK(ok.status == DiskTierRestoreStatus::Ok && ok.entry.has_value());
    CHECK(entries_equal_byte_for_byte(*ok.entry, materialize_ram_entry(snap_good)));

    // 2. On-disk file-swap attack: overwrite snap_good's .b70c file with a CHECKSUM-VALID .b70c file
    //    belonging to a different session_id (and a different rank_count in a second swap)!
    //    Must be rejected as IdentityMismatch BEFORE routing any bytes!
    {
        TempDirGuard td_evil("identity_evil");
        HostPrefixDiskTierConfig evil_cfg = cfg;
        evil_cfg.dir = td_evil.path;
        HostPrefixDiskTier evil_tier(evil_cfg);

        const auto id_evil = sample_identity("sha256:art-A", "qwen4-35b", "sess-EVIL", 2, 0xCAFEBABEull);
        const auto snap_evil = make_simple_snapshot(key, toks, 8192, 4096, 999, 333, false, id_evil);
        CHECK(evil_tier.spill_sync(snap_evil) == DiskTierSpillStatus::Committed);

        const auto good_fp = tier.file_path_for(key, toks, id_good);
        const auto evil_fp = evil_tier.file_path_for(key, toks, id_evil);
        CHECK(good_fp.has_value() && evil_fp.has_value());

        fs::copy_file(*evil_fp, *good_fp, fs::copy_options::overwrite_existing);
        const auto swapped = tier.restore_longest_prefix(key, toks.data(), toks.size(), true, false, id_good);
        CHECK(swapped.status == DiskTierRestoreStatus::IdentityMismatch);
        CHECK(!swapped.entry.has_value());
        CHECK(!fs::exists(*good_fp)); // tainted file unlinked & removed
        CHECK(tier.stats().restores_identity_mismatch == 6);

        evil_tier.shutdown();
        CHECK(count_all_entries_recursive(td_evil.path) == 0);
    }

    tier.shutdown();
    CHECK(count_all_entries_recursive(td.path) == 0);
}

// ---- Wave AQ Exception-Safety & Failed-Teardown Ownership Hardening Tests ----

void test_adversarial_failed_teardown_ownership_retention_and_retry() {
    TempDirGuard td_a("teardown_fail_a");
    TempDirGuard td_b("teardown_fail_b");

    HostPrefixDiskTierConfig cfg_a{};
    cfg_a.enabled = true;
    cfg_a.dir = td_a.path;
    cfg_a.max_disk_bytes = 512u * 1024u;
    cfg_a.max_staging_bytes = 32u * 1024u;
    cfg_a.chunk_bytes = 8192u;
    cfg_a.start_background_worker = true;

    const auto key = sample_key();
    const auto id = sample_identity("art-td", "mod-td", "sess-td", 1, 0x55AA);
    const auto s1 = make_simple_snapshot(key, make_tokens(18, 100), 12u * 1024u, 0, 701, 11, false, id);
    const auto s2 = make_simple_snapshot(key, make_tokens(18, 200), 12u * 1024u, 0, 702, 12, false, id);

    HostPrefixDiskTier tier(cfg_a);
    const fs::path inst_a = tier.instance_dir();
    CHECK(tier.spill_sync(s1) == DiskTierSpillStatus::Committed);
    CHECK(tier.spill_sync(s2) == DiskTierSpillStatus::Committed);
    const uint64_t bytes_before = tier.stats().committed_disk_bytes;
    CHECK(bytes_before > 24u * 1024u);

    // 1. Failing unlink during shutdown() MUST retain failed records/accounting and instance_dir_ ownership!
    tier.set_unlink_fault_injector([](const fs::path&) { return false; });
    CHECK(!tier.shutdown());
    CHECK(!tier.enabled());
    CHECK(tier.has_pending_cleanup());
    CHECK(tier.instance_dir() == inst_a);
    CHECK(fs::is_directory(inst_a));
    CHECK(tier.stats().committed_disk_bytes == bytes_before);
    CHECK(tier.stats().unlink_failures >= 2);
    CHECK(tier.stats().entry_count == 0); // unusable for restore while retained for fail-closed ownership

    // 2. Refusing reuse/new configure() while unlink still fails!
    HostPrefixDiskTierConfig cfg_b = cfg_a;
    cfg_b.dir = td_b.path;
    CHECK(!tier.configure(cfg_b));
    CHECK(!tier.enabled());
    CHECK(tier.has_pending_cleanup());
    CHECK(tier.instance_dir() == inst_a);
    CHECK(tier.stats().committed_disk_bytes == bytes_before);
    CHECK(count_all_entries_recursive(td_b.path) == 0);

    // 3. Throwing unlink fault injector MUST be caught safely inside noexcept shutdown() (no terminate).
    tier.set_unlink_fault_injector([](const fs::path&) -> bool {
        throw std::runtime_error("injected unlink exception");
    });
    CHECK(!tier.shutdown());
    CHECK(tier.has_pending_cleanup());
    CHECK(tier.instance_dir() == inst_a);
    CHECK(tier.stats().committed_disk_bytes == bytes_before);

    // 4. Clearing unlink fault allows configure(cfg_b) to retry cleanup, remove inst_a, and start fresh in td_b!
    tier.set_unlink_fault_injector({});
    CHECK(tier.configure(cfg_b));
    CHECK(tier.enabled());
    CHECK(!tier.has_pending_cleanup());
    CHECK(!fs::exists(inst_a));
    CHECK(count_all_entries_recursive(td_a.path) == 0);
    CHECK(tier.stats().committed_disk_bytes == 0);
    CHECK(tier.stats().reserved_disk_bytes == 0);

    CHECK(tier.spill_sync(s1) == DiskTierSpillStatus::Committed);
    const auto restored = tier.restore_longest_prefix(key, s1.tokens.data(), s1.tokens.size(), true, false, id);
    CHECK(restored.status == DiskTierRestoreStatus::Ok && restored.entry.has_value());
    CHECK(entries_equal_byte_for_byte(*restored.entry, materialize_ram_entry(s1)));

    CHECK(tier.shutdown());
    CHECK(!tier.has_pending_cleanup());
    CHECK(count_all_entries_recursive(td_b.path) == 0);
}

void test_adversarial_spillguard_unlink_failure_retains_reservation() {
    TempDirGuard td("spillguard_retain");
    HostPrefixDiskTierConfig cfg{};
    cfg.enabled = true;
    cfg.dir = td.path;
    cfg.max_disk_bytes = 64u * 1024u;
    cfg.max_staging_bytes = 16u * 1024u;
    cfg.chunk_bytes = 4096u;
    cfg.start_background_worker = false;

    HostPrefixDiskTier tier(cfg);
    const fs::path inst = tier.instance_dir();
    const auto key = sample_key();
    const auto s1 = make_simple_snapshot(key, make_tokens(16, 300), 40u * 1024u, 0, 801);
    const auto s2 = make_simple_snapshot(key, make_tokens(16, 400), 40u * 1024u, 0, 802);
    const auto layout1 = compute_exact_disk_layout(16, {40u * 1024u}, cfg.chunk_bytes, cfg.max_staging_bytes);
    CHECK(layout1.has_value());

    // Fail chunk 1 write AND fail temp-file unlink -> SpillGuard MUST retain reserved_disk_bytes!
    tier.set_fault_injector([](size_t chunk_idx, const fs::path&) { return chunk_idx != 1; });
    tier.set_unlink_fault_injector([](const fs::path&) { return false; });
    CHECK(tier.spill_sync(s1) == DiskTierSpillStatus::IoError);
    {
        const auto st = tier.stats();
        CHECK(st.reserved_disk_bytes == layout1->total_file_bytes);
        CHECK(st.retained_temp_count == 1);
        CHECK(tier.retained_temp_count() == 1);
        CHECK(st.active_staging_leases == 0);
        CHECK(st.current_staging_bytes == 0);
        CHECK(st.rollbacks == 1);
        CHECK(st.unlink_failures >= 1);
        CHECK(tier.count_process_temp_files() == 1);
    }

    // Retained temp reservation MUST block quota overcommit while unlink still fails!
    tier.set_fault_injector({});
    CHECK(tier.spill_sync(s2) == DiskTierSpillStatus::QuotaFullSkipped);
    CHECK(tier.stats().reserved_disk_bytes == layout1->total_file_bytes);

    // Clear unlink fault -> next spill reaps retained temp in Pass 0a and commits s2!
    tier.set_unlink_fault_injector({});
    CHECK(tier.spill_sync(s2) == DiskTierSpillStatus::Committed);
    CHECK(tier.stats().reserved_disk_bytes == 0);
    CHECK(tier.stats().retained_temp_count == 0);
    CHECK(tier.count_process_temp_files() == 0);

    // Now retain a failed temp across shutdown(): shutdown() MUST fail closed until unlink succeeds.
    CHECK(tier.shutdown());
    CHECK(tier.configure(cfg));
    const fs::path inst2 = tier.instance_dir();
    CHECK(inst2 != inst);
    tier.set_fault_injector([](size_t chunk_idx, const fs::path&) { return chunk_idx != 1; });
    tier.set_unlink_fault_injector([](const fs::path&) { return false; });
    CHECK(tier.spill_sync(s1) == DiskTierSpillStatus::IoError);
    CHECK(tier.stats().reserved_disk_bytes == layout1->total_file_bytes);
    CHECK(!tier.shutdown());
    CHECK(tier.has_pending_cleanup());
    CHECK(tier.instance_dir() == inst2);
    CHECK(tier.stats().reserved_disk_bytes == layout1->total_file_bytes);
    CHECK(tier.retained_temp_count() == 1);

    // Clear unlink fault and retry shutdown() -> full cleanup succeeds!
    tier.set_unlink_fault_injector({});
    CHECK(tier.shutdown());
    CHECK(!tier.has_pending_cleanup());
    CHECK(tier.stats().reserved_disk_bytes == 0);
    CHECK(tier.retained_temp_count() == 0);
    CHECK(count_all_entries_recursive(td.path) == 0);
}

void test_adversarial_exception_safe_spill_restore_and_worker_drain() {
    TempDirGuard td("exc_safe");
    HostPrefixDiskTierConfig cfg{};
    cfg.enabled = true;
    cfg.dir = td.path;
    cfg.max_disk_bytes = 512u * 1024u;
    cfg.max_staging_bytes = 32u * 1024u;
    cfg.max_restore_bytes = 128u * 1024u;
    cfg.chunk_bytes = 4096u;
    cfg.start_background_worker = true;

    HostPrefixDiskTier tier(cfg);
    const auto key = sample_key();
    const auto id = sample_identity("art-exc", "mod-exc", "sess-exc", 1, 0x9988);
    const auto s1 = make_simple_snapshot(key, make_tokens(20, 100), 16u * 1024u, 0, 901, 41, false, id);
    const auto s2 = make_simple_snapshot(key, make_tokens(20, 200), 16u * 1024u, 0, 902, 42, false, id);
    const auto s3 = make_simple_snapshot(key, make_tokens(20, 300), 16u * 1024u, 0, 903, 43, false, id);

    // 1. Pre-reservation allocation throw ("spill_prealloc") -> 0 counters mutated, 0 leases, 0 rollbacks.
    tier.set_allocation_fault_injector([](const char* site) {
        if (std::strcmp(site, "spill_prealloc") == 0) throw std::bad_alloc();
    });
    bool caught = false;
    try {
        (void)tier.spill_sync(s1);
    } catch (const std::bad_alloc&) {
        caught = true;
    }
    CHECK(caught);
    CHECK(tier.stats().reserved_disk_bytes == 0);
    CHECK(tier.stats().active_staging_leases == 0);
    CHECK(tier.stats().rollbacks == 0);
    CHECK(tier.count_process_temp_files() == 0);

    // 2. Post-reservation pre-open allocation throw ("spill_phase2_buffers") -> SpillGuard rolls back cleanly.
    tier.set_allocation_fault_injector([](const char* site) {
        if (std::strcmp(site, "spill_phase2_buffers") == 0) throw std::bad_alloc();
    });
    caught = false;
    try {
        (void)tier.spill_sync(s1);
    } catch (const std::bad_alloc&) {
        caught = true;
    }
    CHECK(caught);
    CHECK(tier.stats().reserved_disk_bytes == 0);
    CHECK(tier.stats().active_staging_leases == 0);
    CHECK(tier.stats().current_staging_bytes == 0);
    CHECK(tier.stats().rollbacks == 1);
    CHECK(tier.count_process_temp_files() == 0);
    tier.set_allocation_fault_injector({});

    // 3. Mid-stream throwing fault_injector_ -> SpillGuard closes + unlinks partial .tmp & releases reservation.
    tier.set_fault_injector([](size_t chunk_idx, const fs::path&) -> bool {
        if (chunk_idx == 1) throw std::runtime_error("mid-stream spill boom");
        return true;
    });
    caught = false;
    try {
        (void)tier.spill_sync(s1);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    CHECK(caught);
    CHECK(tier.stats().reserved_disk_bytes == 0);
    CHECK(tier.stats().active_staging_leases == 0);
    CHECK(tier.stats().rollbacks == 2);
    CHECK(tier.count_process_temp_files() == 0);

    // 4. Mid-stream throwing fault_injector_ WITH unlink failure -> retains temp reservation fail-closed!
    tier.set_unlink_fault_injector([](const fs::path&) { return false; });
    caught = false;
    try {
        (void)tier.spill_sync(s1);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    CHECK(caught);
    CHECK(tier.stats().reserved_disk_bytes > 0);
    CHECK(tier.retained_temp_count() == 1);
    CHECK(tier.stats().active_staging_leases == 0);
    tier.set_unlink_fault_injector({});
    tier.set_fault_injector({});
    tier.clear_entries();
    CHECK(tier.stats().reserved_disk_bytes == 0);
    CHECK(tier.retained_temp_count() == 0);

    // 5. Background worker catches throwing alloc & throwing fault callbacks without stranding drain!
    std::atomic<int> worker_throws{0};
    tier.set_allocation_fault_injector([&](const char* site) {
        if (std::strcmp(site, "spill_phase2_buffers") == 0 && worker_throws.fetch_add(1) == 0) {
            throw std::bad_alloc();
        }
    });
    CHECK(tier.enqueue_spill(s1) == DiskTierSpillStatus::Queued);
    CHECK(tier.wait_until_idle(std::chrono::milliseconds(5000)));
    CHECK(tier.stats().worker_exceptions == 1);
    CHECK(tier.stats().reserved_disk_bytes == 0);
    CHECK(tier.stats().active_staging_leases == 0);
    tier.set_allocation_fault_injector({});

    std::atomic<int> fault_throws{0};
    tier.set_fault_injector([&](size_t chunk_idx, const fs::path&) -> bool {
        if (chunk_idx == 1 && fault_throws.fetch_add(1) == 0) {
            throw std::runtime_error("worker callback boom");
        }
        return true;
    });
    CHECK(tier.enqueue_spill(s2) == DiskTierSpillStatus::Queued);
    CHECK(tier.wait_until_idle(std::chrono::milliseconds(5000)));
    CHECK(tier.stats().worker_exceptions == 2);
    CHECK(tier.stats().reserved_disk_bytes == 0);
    CHECK(tier.stats().active_staging_leases == 0);
    CHECK(tier.count_process_temp_files() == 0);
    tier.set_fault_injector({});

    // Worker stays healthy after exceptions and commits s3 cleanly.
    CHECK(tier.enqueue_spill(s3) == DiskTierSpillStatus::Queued);
    CHECK(tier.wait_until_idle(std::chrono::milliseconds(5000)));
    CHECK(tier.stats().spills_committed == 1);
    CHECK(tier.contains_exact(key, s3.tokens, id));

    // 6. Restore exception safety: "restore_precopy", "restore_read_buffers", and throwing restore_hook_.
    tier.set_allocation_fault_injector([](const char* site) {
        if (std::strcmp(site, "restore_precopy") == 0) throw std::bad_alloc();
    });
    caught = false;
    try {
        (void)tier.restore_longest_prefix(key, s3.tokens.data(), s3.tokens.size(), true, false, id);
    } catch (const std::bad_alloc&) {
        caught = true;
    }
    CHECK(caught);
    CHECK(tier.stats().active_restore_bytes == 0);
    CHECK(tier.contains_exact(key, s3.tokens, id));

    tier.set_allocation_fault_injector([](const char* site) {
        if (std::strcmp(site, "restore_read_buffers") == 0) throw std::bad_alloc();
    });
    caught = false;
    try {
        (void)tier.restore_longest_prefix(key, s3.tokens.data(), s3.tokens.size(), true, false, id);
    } catch (const std::bad_alloc&) {
        caught = true;
    }
    CHECK(caught);
    CHECK(tier.stats().active_restore_bytes == 0);
    CHECK(tier.contains_exact(key, s3.tokens, id));
    tier.set_allocation_fault_injector({});

    tier.set_restore_hook([](const fs::path&) {
        throw std::runtime_error("restore hook boom");
    });
    caught = false;
    try {
        (void)tier.restore_longest_prefix(key, s3.tokens.data(), s3.tokens.size(), true, false, id);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    CHECK(caught);
    CHECK(tier.stats().active_restore_bytes == 0);
    CHECK(tier.contains_exact(key, s3.tokens, id)); // healthy entry MUST NOT be deleted on callback throw!
    tier.set_restore_hook({});

    // Healthy entry still restores byte-for-byte after all 3 exception paths, and shutdown() drains cleanly!
    const auto ok = tier.restore_longest_prefix(key, s3.tokens.data(), s3.tokens.size(), true, false, id);
    CHECK(ok.status == DiskTierRestoreStatus::Ok && ok.entry.has_value());
    CHECK(entries_equal_byte_for_byte(*ok.entry, materialize_ram_entry(s3)));
    CHECK(tier.stats().active_restore_bytes == 0);

    CHECK(tier.shutdown());
    CHECK(!tier.has_pending_cleanup());
    CHECK(count_all_entries_recursive(td.path) == 0);
}

} // namespace

int main() {
    test_default_off_opt_in_and_env_contract();
    test_exact_byte_arithmetic_and_overflow_rejection();
    test_dedup_quota_reservation_before_flattening();
    test_fault_injection_and_cancellation_rollback();
    test_live_request_pause_resume_and_zero_idle_churn();
    test_divergent_branch_and_hot_shared_prefix_protection();
    test_checksum_tamper_detection_and_ram_parity();
    test_many_turn_cow_stress_bounded_peak_and_parity();
    test_adversarial_concurrent_instances_and_unrelated_root_files();
    test_adversarial_reconfigure_restart_and_reader_drain();
    test_adversarial_fail_closed_unlink_accounting();
    test_adversarial_bounded_restore_memory_cap();
    test_adversarial_identity_validation_and_file_swap();
    test_adversarial_failed_teardown_ownership_retention_and_retry();
    test_adversarial_spillguard_unlink_failure_retains_reservation();
    test_adversarial_exception_safe_spill_restore_and_worker_drain();

    const int checks = g_checks.load(std::memory_order_relaxed);
    const int failures = g_failures.load(std::memory_order_relaxed);
    std::printf("HOST_PREFIX_DISK_TIER_660_CPU %s checks=%d failures=%d\n",
                failures == 0 ? "PASS" : "FAIL", checks, failures);
    return failures == 0 ? 0 : 1;
}
