// Issue #660: CPU-first bounded opt-in disk tier architecture & COW/RSS ASan+UBSan stress gate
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
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace b70;

int g_checks = 0;
int g_failures = 0;

#define CHECK(expr)                                                           \
    do {                                                                      \
        ++g_checks;                                                           \
        if (!(expr)) {                                                        \
            ++g_failures;                                                     \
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
                                    bool explicit_protected = false) {
    CowSnapshotRef snap{};
    snap.key = key;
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
    // Existing HostPrefixCache default remains completely disabled/untouched.
    HostPrefixCache ram_cache;
    CHECK(!ram_cache.enabled());
    CHECK(ram_cache.max_bytes() == 0);

    // Default HostPrefixDiskTier is strictly OFF: zero threads, zero files.
    HostPrefixDiskTier tier;
    CHECK(!tier.enabled());
    const auto snap = make_simple_snapshot(sample_key(), make_tokens(16), 8192, 0, 1);
    CHECK(tier.spill_sync(snap) == DiskTierSpillStatus::Disabled);
    CHECK(tier.enqueue_spill(snap) == DiskTierSpillStatus::Disabled);
    const auto r = tier.restore_longest_prefix(snap.key, snap.tokens.data(), snap.tokens.size());
    CHECK(r.status == DiskTierRestoreStatus::Disabled);
    CHECK(!r.entry.has_value());

    // Env parser is default-OFF and only enables on explicit opt-in with valid dir + MB.
    set_env_var("B70_HOST_CACHE_DISK", nullptr);
    set_env_var("B70_HOST_CACHE_DISK_DIR", nullptr);
    set_env_var("B70_HOST_CACHE_DISK_MB", nullptr);
    set_env_var("B70_HOST_CACHE_DISK_STAGING_MB", nullptr);
    CHECK(!parse_host_prefix_disk_tier_env().config.enabled);

    set_env_var("B70_HOST_CACHE_DISK", "1");
    CHECK(!parse_host_prefix_disk_tier_env().config.enabled); // missing dir & MB

    TempDirGuard td("env");
    const std::string dir_str = td.path.string();
    set_env_var("B70_HOST_CACHE_DISK_DIR", dir_str.c_str());
    set_env_var("B70_HOST_CACHE_DISK_MB", "0");
    const auto bad_mb = parse_host_prefix_disk_tier_env();
    CHECK(!bad_mb.config.enabled);
    CHECK(bad_mb.invalid_mb);

    set_env_var("B70_HOST_CACHE_DISK_MB", "16");
    set_env_var("B70_HOST_CACHE_DISK_STAGING_MB", "2");
    const auto ok_env = parse_host_prefix_disk_tier_env();
    CHECK(ok_env.config.enabled);
    CHECK(ok_env.config.max_disk_bytes == uint64_t(16) * 1024 * 1024);
    CHECK(ok_env.config.max_staging_bytes == size_t(2) * 1024 * 1024);

    set_env_var("B70_HOST_CACHE_DISK", "0");
    CHECK(!parse_host_prefix_disk_tier_env().config.enabled);

    set_env_var("B70_HOST_CACHE_DISK", nullptr);
    set_env_var("B70_HOST_CACHE_DISK_DIR", nullptr);
    set_env_var("B70_HOST_CACHE_DISK_MB", nullptr);
    set_env_var("B70_HOST_CACHE_DISK_STAGING_MB", nullptr);
}

void test_exact_byte_arithmetic_and_overflow_rejection() {
    // Overflow checks reject cleanly before any allocation.
    CHECK(!compute_exact_disk_layout(0, {4096}, 4096, 65536).has_value());
    CHECK(!compute_exact_disk_layout(16, {0}, 4096, 65536).has_value());
    CHECK(!compute_exact_disk_layout(16, {std::numeric_limits<uint64_t>::max(), 1}, 4096, 65536).has_value());
    CHECK(!compute_exact_disk_layout(16, {4096}, 4096, 64).has_value()); // staging smaller than header

    // Exact on-disk byte size matches actual persisted file size byte-for-byte.
    TempDirGuard td("exact");
    HostPrefixDiskTierConfig cfg{};
    cfg.enabled = true;
    cfg.dir = td.path;
    cfg.max_disk_bytes = 256u * 1024u;
    cfg.max_staging_bytes = 32u * 1024u;
    cfg.chunk_bytes = 8192u;
    cfg.start_background_worker = false;

    HostPrefixDiskTier tier(cfg);
    CHECK(tier.enabled());
    const auto snap = make_simple_snapshot(sample_key(), make_tokens(21), 11111, 7777, 42);
    const auto layout = compute_exact_disk_layout(21, {11111, 7777}, cfg.chunk_bytes, cfg.max_staging_bytes);
    CHECK(layout.has_value());
    CHECK(tier.spill_sync(snap) == DiskTierSpillStatus::Committed);

    const auto fpath = tier.file_path_for(snap.key, snap.tokens);
    CHECK(fpath.has_value());
    CHECK(fs::file_size(*fpath) == layout->total_file_bytes);
    const auto st = tier.stats();
    CHECK(st.committed_disk_bytes == layout->total_file_bytes);
    CHECK(st.reserved_disk_bytes == 0);
    CHECK(st.peak_staging_bytes <= cfg.max_staging_bytes);
    CHECK(st.peak_staging_leases == 1);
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

    // 1. Oversize snapshot rejected BEFORE any staging or payload reads.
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

    // 2. Commit a protected snapshot occupying >50% of disk quota.
    const auto prot = make_simple_snapshot(sample_key(), make_tokens(16, 100), 40u * 1024u, 0, 11, 555, true);
    CHECK(tier.spill_sync(prot) == DiskTierSpillStatus::Committed);
    const uint64_t read_after_prot = tier.stats().payload_bytes_read;
    CHECK(read_after_prot == 40u * 1024u);

    // 3. Duplicate snapshot skipped BEFORE reading/flattening any payload bytes.
    CHECK(tier.spill_sync(prot) == DiskTierSpillStatus::DuplicateSkipped);
    {
        const auto s = tier.stats();
        CHECK(s.spills_dedup_skipped == 1);
        CHECK(s.payload_bytes_read == read_after_prot); // ZERO new bytes read
        CHECK(s.reserved_disk_bytes == 0);
    }

    // 4. Quota-full against explicit_protected entry rejected BEFORE reading/flattening any payload bytes.
    const auto cant_fit = make_simple_snapshot(sample_key(), make_tokens(16, 500), 40u * 1024u, 0, 12);
    CHECK(tier.spill_sync(cant_fit) == DiskTierSpillStatus::QuotaFullSkipped);
    {
        const auto s = tier.stats();
        CHECK(s.spills_quota_skipped == 1);
        CHECK(s.payload_bytes_read == read_after_prot); // ZERO new bytes read
        CHECK(s.reserved_disk_bytes == 0);
        CHECK(s.active_staging_leases == 0);
        CHECK(tier.count_process_temp_files() == 0);
    }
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

    // 1. Mid-stream chunk write failure on chunk index 2.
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

    // 2. Finalize / pre-rename failure.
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

    // 3. Cancellation checkpoint mid-stream.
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

    // 4. Clear fault & cancel -> succeeds cleanly.
    tier.clear_cancel();
    tier.set_fault_injector({});
    CHECK(tier.spill_sync(snap) == DiskTierSpillStatus::Committed);
    CHECK(tier.stats().committed_disk_bytes > 0);
    CHECK(tier.stats().reserved_disk_bytes == 0);
    CHECK(tier.count_process_temp_files() == 0);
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

    // Wait for worker to reach chunk 1, then trigger a live request.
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
        CHECK(paused_s.queued_count == 1); // re-queued for resume after live request
        CHECK(tier.count_process_temp_files() == 0);

        // Zero wakeups while parked during live request.
        const uint64_t wakes_before = paused_s.worker_wakeups;
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
        CHECK(tier.stats().worker_wakeups == wakes_before);
    }

    // Live request ended -> worker automatically wakes and finishes spilling.
    CHECK(tier.wait_until_idle(std::chrono::milliseconds(5000)));
    const auto done_s = tier.stats();
    CHECK(done_s.spills_committed == 1);
    CHECK(done_s.queued_count == 0);
    CHECK(done_s.reserved_disk_bytes == 0);
    CHECK(tier.count_process_temp_files() == 0);

    // Verify exact restore parity after resume.
    const auto restored = tier.restore_longest_prefix(snap.key, snap.tokens.data(), snap.tokens.size());
    CHECK(restored.status == DiskTierRestoreStatus::Ok);
    CHECK(restored.entry.has_value());
    CHECK(entries_equal_byte_for_byte(*restored.entry, materialize_ram_entry(snap)));

    // Zero idle CPU churn when queue is empty.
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

    // Enqueue an item that fits max_disk_bytes individually, but cannot fit because prot is explicit_protected.
    const auto blocked = make_simple_snapshot(sample_key(), make_tokens(16, 200), 40u * 1024u, 0, 93);
    CHECK(full_tier.enqueue_spill(blocked) == DiskTierSpillStatus::Queued);
    CHECK(full_tier.wait_until_idle(std::chrono::milliseconds(5000)));
    const auto full_s1 = full_tier.stats();
    CHECK(full_s1.spills_quota_skipped == 1);
    CHECK(full_s1.queued_count == 0);
    CHECK(full_s1.reserved_disk_bytes == 0);

    // Worker must sleep with ZERO spin wakes while tier stays full and unchanged.
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    const auto full_s2 = full_tier.stats();
    CHECK(full_s2.worker_wakeups == full_s1.worker_wakeups);
    CHECK(full_s2.worker_noop_wakes == 0);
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

    // Part A: Linear chain P0 (hot: 3 hits) -> P1 (cold: 0 hits) -> P2.
    // P1 must be pruned as a superseded linear ancestor; hot P0 must survive.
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
        const auto rr = tier.restore_longest_prefix(k, t0.data(), t0.size());
        CHECK(rr.status == DiskTierRestoreStatus::Ok);
    }
    CHECK(tier.spill_sync(p1) == DiskTierSpillStatus::Committed);
    CHECK(tier.contains_exact(k, t0)); // hot P0 survived P1 commit
    CHECK(tier.contains_exact(k, t1));

    CHECK(tier.spill_sync(p2) == DiskTierSpillStatus::Committed);
    CHECK(tier.contains_exact(k, t0));  // hot shared prefix protected!
    CHECK(!tier.contains_exact(k, t1)); // cold linear ancestor P1 pruned!
    CHECK(tier.contains_exact(k, t2));
    CHECK(tier.stats().ancestors_pruned == 1);
    CHECK(tier.stats().protected_skips >= 2);

    // Part B: Divergent branch point B1 (cold: hit_count=2 < min_hits=3, observed two distinct
    // continuation tokens 7001 vs 7002) must survive when B2_left and B2_right commit!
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
    // Two divergent prefix queries against B1 (hit_count becomes 2, still < min_hits=3!).
    CHECK(tier.restore_longest_prefix(k, b2_left_toks.data(), b2_left_toks.size()).status == DiskTierRestoreStatus::Ok);
    CHECK(tier.restore_longest_prefix(k, b2_right_toks.data(), b2_right_toks.size()).status == DiskTierRestoreStatus::Ok);

    CHECK(tier.spill_sync(b2_left) == DiskTierSpillStatus::Committed);
    CHECK(tier.contains_exact(k, b1_toks)); // protected as divergent branch despite hit_count < min_hits!
    CHECK(tier.spill_sync(b2_right) == DiskTierSpillStatus::Committed);
    CHECK(tier.contains_exact(k, b1_toks));
    CHECK(tier.contains_exact(k, b2_left_toks));
    CHECK(tier.contains_exact(k, b2_right_toks));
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

    // Non-power-of-2 multi-rank snapshot saved to both RAM HostPrefixCache and DiskTier.
    const auto snap = make_simple_snapshot(sample_key(1), make_tokens(33, 900), 13579, 9871, 505, 1234);
    HostCacheEntry ram_entry = materialize_ram_entry(snap);
    CHECK(ram_cache.insert(std::move(ram_entry)));
    CHECK(tier.spill_sync(snap) == DiskTierSpillStatus::Committed);

    const HostCacheEntry* ram_hit = ram_cache.find_longest_prefix(snap.key, snap.tokens.data(), snap.tokens.size());
    const auto disk_hit = tier.restore_longest_prefix(snap.key, snap.tokens.data(), snap.tokens.size());
    CHECK(ram_hit != nullptr);
    CHECK(disk_hit.status == DiskTierRestoreStatus::Ok && disk_hit.entry.has_value());
    CHECK(entries_equal_byte_for_byte(*ram_hit, *disk_hit.entry));

    // Tamper 1: flip 1 byte in the middle of the payload -> caught by per-chunk XXH64.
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
        CHECK(!fs::exists(*fp)); // corrupt file evicted and unlinked
    }

    // Tamper 2: flip 1 byte in the header -> caught by metadata XXH64 / magic.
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
}

void test_many_turn_cow_stress_bounded_peak_and_parity() {
    TempDirGuard td("cow_stress");

    // Tiny shared COW base: 16 x 4 KiB blocks = 64 KiB physical RAM shared across 64 long logical turns!
    constexpr size_t kBlockBytes = 4096u;
    constexpr size_t kBaseBlocks = 16u;
    constexpr size_t kNumTurns = 64u;
    std::vector<std::shared_ptr<const std::vector<uint8_t>>> shared_base;
    shared_base.reserve(kBaseBlocks);
    for (size_t i = 0; i < kBaseBlocks; ++i) {
        shared_base.push_back(make_block(kBlockBytes, 10000 + i));
    }

    // Each logical snapshot has 2 ranks:
    //   rank 0: 32 references to shared_base blocks (128 KiB) + 1 unique 4 KiB turn delta = 132 KiB
    //   rank 1: 32 references to shared_base blocks (128 KiB) + 1 unique 4 KiB turn delta = 132 KiB
    //   Total logical size per snapshot = 264 KiB; 64 turns = 16.896 MiB logical volume!
    // Meanwhile max_staging_bytes = 32 KiB and max_disk_bytes = 1.5 MiB!
    HostPrefixDiskTierConfig cfg{};
    cfg.enabled = true;
    cfg.dir = td.path;
    cfg.max_disk_bytes = 1536u * 1024u; // 1.5 MiB hard ceiling
    cfg.max_staging_bytes = 32u * 1024u; // 32 KiB hard transient staging ceiling (< 1/8th of one snapshot!)
    cfg.chunk_bytes = 16u * 1024u;
    cfg.max_queue_depth = 128u;
    cfg.ancestor_prune_min_hits = 2u;
    cfg.start_background_worker = true;

    HostPrefixDiskTier tier(cfg);
    CHECK(tier.enabled());

    const HostCacheKey k = sample_key(0);
    std::vector<CowSnapshotRef> snapshots;
    snapshots.reserve(kNumTurns);

    // Build 4 independent 16-turn conversations (to exercise both ancestor pruning and LRU eviction).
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

    // Zero idle spin wakes after queue drain.
    const uint64_t wakes_before = s.worker_wakeups;
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    const auto s_idle = tier.stats();
    CHECK(s_idle.worker_wakeups == wakes_before);
    CHECK(s_idle.worker_noop_wakes == 0);

    // Exact byte-for-byte restore parity vs RAM HostPrefixCache on the terminal turns of each conversation.
    HostPrefixCache ram_ref(true, 4u * 1024u * 1024u, 16);
    size_t verified_terminals = 0;
    for (size_t conv = 0; conv < 4; ++conv) {
        const size_t idx = conv * 16u + 15u;
        if (!tier.contains_exact(k, snapshots[idx].tokens)) continue;
        HostCacheEntry expected = materialize_ram_entry(snapshots[idx]);
        CHECK(ram_ref.insert(std::move(expected)));
        const HostCacheEntry* ram_hit = ram_ref.find_longest_prefix(
            k, snapshots[idx].tokens.data(), snapshots[idx].tokens.size());
        const auto disk_hit = tier.restore_longest_prefix(
            k, snapshots[idx].tokens.data(), snapshots[idx].tokens.size());
        CHECK(ram_hit != nullptr);
        CHECK(disk_hit.status == DiskTierRestoreStatus::Ok && disk_hit.entry.has_value());
        if (ram_hit && disk_hit.entry.has_value()) {
            CHECK(entries_equal_byte_for_byte(*ram_hit, *disk_hit.entry));
            ++verified_terminals;
        }
    }
    CHECK(verified_terminals == 4);

    // Verify process-local temp cleanup on shutdown.
    tier.shutdown();
    CHECK(!tier.enabled());
    CHECK(tier.count_process_temp_files() == 0);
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

    std::printf("HOST_PREFIX_DISK_TIER_660_CPU %s checks=%d failures=%d\n",
                g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
