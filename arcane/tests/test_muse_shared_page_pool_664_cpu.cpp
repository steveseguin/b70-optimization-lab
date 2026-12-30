// Issue #664 Stage 1: CPU-only Muse Global KV Shared Live-Page Pool & Lineage Simulator Gate
// (arcane/include/runtime/muse_shared_page_pool.hpp).
// Pure C++20 host test — zero SYCL, zero GPU, zero model file, zero edits to muse_glimmer_graph.hpp.
//
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -pthread -fsanitize=address,undefined
//       -fno-sanitize-recover=all -Iarcane/include -Iarcane/include/runtime
//       arcane/tests/test_muse_shared_page_pool_664_cpu.cpp -o /tmp/test_muse_shared_page_pool_664_cpu
//   /tmp/test_muse_shared_page_pool_664_cpu

#include "runtime/muse_shared_page_pool.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace b70::muse_pages;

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

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value && *value) ::setenv(name, value, 1);
    else ::unsetenv(name);
#endif
}

std::vector<uint64_t> make_seq_tokens(uint64_t tag, size_t start, size_t count) {
    std::vector<uint64_t> out(count);
    for (size_t i = 0; i < count; ++i) out[i] = (tag << 32) | uint64_t(start + i);
    return out;
}

void test_default_off_opt_in_and_honest_architecture_comparison() {
    MuseSharedPagePool def_pool;
    CHECK(!def_pool.enabled());
    CHECK(def_pool.create_session().status == PagePoolStatus::Disabled);

    set_env_var("B70_MUSE_SHARED_PAGES", nullptr);
    set_env_var("B70_MUSE_SHARED_PAGES_MAX", nullptr);
    set_env_var("B70_MUSE_SHARED_PAGES_RAM_MB", nullptr);
    CHECK(!parse_muse_shared_page_pool_env().config.enabled);

    set_env_var("B70_MUSE_SHARED_PAGES", "bad");
    const auto bad = parse_muse_shared_page_pool_env();
    CHECK(!bad.config.enabled && bad.invalid_flag);

    set_env_var("B70_MUSE_SHARED_PAGES", "1");
    set_env_var("B70_MUSE_SHARED_PAGES_MAX", "2048");
    set_env_var("B70_MUSE_SHARED_PAGES_RAM_MB", "512");
    const auto ok = parse_muse_shared_page_pool_env();
    CHECK(ok.config.enabled);
    CHECK(ok.config.max_physical_pages == 2048u);
    CHECK(ok.config.max_ram_spill_bytes == uint64_t(512) * 1024u * 1024u);

    set_env_var("B70_MUSE_SHARED_PAGES", nullptr);
    set_env_var("B70_MUSE_SHARED_PAGES_MAX", nullptr);
    set_env_var("B70_MUSE_SHARED_PAGES_RAM_MB", nullptr);

    // Verify exact Muse 13-global / 39-SWA byte constants & honest NO-1M-FP16-fit accounting!
    CHECK(global_row_bytes(GlobalKvPrecision::Fp16) == 13312u);
    CHECK(global_row_bytes(GlobalKvPrecision::Q8_0) == 7072u);
    CHECK(global_row_bytes(GlobalKvPrecision::Fp4) == 3744u);
    CHECK(global_page_bytes(GlobalKvPrecision::Fp16) == 851968u);
    CHECK(default_swa_ring_bytes_per_slot() == uint64_t(39) * 2048u * 1024u); // 78 MiB per live slot

    // 1x962K + 7x20K uneven workload = 1,102,000 rows:
    // - On a 24 GiB card with 15 GiB weights (~8 GiB KV budget), FP16 (14.6+ GiB) MUST report fits_vram_budget=false!
    // - Under FP4 (~4.13 GiB global + 8 * 94 MiB local = ~4.9 GiB), shared_page_pool fits while static 8x1M explodes!
    const std::vector<size_t> uneven = {962000, 20000, 20000, 20000, 20000, 20000, 20000, 20000};
    constexpr uint64_t kKvBudget8GiB = uint64_t(8) * 1024u * 1024u * 1024u;
    const auto cmp_fp16 = compare_muse_kv_architectures(uneven, 0, 1000000, GlobalKvPrecision::Fp16, kKvBudget8GiB);
    CHECK(!cmp_fp16.shared_page_pool.fits_vram_budget); // honest: 1M FP16 does NOT fit 8 GiB KV budget!
    CHECK(!cmp_fp16.static_slot_reservation.fits_vram_budget);

    const auto cmp_fp4 = compare_muse_kv_architectures(uneven, 0, 1000000, GlobalKvPrecision::Fp4, kKvBudget8GiB);
    CHECK(cmp_fp4.shared_page_pool.fits_vram_budget);
    CHECK(!cmp_fp4.static_slot_reservation.fits_vram_budget);
    CHECK(cmp_fp4.shared_page_pool.vram_total_kv_bytes < cmp_fp4.static_slot_reservation.vram_total_kv_bytes / 4u);
    CHECK(cmp_fp4.shared_page_pool.vram_local_swa_df2_bytes ==
          8u * (default_swa_ring_bytes_per_slot() + default_df2_and_logits_bytes_per_slot()));
    CHECK(cmp_fp4.sequential_parking.ram_spill_bytes > 0);
}

// 1x962K + 7x20K uneven fit AND 8x125K with preemption-to-RAM fallback & resume under tight shared page pool!
void test_uneven_1x962k_7x20k_and_8x125k_preemption_resume() {
    // 1. 1x962K (15,032 pages) + 7x20K (7 * 313 = 2,191 pages) = 17,223 physical 64-row pages!
    //    Fits in 17,224 shared pages (far less than static 8 * 15,032 = 120,256 pages!).
    {
        MuseSharedPagePoolConfig cfg{};
        cfg.enabled = true;
        cfg.max_physical_pages = 17224;
        cfg.precision = GlobalKvPrecision::Fp4;
        cfg.max_ram_spill_bytes = uint64_t(4) * 1024u * 1024u * 1024u;
        cfg.shuffle_freelist = true;

        MuseSharedPagePool pool(cfg);
        CHECK(pool.enabled());

        std::vector<MuseSessionHandle> sessions;
        for (int i = 0; i < 8; ++i) {
            auto r = pool.create_session();
            CHECK(r.status == PagePoolStatus::Ok);
            sessions.push_back(r.handle);
        }

        // Grow session 0 to 962,000 rows in chunks + sessions 1..7 to 20,000 rows each!
        const size_t chunk = 65536;
        for (size_t off = 0; off < 962000; off += chunk) {
            const size_t n = std::min(chunk, size_t(962000) - off);
            CHECK(pool.append_rows(sessions[0], make_seq_tokens(100, off, n)) == PagePoolStatus::Ok);
        }
        for (int i = 1; i < 8; ++i) {
            CHECK(pool.append_rows(sessions[i], make_seq_tokens(100 + uint64_t(i), 0, 20000)) == PagePoolStatus::Ok);
        }

        const auto st = pool.stats();
        CHECK(st.allocated_physical_pages == 15032u + 7u * 313u); // exact 17,223 pages!
        CHECK(st.free_physical_pages == 1u);
        CHECK(st.active_live_sessions == 8u);
        CHECK(st.live_local_slot_bytes == 8u * (cfg.local_swa_bytes_per_slot + cfg.local_df2_logits_bytes_per_slot));

        // Verify exact row lineage at start/mid/end of long & short sessions!
        uint64_t tok = 0;
        CHECK(pool.read_row_token(sessions[0], 0, tok) == PagePoolStatus::Ok && tok == ((100ull << 32) | 0ull));
        CHECK(pool.read_row_token(sessions[0], 961999, tok) == PagePoolStatus::Ok && tok == ((100ull << 32) | 961999ull));
        CHECK(pool.read_row_token(sessions[7], 19999, tok) == PagePoolStatus::Ok && tok == ((107ull << 32) | 19999ull));

        // Verify SWA ring state at 962K (wrapped, valid_window=2048).
        SessionSnapshot snap0{};
        CHECK(pool.session_snapshot(sessions[0], snap0) == PagePoolStatus::Ok);
        CHECK(snap0.total_rows == 962000 && snap0.swa.wrapped && snap0.swa.valid_window_rows == 2048u);

        for (auto& s : sessions) CHECK(pool.free_session(s) == PagePoolStatus::Ok);
        CHECK(pool.stats().allocated_physical_pages == 0);
        CHECK(pool.stats().free_physical_pages == cfg.max_physical_pages);
        pool.shutdown();
    }

    // 2. 8x125K (each 1,954 pages -> 8 * 1,954 = 15,632 pages) under a tighter 12,000-page VRAM budget:
    //    hits OutOfPages cleanly, preempts 2 sessions to bounded RAM spill, finishes remaining sessions,
    //    then frees 2 sessions and resumes the preempted sessions with bit-exact row parity!
    {
        MuseSharedPagePoolConfig cfg{};
        cfg.enabled = true;
        cfg.max_physical_pages = 12000;
        cfg.precision = GlobalKvPrecision::Fp4;
        cfg.max_ram_spill_bytes = uint64_t(2) * 1024u * 1024u * 1024u; // 2 GiB RAM spill cap
        cfg.shuffle_freelist = true;

        MuseSharedPagePool pool(cfg);
        std::vector<MuseSessionHandle> sess(8);
        for (int i = 0; i < 8; ++i) {
            auto r = pool.create_session();
            CHECK(r.status == PagePoolStatus::Ok);
            sess[i] = r.handle;
        }
        // First 6 x 125K = 11,724 pages fit cleanly!
        for (int i = 0; i < 6; ++i) {
            CHECK(pool.append_rows(sess[i], make_seq_tokens(200 + uint64_t(i), 0, 125000)) == PagePoolStatus::Ok);
        }
        // 7th x 125K needs 1,954 pages > 276 free -> OutOfPages with 0 leaked pages!
        CHECK(pool.append_rows(sess[6], make_seq_tokens(206, 0, 125000)) == PagePoolStatus::OutOfPages);
        CHECK(pool.stats().out_of_pages_refusals == 1);
        CHECK(pool.stats().allocated_physical_pages == 6u * 1954u);

        // Preempt sessions 0 & 1 to bounded RAM spill -> frees 3,908 VRAM pages & 2 live SWA/DF2 slots!
        CHECK(pool.preempt_session_to_ram(sess[0]) == PagePoolStatus::Ok);
        CHECK(pool.preempt_session_to_ram(sess[1]) == PagePoolStatus::Ok);
        CHECK(pool.stats().preempted_sessions == 2u);
        CHECK(pool.stats().active_live_sessions == 6u);
        CHECK(pool.stats().ram_spill_bytes == 2u * 125000u * global_row_bytes(GlobalKvPrecision::Fp4));

        // Now sessions 6 & 7 fit cleanly!
        CHECK(pool.append_rows(sess[6], make_seq_tokens(206, 0, 125000)) == PagePoolStatus::Ok);
        CHECK(pool.append_rows(sess[7], make_seq_tokens(207, 0, 125000)) == PagePoolStatus::Ok);
        CHECK(pool.stats().allocated_physical_pages == 6u * 1954u);

        // Free sessions 2 & 3, then resume preempted sessions 0 & 1 and verify bit-exact lineage!
        CHECK(pool.free_session(sess[2]) == PagePoolStatus::Ok);
        CHECK(pool.free_session(sess[3]) == PagePoolStatus::Ok);
        CHECK(pool.resume_session_from_ram(sess[0]) == PagePoolStatus::Ok);
        CHECK(pool.resume_session_from_ram(sess[1]) == PagePoolStatus::Ok);
        CHECK(pool.stats().preempted_sessions == 0u);
        CHECK(pool.stats().ram_spill_bytes == 0u);

        uint64_t tok = 0;
        CHECK(pool.read_row_token(sess[0], 0, tok) == PagePoolStatus::Ok && tok == ((200ull << 32) | 0ull));
        CHECK(pool.read_row_token(sess[0], 124999, tok) == PagePoolStatus::Ok && tok == ((200ull << 32) | 124999ull));
        CHECK(pool.read_row_token(sess[1], 62500, tok) == PagePoolStatus::Ok && tok == ((201ull << 32) | 62500ull));

        for (int i : {0, 1, 4, 5, 6, 7}) CHECK(pool.free_session(sess[i]) == PagePoolStatus::Ok);
        CHECK(pool.stats().allocated_physical_pages == 0);
        pool.shutdown();
    }
}

// 63/64/65 page-boundary & SWA 2047/2048/2049 transitions, shuffled physical IDs, COW fork,
// partial accept/rollback, freed-page poison check, and stale page_epoch ABA rejection!
void test_boundaries_cow_fork_poison_and_stale_epoch() {
    MuseSharedPagePoolConfig cfg{};
    cfg.enabled = true;
    cfg.max_physical_pages = 128;
    cfg.precision = GlobalKvPrecision::Q8_0;
    cfg.max_ram_spill_bytes = 64u * 1024u * 1024u;
    cfg.shuffle_freelist = true;
    cfg.shuffle_seed = 0x123456789ABCDEF0ull;

    MuseSharedPagePool pool(cfg);
    auto parent = pool.create_session().handle;

    // 1. Page boundary 63 -> 64 -> 65 & shuffled non-contiguous physical page IDs!
    CHECK(pool.append_rows(parent, make_seq_tokens(1, 0, 63)) == PagePoolStatus::Ok);
    SessionSnapshot sn{};
    CHECK(pool.session_snapshot(parent, sn) == PagePoolStatus::Ok);
    CHECK(sn.total_rows == 63 && sn.logical_pages == 1);

    CHECK(pool.append_rows(parent, make_seq_tokens(1, 63, 1)) == PagePoolStatus::Ok);
    CHECK(pool.session_snapshot(parent, sn) == PagePoolStatus::Ok);
    CHECK(sn.total_rows == 64 && sn.logical_pages == 1);

    CHECK(pool.append_rows(parent, make_seq_tokens(1, 64, 1)) == PagePoolStatus::Ok);
    CHECK(pool.session_snapshot(parent, sn) == PagePoolStatus::Ok);
    CHECK(sn.total_rows == 65 && sn.logical_pages == 2);

    PageAddress p0{}, p1{};
    CHECK(pool.logical_page_address(parent, 0, p0) == PagePoolStatus::Ok);
    CHECK(pool.logical_page_address(parent, 1, p1) == PagePoolStatus::Ok);
    CHECK(p0.phys_id != p1.phys_id);

    // 2. COW fork at 65 rows (page 1 has 1 valid row and refcount=2!):
    //    Child appends 5 rows -> triggers COW split on page 1 ONLY, leaving parent untouched!
    auto child = pool.fork_session(parent).handle;
    CHECK(child.valid());
    CHECK(pool.stats().allocated_physical_pages == 2u); // 0 pages copied on fork!

    CHECK(pool.append_rows(child, make_seq_tokens(2, 65, 5)) == PagePoolStatus::Ok);
    CHECK(pool.stats().total_cow_splits == 1u);
    CHECK(pool.stats().allocated_physical_pages == 3u); // page 0 shared, page 1 split!

    PageAddress child_p0{}, child_p1{};
    CHECK(pool.logical_page_address(child, 0, child_p0) == PagePoolStatus::Ok);
    CHECK(pool.logical_page_address(child, 1, child_p1) == PagePoolStatus::Ok);
    CHECK(child_p0.phys_id == p0.phys_id);
    CHECK(child_p1.phys_id != p1.phys_id); // COW split allocated a distinct physical page!

    // Verify parent still has 65 rows with original tag 1, child has 70 rows with tag 1 for 0..64 & tag 2 for 65..69!
    uint64_t tok = 0;
    CHECK(pool.read_row_token(parent, 64, tok) == PagePoolStatus::Ok && tok == ((1ull << 32) | 64ull));
    CHECK(pool.read_row_token(parent, 65, tok) == PagePoolStatus::InvalidInput);
    CHECK(pool.read_row_token(child, 64, tok) == PagePoolStatus::Ok && tok == ((1ull << 32) | 64ull));
    CHECK(pool.read_row_token(child, 65, tok) == PagePoolStatus::Ok && tok == ((2ull << 32) | 65ull));

    // 3. Rollback child back to 64 rows -> frees & POISONS child_p1, bumps page_epoch -> stale ABA access rejected!
    CHECK(pool.rollback_rows(child, 64) == PagePoolStatus::Ok);
    CHECK(pool.is_physical_page_poisoned(child_p1.phys_id));
    CHECK(pool.stats().total_page_poisons >= 1u);
    CHECK(pool.pin_physical_page(child_p1).status == PagePoolStatus::StalePageEpoch);
    CHECK(pool.stats().stale_epoch_rejections >= 1u);

    // 4. SWA window boundary 2047 -> 2048 -> 2049 transitions!
    CHECK(pool.append_rows(parent, make_seq_tokens(1, 65, 2047 - 65)) == PagePoolStatus::Ok);
    CHECK(pool.session_snapshot(parent, sn) == PagePoolStatus::Ok);
    CHECK(sn.swa.total_rows == 2047 && sn.swa.valid_window_rows == 2047 && sn.swa.ring_write_head == 2047 && !sn.swa.wrapped);

    CHECK(pool.append_rows(parent, make_seq_tokens(1, 2047, 1)) == PagePoolStatus::Ok);
    CHECK(pool.session_snapshot(parent, sn) == PagePoolStatus::Ok);
    CHECK(sn.swa.total_rows == 2048 && sn.swa.valid_window_rows == 2048 && sn.swa.ring_write_head == 0 && !sn.swa.wrapped);

    CHECK(pool.append_rows(parent, make_seq_tokens(1, 2048, 1)) == PagePoolStatus::Ok);
    CHECK(pool.session_snapshot(parent, sn) == PagePoolStatus::Ok);
    CHECK(sn.swa.total_rows == 2049 && sn.swa.valid_window_rows == 2048 && sn.swa.ring_write_head == 1 && sn.swa.wrapped);

    CHECK(pool.free_session(child) == PagePoolStatus::Ok);
    CHECK(pool.free_session(parent) == PagePoolStatus::Ok);
    CHECK(pool.stats().allocated_physical_pages == 0);
    pool.shutdown();
}

// Foreign-handle rejection, retained PagePinLease across release/eviction/shutdown/dtor,
// injected copy/cancel/alloc failure atomic rollback, and multi-thread TSan stress!
void test_foreign_handle_pin_leases_fault_rollback_and_tsan() {
    // 1. Two-pool foreign-handle rejection across ALL APIs with ZERO state mutations!
    {
        MuseSharedPagePoolConfig cfg{};
        cfg.enabled = true;
        cfg.max_physical_pages = 8;
        cfg.precision = GlobalKvPrecision::Q8_0;
        cfg.max_ram_spill_bytes = 8u * 1024u * 1024u;

        MuseSharedPagePool pool_a(cfg);
        MuseSharedPagePool pool_b(cfg);
        auto sa = pool_a.create_session().handle;
        auto sb = pool_b.create_session().handle;
        CHECK(pool_a.append_rows(sa, make_seq_tokens(1, 0, 10)) == PagePoolStatus::Ok);
        CHECK(pool_b.append_rows(sb, make_seq_tokens(2, 0, 10)) == PagePoolStatus::Ok);
        const auto st_b0 = pool_b.stats();

        uint64_t dummy_tok = 0;
        PageAddress dummy_addr{};
        SessionSnapshot dummy_snap{};
        CHECK(pool_b.append_rows(sa, make_seq_tokens(9, 10, 5)) == PagePoolStatus::ForeignSession);
        CHECK(pool_b.fork_session(sa).status == PagePoolStatus::ForeignSession);
        CHECK(pool_b.rollback_rows(sa, 5) == PagePoolStatus::ForeignSession);
        CHECK(pool_b.pin_logical_page(sa, 0).status == PagePoolStatus::ForeignSession);
        CHECK(pool_b.read_row_token(sa, 0, dummy_tok) == PagePoolStatus::ForeignSession);
        CHECK(pool_b.logical_page_address(sa, 0, dummy_addr) == PagePoolStatus::ForeignSession);
        CHECK(pool_b.preempt_session_to_ram(sa) == PagePoolStatus::ForeignSession);
        CHECK(pool_b.resume_session_from_ram(sa) == PagePoolStatus::ForeignSession);
        CHECK(pool_b.free_session(sa) == PagePoolStatus::ForeignSession);
        CHECK(pool_b.session_snapshot(sa, dummy_snap) == PagePoolStatus::ForeignSession);

        const auto st_b1 = pool_b.stats();
        CHECK(st_b1.foreign_session_rejections == st_b0.foreign_session_rejections + 10u);
        CHECK(st_b1.allocated_physical_pages == st_b0.allocated_physical_pages);
        CHECK(st_b1.active_live_sessions == st_b0.active_live_sessions);
        CHECK(pool_a.free_session(sa) == PagePoolStatus::Ok);
        CHECK(pool_b.free_session(sb) == PagePoolStatus::Ok);
        pool_a.shutdown();
        pool_b.shutdown();
    }

    // 2. Retained PagePinLease across release/preemption/free/async thread/shutdown/dtor!
    {
        MuseSharedPagePoolConfig cfg{};
        cfg.enabled = true;
        cfg.max_physical_pages = 2;
        cfg.precision = GlobalKvPrecision::Q8_0;
        cfg.max_ram_spill_bytes = 8u * 1024u * 1024u;

        MuseSharedPagePool pool(cfg);
        auto s1 = pool.create_session().handle;
        CHECK(pool.append_rows(s1, make_seq_tokens(77, 0, 10)) == PagePoolStatus::Ok);
        auto pin_res = pool.pin_logical_page(s1, 0);
        CHECK(pin_res.status == PagePoolStatus::Ok && pin_res.lease.valid());
        CHECK(pin_res.lease.row_token(0) == ((77ull << 32) | 0ull));
        CHECK(pool.stats().pinned_physical_pages == 1u);

        // Cannot preempt, rollback-free, or free_session while pin lease is held!
        CHECK(pool.preempt_session_to_ram(s1) == PagePoolStatus::PagePinned);
        CHECK(pool.rollback_rows(s1, 0) == PagePoolStatus::PagePinned);
        CHECK(pool.free_session(s1) == PagePoolStatus::PagePinned);

        // Move lease to async consumer thread; after drop, free_session succeeds!
        std::thread async_reader([lease = std::move(pin_res.lease)]() mutable {
            CHECK(lease.row_token(9) == ((77ull << 32) | 9ull));
        });
        async_reader.join();
        CHECK(pool.stats().active_pin_leases == 0u);
        CHECK(pool.stats().pinned_physical_pages == 0u);

        // Re-pin and retain across pool.shutdown() (no deadlock, bytes stay accounted until lease drops!)
        auto pin2 = pool.pin_logical_page(s1, 0);
        CHECK(pin2.status == PagePoolStatus::Ok);
        pool.shutdown();
        CHECK(!pool.enabled());
        CHECK(pool.stats().active_pin_leases == 1u);
        CHECK(pool.stats().live_global_kv_bytes == global_page_bytes(GlobalKvPrecision::Q8_0));
        CHECK(pin2.lease.row_token(5) == ((77ull << 32) | 5ull));
        pin2.lease.reset();
        CHECK(pool.stats().active_pin_leases == 0u);
        CHECK(pool.stats().live_global_kv_bytes == 0u);

        // Retained lease outliving ~MuseSharedPagePool() completely (zero UAF, zero ASan leak)!
        PagePinLease outlived;
        {
            auto eph = std::make_unique<MuseSharedPagePool>(cfg);
            auto se = eph->create_session().handle;
            CHECK(eph->append_rows(se, make_seq_tokens(88, 0, 8)) == PagePoolStatus::Ok);
            outlived = eph->pin_logical_page(se, 0).lease;
        }
        CHECK(outlived.valid() && outlived.row_token(7) == ((88ull << 32) | 7ull));
        outlived.reset();
    }

    // 3. Injected copy failure, cancellation, throwing copy hook, and allocation fault atomic rollback!
    {
        MuseSharedPagePoolConfig cfg{};
        cfg.enabled = true;
        cfg.max_physical_pages = 8;
        cfg.precision = GlobalKvPrecision::Q8_0;
        cfg.max_ram_spill_bytes = 8u * 1024u * 1024u;

        MuseSharedPagePool pool(cfg);
        auto p = pool.create_session().handle;
        CHECK(pool.append_rows(p, make_seq_tokens(5, 0, 10)) == PagePoolStatus::Ok);
        auto c = pool.fork_session(p).handle;

        // Fail copy on 2nd page during COW + multi-page append -> rolls back ALL pages & restores refcount!
        int calls = 0;
        CHECK(pool.append_rows(c, make_seq_tokens(6, 10, 128), [&](uint32_t, uint64_t, bool) {
            return (++calls) < 2;
        }) == PagePoolStatus::CopyFailed);
        CHECK(pool.stats().allocated_physical_pages == 1u); // 0 leaked pages!
        SessionSnapshot csnap{};
        CHECK(pool.session_snapshot(c, csnap) == PagePoolStatus::Ok && csnap.total_rows == 10);

        // Throwing copy hook -> rolls back cleanly!
        bool threw = false;
        try {
            (void)pool.append_rows(c, make_seq_tokens(6, 10, 128), [](uint32_t, uint64_t, bool) -> bool {
                throw std::runtime_error("simulated DMA copy error");
            });
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(pool.stats().allocated_physical_pages == 1u);

        // Cancellation mid-append -> rolls back cleanly!
        std::atomic<bool> cancel{false};
        CHECK(pool.append_rows(
            c, make_seq_tokens(6, 10, 128),
            [&](uint32_t, uint64_t, bool) {
                cancel.store(true, std::memory_order_release);
                return true;
            },
            &cancel) == PagePoolStatus::Cancelled);
        CHECK(pool.stats().allocated_physical_pages == 1u);

        // Deterministic allocation fault injection -> 0 leaked pages!
        pool.set_allocation_fault_injector([](const char* site) {
            if (std::strcmp(site, "append_rows_prealloc") == 0) throw std::bad_alloc();
        });
        bool oom = false;
        try {
            (void)pool.append_rows(c, make_seq_tokens(6, 10, 128));
        } catch (const std::bad_alloc&) {
            oom = true;
        }
        CHECK(oom);
        CHECK(pool.stats().allocated_physical_pages == 1u);
        pool.set_allocation_fault_injector({});

        CHECK(pool.free_session(c) == PagePoolStatus::Ok);
        CHECK(pool.free_session(p) == PagePoolStatus::Ok);
        CHECK(pool.stats().allocated_physical_pages == 0u);
        pool.shutdown();
    }

    // 4. Multi-thread TSan concurrency stress: 6 concurrent threads creating, appending, forking, pinning, rolling back, freeing!
    {
        MuseSharedPagePoolConfig cfg{};
        cfg.enabled = true;
        cfg.max_physical_pages = 256;
        cfg.precision = GlobalKvPrecision::Fp4;
        cfg.max_ram_spill_bytes = 64u * 1024u * 1024u;
        cfg.shuffle_freelist = true;

        MuseSharedPagePool pool(cfg);
        std::vector<std::thread> threads;
        for (uint64_t t = 0; t < 6; ++t) {
            threads.emplace_back([&, t] {
                for (int round = 0; round < 12; ++round) {
                    auto s = pool.create_session().handle;
                    CHECK(s.valid());
                    CHECK(pool.append_rows(s, make_seq_tokens(t * 100 + uint64_t(round), 0, 100)) == PagePoolStatus::Ok);
                    auto f = pool.fork_session(s).handle;
                    CHECK(f.valid());
                    CHECK(pool.append_rows(f, make_seq_tokens(t * 100 + 50 + uint64_t(round), 100, 40)) == PagePoolStatus::Ok);
                    {
                        auto pin = pool.pin_logical_page(f, 1);
                        CHECK(pin.status == PagePoolStatus::Ok);
                        CHECK(pin.lease.row_token(0) == (((t * 100 + uint64_t(round)) << 32) | 64ull));
                    }
                    CHECK(pool.rollback_rows(f, 80) == PagePoolStatus::Ok);
                    CHECK(pool.free_session(f) == PagePoolStatus::Ok);
                    CHECK(pool.free_session(s) == PagePoolStatus::Ok);
                }
            });
        }
        for (auto& th : threads) th.join();
        const auto st = pool.stats();
        CHECK(st.allocated_physical_pages == 0u);
        CHECK(st.free_physical_pages == cfg.max_physical_pages);
        CHECK(st.active_pin_leases == 0u);
        CHECK(st.active_live_sessions == 0u);
        pool.shutdown();
    }
}

} // namespace

int main() {
    test_default_off_opt_in_and_honest_architecture_comparison();
    test_uneven_1x962k_7x20k_and_8x125k_preemption_resume();
    test_boundaries_cow_fork_poison_and_stale_epoch();
    test_foreign_handle_pin_leases_fault_rollback_and_tsan();

    const int checks = g_checks.load(std::memory_order_relaxed);
    const int failures = g_failures.load(std::memory_order_relaxed);
    std::printf("MUSE_SHARED_PAGE_POOL_664_CPU %s checks=%d failures=%d\n",
                failures == 0 ? "PASS" : "FAIL", checks, failures);
    return failures == 0 ? 0 : 1;
}
