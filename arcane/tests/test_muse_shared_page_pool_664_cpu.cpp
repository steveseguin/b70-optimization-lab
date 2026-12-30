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
#include <future>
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

MuseSharedPagePoolEnvResult read_env_for_test() {
    return parse_muse_shared_page_pool_env(
        std::getenv("B70_MUSE_SHARED_PAGES"),
        std::getenv("B70_MUSE_SHARED_PAGES_MAX"),
        std::getenv("B70_MUSE_SHARED_PAGES_RAM_MB"));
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
    CHECK(!read_env_for_test().config.enabled);

    set_env_var("B70_MUSE_SHARED_PAGES", "bad");
    const auto bad = read_env_for_test();
    CHECK(!bad.config.enabled && bad.invalid_flag);

    set_env_var("B70_MUSE_SHARED_PAGES", "1");
    set_env_var("B70_MUSE_SHARED_PAGES_MAX", "2048");
    set_env_var("B70_MUSE_SHARED_PAGES_RAM_MB", "512");
    const auto ok = read_env_for_test();
    CHECK(ok.config.enabled);
    CHECK(ok.config.max_physical_pages == 2048u);
    CHECK(ok.config.max_ram_spill_bytes == uint64_t(512) * 1024u * 1024u);

    set_env_var("B70_MUSE_SHARED_PAGES", nullptr);
    set_env_var("B70_MUSE_SHARED_PAGES_MAX", nullptr);
    set_env_var("B70_MUSE_SHARED_PAGES_RAM_MB", nullptr);

    // Verify exact Muse 13-global / 39-SWA byte constants & logical (78 MiB) vs physical mirrored ring (312 MiB)!
    CHECK(global_row_bytes(GlobalKvPrecision::Fp16) == 13312u);
    CHECK(global_row_bytes(GlobalKvPrecision::Q8_0) == 7072u);
    CHECK(global_row_bytes(GlobalKvPrecision::Fp4) == 3744u);
    CHECK(global_page_bytes(GlobalKvPrecision::Fp16) == 851968u);

    CHECK(swa_mirrored_ring_cap(2048u) == 4096u);
    CHECK(swa_mirrored_ring_rows(2048u) == 8192u);
    CHECK(swa_logical_window_bytes_per_slot(2048u) == uint64_t(78) * 1024u * 1024u);  // 78 MiB logical
    CHECK(swa_physical_ring_bytes_per_slot(2048u) == uint64_t(312) * 1024u * 1024u);  // 312 MiB physical mirrored ring
    CHECK(default_swa_logical_window_bytes_per_slot() == uint64_t(78) * 1024u * 1024u);
    CHECK(default_swa_ring_bytes_per_slot() == uint64_t(312) * 1024u * 1024u);
    CHECK(default_swa_ring_bytes_per_slot() == 4u * default_swa_logical_window_bytes_per_slot());

    // 1x962K + 7x20K uneven workload = 1,102,000 rows:
    // - On a 24 GiB card with 15 GiB weights (~8 GiB KV budget), FP16 (14.6+ GiB) MUST report fits_vram_budget=false!
    // - Under FP4 (~3.84 GiB global + 8 * (312 + 16) MiB = ~6.41 GiB), shared_page_pool fits while static 8x1M explodes!
    const std::vector<size_t> uneven = {962000, 20000, 20000, 20000, 20000, 20000, 20000, 20000};
    constexpr uint64_t kKvBudget8GiB = uint64_t(8) * 1024u * 1024u * 1024u;
    const auto cmp_fp16 = compare_muse_kv_architectures(uneven, 0, 1000000, GlobalKvPrecision::Fp16, kKvBudget8GiB);
    CHECK(!cmp_fp16.shared_page_pool.fits_vram_budget); // honest: 1M FP16 does NOT fit 8 GiB KV budget!
    CHECK(!cmp_fp16.static_slot_reservation.fits_vram_budget);

    const auto cmp_fp4 = compare_muse_kv_architectures(uneven, 0, 1000000, GlobalKvPrecision::Fp4, kKvBudget8GiB);
    CHECK(cmp_fp4.shared_page_pool.fits_vram_budget);
    CHECK(!cmp_fp4.static_slot_reservation.fits_vram_budget);
    CHECK(cmp_fp4.shared_page_pool.vram_total_kv_bytes < cmp_fp4.static_slot_reservation.vram_total_kv_bytes / 4u);
    CHECK(cmp_fp4.shared_page_pool.vram_local_swa_logical_bytes == 8u * uint64_t(78) * 1024u * 1024u);
    CHECK(cmp_fp4.shared_page_pool.vram_local_swa_physical_bytes == 8u * uint64_t(312) * 1024u * 1024u);
    CHECK(cmp_fp4.shared_page_pool.vram_local_df2_logits_bytes == 8u * default_df2_and_logits_bytes_per_slot());
    CHECK(cmp_fp4.shared_page_pool.vram_local_swa_df2_bytes ==
          8u * (default_swa_ring_bytes_per_slot() + default_df2_and_logits_bytes_per_slot()));
    // Sequential parking charges BOTH parked global KV AND parked local SWA (78 MiB) + DF2 (16 MiB) per parked slot!
    const uint64_t expected_parked_global = 7u * uint64_t(20000) * global_row_bytes(GlobalKvPrecision::Fp4);
    const uint64_t expected_parked_local =
        7u * (default_swa_logical_window_bytes_per_slot() + default_df2_and_logits_bytes_per_slot());
    CHECK(cmp_fp4.sequential_parking.ram_spill_bytes == expected_parked_global + expected_parked_local);
}

// 1x962K + 7x20K uneven fit AND 8x125K with preemption-to-RAM fallback & resume (charging local SWA/DF2 host spill
// AND verifying explicit ReconstructOnResume validation)!
void test_uneven_1x962k_7x20k_and_8x125k_preemption_resume() {
    // 1. 1x962K (15,032 pages) + 7x20K (7 * 313 = 2,191 pages) = 17,223 physical 64-row pages!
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
        CHECK(st.live_local_swa_logical_bytes == 8u * default_swa_logical_window_bytes_per_slot());
        CHECK(st.live_local_swa_physical_bytes == 8u * default_swa_ring_bytes_per_slot());
        CHECK(st.live_local_slot_bytes == 8u * (cfg.local_swa_bytes_per_slot + cfg.local_df2_logits_bytes_per_slot));

        uint64_t tok = 0;
        CHECK(pool.read_row_token(sessions[0], 0, tok) == PagePoolStatus::Ok && tok == ((100ull << 32) | 0ull));
        CHECK(pool.read_row_token(sessions[0], 961999, tok) == PagePoolStatus::Ok && tok == ((100ull << 32) | 961999ull));
        CHECK(pool.read_row_token(sessions[7], 19999, tok) == PagePoolStatus::Ok && tok == ((107ull << 32) | 19999ull));

        SessionSnapshot snap0{};
        CHECK(pool.session_snapshot(sessions[0], snap0) == PagePoolStatus::Ok);
        CHECK(snap0.total_rows == 962000 && snap0.swa.wrapped &&
              snap0.swa.valid_window_rows == 2048u && snap0.swa.physical_ring_rows == 8192u);

        for (auto& s : sessions) CHECK(pool.free_session(s) == PagePoolStatus::Ok);
        CHECK(pool.stats().allocated_physical_pages == 0);
        CHECK(pool.stats().free_physical_pages == cfg.max_physical_pages);
        pool.shutdown();
    }

    // 2. 8x125K under tight 12,000-page VRAM budget with honest global + local SWA/DF2 host RAM spill accounting!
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
        for (int i = 0; i < 6; ++i) {
            CHECK(pool.append_rows(sess[i], make_seq_tokens(200 + uint64_t(i), 0, 125000)) == PagePoolStatus::Ok);
        }
        CHECK(pool.append_rows(sess[6], make_seq_tokens(206, 0, 125000)) == PagePoolStatus::OutOfPages);
        CHECK(pool.stats().out_of_pages_refusals == 1);
        CHECK(pool.stats().allocated_physical_pages == 6u * 1954u);

        // Preempt sessions 0 & 1 -> charges BOTH global KV spill AND local SWA (78 MiB) + DF2 (16 MiB) spill!
        CHECK(pool.preempt_session_to_ram(sess[0]) == PagePoolStatus::Ok);
        CHECK(pool.preempt_session_to_ram(sess[1]) == PagePoolStatus::Ok);
        const uint64_t expected_global_spill = 2u * 125000u * global_row_bytes(GlobalKvPrecision::Fp4);
        const uint64_t expected_local_spill =
            2u * (default_swa_logical_window_bytes_per_slot() + default_df2_and_logits_bytes_per_slot());
        const auto pst = pool.stats();
        CHECK(pst.preempted_sessions == 2u);
        CHECK(pst.active_live_sessions == 6u);
        CHECK(pst.ram_spill_global_kv_bytes == expected_global_spill);
        CHECK(pst.ram_spill_local_swa_df2_bytes == expected_local_spill);
        CHECK(pst.ram_spill_bytes == expected_global_spill + expected_local_spill);

        SessionSnapshot snap0{};
        CHECK(pool.session_snapshot(sess[0], snap0) == PagePoolStatus::Ok);
        CHECK(snap0.preempted && !snap0.local_state_needs_reconstruction);
        CHECK(snap0.ram_spill_global_kv_bytes == expected_global_spill / 2u);
        CHECK(snap0.ram_spill_local_swa_df2_bytes == expected_local_spill / 2u);

        CHECK(pool.append_rows(sess[6], make_seq_tokens(206, 0, 125000)) == PagePoolStatus::Ok);
        CHECK(pool.append_rows(sess[7], make_seq_tokens(207, 0, 125000)) == PagePoolStatus::Ok);
        CHECK(pool.stats().allocated_physical_pages == 6u * 1954u);

        CHECK(pool.free_session(sess[2]) == PagePoolStatus::Ok);
        CHECK(pool.free_session(sess[3]) == PagePoolStatus::Ok);
        CHECK(pool.resume_session_from_ram(sess[0]) == PagePoolStatus::Ok);
        CHECK(pool.resume_session_from_ram(sess[1]) == PagePoolStatus::Ok);
        CHECK(pool.stats().preempted_sessions == 0u);
        CHECK(pool.stats().ram_spill_bytes == 0u);
        CHECK(pool.stats().ram_spill_global_kv_bytes == 0u);
        CHECK(pool.stats().ram_spill_local_swa_df2_bytes == 0u);

        uint64_t tok = 0;
        CHECK(pool.read_row_token(sess[0], 0, tok) == PagePoolStatus::Ok && tok == ((200ull << 32) | 0ull));
        CHECK(pool.read_row_token(sess[0], 124999, tok) == PagePoolStatus::Ok && tok == ((200ull << 32) | 124999ull));
        CHECK(pool.read_row_token(sess[1], 62500, tok) == PagePoolStatus::Ok && tok == ((201ull << 32) | 62500ull));

        for (int i : {0, 1, 4, 5, 6, 7}) CHECK(pool.free_session(sess[i]) == PagePoolStatus::Ok);
        CHECK(pool.stats().allocated_physical_pages == 0);
        pool.shutdown();
    }

    // 3. Verify RAM preempt enforces local SWA/DF2 host spill against max_ram_spill_bytes, AND
    //    verify explicit ReconstructOnResume mode fails closed without validated reconstruction!
    {
        // 3a: SpillToHostRam rejects if RAM cap only covers global KV and NOT local SWA/DF2!
        const uint64_t global_only = 2048u * global_row_bytes(GlobalKvPrecision::Q8_0);
        MuseSharedPagePoolConfig cfg{};
        cfg.enabled = true;
        cfg.max_physical_pages = 64;
        cfg.precision = GlobalKvPrecision::Q8_0;
        cfg.max_ram_spill_bytes = global_only; // Enough for global KV ONLY, too small for +94 MiB local SWA/DF2!
        cfg.preempt_local_mode = PreemptLocalStateMode::SpillToHostRam;

        MuseSharedPagePool pool(cfg);
        auto s = pool.create_session().handle;
        CHECK(pool.append_rows(s, make_seq_tokens(301, 0, 2048)) == PagePoolStatus::Ok);
        CHECK(pool.preempt_session_to_ram(s) == PagePoolStatus::RamSpillBudgetExceeded);
        CHECK(pool.stats().preempted_sessions == 0u);
        CHECK(pool.stats().ram_spill_bytes == 0u);
        CHECK(pool.free_session(s) == PagePoolStatus::Ok);
        pool.shutdown();

        // 3b: ReconstructOnResume mode: preempt succeeds with 0 local spill, but resume MUST fail closed
        //     unless an explicit reconstruction hook validates local SWA/DF2 reconstruction!
        cfg.preempt_local_mode = PreemptLocalStateMode::ReconstructOnResume;
        pool.configure(cfg);
        auto s2 = pool.create_session().handle;
        CHECK(pool.append_rows(s2, make_seq_tokens(302, 0, 2048)) == PagePoolStatus::Ok);
        CHECK(pool.preempt_session_to_ram(s2) == PagePoolStatus::Ok);
        CHECK(pool.stats().ram_spill_global_kv_bytes == global_only);
        CHECK(pool.stats().ram_spill_local_swa_df2_bytes == 0u);

        SessionSnapshot sn{};
        CHECK(pool.session_snapshot(s2, sn) == PagePoolStatus::Ok);
        CHECK(sn.preempted && sn.local_state_needs_reconstruction);

        // Missing hook -> fails closed with LocalStateReconstructionRequired and 0 allocated pages!
        CHECK(pool.resume_session_from_ram(s2) == PagePoolStatus::LocalStateReconstructionRequired);
        CHECK(pool.stats().allocated_physical_pages == 0u);
        CHECK(pool.stats().preempted_sessions == 1u);

        // Failing hook -> rolls back all allocated pages and returns LocalStateReconstructionFailed!
        CHECK(pool.resume_session_from_ram(
                  s2, {}, [](uint64_t, size_t, uint32_t) { return false; }) ==
              PagePoolStatus::LocalStateReconstructionFailed);
        CHECK(pool.stats().allocated_physical_pages == 0u);
        CHECK(pool.stats().preempted_sessions == 1u);

        // Succeeding hook -> validates session_id, total_rows, valid_swa_rows and restores bit-exact lineage!
        bool hook_ran = false;
        CHECK(pool.resume_session_from_ram(
                  s2, {}, [&](uint64_t sid, size_t rows, uint32_t swa_rows) {
                      hook_ran = (sid == s2.session_id() && rows == 2048u && swa_rows == 2048u);
                      return hook_ran;
                  }) == PagePoolStatus::Ok);
        CHECK(hook_ran);
        CHECK(pool.stats().preempted_sessions == 0u);
        CHECK(pool.stats().ram_spill_bytes == 0u);
        uint64_t tok = 0;
        CHECK(pool.read_row_token(s2, 2047, tok) == PagePoolStatus::Ok && tok == ((302ull << 32) | 2047ull));
        CHECK(pool.free_session(s2) == PagePoolStatus::Ok);
        pool.shutdown();
    }
}

// 63/64/65 page-boundary & SWA 2047/2048/2049 transitions, shuffled physical IDs, COW fork,
// partial accept/rollback, freed-page poison check, AND cross-configure + foreign-pool ABA rejection!
void test_boundaries_cow_fork_poison_and_stale_address_aba() {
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
    CHECK(p0.valid() && p1.valid());
    CHECK(p0.pool_instance_id == pool.instance_id());
    CHECK(p0.pool_config_gen == pool.config_gen());
    CHECK(p0.page_id != p1.page_id);
    CHECK(p0.committed_rows == 64u && p1.committed_rows == 1u);

    // 2. COW fork at 65 rows (page 1 has 1 valid row and refcount=2!):
    auto child = pool.fork_session(parent).handle;
    CHECK(child.valid());
    CHECK(pool.stats().allocated_physical_pages == 2u); // 0 pages copied on fork!

    CHECK(pool.append_rows(child, make_seq_tokens(2, 65, 5)) == PagePoolStatus::Ok);
    CHECK(pool.stats().total_cow_splits == 1u);
    CHECK(pool.stats().allocated_physical_pages == 3u); // page 0 shared, page 1 split!

    PageAddress child_p0{}, child_p1{};
    CHECK(pool.logical_page_address(child, 0, child_p0) == PagePoolStatus::Ok);
    CHECK(pool.logical_page_address(child, 1, child_p1) == PagePoolStatus::Ok);
    CHECK(child_p0.page_id == p0.page_id);
    CHECK(child_p1.page_id != p1.page_id);
    CHECK(child_p1.committed_rows == 6u);

    uint64_t tok = 0;
    CHECK(pool.read_row_token(parent, 64, tok) == PagePoolStatus::Ok && tok == ((1ull << 32) | 64ull));
    CHECK(pool.read_row_token(parent, 65, tok) == PagePoolStatus::InvalidInput);
    CHECK(pool.read_row_token(child, 64, tok) == PagePoolStatus::Ok && tok == ((1ull << 32) | 64ull));
    CHECK(pool.read_row_token(child, 65, tok) == PagePoolStatus::Ok && tok == ((2ull << 32) | 65ull));

    // 3. Rollback child back to 64 rows -> frees & POISONS child_p1, invalidates alloc_incarnation -> stale ABA rejected!
    CHECK(pool.rollback_rows(child, 64) == PagePoolStatus::Ok);
    CHECK(pool.is_physical_page_poisoned(child_p1.page_id));
    CHECK(pool.stats().total_page_poisons >= 1u);
    CHECK(pool.pin_physical_page(child_p1).status == PagePoolStatus::StalePageEpoch);
    CHECK(pool.read_physical_row_token(child_p1, 0, tok) == PagePoolStatus::StalePageEpoch);
    CHECK(pool.validate_page_address(child_p1) == PagePoolStatus::StalePageEpoch);
    CHECK(pool.stats().stale_epoch_rejections >= 3u);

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

    // 5. Cross-configure stale PageAddress ABA test (same pool instance, same page_id=0 re-allocated in new config_gen!):
    {
        MuseSharedPagePoolConfig unshuf{};
        unshuf.enabled = true;
        unshuf.max_physical_pages = 8;
        unshuf.precision = GlobalKvPrecision::Q8_0;
        unshuf.shuffle_freelist = false; // Guarantees page_id=0 is allocated first in EVERY generation!

        MuseSharedPagePool p(unshuf);
        auto s_gen1 = p.create_session().handle;
        CHECK(p.append_rows(s_gen1, make_seq_tokens(11, 0, 10)) == PagePoolStatus::Ok);
        PageAddress addr_gen1{};
        CHECK(p.logical_page_address(s_gen1, 0, addr_gen1) == PagePoolStatus::Ok);
        CHECK(addr_gen1.page_id == 0u && addr_gen1.committed_rows == 10u);

        // Reconfigure the SAME pool -> new config_gen, page_id=0 reallocated!
        CHECK(p.configure(unshuf));
        auto s_gen2 = p.create_session().handle;
        CHECK(p.append_rows(s_gen2, make_seq_tokens(22, 0, 10)) == PagePoolStatus::Ok);
        PageAddress addr_gen2{};
        CHECK(p.logical_page_address(s_gen2, 0, addr_gen2) == PagePoolStatus::Ok);
        CHECK(addr_gen2.pool_instance_id == addr_gen1.pool_instance_id);
        CHECK(addr_gen2.page_id == addr_gen1.page_id);
        CHECK(addr_gen2.pool_config_gen > addr_gen1.pool_config_gen);
        CHECK(addr_gen2.alloc_incarnation > addr_gen1.alloc_incarnation);

        // Stale gen-1 address MUST fail closed across pin / read / validate!
        uint64_t out_tok = 0;
        CHECK(p.validate_page_address(addr_gen1) == PagePoolStatus::StalePageEpoch);
        CHECK(p.pin_physical_page(addr_gen1).status == PagePoolStatus::StalePageEpoch);
        CHECK(p.read_physical_row_token(addr_gen1, 0, out_tok) == PagePoolStatus::StalePageEpoch);
        CHECK(p.stats().stale_config_gen_rejections == 3u);

        // Forged addresses violating ANY single field of the 5-tuple MUST fail closed!
        PageAddress bad_gen = addr_gen2;
        bad_gen.pool_config_gen = addr_gen1.pool_config_gen;
        CHECK(p.pin_physical_page(bad_gen).status == PagePoolStatus::StalePageEpoch);

        PageAddress bad_inc = addr_gen2;
        bad_inc.alloc_incarnation = addr_gen1.alloc_incarnation;
        CHECK(p.pin_physical_page(bad_inc).status == PagePoolStatus::StalePageEpoch);

        PageAddress bad_rows_hi = addr_gen2;
        bad_rows_hi.committed_rows = 11u; // > actual committed_rows (10)!
        CHECK(p.pin_physical_page(bad_rows_hi).status == PagePoolStatus::StalePageEpoch);
        CHECK(p.read_physical_row_token(bad_rows_hi, 10, out_tok) == PagePoolStatus::StalePageEpoch);

        PageAddress bad_rows_zero = addr_gen2;
        bad_rows_zero.committed_rows = 0u;
        CHECK(p.pin_physical_page(bad_rows_zero).status == PagePoolStatus::StalePageEpoch);

        PageAddress bad_rows_over = addr_gen2;
        bad_rows_over.committed_rows = kPageRows + 1u;
        CHECK(p.pin_physical_page(bad_rows_over).status == PagePoolStatus::StalePageEpoch);

        // Valid gen-2 address succeeds cleanly!
        CHECK(p.validate_page_address(addr_gen2) == PagePoolStatus::Ok);
        CHECK(p.read_physical_row_token(addr_gen2, 9, out_tok) == PagePoolStatus::Ok &&
              out_tok == ((22ull << 32) | 9ull));
        CHECK(p.read_physical_row_token(addr_gen2, 10, out_tok) == PagePoolStatus::InvalidInput);
        CHECK(p.free_session(s_gen2) == PagePoolStatus::Ok);
        p.shutdown();
    }

    // 6. Foreign-pool stale PageAddress test (two independent pools with identical unshuffled geometry,
    //    matching config_gen, matching page_id=0, matching alloc_incarnation=1, matching committed_rows=10!):
    {
        MuseSharedPagePoolConfig unshuf{};
        unshuf.enabled = true;
        unshuf.max_physical_pages = 8;
        unshuf.precision = GlobalKvPrecision::Q8_0;
        unshuf.shuffle_freelist = false;

        MuseSharedPagePool pool_a(unshuf);
        MuseSharedPagePool pool_b(unshuf);
        auto sa = pool_a.create_session().handle;
        auto sb = pool_b.create_session().handle;
        CHECK(pool_a.append_rows(sa, make_seq_tokens(51, 0, 10)) == PagePoolStatus::Ok);
        CHECK(pool_b.append_rows(sb, make_seq_tokens(52, 0, 10)) == PagePoolStatus::Ok);

        PageAddress addr_a{}, addr_b{};
        CHECK(pool_a.logical_page_address(sa, 0, addr_a) == PagePoolStatus::Ok);
        CHECK(pool_b.logical_page_address(sb, 0, addr_b) == PagePoolStatus::Ok);
        CHECK(addr_a.pool_instance_id != addr_b.pool_instance_id);
        CHECK(addr_a.pool_config_gen == addr_b.pool_config_gen);
        CHECK(addr_a.page_id == addr_b.page_id);
        CHECK(addr_a.alloc_incarnation == addr_b.alloc_incarnation);
        CHECK(addr_a.committed_rows == addr_b.committed_rows);

        const auto st_b0 = pool_b.stats();
        uint64_t out_tok = 0;
        CHECK(pool_b.validate_page_address(addr_a) == PagePoolStatus::ForeignPageAddress);
        CHECK(pool_b.pin_physical_page(addr_a).status == PagePoolStatus::ForeignPageAddress);
        CHECK(pool_b.read_physical_row_token(addr_a, 0, out_tok) == PagePoolStatus::ForeignPageAddress);

        const auto st_b1 = pool_b.stats();
        CHECK(st_b1.foreign_address_rejections == st_b0.foreign_address_rejections + 3u);
        CHECK(st_b1.active_pin_leases == 0u);
        CHECK(st_b1.allocated_physical_pages == st_b0.allocated_physical_pages);

        CHECK(pool_a.free_session(sa) == PagePoolStatus::Ok);
        CHECK(pool_b.free_session(sb) == PagePoolStatus::Ok);
        pool_a.shutdown();
        pool_b.shutdown();
    }
}

// Auditor item (d): append 63 rows -> pin read lease -> append 2 rows where page-2 allocation fails ->
// assert logical length remains 63 AND raw pinned page data NEVER exposes failed row 63 (neither in logical
// length nor in underlying page bytes visible to the lease holder!), AND physical COW/retained bytes are
// accurately charged & released on succeeding leased-tail extension!
void test_failed_leased_tail_extension_and_cow_accounting() {
    const uint64_t page_b = global_page_bytes(GlobalKvPrecision::Q8_0);
    const std::vector<uint64_t> failed_ext = {0xBAD0000000000063ull, 0xBAD0000000000064ull};
    const std::vector<uint64_t> good_ext = {0xA00D000000000063ull, 0xA00D000000000064ull};

    auto assert_row63_out_of_range = [](const PagePinLease& lease) {
        bool threw = false;
        try {
            (void)lease.row_token(63u);
        } catch (const std::out_of_range&) {
            threw = true;
        }
        CHECK(threw);
    };

    // Case 1: Page-2 allocation fails via OutOfPages (max_physical_pages = 1)!
    {
        MuseSharedPagePoolConfig cfg{};
        cfg.enabled = true;
        cfg.max_physical_pages = 1;
        cfg.precision = GlobalKvPrecision::Q8_0;

        MuseSharedPagePool pool(cfg);
        auto s = pool.create_session().handle;
        CHECK(pool.append_rows(s, make_seq_tokens(41, 0, 63)) == PagePoolStatus::Ok);

        auto pin = pool.pin_logical_page(s, 0);
        CHECK(pin.status == PagePoolStatus::Ok && pin.lease.valid());
        CHECK(pin.lease.committed_rows() == 63u);
        CHECK(pin.lease.row_token(62u) == ((41ull << 32) | 62ull));
        assert_row63_out_of_range(pin.lease);
        CHECK(pin.lease.raw_backing_rows()[63] == kPoisonMarker);

        CHECK(pool.append_rows(s, failed_ext) == PagePoolStatus::OutOfPages);

        SessionSnapshot sn{};
        CHECK(pool.session_snapshot(s, sn) == PagePoolStatus::Ok);
        CHECK(sn.total_rows == 63u && sn.logical_pages == 1u);
        uint64_t tok = 0;
        CHECK(pool.read_row_token(s, 63u, tok) == PagePoolStatus::InvalidInput);
        CHECK(pin.lease.committed_rows() == 63u);
        assert_row63_out_of_range(pin.lease);
        CHECK(pin.lease.raw_backing_rows()[63] == kPoisonMarker);

        // Fresh re-pin ALSO proves underlying page backing bytes never absorbed failed row 63!
        auto pin_check = pool.pin_logical_page(s, 0);
        CHECK(pin_check.status == PagePoolStatus::Ok && pin_check.lease.committed_rows() == 63u);
        CHECK(pin_check.lease.raw_backing_rows()[63] == kPoisonMarker);
        CHECK(pool.stats().retained_cow_bytes == 0u);
        CHECK(pool.stats().live_global_kv_bytes == page_b);

        pin_check.lease.reset();
        pin.lease.reset();
        CHECK(pool.free_session(s) == PagePoolStatus::Ok);
        CHECK(pool.stats().live_global_kv_bytes == 0u);
        pool.shutdown();
    }

    // Cases 2, 3, 4: Page-2 alloc fault (bad_alloc), page-2 copy failure, and succeeding leased-tail extension!
    {
        MuseSharedPagePoolConfig cfg{};
        cfg.enabled = true;
        cfg.max_physical_pages = 4;
        cfg.precision = GlobalKvPrecision::Q8_0;

        MuseSharedPagePool pool(cfg);
        auto s = pool.create_session().handle;
        CHECK(pool.append_rows(s, make_seq_tokens(42, 0, 63)) == PagePoolStatus::Ok);

        auto pin = pool.pin_logical_page(s, 0);
        CHECK(pin.status == PagePoolStatus::Ok && pin.lease.valid());
        CHECK(pin.lease.committed_rows() == 63u);
        CHECK(pin.lease.raw_backing_rows()[63] == kPoisonMarker);

        // Case 2: Page-2 payload allocation throws std::bad_alloc AFTER tail COW payload was allocated!
        pool.set_allocation_fault_injector([](const char* site) {
            if (std::strcmp(site, "append_new_page_payload_alloc") == 0) throw std::bad_alloc();
        });
        bool threw_oom = false;
        try {
            (void)pool.append_rows(s, failed_ext);
        } catch (const std::bad_alloc&) {
            threw_oom = true;
        }
        CHECK(threw_oom);
        pool.set_allocation_fault_injector({});

        SessionSnapshot sn{};
        CHECK(pool.session_snapshot(s, sn) == PagePoolStatus::Ok);
        CHECK(sn.total_rows == 63u && sn.logical_pages == 1u);
        CHECK(pin.lease.committed_rows() == 63u);
        assert_row63_out_of_range(pin.lease);
        CHECK(pin.lease.raw_backing_rows()[63] == kPoisonMarker);
        {
            auto fresh = pool.pin_logical_page(s, 0);
            CHECK(fresh.status == PagePoolStatus::Ok && fresh.lease.committed_rows() == 63u);
            CHECK(fresh.lease.raw_backing_rows()[63] == kPoisonMarker);
        }
        CHECK(pool.stats().retained_cow_bytes == 0u);
        CHECK(pool.stats().allocated_physical_pages == 1u);
        CHECK(pool.stats().live_global_kv_bytes == page_b);

        // Case 3: Page-2 copy_hook fails AFTER tail COW payload was staged & verified on call 1!
        int hook_calls = 0;
        CHECK(pool.append_rows(s, failed_ext, [&](uint32_t, uint64_t, bool) {
            return (++hook_calls) < 2; // call 1 (tail) passes, call 2 (page 2) FAILS!
        }) == PagePoolStatus::CopyFailed);
        CHECK(hook_calls == 2);
        CHECK(pool.session_snapshot(s, sn) == PagePoolStatus::Ok);
        CHECK(sn.total_rows == 63u && sn.logical_pages == 1u);
        CHECK(pin.lease.committed_rows() == 63u);
        assert_row63_out_of_range(pin.lease);
        CHECK(pin.lease.raw_backing_rows()[63] == kPoisonMarker);
        {
            auto fresh = pool.pin_logical_page(s, 0);
            CHECK(fresh.status == PagePoolStatus::Ok && fresh.lease.committed_rows() == 63u);
            CHECK(fresh.lease.raw_backing_rows()[63] == kPoisonMarker);
        }
        CHECK(pool.stats().retained_cow_bytes == 0u);
        CHECK(pool.stats().allocated_physical_pages == 1u);
        CHECK(pool.stats().live_global_kv_bytes == page_b);

        // Case 4: Succeeding 2-row append while 63-row read lease is STILL held!
        // -> Existing lease stays immutable at 63 rows (raw row 63 STILL kPoisonMarker),
        //    AND physical COW/retained bytes (+1 page) are accurately charged until lease drops!
        CHECK(pool.append_rows(s, good_ext) == PagePoolStatus::Ok);
        CHECK(pool.session_snapshot(s, sn) == PagePoolStatus::Ok);
        CHECK(sn.total_rows == 65u && sn.logical_pages == 2u);

        // Old 63-row lease STILL sees ONLY 63 committed rows and untouched raw backing row 63!
        CHECK(pin.lease.committed_rows() == 63u);
        CHECK(pin.lease.row_token(62u) == ((42ull << 32) | 62ull));
        assert_row63_out_of_range(pin.lease);
        CHECK(pin.lease.raw_backing_rows()[63] == kPoisonMarker);

        // Session itself sees committed rows 63 and 64 accurately!
        uint64_t tok = 0;
        CHECK(pool.read_row_token(s, 63u, tok) == PagePoolStatus::Ok && tok == good_ext[0]);
        CHECK(pool.read_row_token(s, 64u, tok) == PagePoolStatus::Ok && tok == good_ext[1]);

        // Physical COW/retained bytes accurately charged in stats!
        const auto st_cow = pool.stats();
        CHECK(st_cow.allocated_physical_pages == 2u);
        CHECK(st_cow.retained_cow_bytes == page_b);
        CHECK(st_cow.peak_retained_cow_bytes >= page_b);
        CHECK(st_cow.live_global_kv_bytes == 3u * page_b); // 2 live pages + 1 retained COW snapshot!
        CHECK(st_cow.pinned_physical_pages == 1u);
        CHECK(st_cow.active_pin_leases == 1u);

        // Dropping the 63-row lease releases retained COW bytes back to 0!
        pin.lease.reset();
        const auto st_after = pool.stats();
        CHECK(st_after.retained_cow_bytes == 0u);
        CHECK(st_after.live_global_kv_bytes == 2u * page_b);
        CHECK(st_after.pinned_physical_pages == 0u);
        CHECK(st_after.active_pin_leases == 0u);

        CHECK(pool.free_session(s) == PagePoolStatus::Ok);
        CHECK(pool.stats().live_global_kv_bytes == 0u);
        CHECK(pool.stats().allocated_physical_pages == 0u);
        pool.shutdown();
    }
}

// Wave CM: Rollback content-lineage ABA hardening!
// - Scenario A (no-pin saved raw PageAddress): append [A, B] -> save raw PageAddress -> rollback to 1 ->
//   append C != B -> stale saved raw PageAddress MUST be rejected fail-closed (NEVER silently return C for B!).
// - Scenario B (leased rollback COW on same page_id): acquire read lease on [A, B] -> rollback to 1 ->
//   append C != B -> existing read lease MUST remain immutable observing [A, B], new readers observe [A, C],
//   and stale raw PageAddress from before rollback is rejected fail-closed!
// - Scenario C (shared fork -> child rollback -> parent freed -> child appends C != B on same page_id):
//   parent's previously saved raw PageAddress MUST be rejected fail-closed!
void test_rollback_content_lineage_aba() {
    constexpr uint64_t kTokA = 0xAAAA000000000001ull;
    constexpr uint64_t kTokB = 0xBBBB000000000002ull;
    constexpr uint64_t kTokC = 0xCCCC000000000003ull;
    const uint64_t q8_page = global_page_bytes(GlobalKvPrecision::Q8_0);

    // Scenario A: No-pin saved raw PageAddress across rollback + append C != B!
    {
        MuseSharedPagePoolConfig cfg{};
        cfg.enabled = true;
        cfg.max_physical_pages = 2;
        cfg.precision = GlobalKvPrecision::Q8_0;
        cfg.shuffle_freelist = false;

        MuseSharedPagePool pool(cfg);
        auto s = pool.create_session().handle;
        const std::array<uint64_t, 2> ab = {kTokA, kTokB};
        CHECK(pool.append_rows(s, ab) == PagePoolStatus::Ok);

        PageAddress stale_addr_ab{};
        CHECK(pool.logical_page_address(s, 0, stale_addr_ab) == PagePoolStatus::Ok);
        CHECK(stale_addr_ab.page_id == 0u && stale_addr_ab.committed_rows == 2u);

        uint64_t tok = 0;
        CHECK(pool.read_physical_row_token(stale_addr_ab, 0, tok) == PagePoolStatus::Ok && tok == kTokA);
        CHECK(pool.read_physical_row_token(stale_addr_ab, 1, tok) == PagePoolStatus::Ok && tok == kTokB);

        // Destructive rollback to 1 row, then append C != B onto the SAME physical page_id!
        CHECK(pool.rollback_rows(s, 1) == PagePoolStatus::Ok);
        const std::array<uint64_t, 1> c_only = {kTokC};
        CHECK(pool.append_rows(s, c_only) == PagePoolStatus::Ok);

        PageAddress fresh_addr_ac{};
        CHECK(pool.logical_page_address(s, 0, fresh_addr_ac) == PagePoolStatus::Ok);
        CHECK(fresh_addr_ac.page_id == stale_addr_ab.page_id);
        CHECK(fresh_addr_ac.committed_rows == 2u);
        CHECK(fresh_addr_ac.alloc_incarnation > stale_addr_ab.alloc_incarnation);

        // Stale saved raw PageAddress MUST fail closed (NEVER return C for B)!
        tok = 0;
        CHECK(pool.validate_page_address(stale_addr_ab) == PagePoolStatus::StalePageEpoch);
        CHECK(pool.pin_physical_page(stale_addr_ab).status == PagePoolStatus::StalePageEpoch);
        CHECK(pool.read_physical_row_token(stale_addr_ab, 1, tok) == PagePoolStatus::StalePageEpoch);
        CHECK(tok == 0u);
        // Even with committed_rows clamped to 1, old incarnation is stale after destructive rollback!
        PageAddress stale_addr_a = stale_addr_ab;
        stale_addr_a.committed_rows = 1u;
        CHECK(pool.validate_page_address(stale_addr_a) == PagePoolStatus::StalePageEpoch);
        CHECK(pool.pin_physical_page(stale_addr_a).status == PagePoolStatus::StalePageEpoch);

        // Fresh address & session reads observe [A, C] accurately!
        CHECK(pool.read_physical_row_token(fresh_addr_ac, 0, tok) == PagePoolStatus::Ok && tok == kTokA);
        CHECK(pool.read_physical_row_token(fresh_addr_ac, 1, tok) == PagePoolStatus::Ok && tok == kTokC);
        CHECK(pool.read_row_token(s, 0, tok) == PagePoolStatus::Ok && tok == kTokA);
        CHECK(pool.read_row_token(s, 1, tok) == PagePoolStatus::Ok && tok == kTokC);

        CHECK(pool.free_session(s) == PagePoolStatus::Ok);
        CHECK(pool.stats().live_global_kv_bytes == 0u);
        pool.shutdown();
    }

    // Scenario B: Leased rollback COW on the SAME page_id!
    {
        MuseSharedPagePoolConfig cfg{};
        cfg.enabled = true;
        cfg.max_physical_pages = 2;
        cfg.precision = GlobalKvPrecision::Q8_0;
        cfg.shuffle_freelist = false;

        MuseSharedPagePool pool(cfg);
        auto s = pool.create_session().handle;
        const std::array<uint64_t, 2> ab = {kTokA, kTokB};
        CHECK(pool.append_rows(s, ab) == PagePoolStatus::Ok);

        PageAddress stale_addr_ab{};
        CHECK(pool.logical_page_address(s, 0, stale_addr_ab) == PagePoolStatus::Ok);
        auto lease_ab = pool.pin_logical_page(s, 0);
        CHECK(lease_ab.status == PagePoolStatus::Ok && lease_ab.lease.valid());
        CHECK(lease_ab.lease.committed_rows() == 2u);
        CHECK(lease_ab.lease.row_token(0) == kTokA && lease_ab.lease.row_token(1) == kTokB);

        // Destructive rollback to 1 row (triggers rollback COW + advances incarnation) then append C != B!
        CHECK(pool.rollback_rows(s, 1) == PagePoolStatus::Ok);
        const std::array<uint64_t, 1> c_only = {kTokC};
        CHECK(pool.append_rows(s, c_only) == PagePoolStatus::Ok);

        // Existing read lease MUST remain immutable and STILL observe [A, B] (NOT mutated to [A, C])!
        CHECK(lease_ab.lease.committed_rows() == 2u);
        CHECK(lease_ab.lease.row_token(0) == kTokA);
        CHECK(lease_ab.lease.row_token(1) == kTokB);
        CHECK(lease_ab.lease.raw_backing_rows()[1] == kTokB);
        CHECK(lease_ab.lease.raw_backing_rows()[2] == kPoisonMarker);

        // New readers observe [A, C] on the SAME page_id with strictly newer alloc_incarnation!
        PageAddress fresh_addr_ac{};
        CHECK(pool.logical_page_address(s, 0, fresh_addr_ac) == PagePoolStatus::Ok);
        CHECK(fresh_addr_ac.page_id == stale_addr_ab.page_id);
        CHECK(fresh_addr_ac.alloc_incarnation > stale_addr_ab.alloc_incarnation);
        auto lease_ac = pool.pin_logical_page(s, 0);
        CHECK(lease_ac.status == PagePoolStatus::Ok && lease_ac.lease.committed_rows() == 2u);
        CHECK(lease_ac.lease.row_token(0) == kTokA && lease_ac.lease.row_token(1) == kTokC);
        uint64_t tok = 0;
        CHECK(pool.read_row_token(s, 0, tok) == PagePoolStatus::Ok && tok == kTokA);
        CHECK(pool.read_row_token(s, 1, tok) == PagePoolStatus::Ok && tok == kTokC);

        // Stale raw PageAddress from before rollback MUST fail closed!
        tok = 0;
        CHECK(pool.validate_page_address(stale_addr_ab) == PagePoolStatus::StalePageEpoch);
        CHECK(pool.pin_physical_page(stale_addr_ab).status == PagePoolStatus::StalePageEpoch);
        CHECK(pool.read_physical_row_token(stale_addr_ab, 1, tok) == PagePoolStatus::StalePageEpoch);

        // Retained COW accounting accurate while lease_ab is held, and cleanly released on drop!
        auto st = pool.stats();
        CHECK(st.allocated_physical_pages == 1u);
        CHECK(st.retained_cow_pages == 1u);
        CHECK(st.free_physical_pages == 0u);
        CHECK(st.live_global_kv_bytes == 2u * q8_page);

        lease_ab.lease.reset();
        st = pool.stats();
        CHECK(st.retained_cow_pages == 0u);
        CHECK(st.free_physical_pages == 1u);
        CHECK(st.live_global_kv_bytes == q8_page);

        lease_ac.lease.reset();
        CHECK(pool.free_session(s) == PagePoolStatus::Ok);
        CHECK(pool.stats().live_global_kv_bytes == 0u);
        pool.shutdown();
    }

    // Scenario C: Shared fork -> child rolls back to 1 -> parent freed -> child appends C != B on same page_id!
    {
        MuseSharedPagePoolConfig cfg{};
        cfg.enabled = true;
        cfg.max_physical_pages = 2;
        cfg.precision = GlobalKvPrecision::Q8_0;
        cfg.shuffle_freelist = false;

        MuseSharedPagePool pool(cfg);
        auto parent = pool.create_session().handle;
        const std::array<uint64_t, 2> ab = {kTokA, kTokB};
        CHECK(pool.append_rows(parent, ab) == PagePoolStatus::Ok);
        PageAddress parent_addr_ab{};
        CHECK(pool.logical_page_address(parent, 0, parent_addr_ab) == PagePoolStatus::Ok);

        auto child = pool.fork_session(parent).handle;
        CHECK(child.valid());
        CHECK(pool.rollback_rows(child, 1) == PagePoolStatus::Ok);
        CHECK(pool.free_session(parent) == PagePoolStatus::Ok); // refcount drops 2 -> 1 while p.committed_rows==2

        const std::array<uint64_t, 1> c_only = {kTokC};
        CHECK(pool.append_rows(child, c_only) == PagePoolStatus::Ok);

        uint64_t tok = 0;
        CHECK(pool.validate_page_address(parent_addr_ab) == PagePoolStatus::StalePageEpoch);
        CHECK(pool.pin_physical_page(parent_addr_ab).status == PagePoolStatus::StalePageEpoch);
        CHECK(pool.read_physical_row_token(parent_addr_ab, 1, tok) == PagePoolStatus::StalePageEpoch);
        CHECK(pool.read_row_token(child, 0, tok) == PagePoolStatus::Ok && tok == kTokA);
        CHECK(pool.read_row_token(child, 1, tok) == PagePoolStatus::Ok && tok == kTokC);

        CHECK(pool.free_session(child) == PagePoolStatus::Ok);
        CHECK(pool.stats().live_global_kv_bytes == 0u);
        pool.shutdown();
    }
}

// Wave CI Fixture 1 & 2:
// (1) max_physical_pages == 1 repeated append + pin COW cap (leased-tail COW + rollback COW refuse cleanly
//     with OutOfPages once physical budget is full, never spawning unbounded retained physical versions, and
//     recover cleanly once leases drop!).
// (2) Reconfigure with retained/detached leases budget enforcement (rejects over-budget reconfigures by page
//     count OR cross-precision byte budget, reduces admissible free pages by exact retained count on valid
//     reconfigure, and credits capacity back cleanly as retained leases drop!).
void test_physical_budget_cow_cap_and_reconfigure_retained_leases() {
    const uint64_t q8_page = global_page_bytes(GlobalKvPrecision::Q8_0);

    // 1a. max_physical_pages == 1: repeated append + pin MUST refuse COW once 1-page budget is occupied!
    {
        MuseSharedPagePoolConfig cfg{};
        cfg.enabled = true;
        cfg.max_physical_pages = 1;
        cfg.precision = GlobalKvPrecision::Q8_0;

        MuseSharedPagePool pool(cfg);
        auto s = pool.create_session().handle;
        CHECK(pool.append_rows(s, make_seq_tokens(501, 0, 10)) == PagePoolStatus::Ok);
        CHECK(pool.stats().allocated_physical_pages == 1u);
        CHECK(pool.stats().free_physical_pages == 0u);
        CHECK(pool.stats().live_global_kv_bytes == q8_page);

        auto lease1 = pool.pin_logical_page(s, 0);
        CHECK(lease1.status == PagePoolStatus::Ok && lease1.lease.committed_rows() == 10u);

        // Repeatedly attempt leased-tail COW append while 1/1 physical page is occupied -> MUST refuse OutOfPages!
        for (int i = 0; i < 16; ++i) {
            CHECK(pool.append_rows(s, make_seq_tokens(502, 10 + size_t(i), 1)) == PagePoolStatus::OutOfPages);
        }
        auto st = pool.stats();
        CHECK(st.out_of_pages_refusals == 16u);
        CHECK(st.allocated_physical_pages == 1u);
        CHECK(st.retained_cow_pages == 0u);
        CHECK(st.retained_cow_bytes == 0u);
        CHECK(st.live_global_kv_bytes == q8_page);
        CHECK(st.free_physical_pages == 0u);

        // Rollback COW on pinned tail MUST also refuse OutOfPages under max_physical_pages == 1!
        CHECK(pool.rollback_rows(s, 5) == PagePoolStatus::OutOfPages);
        CHECK(pool.stats().retained_cow_pages == 0u);
        CHECK(pool.stats().live_global_kv_bytes == q8_page);
        SessionSnapshot sn{};
        CHECK(pool.session_snapshot(s, sn) == PagePoolStatus::Ok && sn.total_rows == 10u);
        CHECK(lease1.lease.row_token(9u) == ((501ull << 32) | 9ull));

        // Release lease -> pool recovers cleanly for both append and rollback!
        lease1.lease.reset();
        CHECK(pool.append_rows(s, make_seq_tokens(503, 10, 5)) == PagePoolStatus::Ok);
        CHECK(pool.session_snapshot(s, sn) == PagePoolStatus::Ok && sn.total_rows == 15u);
        CHECK(pool.rollback_rows(s, 12) == PagePoolStatus::Ok);
        CHECK(pool.session_snapshot(s, sn) == PagePoolStatus::Ok && sn.total_rows == 12u);

        CHECK(pool.free_session(s) == PagePoolStatus::Ok);
        CHECK(pool.stats().live_global_kv_bytes == 0u);
        CHECK(pool.stats().free_physical_pages == 1u);
        pool.shutdown();
    }

    // 1b. max_physical_pages == 2: admits 1 live + 1 retained COW version, refuses a 3rd version (append OR rollback),
    //     and credits capacity back immediately when the retained COW lease drops!
    {
        MuseSharedPagePoolConfig cfg{};
        cfg.enabled = true;
        cfg.max_physical_pages = 2;
        cfg.precision = GlobalKvPrecision::Q8_0;

        MuseSharedPagePool pool(cfg);
        auto s = pool.create_session().handle;
        CHECK(pool.append_rows(s, make_seq_tokens(510, 0, 10)) == PagePoolStatus::Ok);

        auto l1 = pool.pin_logical_page(s, 0);
        CHECK(l1.status == PagePoolStatus::Ok);
        // 1st leased-tail COW fits (1 live + 1 retained COW = 2 <= 2)!
        CHECK(pool.append_rows(s, make_seq_tokens(511, 10, 5)) == PagePoolStatus::Ok);
        auto st = pool.stats();
        CHECK(st.allocated_physical_pages == 1u);
        CHECK(st.retained_cow_pages == 1u);
        CHECK(st.free_physical_pages == 0u);
        CHECK(st.live_global_kv_bytes == 2u * q8_page);

        // Pin new 15-row version; now BOTH append-COW AND rollback-COW MUST refuse OutOfPages (would need 3rd version)!
        auto l2 = pool.pin_logical_page(s, 0);
        CHECK(l2.status == PagePoolStatus::Ok && l2.lease.committed_rows() == 15u);
        CHECK(pool.append_rows(s, make_seq_tokens(512, 15, 5)) == PagePoolStatus::OutOfPages);
        CHECK(pool.rollback_rows(s, 12) == PagePoolStatus::OutOfPages);
        CHECK(pool.stats().retained_cow_pages == 1u);
        CHECK(pool.stats().live_global_kv_bytes == 2u * q8_page);

        // Drop l1 (RetainedCow) -> capacity credits back (free == 1)!
        l1.lease.reset();
        st = pool.stats();
        CHECK(st.retained_cow_pages == 0u);
        CHECK(st.retained_cow_bytes == 0u);
        CHECK(st.free_physical_pages == 1u);
        CHECK(st.live_global_kv_bytes == q8_page);

        // Now rollback-COW with l2 still held succeeds cleanly (1 live + 1 retained COW = 2)!
        CHECK(pool.rollback_rows(s, 12) == PagePoolStatus::Ok);
        st = pool.stats();
        CHECK(st.allocated_physical_pages == 1u);
        CHECK(st.retained_cow_pages == 1u);
        CHECK(st.free_physical_pages == 0u);
        CHECK(st.live_global_kv_bytes == 2u * q8_page);
        CHECK(l2.lease.committed_rows() == 15u && l2.lease.row_token(14u) == ((511ull << 32) | 14ull));
        uint64_t tok = 0;
        CHECK(pool.read_row_token(s, 11u, tok) == PagePoolStatus::Ok && tok == ((511ull << 32) | 11ull));
        CHECK(pool.read_row_token(s, 12u, tok) == PagePoolStatus::InvalidInput);

        l2.lease.reset();
        CHECK(pool.stats().retained_cow_pages == 0u);
        CHECK(pool.stats().free_physical_pages == 1u);
        CHECK(pool.stats().live_global_kv_bytes == q8_page);
        CHECK(pool.free_session(s) == PagePoolStatus::Ok);
        CHECK(pool.stats().free_physical_pages == 2u);
        CHECK(pool.stats().live_global_kv_bytes == 0u);
        pool.shutdown();
    }

    // 2. Reconfigure with retained/detached leases budget enforcement!
    {
        MuseSharedPagePoolConfig cfg4{};
        cfg4.enabled = true;
        cfg4.max_physical_pages = 4;
        cfg4.precision = GlobalKvPrecision::Q8_0;

        MuseSharedPagePool pool(cfg4);
        auto s1 = pool.create_session().handle;
        CHECK(pool.append_rows(s1, make_seq_tokens(600, 0, 128)) == PagePoolStatus::Ok); // 2 pages
        auto d0 = pool.pin_logical_page(s1, 0);
        auto d1 = pool.pin_logical_page(s1, 1);
        CHECK(d0.status == PagePoolStatus::Ok && d1.status == PagePoolStatus::Ok);

        // Live-pool shrink reconfigure below active pinned pages (1 < 2) fails closed WITHOUT tearing down pool!
        MuseSharedPagePoolConfig cfg1 = cfg4;
        cfg1.max_physical_pages = 1;
        CHECK(!pool.configure(cfg1));
        CHECK(pool.enabled());
        uint64_t tok = 0;
        CHECK(pool.read_row_token(s1, 127u, tok) == PagePoolStatus::Ok && tok == ((600ull << 32) | 127ull));

        // Shutdown detaches both leases -> detached_shutdown_pages == 2, live_global_kv_bytes == 2 * q8_page!
        pool.shutdown();
        CHECK(pool.stats().detached_shutdown_pages == 2u);
        CHECK(pool.stats().live_global_kv_bytes == 2u * q8_page);
        CHECK(pool.stats().active_pin_leases == 2u);

        // Reconfigure with max_physical_pages = 1 (< 2 retained) MUST fail closed!
        CHECK(!pool.configure(cfg1));
        CHECK(!pool.enabled());
        CHECK(pool.stats().detached_shutdown_pages == 2u);
        CHECK(pool.stats().live_global_kv_bytes == 2u * q8_page);

        // Cross-precision byte budget check: 2 * Q8_0 (905,216 B) > 3 * Fp4 (718,848 B) -> MUST fail closed!
        MuseSharedPagePoolConfig cfg_fp4_3{};
        cfg_fp4_3.enabled = true;
        cfg_fp4_3.max_physical_pages = 3;
        cfg_fp4_3.precision = GlobalKvPrecision::Fp4;
        CHECK(!pool.configure(cfg_fp4_3));
        CHECK(!pool.enabled());

        // Reconfigure with max_physical_pages = 3 (Q8_0) SUCCEEDS and charges 2 detached pages -> only 1 free!
        MuseSharedPagePoolConfig cfg3 = cfg4;
        cfg3.max_physical_pages = 3;
        CHECK(pool.configure(cfg3));
        auto st = pool.stats();
        CHECK(st.total_physical_pages == 3u);
        CHECK(st.detached_shutdown_pages == 2u);
        CHECK(st.allocated_physical_pages == 0u);
        CHECK(st.free_physical_pages == 1u);
        CHECK(st.live_global_kv_bytes == 2u * q8_page);
        CHECK(st.active_pin_leases == 2u);

        auto s2 = pool.create_session().handle;
        // 2-page append exceeds admissible free (1) -> OutOfPages!
        CHECK(pool.append_rows(s2, make_seq_tokens(601, 0, 128)) == PagePoolStatus::OutOfPages);
        // 1-page append fits -> allocated=1, detached=2, free=0, live_bytes=3*q8_page!
        CHECK(pool.append_rows(s2, make_seq_tokens(601, 0, 64)) == PagePoolStatus::Ok);
        st = pool.stats();
        CHECK(st.allocated_physical_pages == 1u);
        CHECK(st.detached_shutdown_pages == 2u);
        CHECK(st.free_physical_pages == 0u);
        CHECK(st.live_global_kv_bytes == 3u * q8_page);
        CHECK(pool.append_rows(s2, make_seq_tokens(601, 64, 1)) == PagePoolStatus::OutOfPages);

        // Drop d0 -> credits 1 page back cleanly!
        d0.lease.reset();
        st = pool.stats();
        CHECK(st.detached_shutdown_pages == 1u);
        CHECK(st.free_physical_pages == 1u);
        CHECK(st.live_global_kv_bytes == 2u * q8_page);
        CHECK(st.active_pin_leases == 1u);

        // Now page 2 fits!
        CHECK(pool.append_rows(s2, make_seq_tokens(601, 64, 64)) == PagePoolStatus::Ok);
        CHECK(pool.stats().free_physical_pages == 0u);

        // Drop d1 -> credits 2nd detached page back cleanly!
        d1.lease.reset();
        st = pool.stats();
        CHECK(st.detached_shutdown_pages == 0u);
        CHECK(st.allocated_physical_pages == 2u);
        CHECK(st.free_physical_pages == 1u);
        CHECK(st.live_global_kv_bytes == 2u * q8_page);
        CHECK(st.active_pin_leases == 0u);

        CHECK(pool.free_session(s2) == PagePoolStatus::Ok);
        CHECK(pool.stats().free_physical_pages == 3u);
        CHECK(pool.stats().live_global_kv_bytes == 0u);
        pool.shutdown();
    }
}

// Wave CI Fixture 3: Concurrent configure() A/B barrier fixture + multi-thread lifecycle stress!
// Thread A pauses during configure() preallocation outside locks while Thread B configures the pool & pins
// a live lease; Thread A then resumes and atomically detaches & charges Thread B's live lease (0 stranded
// groups, 0 leaks, 0 deadlocks, 0 TSan races!).
void test_concurrent_configure_ab_barrier() {
    const uint64_t q8_page = global_page_bytes(GlobalKvPrecision::Q8_0);

    // 1. Accepted A/B barrier: Thread A (max_physical_pages = 4) resumes after Thread B pins 1 live lease ->
    //    Thread B's lease is atomically detached & charged against Thread A's budget until release!
    {
        MuseSharedPagePool pool;
        MuseSharedPagePoolConfig cfg_a{};
        cfg_a.enabled = true;
        cfg_a.max_physical_pages = 4;
        cfg_a.precision = GlobalKvPrecision::Q8_0;

        MuseSharedPagePoolConfig cfg_b = cfg_a;
        cfg_b.max_physical_pages = 4;
        cfg_b.shuffle_freelist = true;

        std::promise<void> a_in_prealloc;
        std::promise<void> resume_a;
        auto a_in_prealloc_fut = a_in_prealloc.get_future();
        auto resume_a_fut = resume_a.get_future();

        std::atomic<bool> a_ok{false};
        std::thread thread_a([&] {
            const bool ok = pool.configure(cfg_a, [&] {
                a_in_prealloc.set_value();
                resume_a_fut.wait();
            });
            a_ok.store(ok, std::memory_order_release);
        });

        // Wait until Thread A is paused inside preallocation outside locks!
        a_in_prealloc_fut.wait();

        // Thread B configures the pool, populates 1 page, and pins a live lease!
        CHECK(pool.configure(cfg_b));
        auto sb = pool.create_session().handle;
        CHECK(pool.append_rows(sb, make_seq_tokens(700, 0, 64)) == PagePoolStatus::Ok);
        auto lease_b = pool.pin_logical_page(sb, 0);
        CHECK(lease_b.status == PagePoolStatus::Ok && lease_b.lease.valid());
        CHECK(pool.stats().active_pin_leases == 1u);
        CHECK(pool.stats().live_global_kv_bytes == q8_page);

        // Resume Thread A and wait for it to finish configure(cfg_a)!
        resume_a.set_value();
        thread_a.join();
        CHECK(a_ok.load(std::memory_order_acquire));

        // Thread B's lease MUST NOT be stranded: still valid, readable, and charged in pool stats!
        CHECK(lease_b.lease.valid());
        CHECK(lease_b.lease.row_token(63u) == ((700ull << 32) | 63ull));
        auto st = pool.stats();
        CHECK(st.total_physical_pages == 4u);
        CHECK(st.allocated_physical_pages == 0u);
        CHECK(st.detached_shutdown_pages == 1u);
        CHECK(st.pinned_physical_pages == 1u);
        CHECK(st.active_pin_leases == 1u);
        CHECK(st.live_global_kv_bytes == q8_page);
        CHECK(st.free_physical_pages == 3u); // 4 - 1 displaced live B lease!

        // New pool under A can allocate 3 pages, 4th refuses OutOfPages until B's lease drops!
        auto sa = pool.create_session().handle;
        CHECK(pool.append_rows(sa, make_seq_tokens(701, 0, 192)) == PagePoolStatus::Ok); // 3 pages
        CHECK(pool.stats().free_physical_pages == 0u);
        CHECK(pool.append_rows(sa, make_seq_tokens(701, 192, 64)) == PagePoolStatus::OutOfPages);

        // Release B's lease -> credits 1 page back cleanly with 0 stranded groups!
        lease_b.lease.reset();
        st = pool.stats();
        CHECK(st.active_pin_leases == 0u);
        CHECK(st.pinned_physical_pages == 0u);
        CHECK(st.detached_shutdown_pages == 0u);
        CHECK(st.free_physical_pages == 1u);
        CHECK(st.live_global_kv_bytes == 3u * q8_page);

        CHECK(pool.append_rows(sa, make_seq_tokens(701, 192, 64)) == PagePoolStatus::Ok); // 4th page now fits!
        CHECK(pool.free_session(sa) == PagePoolStatus::Ok);
        CHECK(pool.stats().live_global_kv_bytes == 0u);
        CHECK(pool.stats().free_physical_pages == 4u);
        pool.shutdown();
    }

    // 2. Over-budget A/B barrier: Thread A wants max_physical_pages=1 while Thread B pinned 2 live pages ->
    //    Thread A's configure() MUST reject fail-closed without stranding or tearing down B's 2 live leases!
    {
        MuseSharedPagePool pool;
        MuseSharedPagePoolConfig cfg_a{};
        cfg_a.enabled = true;
        cfg_a.max_physical_pages = 1;
        cfg_a.precision = GlobalKvPrecision::Q8_0;

        MuseSharedPagePoolConfig cfg_b = cfg_a;
        cfg_b.max_physical_pages = 4;

        std::promise<void> a_in_prealloc;
        std::promise<void> resume_a;
        auto a_in_prealloc_fut = a_in_prealloc.get_future();
        auto resume_a_fut = resume_a.get_future();

        std::atomic<bool> a_ok{true};
        std::thread thread_a([&] {
            const bool ok = pool.configure(cfg_a, [&] {
                a_in_prealloc.set_value();
                resume_a_fut.wait();
            });
            a_ok.store(ok, std::memory_order_release);
        });

        a_in_prealloc_fut.wait();
        CHECK(pool.configure(cfg_b));
        auto sb = pool.create_session().handle;
        CHECK(pool.append_rows(sb, make_seq_tokens(710, 0, 128)) == PagePoolStatus::Ok); // 2 pages
        auto lb0 = pool.pin_logical_page(sb, 0);
        auto lb1 = pool.pin_logical_page(sb, 1);
        CHECK(lb0.status == PagePoolStatus::Ok && lb1.status == PagePoolStatus::Ok);

        resume_a.set_value();
        thread_a.join();
        CHECK(!a_ok.load(std::memory_order_acquire)); // Rejected fail-closed!

        // B's pool & 2 live leases remain intact and accounted!
        auto st = pool.stats();
        CHECK(pool.enabled());
        CHECK(st.allocated_physical_pages == 2u);
        CHECK(st.active_pin_leases == 2u);
        CHECK(st.pinned_physical_pages == 2u);
        CHECK(st.live_global_kv_bytes == 2u * q8_page);

        lb0.lease.reset();
        lb1.lease.reset();
        CHECK(pool.free_session(sb) == PagePoolStatus::Ok);
        CHECK(pool.stats().live_global_kv_bytes == 0u);
        pool.shutdown();
    }

    // 3. Multi-thread concurrent configure() + shutdown() + pin/release TSan stress (0 deadlocks, 0 stranded groups)!
    {
        MuseSharedPagePool pool;
        MuseSharedPagePoolConfig cfg{};
        cfg.enabled = true;
        cfg.max_physical_pages = 32;
        cfg.precision = GlobalKvPrecision::Fp4;
        CHECK(pool.configure(cfg));

        std::atomic<bool> stop_workers{false};
        std::vector<std::thread> workers;
        for (int t = 0; t < 2; ++t) {
            workers.emplace_back([&, t] {
                for (int i = 0; i < 60 && !stop_workers.load(std::memory_order_acquire); ++i) {
                    auto sr = pool.create_session();
                    if (sr.status != PagePoolStatus::Ok) continue;
                    if (pool.append_rows(sr.handle, make_seq_tokens(uint64_t(800 + t), 0, 64)) == PagePoolStatus::Ok) {
                        auto pin = pool.pin_logical_page(sr.handle, 0);
                        if (pin.status == PagePoolStatus::Ok) {
                            CHECK(pin.lease.committed_rows() == 64u);
                        }
                    }
                    (void)pool.free_session(sr.handle);
                }
            });
        }
        std::thread reconfigurer([&] {
            for (int i = 0; i < 40; ++i) {
                if ((i & 3) == 3) pool.shutdown();
                else (void)pool.configure(cfg);
            }
        });

        reconfigurer.join();
        stop_workers.store(true, std::memory_order_release);
        for (auto& w : workers) w.join();

        pool.shutdown();
        const auto st = pool.stats();
        CHECK(st.active_pin_leases == 0u);
        CHECK(st.pinned_physical_pages == 0u);
        CHECK(st.detached_shutdown_pages == 0u);
        CHECK(st.retained_cow_pages == 0u);
        CHECK(st.live_global_kv_bytes == 0u);
    }
}

// Foreign-handle rejection, retained PagePinLease across release/eviction/shutdown/dtor,
// tracking allocation failure injection (zero deadlock!), concurrent last-release + shutdown() under TSan,
// injected copy/cancel/alloc failure atomic rollback, and multi-thread TSan stress!
void test_foreign_handle_pin_leases_fault_rollback_and_tsan() {
    // 1. Two-pool foreign-handle rejection across ALL APIs with ZERO state mutations!
    {
        MuseSharedPagePoolConfig cfg{};
        cfg.enabled = true;
        cfg.max_physical_pages = 8;
        cfg.precision = GlobalKvPrecision::Q8_0;
        cfg.max_ram_spill_bytes = uint64_t(128) * 1024u * 1024u;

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
        cfg.max_ram_spill_bytes = uint64_t(128) * 1024u * 1024u;

        MuseSharedPagePool pool(cfg);
        auto s1 = pool.create_session().handle;
        CHECK(pool.append_rows(s1, make_seq_tokens(77, 0, 10)) == PagePoolStatus::Ok);
        auto pin_res = pool.pin_logical_page(s1, 0);
        CHECK(pin_res.status == PagePoolStatus::Ok && pin_res.lease.valid());
        CHECK(pin_res.lease.committed_rows() == 10u);
        CHECK(pin_res.lease.row_token(0) == ((77ull << 32) | 0ull));
        CHECK(pool.stats().pinned_physical_pages == 1u);

        CHECK(pool.preempt_session_to_ram(s1) == PagePoolStatus::PagePinned);
        CHECK(pool.rollback_rows(s1, 0) == PagePoolStatus::PagePinned);
        CHECK(pool.free_session(s1) == PagePoolStatus::PagePinned);

        std::thread async_reader([lease = std::move(pin_res.lease)]() mutable {
            CHECK(lease.row_token(9) == ((77ull << 32) | 9ull));
        });
        async_reader.join();
        CHECK(pool.stats().active_pin_leases == 0u);
        CHECK(pool.stats().pinned_physical_pages == 0u);

        // Re-pin twice on same page & retain across pool.shutdown() (0-alloc noexcept, bytes counted ONCE!).
        auto pin2a = pool.pin_logical_page(s1, 0);
        auto pin2b = pool.pin_logical_page(s1, 0);
        CHECK(pin2a.status == PagePoolStatus::Ok && pin2b.status == PagePoolStatus::Ok);
        pool.shutdown();
        CHECK(!pool.enabled());
        CHECK(pool.stats().active_pin_leases == 2u);
        CHECK(pool.stats().pinned_physical_pages == 1u);
        CHECK(pool.stats().live_global_kv_bytes == global_page_bytes(GlobalKvPrecision::Q8_0));
        CHECK(pin2a.lease.row_token(5) == ((77ull << 32) | 5ull));
        pin2a.lease.reset();
        CHECK(pool.stats().active_pin_leases == 1u);
        CHECK(pool.stats().live_global_kv_bytes == global_page_bytes(GlobalKvPrecision::Q8_0));
        pin2b.lease.reset();
        CHECK(pool.stats().active_pin_leases == 0u);
        CHECK(pool.stats().pinned_physical_pages == 0u);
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

    // 3. Auditor item (c): Tracking allocation failure injection during pin (ZERO re-entrant deadlock!)
    //    AND injected copy/cancel/alloc failure atomic rollback!
    {
        MuseSharedPagePoolConfig cfg{};
        cfg.enabled = true;
        cfg.max_physical_pages = 8;
        cfg.precision = GlobalKvPrecision::Q8_0;
        cfg.max_ram_spill_bytes = uint64_t(128) * 1024u * 1024u;

        MuseSharedPagePool pool(cfg);
        auto p = pool.create_session().handle;
        CHECK(pool.append_rows(p, make_seq_tokens(5, 0, 10)) == PagePoolStatus::Ok);

        // 3a: Inject bad_alloc at pin_body_alloc and pin_tracking_alloc -> ZERO deadlock, ZERO leaked pins!
        for (const char* site_name : {"pin_body_alloc", "pin_tracking_alloc"}) {
            pool.set_allocation_fault_injector([site_name](const char* site) {
                if (std::strcmp(site, site_name) == 0) throw std::bad_alloc();
            });
            bool threw = false;
            try {
                (void)pool.pin_logical_page(p, 0);
            } catch (const std::bad_alloc&) {
                threw = true;
            }
            CHECK(threw);
            CHECK(pool.stats().active_pin_leases == 0u);
            CHECK(pool.stats().pinned_physical_pages == 0u);
        }

        // Also test tracking alloc failure when a FIRST pin is already live on the same page!
        pool.set_allocation_fault_injector({});
        auto live_pin = pool.pin_logical_page(p, 0);
        CHECK(live_pin.status == PagePoolStatus::Ok);
        pool.set_allocation_fault_injector([](const char* site) {
            if (std::strcmp(site, "pin_tracking_alloc") == 0) throw std::bad_alloc();
        });
        bool threw_second = false;
        try {
            (void)pool.pin_logical_page(p, 0);
        } catch (const std::bad_alloc&) {
            threw_second = true;
        }
        CHECK(threw_second);
        CHECK(pool.stats().active_pin_leases == 1u);
        CHECK(pool.stats().pinned_physical_pages == 1u);
        pool.set_allocation_fault_injector({});
        live_pin.lease.reset();
        CHECK(pool.stats().active_pin_leases == 0u);
        CHECK(pool.stats().pinned_physical_pages == 0u);

        // 3b: Copy failure, throwing copy hook, cancellation, and append_rows_prealloc fault!
        auto c = pool.fork_session(p).handle;
        int calls = 0;
        CHECK(pool.append_rows(c, make_seq_tokens(6, 10, 128), [&](uint32_t, uint64_t, bool) {
            return (++calls) < 2;
        }) == PagePoolStatus::CopyFailed);
        CHECK(pool.stats().allocated_physical_pages == 1u);
        SessionSnapshot csnap{};
        CHECK(pool.session_snapshot(c, csnap) == PagePoolStatus::Ok && csnap.total_rows == 10);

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

        std::atomic<bool> cancel{false};
        CHECK(pool.append_rows(
            c, make_seq_tokens(6, 10, 128),
            [&](uint32_t, uint64_t, bool) {
                cancel.store(true, std::memory_order_release);
                return true;
            },
            &cancel) == PagePoolStatus::Cancelled);
        CHECK(pool.stats().allocated_physical_pages == 1u);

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

    // 4. Auditor item (c): Concurrent last-release + shutdown() stress (ZERO deadlock, ZERO TSan race!)
    //    Exercises BOTH Attached AND RetainedCow leases racing last drop against shutdown()!
    {
        MuseSharedPagePoolConfig cfg{};
        cfg.enabled = true;
        cfg.max_physical_pages = 16;
        cfg.precision = GlobalKvPrecision::Fp4;
        cfg.shuffle_freelist = true;

        MuseSharedPagePool pool;
        for (int round = 0; round < 160; ++round) {
            CHECK(pool.configure(cfg));
            auto s = pool.create_session().handle;
            CHECK(pool.append_rows(s, make_seq_tokens(uint64_t(round + 1), 0, 63)) == PagePoolStatus::Ok);

            // Pin 2 leases on page 0; on odd rounds extend tail to trigger RetainedCow, plus pin page 1 Attached!
            auto p0_a = pool.pin_logical_page(s, 0);
            auto p0_b = pool.pin_logical_page(s, 0);
            CHECK(p0_a.status == PagePoolStatus::Ok && p0_b.status == PagePoolStatus::Ok);

            PagePinLease extra_lease;
            if ((round & 1) != 0) {
                CHECK(pool.append_rows(s, make_seq_tokens(uint64_t(round + 1000), 63, 2)) == PagePoolStatus::Ok);
                auto p1 = pool.pin_logical_page(s, 1);
                CHECK(p1.status == PagePoolStatus::Ok);
                extra_lease = std::move(p1.lease);
            }

            std::atomic<bool> go{false};
            std::thread releaser_a([&go, lease = std::move(p0_a.lease)]() mutable {
                while (!go.load(std::memory_order_acquire)) {}
                CHECK(lease.committed_rows() == 63u);
                lease.reset();
            });
            std::thread releaser_b([&go, lease = std::move(p0_b.lease)]() mutable {
                while (!go.load(std::memory_order_acquire)) {}
                CHECK(lease.committed_rows() == 63u);
                lease.reset();
            });
            std::thread releaser_extra([&go, lease = std::move(extra_lease)]() mutable {
                while (!go.load(std::memory_order_acquire)) {}
                lease.reset();
            });

            // Fire releasers & shutdown() simultaneously to maximize last-release vs shutdown() interleaving!
            go.store(true, std::memory_order_release);
            pool.shutdown();

            releaser_a.join();
            releaser_b.join();
            releaser_extra.join();

            const auto st = pool.stats();
            CHECK(st.active_pin_leases == 0u);
            CHECK(st.pinned_physical_pages == 0u);
            CHECK(st.retained_cow_bytes == 0u);
            CHECK(st.live_global_kv_bytes == 0u);
        }
    }

    // 5. Multi-thread TSan concurrency stress: 6 concurrent threads creating, appending, forking, pinning, rolling back, freeing!
    {
        MuseSharedPagePoolConfig cfg{};
        cfg.enabled = true;
        cfg.max_physical_pages = 256;
        cfg.precision = GlobalKvPrecision::Fp4;
        cfg.max_ram_spill_bytes = uint64_t(256) * 1024u * 1024u;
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
        CHECK(st.retained_cow_bytes == 0u);
        CHECK(st.live_global_kv_bytes == 0u);
        CHECK(st.active_live_sessions == 0u);
        pool.shutdown();
    }
}

} // namespace

int main() {
    test_default_off_opt_in_and_honest_architecture_comparison();
    test_uneven_1x962k_7x20k_and_8x125k_preemption_resume();
    test_boundaries_cow_fork_poison_and_stale_address_aba();
    test_failed_leased_tail_extension_and_cow_accounting();
    test_rollback_content_lineage_aba();
    test_physical_budget_cow_cap_and_reconfigure_retained_leases();
    test_concurrent_configure_ab_barrier();
    test_foreign_handle_pin_leases_fault_rollback_and_tsan();

    const int checks = g_checks.load(std::memory_order_relaxed);
    const int failures = g_failures.load(std::memory_order_relaxed);
    std::printf("MUSE_SHARED_PAGE_POOL_664_CPU %s checks=%d failures=%d\n",
                failures == 0 ? "PASS" : "FAIL", checks, failures);
    return failures == 0 ? 0 : 1;
}
