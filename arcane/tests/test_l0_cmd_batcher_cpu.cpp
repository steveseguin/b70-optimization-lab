/* SPDX-License-Identifier: MIT-0
 *
 * test_l0_cmd_batcher_cpu.cpp — Host CPU unit tests for l0_cmd_batcher.hpp using a
 * mock Level Zero Ops table (zero libze_loader linkage). Verifies policy defaults,
 * strict env parsing, cap/flush triggers, pass-through non-interference, and error
 * injection on close/execute/reset/sync with zero double-close and zero leak.
 */

#include "l0_cmd_batcher.hpp"
#include "ze_api_compat.hpp"
#if defined(__has_include)
  #if __has_include(<level_zero/ze_api.h>)
    #include <level_zero/ze_api.h>
    #define B70_TEST_HAS_REAL_ZE_API 1
  #endif
#endif

#include <algorithm>
#include <cstdio>
#include <vector>

#ifndef _WIN32
#include <cstdlib>
#endif

using namespace b70::l0_batch;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* label) {
    if (cond) {
        ++g_pass;
        std::printf("  [PASS] %s\n", label);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", label);
    }
}

constexpr Result kMockError = 0x78000004;
constexpr Result kMockTimeout = 0x78000005;

struct FakeList {
    bool closed = false;   // newly created command lists are open for appending
    bool in_flight = false;
    bool dirty = false;    // recorded work not yet reset
    int close_attempts = 0;
    int close_successes = 0;
    int reset_successes = 0;
};

struct MockBackend {
    Handle queue_token = reinterpret_cast<Handle>(static_cast<uintptr_t>(0xB70));
    std::vector<FakeList*> owned;

    // Fault injection flags: once flags auto-clear after one injected failure.
    bool fail_close_once = false, fail_close_always = false;
    bool fail_execute_once = false, fail_execute_always = false;
    bool fail_reset_once = false, fail_reset_always = false;
    bool fail_sync_once = false, fail_sync_always = false;
    bool timeout_sync_always = false;

    int execute_calls = 0;
    uint32_t last_batch_count = 0;
    int sync_calls = 0;
    uint64_t last_sync_timeout = 0;
    int reset_calls = 0;
    int close_calls_total = 0;
    int close_calls_seen = 0;
    int fail_close_at_call = -1;
    int double_close_violations = 0;
    int executed_open_violations = 0;
    int reset_open_violations = 0;
    int reset_inflight_violations = 0;
    int max_batch_seen = 0;
    std::vector<uint32_t> batch_sizes;

    ~MockBackend() { destroy_all(); }
    MockBackend(const MockBackend&) = delete;
    MockBackend& operator=(const MockBackend&) = delete;
    MockBackend() = default;

    std::vector<Handle> make_handles(size_t n) {
        std::vector<Handle> out;
        out.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            FakeList* p = new FakeList();
            owned.push_back(p);
            out.push_back(static_cast<Handle>(p));
        }
        return out;
    }

    void destroy_all() {
        for (FakeList* p : owned) delete p;
        owned.clear();
    }

    static MockBackend* self(void* user) { return static_cast<MockBackend*>(user); }
    static FakeList* fl(Handle h) { return static_cast<FakeList*>(h); }

    static Result s_close(void* user, Handle h) {
        MockBackend* m = self(user);
        FakeList* p = MockBackend::fl(h);
        ++m->close_calls_total;
        ++p->close_attempts;
        if (p->closed) {
            ++m->double_close_violations;
            return kMockError;
        }
        const int call_idx = m->close_calls_seen++;
        if (call_idx == m->fail_close_at_call || m->fail_close_always || m->fail_close_once) {
            m->fail_close_once = false;
            return kMockError;
        }
        p->closed = true;
        ++p->close_successes;
        return kResultSuccess;
    }

    static Result s_execute(void* user, Handle, uint32_t count, Handle* lists, Handle) {
        MockBackend* m = self(user);
        ++m->execute_calls;
        m->last_batch_count = count;
        m->batch_sizes.push_back(count);
        m->max_batch_seen = count > static_cast<uint32_t>(m->max_batch_seen)
                                ? static_cast<int>(count) : m->max_batch_seen;
        if (m->fail_execute_always || m->fail_execute_once) {
            m->fail_execute_once = false;
            return kMockError;
        }
        for (uint32_t i = 0; i < count; ++i) {
            FakeList* p = fl(lists[i]);
            if (!p->closed) ++m->executed_open_violations;
            p->in_flight = true;
            p->dirty = true;
        }
        return kResultSuccess;
    }

    static Result s_reset(void* user, Handle h) {
        MockBackend* m = self(user);
        FakeList* p = MockBackend::fl(h);
        ++m->reset_calls;
        if (!p->closed) {
            ++m->reset_open_violations;
            return kMockError;
        }
        if (p->in_flight) {
            ++m->reset_inflight_violations;
            return kMockError;
        }
        if (m->fail_reset_always || m->fail_reset_once) {
            m->fail_reset_once = false;
            return kMockError;
        }
        p->dirty = false;
        // Level Zero spec: zeCommandListReset prepares the list for recording again (open).
        p->closed = false;
        ++p->reset_successes;
        return kResultSuccess;
    }

    static Result s_sync(void* user, Handle, uint64_t timeout_ns) {
        MockBackend* m = self(user);
        ++m->sync_calls;
        m->last_sync_timeout = timeout_ns;
        if (m->timeout_sync_always) return kMockTimeout;
        if (m->fail_sync_always || m->fail_sync_once) {
            m->fail_sync_once = false;
            return kMockError;
        }
        for (FakeList* p : m->owned) p->in_flight = false;
        return kResultSuccess;
    }

    Ops ops() const noexcept {
        Ops o{};
        o.user = const_cast<MockBackend*>(this);
        o.close_list = &MockBackend::s_close;
        o.execute_lists = &MockBackend::s_execute;
        o.reset_list = &MockBackend::s_reset;
        o.sync_queue = &MockBackend::s_sync;
        return o;
    }

    bool clean_reusable(const std::vector<Handle>& hs, int expected_closes = 1) const {
        for (Handle h : hs) {
            const FakeList* p = MockBackend::fl(h);
            if (p->closed || p->in_flight || p->dirty || p->close_successes != expected_closes) {
                return false;
            }
        }
        return true;
    }

    int dirty_count() const {
        int n = 0;
        for (const FakeList* p : owned) {
            if (p->dirty || p->in_flight) ++n;
        }
        return n;
    }

    // Simulate caller reclaiming handles batcher safely relinquished (never closed by batcher).
    void caller_reclaim(const std::vector<Handle>& hs) {
        for (Handle h : hs) {
            FakeList* p = MockBackend::fl(h);
            if (!p->closed && (p->dirty || p->close_successes == 0)) {
                p->closed = true;
                ++p->close_attempts;
                ++p->close_successes;
            }
            if (p->closed && !p->in_flight) {
                p->dirty = false;
                p->closed = false; // reset prepares for recording again
                ++p->reset_successes;
            }
        }
    }

    bool no_violations() const {
        return double_close_violations == 0 && executed_open_violations == 0 &&
               reset_open_violations == 0 && reset_inflight_violations == 0;
    }
};

void test_abi_and_include_order() {
    std::printf("\n[L0] Private Win32 ABI layout + include-order compatibility\n");
    check(kResultErrorUnknown == 0x7FFFFFFE, "kResultErrorUnknown matches ZE_RESULT_ERROR_UNKNOWN (0x7FFFFFFE)");
    check(sizeof(win32_abi::AbiQueueDesc) == 40 && sizeof(win32_abi::AbiListDesc) == 24,
          "win32_abi AbiQueueDesc == 40 B and AbiListDesc == 24 B");
#ifdef B70_TEST_HAS_REAL_ZE_API
    check(win32_abi::kAbiStructureTypeCommandQueueDesc == ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC &&
          win32_abi::kAbiStructureTypeCommandListDesc == ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC &&
          sizeof(win32_abi::AbiQueueDesc) == sizeof(ze_command_queue_desc_t) &&
          sizeof(win32_abi::AbiListDesc) == sizeof(ze_command_list_desc_t),
          "private win32_abi enums/sizes match real <level_zero/ze_api.h> (co-included with ze_api_compat.hpp)");
#endif
}

void test_defaults_and_env_parse() {
    std::printf("\n[L0] Policy defaults and B70_L0_CMD_BATCH strict parsing\n");
    check(default_batch_cap_for_platform(false) == 0u &&
          default_batch_cap_for_platform(true) == 64u &&
          kWin32DefaultBatchCap == 64u && kLinuxDefaultBatchCap == 0u,
          "platform policy defaults: Linux=0 (pass-through), Win32=64 (TDR guard)");

#ifdef _WIN32
    const uint32_t expected_native = 64u;
#else
    const uint32_t expected_native = 0u;
#endif
    check(default_batch_cap() == expected_native, "native default_batch_cap matches target platform");

    const uint32_t fb = expected_native;
    check(parse_batch_cap_env(nullptr, fb) == fb &&
          parse_batch_cap_env("", fb) == fb &&
          parse_batch_cap_env("0", fb) == 0u &&
          parse_batch_cap_env("64", fb) == 64u &&
          parse_batch_cap_env("1", fb) == 1u &&
          parse_batch_cap_env("7", fb) == 7u,
          "env parse: unset/empty use default; 0, 1, 7, 64 accepted");

    check(parse_batch_cap_env("-1", fb) == fb &&
          parse_batch_cap_env("-64", fb) == fb &&
          parse_batch_cap_env("abc", fb) == fb &&
          parse_batch_cap_env("64abc", fb) == fb &&
          parse_batch_cap_env(" 64", fb) == fb &&
          parse_batch_cap_env("+64", fb) == fb &&
          parse_batch_cap_env("0x40", fb) == fb &&
          parse_batch_cap_env("4294967296", fb) == fb &&
          parse_batch_cap_env("99999999999999999999999999", fb) == fb,
          "env parse fails closed on negative, garbage, whitespace, hex and overflow");

    check(parse_batch_cap_env("4294967295", fb) == 4294967295u,
          "env parse accepts exact UINT32_MAX without overflow");

#ifndef _WIN32
    unsetenv(kBatchEnvVar);
    check(batch_cap_from_env() == 0u, "Linux getenv(B70_L0_CMD_BATCH) unset -> cap 0");
    setenv(kBatchEnvVar, "8", 1);
    MockBackend m;
    auto hs = m.make_handles(8);
    {
        L0CmdBatcher b = L0CmdBatcher::from_env(m.ops(), m.queue_token);
        bool ok = b.cap() == 8u;
        for (Handle h : hs) ok &= b.record_append(h);
        ok &= (m.execute_calls == 1 && m.last_batch_count == 8u);
        ok &= b.sync_default_timeout();
        check(ok && m.clean_reusable(hs), "from_env reads B70_L0_CMD_BATCH=8 and batches at cap 8");
    }
    setenv(kBatchEnvVar, "garbage", 1);
    check(batch_cap_from_env() == 0u, "Linux getenv garbage -> falls back to 0");
    unsetenv(kBatchEnvVar);
#endif
}

void test_pass_through_and_cap_flush() {
    std::printf("\n[L0] Pass-through (cap=0) and cap auto-flush\n");
    {
        MockBackend m;
        auto hs = m.make_handles(70);
        {
            L0CmdBatcher b(m.ops(), m.queue_token, 0u);
            bool ok = b.cap() == 0u;
            for (Handle h : hs) ok &= b.record_append(h);
            ok &= b.pending_count() == 0u && b.tracked_count() == 0u;
            ok &= b.flush() && b.flush_for_event() && b.flush_for_fence() &&
                  b.flush_for_barrier() && b.end_slice() && b.sync(0) && b.reset_on_error();
            // Batcher in pass-through never closes, executes, resets or syncs handles itself.
            ok &= (m.close_calls_total == 0 && m.execute_calls == 0 &&
                   m.reset_calls == 0 && m.sync_calls == 0);
            check(ok, "cap=0 pass-through never batches, closes, or double-closes handles");
        }
        m.caller_reclaim(hs);
        check(m.no_violations() && m.dirty_count() == 0, "pass-through leaves handles clean for caller");
    }

    {
        MockBackend m;
        auto hs = m.make_handles(130);
        L0CmdBatcher b(m.ops(), m.queue_token, 64u);
        bool ok = b.cap() == 64u;
        for (int i = 0; i < 63; ++i) ok &= b.record_append(hs[i]);
        ok &= (m.execute_calls == 0 && b.pending_count() == 63u);
        ok &= b.record_append(hs[63]); // 64th append auto-flushes
        ok &= (m.execute_calls == 1 && m.last_batch_count == 64u && b.pending_count() == 0u);
        for (int i = 64; i < 128; ++i) ok &= b.record_append(hs[i]);
        ok &= (m.execute_calls == 2 && m.last_batch_count == 64u);
        // 2 leftover below cap stay pending until flush/sync trigger.
        for (int i = 128; i < 130; ++i) ok &= b.record_append(hs[i]);
        ok &= (m.execute_calls == 2 && b.pending_count() == 2u);
        ok &= b.sync_default_timeout();
        ok &= (m.execute_calls == 3 && m.max_batch_seen == 64);
        check(ok && m.clean_reusable(hs) && m.no_violations() && m.dirty_count() == 0,
              "record_append auto-flushes at cap 64; sync flushes remainder and resets all lists");
    }

    {
        // Duplicate handle while still tracked (pending or in-flight) is rejected fail-closed.
        MockBackend m;
        auto hs = m.make_handles(2);
        L0CmdBatcher b(m.ops(), m.queue_token, 2u);
        const bool first = b.record_append(hs[0]);
        const bool dup_pending = b.record_append(hs[0]);
        const bool other = b.record_append(hs[1]); // reaches cap=2 -> flushes both to inflight
        const bool dup_inflight = b.record_append(hs[0]);
        const bool clean_sync = b.sync_default_timeout();
        check(first && !dup_pending && other && !dup_inflight && clean_sync &&
              m.clean_reusable(hs) && m.no_violations(),
              "duplicate handle while pending/in-flight rejected (prevents double-close)");
    }
}

void test_two_reuse_cycles() {
    std::printf("\n[L0] Two complete record->flush->sync->reset->reuse cycles\n");
    MockBackend m;
    auto hs = m.make_handles(8);
    L0CmdBatcher b(m.ops(), m.queue_token, 4u);
    bool ok = true;
    for (int cycle = 0; cycle < 2; ++cycle) {
        // Reuse the exact same handles after the previous sync reset them to open state.
        for (int i = 0; i < 8; ++i) ok &= b.record_append(hs[i]);
        ok &= b.flush();
        ok &= b.sync(5000000ULL + static_cast<uint64_t>(cycle));
        ok &= (b.pending_count() == 0u && b.tracked_count() == 0u && !b.has_unresolved());
        for (Handle h : hs) ok &= !MockBackend::fl(h)->closed; // reset opened list for recording
    }
    ok &= (m.execute_calls == 4 && m.close_calls_total == 16);
    ok &= m.clean_reusable(hs, 2) && m.no_violations() && m.dirty_count() == 0;
    check(ok, "TWO complete record->flush->sync->reset->reuse cycles: 0 double-close, lists reopened by reset");
}

void test_flush_triggers() {
    std::printf("\n[L0] Explicit flush triggers below cap\n");
    MockBackend m;
    auto hs = m.make_handles(21);
    L0CmdBatcher b(m.ops(), m.queue_token, 64u);
    bool ok = true;
    size_t pos = 0;

    auto feed = [&](int n) {
        bool f = true;
        for (int i = 0; i < n; ++i) f &= b.record_append(hs[pos++]);
        return f;
    };

    ok &= feed(4) && (m.execute_calls == 0);
    ok &= b.flush() && (m.execute_calls == 1 && m.last_batch_count == 4u && b.pending_count() == 0u);

    ok &= feed(3) && b.flush_for_event() && (m.execute_calls == 2 && m.last_batch_count == 3u);
    ok &= feed(2) && b.flush_for_fence() && (m.execute_calls == 3 && m.last_batch_count == 2u);
    ok &= feed(5) && b.flush_for_barrier() && (m.execute_calls == 4 && m.last_batch_count == 5u);
    ok &= feed(1) && b.end_slice() && (m.execute_calls == 5 && m.last_batch_count == 1u);
    // Explicit flush on empty batch is a harmless no-op.
    ok &= b.flush() && (m.execute_calls == 5);
    // Sync flushes remaining pending work and drains queue.
    ok &= feed(6) && b.sync_default_timeout() && (m.execute_calls == 6 && m.last_batch_count == 6u);
    ok &= (b.pending_count() == 0u && b.tracked_count() == 0u && m.dirty_count() == 0);

    check(ok && m.clean_reusable(hs) && m.no_violations(),
          "flush on explicit/event/fence/barrier/slice-end/sync all submit pending lists once");
}

void test_sync_timeout_and_missing_sync() {
    std::printf("\n[L0] Unresolved in-flight retention, timeout forwarding, missing sync_queue\n");
    // 1. Persistent sync failure: handles retained in tracked_, caller timeout forwarded verbatim.
    {
        MockBackend m;
        auto hs = m.make_handles(4);
        bool ok = true;
        {
            L0CmdBatcher b(m.ops(), m.queue_token, 64u, /*timeout_ns=*/777ULL);
            for (Handle h : hs) ok &= b.record_append(h);
            m.fail_sync_always = true;
            ok &= !b.sync(123456789ULL); // caller timeout, NOT default 777
            ok &= (m.sync_calls == 1 && m.last_sync_timeout == 123456789ULL);
            ok &= (b.tracked_count() == 4u && b.unresolved_count() == 4u && b.has_unresolved());
            ok &= !b.record_append(hs[0]); // cannot re-append a still-tracked handle
            ok &= (m.reset_inflight_violations == 0 && m.dirty_count() == 4);
            m.fail_sync_always = false;
            ok &= b.reset_on_error();
            ok &= (b.tracked_count() == 0u && !b.has_unresolved());
        }
        check(ok && m.clean_reusable(hs) && m.no_violations() && m.dirty_count() == 0,
              "persistent sync failure retains unsafe handles, blocks re-append, recovers cleanly");
    }

    // 2. Sync timeout result (kMockTimeout): retained and caller timeout forwarded.
    {
        MockBackend m;
        auto hs = m.make_handles(3);
        bool ok = true;
        {
            L0CmdBatcher b(m.ops(), m.queue_token, 64u);
            for (Handle h : hs) ok &= b.record_append(h);
            m.timeout_sync_always = true;
            ok &= !b.sync(4242ULL) && m.last_sync_timeout == 4242ULL;
            ok &= (b.tracked_count() == 3u && b.unresolved_count() == 3u);
            ok &= !b.record_append(hs[1]);
            m.timeout_sync_always = false;
            ok &= b.sync(4242ULL);
            ok &= (b.tracked_count() == 0u && b.unresolved_count() == 0u);
        }
        check(ok && m.clean_reusable(hs) && m.no_violations(),
              "sync timeout retains in-flight handles and recovers once sync succeeds");
    }

    // 3. Missing sync_queue fails closed BEFORE any close/submission.
    {
        MockBackend m;
        auto hs = m.make_handles(4);
        Ops no_sync = m.ops();
        no_sync.sync_queue = nullptr;
        bool ok = !no_sync.complete();
        {
            L0CmdBatcher b(no_sync, m.queue_token, 64u);
            ok &= !b.record_append(hs[0]); // fail closed before accepting unflushable work
            ok &= !b.record_append(hs[1]);
            ok &= (b.pending_count() == 0u);
            ok &= !b.flush(); // flush must fail closed if !ops_.complete()
            ok &= (m.close_calls_total == 0 && m.execute_calls == 0);
            ok &= !b.sync(100ULL);
            ok &= !b.reset_on_error();
            ok &= (m.close_calls_total == 0 && m.execute_calls == 0);
        } // destructor also must not close/submit with incomplete Ops
        ok &= (m.close_calls_total == 0 && m.execute_calls == 0 && m.double_close_violations == 0);
        m.caller_reclaim(hs);
        check(ok && m.no_violations(), "missing sync_queue: append/flush/sync/destructor fail closed with 0 submissions");

        // Also verify record_append fails closed immediately even below cap.
        MockBackend m2;
        auto hs2 = m2.make_handles(2);
        L0CmdBatcher b2(no_sync, m2.queue_token, 2u);
        const bool r1 = b2.record_append(hs2[0]);
        const bool r2 = b2.record_append(hs2[1]);
        check(!r1 && !r2 && b2.pending_count() == 0u && m2.execute_calls == 0 && m2.close_calls_total == 0,
              "missing sync_queue: record_append rejects immediately before accepting work");
        m2.caller_reclaim(hs2);
    }

    // 4. shutdown() invokes sync_queue at most once on persistent failure.
    {
        MockBackend m;
        auto hs = m.make_handles(3);
        m.fail_sync_always = true;
        {
            L0CmdBatcher b(m.ops(), m.queue_token, 64u);
            for (Handle h : hs) (void)b.record_append(h);
        }
        check(m.sync_calls <= 1 && m.sync_calls == 1 &&
              m.double_close_violations == 0 && m.reset_inflight_violations == 0 &&
              m.close_calls_total == 3,
              "shutdown() on persistent sync failure calls sync_queue at most once and never resets in-flight");
    }

    // 5. reset_on_error() propagates pending close failures as false and never re-closes failed handles.
    {
        MockBackend m;
        auto hs = m.make_handles(3);
        m.fail_close_at_call = 0; // first pending close fails
        bool ok = true;
        {
            L0CmdBatcher b(m.ops(), m.queue_token, 64u);
            for (Handle h : hs) ok &= b.record_append(h);
            ok &= !b.reset_on_error(); // close failure must make reset_on_error return false
            ok &= (MockBackend::fl(hs[0])->close_attempts == 1);
            ok &= (MockBackend::fl(hs[1])->close_attempts == 1 && MockBackend::fl(hs[2])->close_attempts == 1);
        }
        ok &= (MockBackend::fl(hs[0])->close_attempts == 1); // destructor didn't re-close
        m.caller_reclaim(hs);
        check(ok && m.no_violations(), "reset_on_error propagates pending close failure (false) with 0 double-close");
    }
}

void test_error_injection() {
    std::printf("\n[L0] Fault injection: close / execute / reset / sync / destructor\n");

    // 1. Close fails on 2nd list of 4: closed prefix reset, failed/unclosed remainder never re-closed.
    {
        MockBackend m;
        auto hs = m.make_handles(4);
        m.fail_close_at_call = 1; // second close call fails
        {
            L0CmdBatcher b(m.ops(), m.queue_token, 64u);
            for (Handle h : hs) (void)b.record_append(h);
            const bool r = b.flush();
            check(!r && m.double_close_violations == 0 && m.executed_open_violations == 0 &&
                  b.pending_count() == 0u && m.dirty_count() == 0,
                  "partial close failure: flush fails closed, resets closed prefix, 0 pending ownership");
        } // destructor must not re-close or touch relinquished lists
        bool attempts_unchanged = MockBackend::fl(hs[0])->close_attempts == 1 &&
                                  MockBackend::fl(hs[1])->close_attempts == 1 &&
                                  MockBackend::fl(hs[2])->close_attempts == 0 &&
                                  MockBackend::fl(hs[3])->close_attempts == 0;
        check(attempts_unchanged && m.no_violations(),
              "partial close failure + destructor: failed/unclosed handles never closed a second time");
        m.caller_reclaim(hs);
        bool each_closed_once = true;
        for (Handle h : hs) each_closed_once &= (MockBackend::fl(h)->close_successes == 1);
        check(each_closed_once && m.no_violations() && m.dirty_count() == 0,
              "partial close failure after caller reclaim: every handle closed exactly once, 0 leak");
    }

    // 2. Execute fails after all lists closed: lists reset cleanly without a second close.
    {
        MockBackend m;
        auto hs = m.make_handles(6);
        {
            L0CmdBatcher b(m.ops(), m.queue_token, 64u);
            for (Handle h : hs) (void)b.record_append(h);
            m.fail_execute_once = true;
            const bool r = b.flush();
            check(!r && b.pending_count() == 0u && b.tracked_count() == 0u && m.dirty_count() == 0,
                  "execute failure: closed unsubmitted lists reset cleanly, 0 retained, 0 dirty");
        }
        check(m.clean_reusable(hs) && m.no_violations(),
              "execute failure + destructor: all lists closed exactly once and clean for reuse");
    }

    // 3. Reset fails once during sync: retained as closed/non-inflight and retried without re-close.
    {
        MockBackend m;
        auto hs = m.make_handles(3);
        bool ok = true;
        {
            L0CmdBatcher b(m.ops(), m.queue_token, 64u);
            for (Handle h : hs) ok &= b.record_append(h);
            m.fail_reset_once = true;
            const bool s = b.sync_default_timeout();
            ok &= !s && b.tracked_count() == 1u; // exactly the one failed reset retained
            ok &= b.reset_on_error();           // retries reset_list only, never close_list
            ok &= (b.tracked_count() == 0u && b.pending_count() == 0u);
        }
        check(ok && m.clean_reusable(hs) && m.no_violations() && m.dirty_count() == 0,
              "reset failure (once): retried on closed list only, 0 double-close, 0 leak");
    }

    // 4. Sync fails once: never resets in-flight lists; reset_on_error re-syncs then resets cleanly.
    {
        MockBackend m;
        auto hs = m.make_handles(4);
        bool ok = true;
        {
            L0CmdBatcher b(m.ops(), m.queue_token, 64u);
            for (Handle h : hs) ok &= b.record_append(h);
            m.fail_sync_once = true;
            const bool s = b.sync_default_timeout();
            ok &= !s && b.tracked_count() == 4u && m.reset_inflight_violations == 0;
            ok &= b.reset_on_error();
            ok &= (b.tracked_count() == 0u && m.reset_inflight_violations == 0);
        }
        check(ok && m.clean_reusable(hs) && m.no_violations() && m.dirty_count() == 0,
              "sync failure (once): never resets in-flight lists; resync+reset recovers with 0 leak");
    }

    // 5. Persistent reset failure across destructor: batcher never double-closes.
    {
        MockBackend m;
        auto hs = m.make_handles(3);
        {
            L0CmdBatcher b(m.ops(), m.queue_token, 64u);
            for (Handle h : hs) (void)b.record_append(h);
            m.fail_reset_always = true;
            (void)b.sync_default_timeout();
            check(b.tracked_count() > 0u, "persistent reset failure retains only closed non-inflight entries");
        }
        bool closed_once = true;
        for (Handle h : hs) closed_once &= (MockBackend::fl(h)->close_attempts == 1 && MockBackend::fl(h)->close_successes == 1);
        check(closed_once && m.double_close_violations == 0 && m.reset_inflight_violations == 0,
              "persistent reset failure + destructor: zero double-close and zero illegal reset");
    }

    // 6. Persistent sync failure across destructor: relinquished without reset or re-close.
    {
        MockBackend m;
        auto hs = m.make_handles(3);
        {
            L0CmdBatcher b(m.ops(), m.queue_token, 64u);
            for (Handle h : hs) (void)b.record_append(h);
            m.fail_sync_always = true;
        }
        check(m.double_close_violations == 0 && m.reset_inflight_violations == 0 &&
              m.close_calls_total == 3,
              "persistent sync failure + destructor: 0 double-close, 0 in-flight reset, handles closed once");
    }

    // 7. Unflushed recorded lists at scope exit (normal destructor path): close+execute+sync+reset cleanly.
    {
        MockBackend m;
        auto hs = m.make_handles(7);
        {
            L0CmdBatcher b(m.ops(), m.queue_token, 64u);
            for (Handle h : hs) (void)b.record_append(h);
        } // never manually flushed: destructor must submit and clean them up, not leak or double-close
        check(m.execute_calls == 1 && m.last_batch_count == 7u && m.clean_reusable(hs) &&
              m.no_violations() && m.dirty_count() == 0,
              "destructor with unflushed pending lists submits + syncs + resets with zero leak");
    }

    // 8. Incomplete Ops table fails closed without crashing or closing twice.
    {
        MockBackend m;
        auto hs = m.make_handles(2);
        Ops bad{};
        bad.close_list = &MockBackend::s_close; // missing execute/reset/sync
        bad.user = &m;
        {
            L0CmdBatcher b(bad, m.queue_token, 64u);
            (void)b.record_append(hs[0]);
            (void)b.record_append(hs[1]);
            const bool r = b.flush();
            check(!r, "incomplete Ops table: flush fails closed");
        }
        check(m.double_close_violations == 0, "incomplete Ops table + destructor: zero double-close");
        m.caller_reclaim(hs);
    }
}

void test_shutdown_retention_sync_on_flush_fail_and_growth() {
    std::printf("\n[L0] Explicit shutdown retention, sync-on-flush-failure drain, >320 growth\n");

    // 1. Explicit shutdown() returns false on persistent sync failure and keeps unresolved handles.
    {
        MockBackend m;
        auto hs = m.make_handles(4);
        L0CmdBatcher b(m.ops(), m.queue_token, 64u, /*timeout_ns=*/999ULL);
        bool ok = true;
        for (Handle h : hs) ok &= b.record_append(h);
        m.fail_sync_always = true;
        const bool sh1 = b.shutdown();
        ok &= !sh1 && b.has_unresolved() && b.unresolved_count() == 4u && b.tracked_count() == 4u &&
              b.pending_count() == 0u && m.sync_calls == 1 && m.last_sync_timeout == 999ULL;
        ok &= !b.record_append(hs[0]) && !b.record_append(hs[3]); // unsafe handles still rejected
        const bool sh2 = b.shutdown(); // idempotent after failure: no second sync
        ok &= !sh2 && m.sync_calls == 1 && b.unresolved_count() == 4u;
        ok &= (m.reset_inflight_violations == 0 && m.double_close_violations == 0);
        // Caller can still explicitly recover once the fault clears; clean shutdown then returns true.
        m.fail_sync_always = false;
        ok &= b.sync(4321ULL) && !b.has_unresolved() && b.unresolved_count() == 0u;
        for (Handle h : hs) ok &= b.record_append(h); // handles reset open by recovery are reusable
        ok &= b.shutdown() && !b.has_unresolved() && b.unresolved_count() == 0u;
        ok &= m.clean_reusable(hs, 2) && m.no_violations() && m.dirty_count() == 0;
        check(ok, "explicit shutdown() false on sync failure retains unresolved, rejects reuse, later clean");
    }

    // 2. sync() still drains previously submitted tracked_ batches when pending_ close fails.
    {
        MockBackend m;
        auto hs = m.make_handles(8);
        L0CmdBatcher b(m.ops(), m.queue_token, 64u);
        bool ok = true;
        for (int i = 0; i < 4; ++i) ok &= b.record_append(hs[i]);
        ok &= b.flush() && b.tracked_count() == 4u && m.execute_calls == 1;
        for (int i = 4; i < 8; ++i) ok &= b.record_append(hs[i]);
        ok &= (b.pending_count() == 4u && m.sync_calls == 0);

        m.fail_close_once = true; // next close (first pending of hs[4..7]) fails
        const bool s = b.sync(987654ULL);
        ok &= !s;                       // sync reports failure because pending flush failed
        ok &= (m.sync_calls == 1 && m.last_sync_timeout == 987654ULL); // tracked drain still ran
        ok &= (b.pending_count() == 0u && b.tracked_count() == 0u && !b.has_unresolved());
        ok &= m.clean_reusable(std::vector<Handle>(hs.begin(), hs.begin() + 4)) && m.no_violations();
        // hs[4..7] were relinquished without a second close (only hs[4] had 1 failed close attempt).
        ok &= (MockBackend::fl(hs[4])->close_attempts == 1 &&
               MockBackend::fl(hs[5])->close_attempts == 0 &&
               MockBackend::fl(hs[6])->close_attempts == 0 &&
               MockBackend::fl(hs[7])->close_attempts == 0);
        m.caller_reclaim(std::vector<Handle>(hs.begin() + 4, hs.end()));
        ok &= m.clean_reusable(hs) && m.no_violations() && m.dirty_count() == 0;
        ok &= b.shutdown();
        check(ok, "sync() drains tracked_ batches even when pending_ close fails (returns false)");
    }

    // 3. record_append() beyond initial 320-entry reservation (10 batches of 64 = 640 entries).
    {
        MockBackend m;
        auto hs = m.make_handles(640);
        L0CmdBatcher b(m.ops(), m.queue_token, 64u);
        bool ok = true;
        for (Handle h : hs) ok &= b.record_append(h);
        ok &= (m.execute_calls == 10 && b.tracked_count() == 640u && b.unresolved_count() == 640u);
        ok &= b.sync_default_timeout() && !b.has_unresolved() && b.unresolved_count() == 0u;
        ok &= m.clean_reusable(hs) && m.no_violations() && m.dirty_count() == 0;
        ok &= b.shutdown();
        check(ok, "record_append 640 outstanding entries (10x64, initial cap 320) succeeds cleanly");
    }

    // 4. Ragged small batches (cap 7, 350 handles = 50 batches) also grow past 320 without sync.
    {
        MockBackend m;
        auto hs = m.make_handles(350);
        L0CmdBatcher b(m.ops(), m.queue_token, 7u);
        bool ok = true;
        for (Handle h : hs) ok &= b.record_append(h);
        ok &= (m.execute_calls == 50 && b.tracked_count() == 350u && b.pending_count() == 0u);
        ok &= b.sync_default_timeout() && m.clean_reusable(hs) && m.no_violations();
        check(ok, "record_append 350 outstanding entries in 50 batches of 7 grows cleanly");
    }
}

} // namespace

int main() {
    std::printf("=== L0 regular command-list batcher CPU unit tests ===\n");
    test_abi_and_include_order();
    test_defaults_and_env_parse();
    test_pass_through_and_cap_flush();
    test_two_reuse_cycles();
    test_flush_triggers();
    test_sync_timeout_and_missing_sync();
    test_error_injection();
    test_shutdown_retention_sync_on_flush_fail_and_growth();
    std::printf("\nSUMMARY: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
