#!/usr/bin/env python3
"""Issue #285. Exercise Qwen4's request path and real host LRU without SYCL or weights."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from arcane_include import ARCANE, include_flags


def host_source() -> str:
    """Compile the production request methods against a single fake rank."""
    graph = (ARCANE / "src/models/qwen4_graph.hpp").read_text(encoding="utf-8")
    fields = graph[graph.index("    HostPrefixCache host_cache;"):graph.index("    PrefillCacheStats last_prefill")]
    methods = []
    for signature in ("void init_host_cache(", "bool host_cache_active(", "int32_t prefill_tokens(",
                      "void finish_request(", "bool save_host_snapshot("):
        start = graph.index("    " + signature)
        end = graph.index("\n    }", start) + len("\n    }")
        methods.append(graph[start:end].replace(" override", ""))
    reset_start = graph.index("        last_prefill = {};", graph.index("    void reset() override"))
    reset = graph[reset_start:graph.index("        for (auto& h : slot_token_history)", reset_start)]
    return CPP.replace("@fields@", fields).replace("@methods@", "\n".join(methods)).replace("@reset@", reset)


CPP = r"""
#include "xe2_host_cache.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <stdlib.h>

using namespace b70;
using Tokens = std::vector<int32_t>;
constexpr size_t KiB = 1024, P = 24 * KiB, PG = 28 * KiB;
const Tokens prompt{10, 20}, generated{10, 20, 30}, growing{10, 20, 30, 40};
const Tokens edited{10, 20, 31}, other{8, 9};
constexpr auto protect = "B70_QWEN4_HOST_CACHE_PROTECT_PROMPT";
constexpr auto only = "B70_QWEN4_HOST_CACHE_PROMPT_ONLY";

void set_env(const char* key, const char* value) {
#ifdef _WIN32
    assert(::_putenv_s(key, value ? value : "") == 0);
#else
    assert((value ? ::setenv(key, value, 1) : ::unsetenv(key)) == 0);
#endif
}

namespace qdf2 { constexpr int WIN = 16; }
struct Qwen4Graph {
    @fields@
    struct { size_t restored, evaluated; double restore_ms, keep_ms; } last_prefill{};
    int wide_slots = 1, max_ctx = 128, prefill_chunk_cap = 4, cur_pos = 0;
    bool prompt_had_picture_ = false, sampled = false, df2 = false;
    struct { int valid_from = 0; } df2_slots[1];
    std::vector<Tokens> slot_token_history{1};
    int copies = 0, finishes = 0;
    static constexpr int tp = 1, TP_MAX_RANKS = 4;
    struct Queue { void wait() {} void wait_and_throw() {} };
    struct { Queue q; } devs[1];
    struct {
        void run_parallel(auto fn) { fn(0); }
        void enqueue_p2p_timeout(int, Queue&) {}
        void check_p2p_timeout(int) {}
    } allreduce;

    // Fixed state plus per-token KV, matching the 24/28 KiB example in test_qwen4_host_cache_copy.cpp.
    size_t visit_rank_snapshot_slices(int, int pos, bool, int, int, bool, auto fn) {
        size_t bytes = (16 + 4 * pos) * KiB;
        fn(nullptr, 0, bytes, false);
        return bytes;
    }
    void copy_slice_rank(int, bool to_dev, void*, uint8_t* dst, size_t bytes, bool) {
        assert(!to_dev);
        std::fill_n(dst, bytes, ++copies);
    }
    void restore_host_snapshot(const HostCacheEntry& entry) {
        slot_token_history[0] = entry.tokens;
        cur_pos = static_cast<int>(entry.tokens.size());
    }
    HostCacheKey current_host_cache_key() const { return {}; }
    void df2_finish_request_stats() { ++finishes; }
    void require_valid_weight_layout() {}
    bool validate_prompt_tokens(const int32_t*, int) const { return false; }
    bool sampling_active() const { return sampled; }
    void set_prefill_future_tokens(int) {}
    int forward_chunk(const int32_t* ids, int n, bool) {
        auto& hist = slot_token_history[0];
        hist.insert(hist.end(), ids, ids + n);
        cur_pos += n;
        return 30;
    }
    void reset() {
        slot_token_history[0].clear();
        cur_pos = 0;
        @reset@
    }
    @methods@
};

void flags() {
    set_env(protect, nullptr);
    set_env(only, nullptr);
    auto cfg = parse_host_cache_env(1);
    assert(cfg.protect_prompt && !cfg.invalid_protect_flag && !cfg.prompt_only);
    for (auto v : {"", "auto", "AuTO", "1", "true", "TrUe", "on", "ON"}) {
        set_env(protect, v);
        cfg = parse_host_cache_env(1);
        assert(cfg.protect_prompt && !cfg.invalid_protect_flag);
    }
    for (auto v : {"0", "false", "FaLsE", "off", "OFF"}) {
        set_env(protect, v);
        cfg = parse_host_cache_env(1);
        assert(!cfg.protect_prompt && !cfg.invalid_protect_flag);
    }
    for (auto v : {"", "0", "true", "on", "01", "1 ", "10", "1"}) {
        set_env(only, v);
        assert(parse_host_cache_env(1).prompt_only == (std::string(v) == "1"));
    }
    set_env(only, nullptr);
    set_env(protect, "InVaLiD");
    cfg = parse_host_cache_env(1);
    assert(cfg.protect_prompt && cfg.invalid_protect_flag && cfg.raw_protect_flag == "InVaLiD");
    Qwen4Graph g;
    g.init_host_cache();
    g.init_host_cache();
    assert(g.host_cache_warned && g.host_cache_protect_prompt);
}

size_t match(HostPrefixCache& cache, const Tokens& ids, bool sampled = false) {
    const auto* hit = cache.find_longest_prefix({}, ids.data(), ids.size() - sampled, true, sampled);
    return hit ? hit->tokens.size() : 0;
}

enum class Policy { Lru, PromptOnly, Protect };

void replay(size_t budget, Policy policy) {
    const bool prompt_only = policy == Policy::PromptOnly;
    const bool protected_skip = policy == Policy::Protect && budget >= PG && budget < P + PG;
    const bool keep_gen = !prompt_only && budget >= PG && !protected_skip;
    const bool keep_prompt = !keep_gen || budget >= P + PG;
    set_env(only, prompt_only ? "1" : "0");
    set_env(protect, policy == Policy::Lru ? "0" : "1");
    Qwen4Graph g;
    g.init_host_cache();
    auto& cache = g.host_cache;
    cache.configure(true, budget, 1);
    assert(!match(cache, prompt));
    for (size_t turn = 1; turn <= 3; ++turn) {
        g.reset();
        assert(g.last_prompt_snapshot_len_ == 0 && g.last_finish_keep_ms_ == 0);
        assert(g.prefill_tokens(prompt.data(), prompt.size(), 1) == 30);
        const size_t restored = turn > 1 && keep_prompt ? prompt.size() : 0;
        assert(g.last_prefill.restored == restored && g.last_prefill.evaluated == prompt.size() - restored);
        assert(g.last_prompt_snapshot_len_ == prompt.size());
        g.forward_chunk(&generated.back(), 1, false);
        g.finish_request();
        assert(g.finishes == int(turn));
        const bool copied = keep_gen && (!keep_prompt || turn == 1);
        if (!copied) assert(g.last_finish_keep_ms_ == 0);
        assert(g.copies == (keep_prompt ? 1 + int(keep_gen) : int(2 * turn)));
        assert(cache.skips_protected() == (protected_skip ? turn : 0));
        assert(cache.skips_oversize() == (!prompt_only && budget < PG ? turn : 0));
        assert(cache.evictions() == (keep_prompt ? 0 : 2 * turn - 1));
        assert(cache.entry_count() == size_t(keep_prompt) + size_t(keep_gen));
        assert(cache.used_bytes() == P * keep_prompt + PG * keep_gen);

        const auto* retry = cache.find_longest_prefix({}, prompt.data(), prompt.size());
        assert(bool(retry) == keep_prompt);
        if (retry) assert(retry->next_tok == 30 && retry->rank_blobs[0][0] == 1);
        const size_t branch = keep_prompt ? prompt.size() : 0;
        const size_t follow = keep_gen ? generated.size() : prompt.size();
        assert(match(cache, edited) == branch);
        assert(match(cache, generated) == branch);  // exact history has no greedy prediction
        assert(match(cache, growing) == follow);
        assert(match(cache, prompt, true) == 0);    // sample the last row again
        assert(match(cache, generated, true) == branch);
        assert(match(cache, growing, true) == follow);
    }
    g.reset();
    g.sampled = true;
    const int copies = g.copies;
    g.prefill_tokens(growing.data(), growing.size(), 1);
    assert(g.last_prefill.restored == (keep_gen ? generated.size() : prompt.size()));
    g.finish_request();
    assert(g.copies == copies && g.last_finish_keep_ms_ == 0);

    // A longer greedy prompt supersedes the restored prefix as the next protected snapshot.
    if (policy == Policy::Protect && budget >= 36 * KiB && budget < (32 + 36) * KiB) {
        g.reset();
        g.sampled = false;
        g.host_cache_stats_ = false;
        g.prefill_tokens(growing.data(), growing.size(), 1);
        assert(g.last_prefill.restored == (keep_gen ? generated.size() : prompt.size()));
        assert(g.last_prompt_snapshot_len_ == growing.size());
        const size_t before = cache.skips_protected();
        int32_t tail = 50;
        g.forward_chunk(&tail, 1, false);
        g.finish_request();
        assert(cache.skips_protected() == before + 1 && match(cache, growing) == growing.size());
    }
}

HostCacheEntry entry(const Tokens& ids, size_t bytes, HostCacheKey key = {}) {
    HostCacheEntry e;
    e.key = key;
    e.tokens = ids;
    e.next_tok = ids == generated ? -1 : 30;
    e.rank_blobs.resize(2);
    e.rank_blobs[0].resize(bytes / 2);
    e.rank_blobs[1].resize(bytes - bytes / 2);
    return e;
}

void eviction(bool direct) {
    auto save = [direct](HostPrefixCache& c, size_t prot_len, HostCacheKey key = {}) {
        if (!direct && !c.prepare_slot(key, generated.data(), generated.size(), PG, -1, prot_len))
            return false;
        return c.insert(entry(generated, PG, key), prot_len);
    };
    // Prompt is LRU. A failed save must leave even the unrelated MRU alone.
    HostPrefixCache tight(true, P + PG - 1, 1);
    assert(tight.insert(entry(prompt, P)));
    assert(tight.insert(entry(other, P)));
    assert(!save(tight, prompt.size()));
    assert(tight.skips_protected() == 1 && tight.evictions() == 0 && tight.used_bytes() == 2 * P);
    assert(match(tight, other) == other.size() && match(tight, prompt) == prompt.size());

    HostPrefixCache room(true, P + PG, 1);
    assert(room.insert(entry(prompt, P)));
    assert(room.insert(entry(other, P)));
    assert(save(room, prompt.size()));
    assert(room.evictions() == 1 && room.used_bytes() == P + PG && room.skips_protected() == 0);
    assert(!match(room, other) && match(room, prompt) == prompt.size());
    assert(match(room, growing) == generated.size());

    // Neither a different key nor an unrelated sequence of the same length qualifies.
    HostPrefixCache ordinary(true, PG, 1);
    assert(ordinary.insert(entry(prompt, P)));
    assert(!ordinary.prepare_slot({}, generated.data(), generated.size(), PG + 1, -1, prompt.size()));
    assert(!ordinary.insert(entry(generated, PG + 1), prompt.size()));
    assert(ordinary.skips_oversize() == 2 && ordinary.skips_protected() == 0);
    assert(ordinary.evictions() == 0 && match(ordinary, prompt) == prompt.size());
    assert(ordinary.prepare_slot({}, other.data(), other.size(), P, 30, 0));
    assert(ordinary.insert(entry(other, P)));
    assert(ordinary.evictions() == 1 && !match(ordinary, prompt));
    assert(save(ordinary, prompt.size()));
    assert(ordinary.evictions() == 2 && !match(ordinary, other));
    assert(ordinary.insert(entry(prompt, P)));
    assert(save(ordinary, prompt.size(), HostCacheKey{.quality_mode = 1}));
    assert(ordinary.evictions() == 4 && ordinary.skips_protected() == 0);
    assert(ordinary.insert(entry(prompt, P)));
    assert(save(ordinary, generated.size()));  // only a strictly shorter prefix can be protected
    assert(ordinary.skips_protected() == 0);
}

int main() {
    set_env("B70_HOST_CACHE", "1");
    set_env("B70_HOST_CACHE_MB", "1");
    set_env("B70_HOST_CACHE_MIN", "1");
    set_env("B70_HOST_CACHE_STATS", "1");
    flags();
    for (size_t budget : {P, PG - 1, PG, 32 * KiB, 51 * KiB, P + PG - 1, P + PG, 64 * KiB})
        for (auto policy : {Policy::Lru, Policy::PromptOnly, Policy::Protect})
            replay(budget, policy);
    eviction(false);
    eviction(true);
    std::puts("PASS 8 budgets x 3 policies, retries, sampling, eviction and direct insert");
}
"""


class Qwen4HostCacheTests(unittest.TestCase):
    def run_host(self, sanitize: bool) -> None:
        compiler = os.environ.get("CXX_HOST") or shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("SKIPPED no host C++20 compiler")
        flags = ["-O2"]
        if sanitize:
            flags = ["-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=address,undefined",
                     "-fno-sanitize-recover=undefined"]
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "host_cache_285"
            cmd = [compiler, "-std=c++20", "-Wall", "-Wextra", "-DB70_SHARED_HOST_ONLY=1",
                   *include_flags(), *flags, "-x", "c++", "-", "-o", str(exe)]
            if sanitize:
                # Only skip on an independent probe failure. Errors in the real test must fail.
                probe = subprocess.run(cmd, input="int main() {}", text=True, capture_output=True)
                if not probe.returncode:
                    probe = subprocess.run([exe], text=True, capture_output=True, timeout=15)
                if probe.returncode:
                    self.skipTest(f"SKIPPED sanitizer compiler/runtime unavailable: {probe.stderr}")
            subprocess.run(cmd, input=host_source(), text=True, check=True)
            result = subprocess.run([exe], text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("PASS 8 budgets x 3 policies", result.stdout)
            self.assertEqual(result.stderr.count("invalid B70_QWEN4_HOST_CACHE_PROTECT_PROMPT=InVaLiD"), 1)
            self.assertIn(", prompt-only)", result.stderr)
            self.assertIn(", protect-prompt)", result.stderr)
            self.assertEqual(result.stderr.count("[Qwen4-HC]"), 8 * 3 * 4)
            self.assertRegex(result.stderr, r"prefill_restored=2 prefill_eval=0 .*finish_keep_ms=0\.000 "
                             r"entries=1 used_bytes=24576 max_bytes=53247 .*evictions=0 skips_oversize=0 "
                             r"skips_protected=3 prot_len=2 cur_pos=3")

    def test_host_O2(self) -> None:
        self.run_host(False)

    def test_host_asan_ubsan(self) -> None:
        self.run_host(True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
