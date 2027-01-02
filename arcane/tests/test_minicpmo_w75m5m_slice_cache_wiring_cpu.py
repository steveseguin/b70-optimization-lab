#!/usr/bin/env python3
"""Pure-CPU regression tests for Vision Sprint Wave 7 (W75M5M) slice-cache wiring.

Covers the real production sources without touching GPU, build.sh or any repo file (Wave 7 v2 Astra fixes included):
  - arcane/src/models/qwen35_tap.hpp (host-only hygiene, slice_cache parser, ScopedMiniCpmOVisionRequest RAII)
  - arcane/tools/b70_engine.cpp (@@CAP exact_slice_cache=1 gating, I/IS parse_vision_options trailing parser,
    F8 key <= 2^30-2 field validation before acquire_next, F2 cmd O session update gated on set_runtime_option success)
  - arcane/src/models/minicpmo_vision.hpp (Wave-5 encode_rgb SHA-256, encode_rgb_cached contracts incl. F6 finite cache-hit
    check, F5 injective norm_lut check, vram_bytes, zero getenv)
  - arcane/src/models/qwen35_graph.hpp (F1 multi-shard interior-byte weights SHA-256 + resize/missing shard guards,
    F2 set_runtime_option session switch/invalidate/clear + reset() persistence, F3 PrecisionMode identity & require_row_mode,
    F7 stale telemetry clear & use_slice_cache-gated emission, whole-picture cached reuse never fabricates slice_hits=)

Probes are compiled with `g++ -std=c++20 -O2 -Wall -Wextra -Werror` and run with env={}.
Mutation checks apply source mutations only to temporary copies / extracted strings and require the
otherwise-passing compiled probe to fail at runtime.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCANE_SRC = REPO_ROOT / "arcane" / "src"
TAP_PATH = ARCANE_SRC / "models" / "qwen35_tap.hpp"
VISION_PATH = ARCANE_SRC / "models" / "minicpmo_vision.hpp"
GRAPH_PATH = ARCANE_SRC / "models" / "qwen35_graph.hpp"
ENGINE_PATH = REPO_ROOT / "arcane" / "tools" / "b70_engine.cpp"
RUNTIME_INC = REPO_ROOT / "arcane" / "include" / "runtime"
TOOLS_INC = REPO_ROOT / "arcane" / "tools"
DISPATCH_H_PATH = RUNTIME_INC / "dispatch_m.hpp"
FULL_INC = [ARCANE_SRC, RUNTIME_INC, TOOLS_INC]

# Exact Wave-5 (d34f0a4ff0) encode_rgb method hash, same as test_minicpmo_w75m5l_contracts_cpu.py.
WAVE5_ENCODE_RGB_SHA256 = "99a48154311aa7bde9c181132089f96f988efdd88b9f7e481d4262a81e7c6317"

ALLOWED_TAP_INCLUDES = {
    "cstddef", "cstdint", "cstdio", "stdexcept", "string", "string_view", "vector",
}

CXXFLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror"]


def norm_ws(src: str) -> str:
    return re.sub(r"\s+", " ", src).strip()


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//.*", "", src)
    return src


def extract_block(src: str, sig_pattern: str, label: str | None = None) -> str:
    m = re.search(sig_pattern, src)
    name = label or sig_pattern
    if not m:
        raise AssertionError(f"Block {name!r} matching {sig_pattern!r} not found")
    open_idx = src.find("{", m.end() - 1)
    if open_idx < 0:
        raise AssertionError(f"Opening brace not found for {name!r}")
    depth = 0
    for i in range(open_idx, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[m.start():i + 1]
    raise AssertionError(f"Closing brace not found for {name!r}")


def find_gxx() -> str:
    p = shutil.which("g++")
    if not p:
        raise RuntimeError("g++ not found on PATH")
    return p


def compile_and_run(code: str, tmp: Path, tag: str, extra_includes: list[Path] | None = None,
                    run_args: list[str] | None = None):
    """Compile a C++20 probe with -Werror and run it (env={}). Returns (compile_cp, run_cp|None)."""
    gxx = find_gxx()
    cpp = tmp / f"probe_{tag}.cpp"
    exe = tmp / f"probe_{tag}"
    cpp.write_text(code, encoding="utf-8")
    cmd = [gxx, *CXXFLAGS]
    for inc in (extra_includes or []):
        cmd += ["-I", str(inc)]
    cmd += [str(cpp), "-o", str(exe)]
    comp = subprocess.run(cmd, text=True, capture_output=True, timeout=60)
    if comp.returncode != 0:
        return comp, None
    run = subprocess.run([str(exe), *(run_args or [])], text=True, capture_output=True, timeout=30, env={})
    return comp, run


def assert_probe_ok(tc: unittest.TestCase, code: str, tmp: Path, tag: str,
                    extra_includes: list[Path] | None = None,
                    run_args: list[str] | None = None) -> str:
    comp, run = compile_and_run(code, tmp, tag, extra_includes, run_args)
    tc.assertEqual(comp.returncode, 0, f"{tag} probe failed to compile:\n{comp.stderr}")
    assert run is not None
    tc.assertEqual(run.returncode, 0,
                   f"{tag} probe failed (rc={run.returncode}):\nstdout={run.stdout}\nstderr={run.stderr}")
    return run.stdout


TAP_PROBE = r"""
#include "models/qwen35_tap.hpp"
#include <cstdio>
#include <cstdlib>
#include <type_traits>

static int g_checks = 0;
#define CHECK(cond) do { ++g_checks; if (!(cond)) { std::fprintf(stderr, "CHECK failed line %d: %s\n", __LINE__, #cond); std::exit(1); } } while (0)

int main() {
    using b70::parse_vision_i_command_slice_cache;
    using b70::ScopedMiniCpmOVisionRequest;
    static_assert(!std::is_copy_constructible_v<ScopedMiniCpmOVisionRequest>);
    static_assert(!std::is_copy_assignable_v<ScopedMiniCpmOVisionRequest>);

    // 1. Strict parser: accepts ONLY slice_cache=1 and slice_cache=0.
    bool out = false;
    CHECK(parse_vision_i_command_slice_cache("slice_cache=1", out) && out == true);
    out = true;
    CHECK(parse_vision_i_command_slice_cache("slice_cache=0", out) && out == false);

    const char* bad_tokens[] = {
        "", "slice_cache=2", "slice_cache=true", "slice_cache=01", "slice_cache=-1",
        "SLICE_CACHE=1", "max_slices=4", "slice_cache=1 ", " slice_cache=1", "slice_cache=1\t",
        "slice_cache=", "slice_cache", "slice_cache=0 ", "slice_cache=+1", "slice_cache=00",
    };
    for (const char* tok : bad_tokens) {
        bool a = false, b = true;
        CHECK(!parse_vision_i_command_slice_cache(tok, a));
        CHECK(!parse_vision_i_command_slice_cache(tok, b));
        CHECK(a == false);  // untouched on rejection
        CHECK(b == true);
    }

    // 2. Default TLS state.
    CHECK(b70::minicpmo_vision_active_max_slices() == 9);
    CHECK(b70::minicpmo_vision_active_stage_timers() == nullptr);
    CHECK(b70::minicpmo_vision_active_slice_cache() == false);
    CHECK(b70::minicpmo_vision_active_slice_cache_session() == 0);
    CHECK(b70::minicpmo_vision_active_slice_cache_telemetry() == nullptr);

    b70::MiniCpmOVisionStageTimers timers1{};
    b70::MiniCpmOVisionStageTimers timers2{};
    b70::MiniCpmOSliceCacheTelemetry telem1{};
    b70::MiniCpmOSliceCacheTelemetry telem2{};

    // 3. Outer + nested inner scopes save/restore all five fields including slice_cache fields.
    {
        ScopedMiniCpmOVisionRequest outer(4, &timers1, true, 77, &telem1);
        CHECK(b70::minicpmo_vision_active_max_slices() == 4);
        CHECK(b70::minicpmo_vision_active_stage_timers() == &timers1);
        CHECK(b70::minicpmo_vision_active_slice_cache() == true);
        CHECK(b70::minicpmo_vision_active_slice_cache_session() == 77);
        CHECK(b70::minicpmo_vision_active_slice_cache_telemetry() == &telem1);
        {
            ScopedMiniCpmOVisionRequest inner(2, &timers2, false, 99, &telem2);
            CHECK(b70::minicpmo_vision_active_max_slices() == 2);
            CHECK(b70::minicpmo_vision_active_stage_timers() == &timers2);
            CHECK(b70::minicpmo_vision_active_slice_cache() == false);
            CHECK(b70::minicpmo_vision_active_slice_cache_session() == 99);
            CHECK(b70::minicpmo_vision_active_slice_cache_telemetry() == &telem2);
            {
                ScopedMiniCpmOVisionRequest innermost(1, nullptr, true, 1234, nullptr);
                CHECK(b70::minicpmo_vision_active_slice_cache() == true);
                CHECK(b70::minicpmo_vision_active_slice_cache_session() == 1234);
                CHECK(b70::minicpmo_vision_active_slice_cache_telemetry() == nullptr);
            }
            // Restored inner state.
            CHECK(b70::minicpmo_vision_active_max_slices() == 2);
            CHECK(b70::minicpmo_vision_active_stage_timers() == &timers2);
            CHECK(b70::minicpmo_vision_active_slice_cache() == false);
            CHECK(b70::minicpmo_vision_active_slice_cache_session() == 99);
            CHECK(b70::minicpmo_vision_active_slice_cache_telemetry() == &telem2);
        }
        // Restored outer state.
        CHECK(b70::minicpmo_vision_active_max_slices() == 4);
        CHECK(b70::minicpmo_vision_active_stage_timers() == &timers1);
        CHECK(b70::minicpmo_vision_active_slice_cache() == true);
        CHECK(b70::minicpmo_vision_active_slice_cache_session() == 77);
        CHECK(b70::minicpmo_vision_active_slice_cache_telemetry() == &telem1);
    }
    CHECK(b70::minicpmo_vision_active_max_slices() == 9);
    CHECK(b70::minicpmo_vision_active_stage_timers() == nullptr);
    CHECK(b70::minicpmo_vision_active_slice_cache() == false);
    CHECK(b70::minicpmo_vision_active_slice_cache_session() == 0);
    CHECK(b70::minicpmo_vision_active_slice_cache_telemetry() == nullptr);

    // 4. Out-of-range max_slices clamps to 9 (and restores outer state).
    {
        ScopedMiniCpmOVisionRequest outer(5, &timers1, true, 555, &telem1);
        {
            ScopedMiniCpmOVisionRequest inner(0, nullptr, false, 0, nullptr);
            CHECK(b70::minicpmo_vision_active_max_slices() == 9);
            CHECK(b70::minicpmo_vision_active_slice_cache() == false);
        }
        CHECK(b70::minicpmo_vision_active_max_slices() == 5);
        CHECK(b70::minicpmo_vision_active_slice_cache() == true);
        CHECK(b70::minicpmo_vision_active_slice_cache_session() == 555);
    }
    CHECK(b70::minicpmo_vision_active_slice_cache() == false);
    CHECK(b70::minicpmo_vision_active_slice_cache_session() == 0);
    // Exception unwinding past nested scopes restores every field.
    bool caught = false;
    try {
        ScopedMiniCpmOVisionRequest outer(6, nullptr, true, 4242, &telem2);
        try {
            ScopedMiniCpmOVisionRequest inner(3, &timers1, false, 7, &telem1);
            throw std::runtime_error("unwind");
        } catch (...) {
            throw;
        }
    } catch (const std::runtime_error&) {
        caught = true;
    }
    CHECK(caught);
    CHECK(b70::minicpmo_vision_active_max_slices() == 9);
    CHECK(b70::minicpmo_vision_active_stage_timers() == nullptr);
    CHECK(b70::minicpmo_vision_active_slice_cache() == false);
    CHECK(b70::minicpmo_vision_active_slice_cache_session() == 0);
    CHECK(b70::minicpmo_vision_active_slice_cache_telemetry() == nullptr);

    std::printf("OK checks=%d\n", g_checks);
    return 0;
}
"""


class TestTapHeaderAndScopedRequest(unittest.TestCase):
    def test_host_only_include_hygiene(self) -> None:
        raw = TAP_PATH.read_text(encoding="utf-8")
        clean = strip_comments(raw)
        includes = re.findall(r"^\s*#\s*include\s*([^\n]+)$", raw, flags=re.M)
        angle = [i.strip() for i in includes if i.strip().startswith("<")]
        quoted = [i.strip() for i in includes if i.strip().startswith('"')]
        self.assertEqual(quoted, [], f"qwen35_tap.hpp must not include quoted headers: {quoted}")
        self.assertEqual({a[1:-1] for a in angle}, ALLOWED_TAP_INCLUDES)
        self.assertEqual(len(angle), len(ALLOWED_TAP_INCLUDES), "unexpected extra include directive")
        low = clean.lower()
        self.assertNotIn("sycl", low)
        self.assertNotIn("qwen35_graph", low)
        self.assertNotIn("getenv", low)

    def test_slice_cache_parser_and_raii_compiled_probe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            assert_probe_ok(self, TAP_PROBE, Path(td), "tap", [ARCANE_SRC])

    def test_mutation_parser_accepts_slice_cache_2(self) -> None:
        raw = TAP_PATH.read_text(encoding="utf-8")
        old = 'if (token == "slice_cache=1") { out = true; return true; }'
        self.assertEqual(raw.count(old), 1)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            inc_root = tdp / "inc" / "models"
            inc_root.mkdir(parents=True)
            (inc_root / "qwen35_tap.hpp").write_text(
                raw.replace(old, 'if (token == "slice_cache=1" || token == "slice_cache=2") { out = true; return true; }'),
                encoding="utf-8")
            comp, run = compile_and_run(TAP_PROBE, tdp, "mut_sc2", [tdp / "inc"])
            self.assertEqual(comp.returncode, 0, f"mutation should compile cleanly:\n{comp.stderr}")
            self.assertIsNotNone(run)
            assert run is not None
            self.assertNotEqual(run.returncode, 0, "parser probe must reject accepting slice_cache=2")

    def test_mutation_raii_omits_prev_restore(self) -> None:
        raw = TAP_PATH.read_text(encoding="utf-8")
        dtor_re = re.compile(r"~ScopedMiniCpmOVisionRequest\(\)\s*noexcept\s*\{\s*detail::minicpmo_vision_tls\(\)\s*=\s*prev_;\s*\}")
        matches = dtor_re.findall(raw)
        self.assertEqual(len(matches), 1, "RAII destructor pattern not found exactly once")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            inc_root = tdp / "inc" / "models"
            inc_root.mkdir(parents=True)
            mutated = dtor_re.sub("~ScopedMiniCpmOVisionRequest() noexcept { (void)prev_; }", raw)
            (inc_root / "qwen35_tap.hpp").write_text(mutated, encoding="utf-8")
            comp, run = compile_and_run(TAP_PROBE, tdp, "mut_raii", [tdp / "inc"])
            self.assertEqual(comp.returncode, 0, f"mutation should compile cleanly:\n{comp.stderr}")
            self.assertIsNotNone(run)
            assert run is not None
            self.assertNotEqual(run.returncode, 0, "RAII probe must fail when prev_ is not restored")


ENGINE_PARSER_PROBE = r"""
#include "models/qwen35_tap.hpp"
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

static int g_checks = 0;
#define CHECK(cond) do { ++g_checks; if (!(cond)) { std::fprintf(stderr, "CHECK failed line %d: %s\n", __LINE__, #cond); std::exit(1); } } while (0)

static const char* run_parse(const std::vector<std::string_view>& fields, size_t first,
                            int& max_slices, bool& slice_cache, bool minicpmo_max_slices_cap) {
    @PARSE_VISION_OPTIONS@;
    return parse_vision_options(fields, first, max_slices, slice_cache);
}

static inline bool i_arity_ok(const std::vector<std::string_view>& fields) {
    return !(@I_ARITY@);
}
static inline bool is_arity_ok(const std::vector<std::string_view>& fields) {
    return !(@IS_ARITY@);
}

static bool ok_opts(std::vector<std::string_view> tail, int exp_ms, bool exp_sc, bool cap = true, size_t first = 5) {
    std::vector<std::string_view> fields(first, "x");
    for (auto t : tail) fields.push_back(t);
    int ms = 9;
    bool sc = false;
    const char* err = run_parse(fields, first, ms, sc, cap);
    return err == nullptr && ms == exp_ms && sc == exp_sc;
}

static bool bad_opts(std::vector<std::string_view> tail, bool cap = true, size_t first = 5) {
    std::vector<std::string_view> fields(first, "x");
    for (auto t : tail) fields.push_back(t);
    int ms = 9;
    bool sc = false;
    return run_parse(fields, first, ms, sc, cap) != nullptr;
}

int main() {
    // 0 optional tokens: defaults max_slices=9, slice_cache=false preserved.
    CHECK(ok_opts({}, 9, false));
    CHECK(ok_opts({}, 9, false, false));

    // 1 optional token, either kind.
    CHECK(ok_opts({"max_slices=1"}, 1, false));
    CHECK(ok_opts({"max_slices=9"}, 9, false));
    CHECK(ok_opts({"slice_cache=0"}, 9, false));
    CHECK(ok_opts({"slice_cache=1"}, 9, true));

    // 2 optional tokens in BOTH orders.
    CHECK(ok_opts({"max_slices=4", "slice_cache=1"}, 4, true));
    CHECK(ok_opts({"slice_cache=1", "max_slices=4"}, 4, true));
    CHECK(ok_opts({"max_slices=9", "slice_cache=1"}, 9, true));
    CHECK(ok_opts({"slice_cache=1", "max_slices=9"}, 9, true));
    CHECK(ok_opts({"max_slices=3", "slice_cache=0"}, 3, false));
    CHECK(ok_opts({"slice_cache=0", "max_slices=3"}, 3, false));

    // IS-style first=7: fields before first are ignored by the parser.
    CHECK(ok_opts({"max_slices=4", "slice_cache=1"}, 4, true, true, 7));
    CHECK(bad_opts({"max_slices=4", "slice_cache=1"}, false, 7));  // cap still gated at first=7

    // Command arity bounds extracted from I and IS: 0..2 trailing tokens fit, 3+ exceed arity.
    CHECK(i_arity_ok(std::vector<std::string_view>(5, "x")));
    CHECK(i_arity_ok(std::vector<std::string_view>(6, "x")));
    CHECK(i_arity_ok(std::vector<std::string_view>(7, "x")));
    CHECK(!i_arity_ok(std::vector<std::string_view>(8, "x")));
    CHECK(is_arity_ok(std::vector<std::string_view>(7, "x")));
    CHECK(is_arity_ok(std::vector<std::string_view>(8, "x")));
    CHECK(is_arity_ok(std::vector<std::string_view>(9, "x")));
    CHECK(!is_arity_ok(std::vector<std::string_view>(10, "x")));

    // Duplicate options rejected (even with identical values, or separated/reversed).
    CHECK(bad_opts({"max_slices=4", "max_slices=4"}));
    CHECK(bad_opts({"max_slices=4", "max_slices=5"}));
    CHECK(bad_opts({"slice_cache=1", "slice_cache=1"}));
    CHECK(bad_opts({"slice_cache=0", "slice_cache=0"}));
    CHECK(bad_opts({"slice_cache=1", "slice_cache=0"}));
    CHECK(bad_opts({"slice_cache=0", "slice_cache=1"}));
    CHECK(bad_opts({"slice_cache=1", "slice_cache=0"}, false));

    // Unknown tokens rejected.
    CHECK(bad_opts({"cached"}));
    CHECK(bad_opts({"foo=1"}));
    CHECK(bad_opts({""}));
    CHECK(bad_opts({"slice_cache"}));
    CHECK(bad_opts({"--slice_cache=1"}));
    CHECK(bad_opts({"max_slices=4", "unknown", "slice_cache=1"}));

    // Bad values rejected (slice_cache via its strict parser, max_slices 1..9).
    CHECK(bad_opts({"slice_cache=2"}));
    CHECK(bad_opts({"slice_cache=true"}));
    CHECK(bad_opts({"slice_cache=01"}));
    CHECK(bad_opts({"slice_cache=-1"}));
    CHECK(bad_opts({"SLICE_CACHE=1"}));
    CHECK(bad_opts({"slice_cache=1 "}));
    CHECK(bad_opts({"max_slices=4", "slice_cache=2"}));
    CHECK(bad_opts({"max_slices=0"}));
    CHECK(bad_opts({"max_slices=10"}));
    CHECK(bad_opts({"max_slices=-1"}));
    CHECK(bad_opts({"max_slices="}));
    CHECK(bad_opts({"max_slices=abc"}));
    CHECK(bad_opts({"max_slices=1 "}));

    // Capability gating when !minicpmo_max_slices_cap: slice_cache=1 refused, slice_cache=0 & max_slices=9 allowed.
    CHECK(bad_opts({"slice_cache=1"}, false));
    CHECK(bad_opts({"slice_cache=1", "max_slices=9"}, false));
    CHECK(bad_opts({"max_slices=9", "slice_cache=1"}, false));
    CHECK(bad_opts({"max_slices=4"}, false));
    CHECK(ok_opts({"slice_cache=0"}, 9, false, false));
    CHECK(ok_opts({"max_slices=9"}, 9, false, false));

    std::printf("OK checks=%d\n", g_checks);
    return 0;
}
"""


class TestEngineTrailingOptionParserAndCap(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine_clean = strip_comments(ENGINE_PATH.read_text(encoding="utf-8"))

    def test_cap_and_i_is_source_wiring(self) -> None:
        clean = self.engine_clean
        self.assertIn(
            norm_ws("const bool minicpmo_max_slices_cap = minicpmo_vision_ok && eng.graph->supports_vision();"),
            norm_ws(clean))

        cap_idx = clean.find('std::printf("@@CAP ')
        self.assertGreaterEqual(cap_idx, 0)
        cap_end = clean.find("format_pci_bdfs_cap(eng.pci_bdfs).c_str());", cap_idx)
        self.assertGreater(cap_end, cap_idx)
        cap_block = norm_ws(clean[cap_idx:cap_end])
        gated_literal = ('minicpmo_max_slices_cap ? " vision_chunks=1 vision_framing=minicpmo5 '
                         'max_slice_nums=1 exact_slice_cache=1" : ""')
        self.assertIn(gated_literal, cap_block)
        self.assertEqual(cap_block.count("exact_slice_cache=1"), 1)
        # v2 (F2): worker session id is mutable and starts at 1; O slice_cache_session <n> updates it on success.
        self.assertIn("uint64_t vision_slice_cache_session_id = 1;", clean)
        self.assertNotIn("const uint64_t vision_slice_cache_session_id", clean)
        self.assertNotIn("vision_slice_cache_session_id = 0", clean)
        o_block = extract_block(clean, r'else if \(cmd == "O"\)', "cmd O")
        self.assertIn("const bool ok = eng.set_runtime_option(key, val);", norm_ws(o_block))
        self.assertIn("if (ok && key == \"slice_cache_session\") vision_slice_cache_session_id = static_cast<uint64_t>(val);",
                      norm_ws(o_block))

        i_block = extract_block(clean, r'else if \(cmd == "I"\)', "cmd I")
        is_block = extract_block(clean, r'else if \(cmd == "IS"\)', "cmd IS")
        i_n, is_n = norm_ws(i_block), norm_ws(is_block)
        self.assertIn("int key = 0, w = 0, h = 0, max_slices = 9; bool slice_cache = false;", i_n)
        self.assertIn("fields.size() < 5 || fields.size() > 7", i_n)
        self.assertIn("parse_vision_options(fields, 5, max_slices, slice_cache)", i_n)
        self.assertIn("fields.size() < 7 || fields.size() > 9", is_n)
        self.assertIn("parse_vision_options(fields, 7, max_slices, slice_cache)", is_n)
        for label, blk in (("I", i_n), ("IS", is_n)):
            self.assertIn("b70::ScopedMiniCpmOVisionRequest req_scope(", blk, label)
            self.assertIn("slice_cache ? vision_slice_cache_session_id : 0, slice_cache ? &slice_telem : nullptr", blk, label)
            # F8: key <= (1 << 30) - 2 is checked in field validation before options/cancel/IS acquire_next.
            key_cap_idx = blk.find("key > (1 << 30) - 2")
            self.assertGreaterEqual(key_cap_idx, 0, f"{label} must cap key at (1 << 30) - 2")
            self.assertLess(key_cap_idx, blk.index("parse_vision_options(fields,"), label)
            self.assertLess(key_cap_idx, blk.index("is_cancelled()"), label)
        self.assertLess(is_n.index("key > (1 << 30) - 2"), is_n.index("acquire_next("))

        # Lambda itself checks duplicate flags and cap gating.
        po = extract_block(clean, r"auto parse_vision_options\s*=", "parse_vision_options")
        pon = norm_ws(po)
        self.assertIn('if (has_max_slices) return "duplicate max_slices";', pon)
        self.assertIn('if (has_slice_cache) return "duplicate slice_cache";', pon)
        self.assertIn("if (slice_cache && !minicpmo_max_slices_cap)", pon)

    def _parser_probe_code(self, source: str) -> str:
        clean = strip_comments(source)
        po = extract_block(clean, r"auto parse_vision_options\s*=", "parse_vision_options")
        m_i = re.search(r"fields\.size\(\) < 5 \|\| fields\.size\(\) > 7", clean)
        m_is = re.search(r"fields\.size\(\) < 7 \|\| fields\.size\(\) > 9", clean)
        self.assertIsNotNone(m_i)
        self.assertIsNotNone(m_is)
        assert m_i and m_is
        return (ENGINE_PARSER_PROBE
                .replace("@PARSE_VISION_OPTIONS@", po)
                .replace("@I_ARITY@", m_i.group(0))
                .replace("@IS_ARITY@", m_is.group(0)))

    def test_trailing_option_parser_compiled_probe(self) -> None:
        code = self._parser_probe_code(ENGINE_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            assert_probe_ok(self, code, Path(td), "engine_parse", [ARCANE_SRC])

    def test_mutation_omitting_duplicate_slice_cache_rejection(self) -> None:
        raw = ENGINE_PATH.read_text(encoding="utf-8")
        old = 'if (has_slice_cache) return "duplicate slice_cache";'
        self.assertEqual(raw.count(old), 1)
        mutated = raw.replace(old, "(void)has_slice_cache;")
        code = self._parser_probe_code(mutated)
        with tempfile.TemporaryDirectory() as td:
            comp, run = compile_and_run(code, Path(td), "mut_dup_sc", [ARCANE_SRC])
            self.assertEqual(comp.returncode, 0, f"mutation should compile cleanly:\n{comp.stderr}")
            self.assertIsNotNone(run)
            assert run is not None
            self.assertNotEqual(run.returncode, 0, "parser probe must fail when duplicate slice_cache is allowed")

    def test_mutation_removing_slice_cache_cap_gate(self) -> None:
        raw = ENGINE_PATH.read_text(encoding="utf-8")
        old = ('if (slice_cache && !minicpmo_max_slices_cap)\n'
               '            return "slice_cache=1 requires minicpmo5 vision (exact_slice_cache=1)";')
        self.assertEqual(raw.count(old), 1)
        mutated = raw.replace(old, "(void)minicpmo_max_slices_cap;")
        code = self._parser_probe_code(mutated)
        with tempfile.TemporaryDirectory() as td:
            comp, run = compile_and_run(code, Path(td), "mut_cap_gate", [ARCANE_SRC])
            self.assertEqual(comp.returncode, 0, f"mutation should compile cleanly:\n{comp.stderr}")
            self.assertIsNotNone(run)
            assert run is not None
            self.assertNotEqual(run.returncode, 0, "parser probe must fail when !cap slice_cache=1 is accepted")


ENGINE_KEY_RANGE_PROBE = r"""
#include "models/qwen35_tap.hpp"
#include "b70_cli_args.hpp"
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

static int g_checks = 0;
#define CHECK(cond) do { ++g_checks; if (!(cond)) { std::fprintf(stderr, "CHECK failed line %d: %s\n", __LINE__, #cond); std::exit(1); } } while (0)

struct ValRes {
    bool ok = false;
    int acquire_calls = 0;
    int max_slices = 0;
    bool slice_cache = false;
    std::string reply;
};

static ValRes run_i(const std::vector<std::string_view>& fields, bool cap) {
    ValRes r;
    const bool minicpmo_max_slices_cap = cap;
    auto reply = [&](const std::string& s) { r.reply = s; };
    @PARSE_VISION_OPTIONS@;
    for (int once = 0; once < 1; ++once) {
        @I_VALIDATION@
        r.ok = true;
        r.max_slices = max_slices;
        r.slice_cache = slice_cache;
        return r;
    }
    return r;
}

static ValRes run_is(const std::vector<std::string_view>& fields, bool cap) {
    ValRes r;
    const bool minicpmo_max_slices_cap = cap;
    auto reply = [&](const std::string& s) { r.reply = s; };
    @PARSE_VISION_OPTIONS@;
    for (int once = 0; once < 1; ++once) {
        @IS_VALIDATION@
        // Reaching here means neither `continue` branch fired; in production vision_shm_ring->acquire_next runs next.
        ++r.acquire_calls;
        r.ok = true;
        r.max_slices = max_slices;
        r.slice_cache = slice_cache;
        return r;
    }
    return r;
}

static std::vector<std::string_view> i_fields(const char* key, std::vector<const char*> tail = {}) {
    std::vector<std::string_view> v = {"I", key, "64", "64", "/tmp/p.rgb"};
    for (auto t : tail) v.push_back(t);
    return v;
}

static std::vector<std::string_view> is_fields(const char* key, std::vector<const char*> tail = {}) {
    std::vector<std::string_view> v = {"IS", key, "0", "1", "64", "64", "12288"};
    for (auto t : tail) v.push_back(t);
    return v;
}
"""


ENGINE_KEY_RANGE_MAIN = r"""
int main() {
    const char* good_keys[] = {"0", "1", "1073741821", "1073741822"};
    for (const char* k : good_keys) {
        auto ri = run_i(i_fields(k), true);
        CHECK(ri.ok && ri.max_slices == 9 && !ri.slice_cache && ri.reply.empty());
        auto rs = run_is(is_fields(k), true);
        CHECK(rs.ok && rs.acquire_calls == 1 && rs.max_slices == 9 && !rs.slice_cache && rs.reply.empty());
    }
    // Valid trailing options at the boundary key still pass.
    {
        auto ri = run_i(i_fields("1073741822", {"max_slices=4", "slice_cache=1"}), true);
        CHECK(ri.ok && ri.max_slices == 4 && ri.slice_cache);
        auto rs = run_is(is_fields("1073741822", {"slice_cache=1", "max_slices=2"}), true);
        CHECK(rs.ok && rs.acquire_calls == 1 && rs.max_slices == 2 && rs.slice_cache);
    }

    // F8: keys > (1 << 30) - 2 (and negative keys) rejected in FIELD validation (not trailing options),
    // and for IS before any acquire_next() attempt.
    const char* bad_keys[] = {"1073741823", "1073741824", "1073741825", "2147483647", "-1"};
    for (const char* k : bad_keys) {
        for (const auto& tail : {std::vector<const char*>{}, std::vector<const char*>{"slice_cache=1"}}) {
            auto ri = run_i(i_fields(k, tail), true);
            CHECK(!ri.ok);
            CHECK(ri.reply.rfind("@@ERR bad_request I: I <key>", 0) == 0);

            auto rs = run_is(is_fields(k, tail), true);
            CHECK(!rs.ok);
            CHECK(rs.acquire_calls == 0);
            CHECK(rs.reply.rfind("@@ERR bad_request IS: IS <key>", 0) == 0);
        }
    }

    // Even with slice_cache disabled by capability gating, boundary key rules hold.
    CHECK(run_i(i_fields("1073741822"), false).ok);
    CHECK(!run_is(is_fields("1073741823"), false).ok);

    std::printf("OK checks=%d\n", g_checks);
    return 0;
}
"""


def _build_engine_key_range_code(source: str) -> str:
    clean = strip_comments(source)
    po = extract_block(clean, r"auto parse_vision_options\s*=", "parse_vision_options")
    i_block = extract_block(clean, r'else if \(cmd == "I"\)', "cmd I")
    is_block = extract_block(clean, r'else if \(cmd == "IS"\)', "cmd IS")
    i_s = i_block.index("int key = 0, w = 0, h = 0, max_slices = 9;")
    i_e = i_block.index("if (is_cancelled())", i_s)
    is_s = is_block.index("auto parse_u64 =")
    is_e = is_block.index("if (is_cancelled())", is_s)
    i_val = i_block[i_s:i_e].strip()
    is_val = is_block[is_s:is_e].strip()
    return ((ENGINE_KEY_RANGE_PROBE + ENGINE_KEY_RANGE_MAIN)
            .replace("@PARSE_VISION_OPTIONS@", po)
            .replace("@I_VALIDATION@", i_val)
            .replace("@IS_VALIDATION@", is_val))


class TestEngineKeyRangeF8(unittest.TestCase):
    def test_key_cap_compiled_probe(self) -> None:
        code = _build_engine_key_range_code(ENGINE_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            assert_probe_ok(self, code, Path(td), "eng_key_cap", [ARCANE_SRC, TOOLS_INC])

    def _assert_mutation_fails(self, old: str, new: str, tag: str) -> None:
        raw = ENGINE_PATH.read_text(encoding="utf-8")
        self.assertEqual(raw.count(old), 1, f"expected 1 occurrence of {old!r}, got {raw.count(old)}")
        code = _build_engine_key_range_code(raw.replace(old, new))
        with tempfile.TemporaryDirectory() as td:
            comp, run = compile_and_run(code, Path(td), tag, [ARCANE_SRC, TOOLS_INC])
            self.assertEqual(comp.returncode, 0, f"mutation should compile cleanly:\n{comp.stderr}")
            self.assertIsNotNone(run)
            assert run is not None
            self.assertNotEqual(run.returncode, 0, f"{tag} mutation must be caught by key-cap probe")

    def test_mutation_i_key_cap_removed(self) -> None:
        self._assert_mutation_fails(
            "key < 0 ||\n                key > (1 << 30) - 2 ||",
            "key < 0 ||",
            "mut_i_key_cap",
        )

    def test_mutation_is_key_cap_removed(self) -> None:
        self._assert_mutation_fails(
            "                !b70::cli::parse_int(fields[1], key) || key < 0 || key > (1 << 30) - 2 ||",
            "                !b70::cli::parse_int(fields[1], key) || key < 0 ||",
            "mut_is_key_cap",
        )


class TestVisionSliceCacheContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vision_raw = VISION_PATH.read_text(encoding="utf-8")
        cls.vision_clean = strip_comments(cls.vision_raw)

    def test_encode_rgb_wave5_sha256(self) -> None:
        raw_encode_rgb = extract_block(self.vision_raw, r"EncodedImage encode_rgb\(", "encode_rgb")
        digest = hashlib.sha256(raw_encode_rgb.encode("utf-8")).hexdigest()
        self.assertEqual(digest, WAVE5_ENCODE_RGB_SHA256, "encode_rgb changed from Wave 5!")

    def test_encode_rgb_cached_contracts(self) -> None:
        cached = extract_block(self.vision_clean, r"EncodedImage encode_rgb_cached\(", "encode_rgb_cached")
        cn = norm_ws(cached)
        self.assertIn("if (session_id == 0 || !slice_cache_.enabled())", cn)

        # session_id == 0 uncached bypass block: pure encode_rgb / encode_rgb_to_device, no cache lookup/put.
        bypass = extract_block(cached, r"if \(session_id == 0 \|\| !slice_cache_\.enabled\(\)\)", "bypass")
        bypass_open = bypass.find("{")
        bypass_body = bypass[bypass_open + 1:-1]
        self.assertIn("encode_rgb_to_device(", bypass_body)
        self.assertIn("encode_rgb(rgb, w, h, fast_fp16, false, eff_max_slices)", bypass_body)
        self.assertNotIn("lookup(", bypass_body)
        self.assertNotIn("slice_cache_.put(", bypass_body)
        self.assertLess(cn.index("if (session_id == 0 || !slice_cache_.enabled())"), cn.index("slice_cache_.lookup("))

        # hit_payloads.reserve present.
        self.assertIn("hit_payloads.reserve(", cached)

        # DrainOnThrow guards declared AFTER host buffers (destroyed before buffers unwind on throw).
        i_host_pix = cached.find("std::vector<float> host_pix, host_out;")
        i_hit_payloads = cached.find("std::vector<sc::SliceCachePayload> hit_payloads")
        i_d_ov = cached.find("DrainOnThrow drain_overview")
        i_d_ref = cached.find("drain_refined(q, taps_refined)")
        i_d_q = cached.find("const detail::DrainOnThrow drain(q)")
        for idx in (i_host_pix, i_hit_payloads, i_d_ov, i_d_ref, i_d_q):
            self.assertGreaterEqual(idx, 0, "missing host buffer or DrainOnThrow declaration in encode_rgb_cached")
        self.assertLess(max(i_host_pix, i_hit_payloads), min(i_d_ov, i_d_ref, i_d_q),
                        "DrainOnThrow guards must be declared after host buffers")

        # vram_bytes() must not charge slice_cache_.
        vram = extract_block(self.vision_clean, r"size_t vram_bytes\(\) const", "vram_bytes")
        self.assertNotIn("slice_cache_", vram)
        expected_vram = ("return weights.capacity_bytes() + scratch.capacity_bytes() + raw_rgb_dev.capacity_bytes() + "
                         "horiz_tmp_dev.capacity_bytes() + taps_overview.capacity_bytes() + taps_refined.capacity_bytes();")
        self.assertIn(expected_vram, norm_ws(vram))

        # Zero new getenv()/env_int()/env_flag() calls (in fact zero in the whole header).
        for name in ("getenv", "env_int", "env_flag"):
            self.assertNotIn(name, cn)
            self.assertIsNone(re.search(rf"\b{name}\s*\(", self.vision_clean),
                              f"unexpected {name}() call in minicpmo_vision.hpp")

        # Cache storage is host-side only (MiniCpmOSliceCache, no device buffers in vram_bytes).
        self.assertIn("MiniCpmOSliceCache slice_cache_", self.vision_clean)

        # F6: cache hits are finite-checked before acceptance when check_finite == true.
        self.assertIn("if (hit && check_finite) require_finite(found.embd);", cn)


F5_NORM_LUT_PROBE = r"""
#define B70_MINICPMO_CPU_ONLY 1
#include "models/minicpmo_vision.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

static int g_checks = 0;
#define CHECK(cond) do { ++g_checks; if (!(cond)) { std::fprintf(stderr, "CHECK failed line %d: %s\n", __LINE__, #cond); std::exit(1); } } while (0)

int main() {
    using b70::minicpmo_vision::build_norm_lut;

    // 1. Standard normalization produces 256 strictly increasing finite entries per channel.
    const float good_mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    const float good_std[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    auto tab = build_norm_lut(good_mean, good_std);
    for (int c = 0; c < 3; ++c) {
        for (int v = 0; v < 256; ++v) {
            CHECK(std::isfinite(tab[size_t(c)][size_t(v)]));
            if (v > 0) CHECK(tab[size_t(c)][size_t(v)] > tab[size_t(c)][size_t(v - 1)]);
        }
    }

    // 2. F5: mean=1e8, std=1 passes finite/positive-std pre-checks and yields finite values, but float32 ULP at 1e8 is 8,
    //    so float(v)/255 - 1e8 collapses consecutive byte values onto the SAME float -> non-injective LUT must throw.
    const float big_mean[3] = {1.0e8f, 1.0e8f, 1.0e8f};
    const float unit_std[3] = {1.0f, 1.0f, 1.0f};
    bool threw_noninj = false;
    try {
        auto bad = build_norm_lut(big_mean, unit_std);
        (void)bad;
    } catch (const std::runtime_error& e) {
        threw_noninj = std::string(e.what()).find("non-injective norm_lut") != std::string::npos;
    }
    CHECK(threw_noninj);

    // Non-injectivity in just ONE channel (c=1) must also be caught.
    const float mixed_mean[3] = {0.5f, 1.0e8f, 0.5f};
    bool threw_mixed = false;
    try {
        auto bad = build_norm_lut(mixed_mean, unit_std);
        (void)bad;
    } catch (const std::runtime_error& e) {
        threw_mixed = std::string(e.what()).find("non-injective norm_lut") != std::string::npos;
    }
    CHECK(threw_mixed);

    // 3. Existing argument validation still throws std::invalid_argument.
    const float zero_std[3] = {0.0f, 1.0f, 1.0f};
    const float nan_mean[3] = {NAN, 0.5f, 0.5f};
    bool inv1 = false, inv2 = false, inv3 = false, inv4 = false;
    try { (void)build_norm_lut(nullptr, good_std); } catch (const std::invalid_argument&) { inv1 = true; }
    try { (void)build_norm_lut(good_mean, nullptr); } catch (const std::invalid_argument&) { inv2 = true; }
    try { (void)build_norm_lut(good_mean, zero_std); } catch (const std::invalid_argument&) { inv3 = true; }
    try { (void)build_norm_lut(nan_mean, good_std); } catch (const std::invalid_argument&) { inv4 = true; }
    CHECK(inv1 && inv2 && inv3 && inv4);

    std::printf("OK checks=%d\n", g_checks);
    return 0;
}
"""


class TestNormLutMonotonicityF5(unittest.TestCase):
    def test_norm_lut_compiled_probe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            assert_probe_ok(self, F5_NORM_LUT_PROBE, Path(td), "norm_lut", [ARCANE_SRC])

    def test_mutation_non_injective_norm_lut_accepted(self) -> None:
        raw = VISION_PATH.read_text(encoding="utf-8")
        old = ('            if (v > 0 && !(val > table[size_t(c)][size_t(v - 1)]))\n'
               '                throw std::runtime_error("minicpmo vision: non-injective norm_lut");\n')
        self.assertEqual(raw.count(old), 1)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            inc_root = tdp / "inc" / "models"
            inc_root.mkdir(parents=True)
            (inc_root / "minicpmo_vision.hpp").write_text(raw.replace(old, ""), encoding="utf-8")
            comp, run = compile_and_run(F5_NORM_LUT_PROBE, tdp, "mut_norm_lut", [tdp / "inc", ARCANE_SRC])
            self.assertEqual(comp.returncode, 0, f"mutation should compile cleanly:\n{comp.stderr}")
            self.assertIsNotNone(run)
            assert run is not None
            self.assertNotEqual(run.returncode, 0, "norm_lut probe must fail when non-injective LUT is accepted")


F6_FINITE_HIT_PROBE = r"""
#define B70_MINICPMO_CPU_ONLY 1
#include "models/minicpmo_vision.hpp"
#include "models/qwen35_tap.hpp"
#include "minicpmo_slice_cache.hpp"
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70::vit_preproc {
struct DrainOnThrow {
    template <class Q, class T> explicit DrainOnThrow(Q&, T&) {}
    DrainOnThrow(const DrainOnThrow&) = delete;
    DrainOnThrow& operator=(const DrainOnThrow&) = delete;
};
}

namespace b70::minicpmo_vision::detail {
struct DrainOnThrow {
    template <class Q> explicit DrainOnThrow(Q&) {}
    DrainOnThrow(const DrainOnThrow&) = delete;
    DrainOnThrow& operator=(const DrainOnThrow&) = delete;
};
}

static int g_checks = 0;
#define CHECK(cond) do { ++g_checks; if (!(cond)) { std::fprintf(stderr, "CHECK failed line %d: %s\n", __LINE__, #cond); std::exit(1); } } while (0)

namespace b70::minicpmo_vision {

struct MockQueue {
    void memcpy(void* dst, const void* src, size_t n) { std::memcpy(dst, src, n); }
    void wait_and_throw() {}
    void wait() {}
};

struct MockEncoder {
    int proj = 64;
    MockQueue q{};
    int taps_overview = 0, taps_refined = 0;
    float* d_pix = nullptr;
    float* d_out = nullptr;
    std::vector<float> pix_buf, out_buf;
    bool inject_nan = false;
    int forward_calls = 0, forwarded_chunks = 0, plain_encode_calls = 0, todev_encode_calls = 0;
    ::b70::minicpmo_slice_cache::MiniCpmOSliceCache slice_cache_{
        ::b70::minicpmo_slice_cache::SliceCacheConfig{true, 64u * 1024u * 1024u, 512u}};
    ::b70::minicpmo_slice_cache::Digest model_weights_sha256_{}, vision_weights_sha256_{};

    struct RgbPass { const uint8_t* rgb; int w, h; };
    RgbPass begin_rgb(const uint8_t* rgb, int w, int h, const SlicePlan&, StageTimers*) { return RgbPass{rgb, w, h}; }

    template <class Chunks, class Run>
    void for_each_batch(const Chunks& chunks, Run&& run) {
        for (size_t i = 0; i < chunks.size(); ++i)
            run(std::vector<size_t>{i}, chunks[i].nx, chunks[i].ny);
    }

    static SliceBox chunk_box(const SlicePlan& plan, size_t i) {
        return i == 0 ? SliceBox{0, 0, plan.overview_w, plan.overview_h} : plan.slices[i - 1];
    }

    void reserve_scratch(int n_chunk_total) {
        pix_buf.assign(size_t(n_chunk_total) * size_t(KP_PAD), 0.0f);
        out_buf.assign(size_t(n_chunk_total) * size_t(proj) / size_t(MERGE * MERGE) + 64u, 0.25f);
        d_pix = pix_buf.data();
        d_out = out_buf.data();
    }

    void write_patches(const RgbPass& pass, const std::vector<size_t>& members, StageTimers*) {
        // Deterministic per-chunk patch data: distinct chunks get distinct pixel hashes, repeats get identical hashes.
        const float v = float(pass.rgb[0]) * 0.125f + float(members[0]) * 3.0f + 1.0f;
        for (float& x : pix_buf) x = v;
    }

    void prepare_indices(int, int) {}
    void forward_batch(int n_chunk, int n_miss, bool) {
        ++forward_calls;
        forwarded_chunks += n_miss;
        const size_t per = size_t(n_chunk / (MERGE * MERGE)) * size_t(proj);
        for (int m = 0; m < n_miss; ++m) {
            float* dst = d_out + size_t(m) * per;
            for (size_t k = 0; k < per; ++k) dst[k] = 0.25f;
            if (inject_nan) dst[0] = std::numeric_limits<float>::quiet_NaN();
        }
    }

    template <class T, class M, class Work>
    void stage(T*, M, Work&& work) { work(); }

    EncodedImage encode_rgb(const uint8_t*, int, int, bool, bool, int) {
        ++plain_encode_calls;
        EncodedImage img;
        EncodedChunk c;
        c.grid_x = 1; c.grid_y = 1; c.n_tokens = 1; c.embd.assign(size_t(proj), 0.5f);
        img.chunks.push_back(c);
        return img;
    }

    EncodedImage encode_rgb_to_device(const uint8_t*, int, int, float* dst, size_t dst_floats, bool, bool, int) {
        ++todev_encode_calls;
        if (dst && dst_floats >= size_t(proj)) for (int i = 0; i < proj; ++i) dst[i] = 0.5f;
        EncodedImage img;
        EncodedChunk c;
        c.grid_x = 1; c.grid_y = 1; c.n_tokens = 1;
        img.chunks.push_back(c);
        return img;
    }

@ENCODE_RGB_CACHED@
};

struct MixedBatchEncoder {
    int proj = 16;
    MockQueue q{};
    int taps_overview = 0, taps_refined = 0;
    float* d_pix = nullptr;
    float* d_out = nullptr;
    std::vector<float> pix_buf, out_buf;
    std::vector<float> compacted_pix_tags;
    int forward_calls = 0, forwarded_chunks = 0;
    ::b70::minicpmo_slice_cache::MiniCpmOSliceCache slice_cache_{
        ::b70::minicpmo_slice_cache::SliceCacheConfig{true, 64u * 1024u * 1024u, 512u}};
    ::b70::minicpmo_slice_cache::Digest model_weights_sha256_{}, vision_weights_sha256_{};

    struct RgbPass { const uint8_t* rgb; int w, h; };
    RgbPass begin_rgb(const uint8_t* p, int w, int h, const SlicePlan&, StageTimers*) { return RgbPass{p, w, h}; }
    template <class Chunks, class Run>
    void for_each_batch(const Chunks& chunks, Run&& run) {
        if (chunks.size() == 5) {
            run(std::vector<size_t>{0}, chunks[0].nx, chunks[0].ny);
            run(std::vector<size_t>{1, 2, 3, 4}, chunks[1].nx, chunks[1].ny);
        } else {
            for (size_t i = 0; i < chunks.size(); ++i)
                run(std::vector<size_t>{i}, chunks[i].nx, chunks[i].ny);
        }
    }
    static SliceBox chunk_box(const SlicePlan& plan, size_t i) {
        return i == 0 ? SliceBox{0, 0, plan.overview_w, plan.overview_h} : plan.slices[i - 1];
    }
    void reserve_scratch(int n_chunk_total) {
        pix_buf.assign(size_t(n_chunk_total) * size_t(KP_PAD), 0.0f);
        out_buf.assign(size_t(n_chunk_total) * size_t(proj) / size_t(MERGE * MERGE) + 64u, 0.0f);
        d_pix = pix_buf.data();
        d_out = out_buf.data();
    }
    void write_patches(const RgbPass& pass, const std::vector<size_t>& members, StageTimers*) {
        const size_t n_chunk = pix_buf.size() / (members.size() * size_t(KP_PAD));
        const size_t in_floats = n_chunk * size_t(KP_PAD);
        for (size_t b = 0; b < members.size(); ++b) {
            const float tag = float(pass.rgb[members[b]]);
            for (size_t k = 0; k < in_floats; ++k) pix_buf[b * in_floats + k] = tag;
        }
    }
    void prepare_indices(int, int) {}
    void forward_batch(int n_chunk, int n_miss, bool) {
        ++forward_calls;
        forwarded_chunks += n_miss;
        const size_t in_floats = size_t(n_chunk) * size_t(KP_PAD);
        const size_t out_floats = size_t(n_chunk / (MERGE * MERGE)) * size_t(proj);
        for (int m = 0; m < n_miss; ++m) {
            const float tag = d_pix[size_t(m) * in_floats];
            if (n_miss > 1) compacted_pix_tags.push_back(tag);
            float* dst = d_out + size_t(m) * out_floats;
            for (size_t k = 0; k < out_floats; ++k) dst[k] = tag * 100.0f + float(k % 7);
        }
    }
    template <class T, class M, class Work>
    void stage(T*, M, Work&& work) { work(); }
    EncodedImage encode_rgb(const uint8_t*, int, int, bool, bool, int) { std::abort(); }
    EncodedImage encode_rgb_to_device(const uint8_t*, int, int, float*, size_t, bool, bool, int) { std::abort(); }
    @ENCODE_RGB_CACHED@
};

}  // namespace b70::minicpmo_vision

int main() {
    using b70::minicpmo_vision::MockEncoder;
    using b70::minicpmo_slice_cache::PrecisionMode;
    const int W = 640, H = 480;
    std::vector<uint8_t> rgb(size_t(W) * size_t(H) * 3, 37);
    MockEncoder enc;

    // 1. Cold encode into session 42 with NaN rows produced and check_finite=false -> NaN payloads get cached.
    b70::MiniCpmOSliceCacheTelemetry telem{};
    enc.inject_nan = true;
    auto cold = enc.encode_rgb_cached(rgb.data(), W, H, nullptr, 0, false, PrecisionMode::Lossless, 42, 4, &telem, false);
    const int n_chunks = int(cold.chunks.size());
    CHECK(n_chunks >= 2);
    CHECK(telem.active && telem.hits == 0 && telem.misses == n_chunks && telem.total == n_chunks);
    CHECK(enc.forwarded_chunks == n_chunks);
    const int fwd_after_cold = enc.forwarded_chunks;

    // 2. F6: pure cache hit (every chunk found in cache) with check_finite=true MUST throw before accepting found.embd.
    //    Note host_out is size 0 when all chunks hit, so the miss-path require_finite(host_out) cannot catch this.
    for (int use_dev = 0; use_dev < 2; ++use_dev) {
        std::vector<float> dev_out(size_t(1) << 20, 0.0f);
        float* dst = use_dev ? dev_out.data() : nullptr;
        size_t dst_n = use_dev ? dev_out.size() : 0;
        b70::MiniCpmOSliceCacheTelemetry ht{};
        bool threw = false;
        try {
            auto out = enc.encode_rgb_cached(rgb.data(), W, H, dst, dst_n, false, PrecisionMode::Lossless, 42, 4, &ht, true);
            (void)out;
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("non-finite rows") != std::string::npos;
        }
        CHECK(threw);
        CHECK(enc.forwarded_chunks == fwd_after_cold);  // failed on a cache HIT, never fell back to re-encoding
    }

    // 3. Same poisoned cache with check_finite=false hits and returns cached rows without throwing or re-encoding.
    telem = {};
    auto unchecked = enc.encode_rgb_cached(rgb.data(), W, H, nullptr, 0, false, PrecisionMode::Lossless, 42, 4, &telem, false);
    CHECK(telem.active && telem.hits == n_chunks && telem.misses == 0);
    CHECK(enc.forwarded_chunks == fwd_after_cold);
    CHECK(std::isnan(unchecked.chunks[0].embd[0]));

    // 4. Clean finite rows pass check_finite=true on both cold encode and subsequent pure cache hits.
    MockEncoder clean_enc;
    clean_enc.inject_nan = false;
    b70::MiniCpmOSliceCacheTelemetry t1{}, t2{};
    auto c1 = clean_enc.encode_rgb_cached(rgb.data(), W, H, nullptr, 0, false, PrecisionMode::Lossless, 43, 4, &t1, true);
    auto c2 = clean_enc.encode_rgb_cached(rgb.data(), W, H, nullptr, 0, false, PrecisionMode::Lossless, 43, 4, &t2, true);
    CHECK(t1.misses == int(c1.chunks.size()) && t2.hits == int(c2.chunks.size()) && t2.misses == 0);
    CHECK(clean_enc.forwarded_chunks == int(c1.chunks.size()));
    for (const auto& ch : c2.chunks)
        for (float v : ch.embd) CHECK(std::isfinite(v));

    // 5. session_id == 0 bypass never touches the slice cache even when check_finite is true.
    const size_t entries_before = enc.slice_cache_.stats().entry_count;
    telem = b70::MiniCpmOSliceCacheTelemetry{9, 9, 9, 9.0, true};
    auto bypass = enc.encode_rgb_cached(rgb.data(), W, H, nullptr, 0, false, PrecisionMode::Lossless, 0, 4, &telem, true);
    CHECK(!telem.active && telem.total == 0 && bypass.chunks.size() == 1);
    CHECK(enc.plain_encode_calls == 1 && enc.slice_cache_.stats().entry_count == entries_before);

    // 6. F10: alternating mixed [miss0, hit1, miss2, hit3] batch verifies compaction order & scatter offsets (host + dst_dev).
    {
        using b70::minicpmo_vision::MixedBatchEncoder;
        using b70::minicpmo_vision::IMAGE_SIZE;
        using b70::minicpmo_vision::PATCH;
        MixedBatchEncoder me;
        const int MW = 896, MH = 896;  // 2x2 = 4 refined slices + 1 overview = 5 chunks
        const auto plan = b70::minicpmo_vision::plan_slices(MW, MH, IMAGE_SIZE, PATCH, 4);
        CHECK(plan.slices.size() == 4);
        // Frame 1 seeds tags [10 (ov), 11, 12, 13, 14]
        std::vector<uint8_t> rgb1(size_t(MW) * size_t(MH) * 3, 0);
        rgb1[0] = 10; rgb1[1] = 11; rgb1[2] = 12; rgb1[3] = 13; rgb1[4] = 14;
        b70::MiniCpmOSliceCacheTelemetry t_seed{};
        auto r1 = me.encode_rgb_cached(rgb1.data(), MW, MH, nullptr, 0, false, PrecisionMode::Lossless, 77, 4, &t_seed, true);
        CHECK(r1.chunks.size() == 5 && t_seed.hits == 0 && t_seed.misses == 5);
        me.compacted_pix_tags.clear();

        // Frame 2 alternates [miss0=21, hit1=12, miss2=23, hit3=14] with ov hit=10!
        std::vector<uint8_t> rgb2(size_t(MW) * size_t(MH) * 3, 0);
        rgb2[0] = 10; rgb2[1] = 21; rgb2[2] = 12; rgb2[3] = 23; rgb2[4] = 14;
        const float expect_tags[5] = {10.0f, 21.0f, 12.0f, 23.0f, 14.0f};
        b70::MiniCpmOSliceCacheTelemetry t_h{};
        auto r_host = me.encode_rgb_cached(rgb2.data(), MW, MH, nullptr, 0, false, PrecisionMode::Lossless, 77, 4, &t_h, true);
        CHECK(t_h.hits == 3 && t_h.misses == 2 && t_h.total == 5);
        CHECK(me.compacted_pix_tags.size() == 2 && me.compacted_pix_tags[0] == 21.0f && me.compacted_pix_tags[1] == 23.0f);
        for (size_t i = 0; i < 5; ++i) {
            CHECK(r_host.chunks[i].embd.size() > 0);
            for (size_t k = 0; k < r_host.chunks[i].embd.size(); ++k)
                CHECK(r_host.chunks[i].embd[k] == expect_tags[i] * 100.0f + float(k % 7));
        }

        // Frame 3 repeats alternating [miss0=31, hit1=12, miss2=33, hit3=14] directly into dst_dev!
        std::vector<uint8_t> rgb3(size_t(MW) * size_t(MH) * 3, 0);
        rgb3[0] = 10; rgb3[1] = 31; rgb3[2] = 12; rgb3[3] = 33; rgb3[4] = 14;
        const float expect_dev_tags[5] = {10.0f, 31.0f, 12.0f, 33.0f, 14.0f};
        size_t total_out = 0;
        for (const auto& c : r_host.chunks) total_out += c.embd.size();
        std::vector<float> dev_dst(total_out, -999.0f);
        me.compacted_pix_tags.clear();
        b70::MiniCpmOSliceCacheTelemetry t_d{};
        auto r_dev = me.encode_rgb_cached(rgb3.data(), MW, MH, dev_dst.data(), dev_dst.size(), false, PrecisionMode::Lossless, 77, 4, &t_d, true);
        CHECK(t_d.hits == 3 && t_d.misses == 2 && t_d.total == 5);
        CHECK(me.compacted_pix_tags.size() == 2 && me.compacted_pix_tags[0] == 31.0f && me.compacted_pix_tags[1] == 33.0f);
        size_t off = 0;
        for (size_t i = 0; i < 5; ++i) {
            const size_t n = r_host.chunks[i].embd.size();
            CHECK(r_dev.chunks[i].embd.empty());
            for (size_t k = 0; k < n; ++k)
                CHECK(dev_dst[off + k] == expect_dev_tags[i] * 100.0f + float(k % 7));
            off += n;
        }
    }

    std::printf("OK checks=%d\n", g_checks);
    return 0;
}
"""


class TestEncodeRgbCachedFiniteHitF6(unittest.TestCase):
    def _probe_code(self, source: str) -> str:
        clean = strip_comments(source)
        erc = extract_block(clean, r"EncodedImage encode_rgb_cached\(", "encode_rgb_cached")
        return F6_FINITE_HIT_PROBE.replace("@ENCODE_RGB_CACHED@", erc)

    def test_finite_cache_hit_compiled_probe(self) -> None:
        code = self._probe_code(VISION_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            assert_probe_ok(self, code, Path(td), "erc_finite", FULL_INC)

    def test_mutation_missing_cache_hit_finite_check(self) -> None:
        raw = VISION_PATH.read_text(encoding="utf-8")
        old = "if (hit && check_finite) require_finite(found.embd);"
        self.assertEqual(raw.count(old), 1)
        code = self._probe_code(raw.replace(old, "(void)0;"))
        with tempfile.TemporaryDirectory() as td:
            comp, run = compile_and_run(code, Path(td), "mut_erc_finite", FULL_INC)
            self.assertEqual(comp.returncode, 0, f"mutation should compile cleanly:\n{comp.stderr}")
            self.assertIsNotNone(run)
            assert run is not None
            self.assertNotEqual(run.returncode, 0, "probe must fail when non-finite cached hit rows are accepted")


GRAPH_PICTURE_PROBE = r"""
#include <chrono>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "models/qwen35_tap.hpp"
#include "minicpmo_slice_cache.hpp"

static int g_checks = 0;
#define CHECK(cond) do { ++g_checks; if (!(cond)) { std::fprintf(stderr, "CHECK failed line %d: %s\n", __LINE__, #cond); std::exit(1); } } while (0)

static bool g_mock_fast_fp16 = false;
namespace b70 {
inline bool vit_fast_fp16_enabled() noexcept { return g_mock_fast_fp16; }
}
@DISPATCH_PRELUDE@

namespace minicpmo_vision {
inline constexpr int MAX_IMAGE_SIDE = 4096;
inline int validate_max_slice_nums(int m) { return (m >= 1 && m <= 9) ? m : 9; }
struct EncodedChunk { int nx=0, ny=0, grid_x=0, grid_y=0, n_tokens=0; bool is_slice=false; std::vector<float> embd; };
struct EncodedImage { int grid_x=0, grid_y=0; std::vector<EncodedChunk> chunks; };
struct PlannedLayout { int total_tokens = 0; };
}

namespace q35_vision {
static uint8_t g_rgb_fill = 7;
inline std::vector<uint8_t> read_rgb(const std::string&, size_t n, int, int, int, int,
                                    std::vector<uint8_t>& raw, double* tms) {
    raw.assign(n, g_rgb_fill);
    if (tms) *tms += 0.01;
    return raw;
}
}

struct Cfg { int n_embd = 4; };

struct Pic {
    int max_slice_nums = 9;
    std::vector<uint8_t> raw_content;
    uint64_t projector_id = 0;
    std::vector<float> rows;
    std::vector<int> chunk_counts;
    int count = 0;
    int first_id = 1000;
    float* d_rows = nullptr;
    int canvas_spec = 0;
    uint64_t used = 0;
};

struct MockEncoder {
    int encode_rgb_calls = 0;
    int encode_rgb_to_device_calls = 0;
    int encode_rgb_cached_calls = 0;
    int last_cached_session = -1;
    int last_cached_max_slices = -1;
    int last_pmode = -1;
    bool pollute_telem_on_uncached = false;
    minicpmo_vision::EncodedImage next_image;
    b70::MiniCpmOSliceCacheTelemetry next_telem{2, 1, 3, 0.5, true};

    void maybe_pollute() {
        if (pollute_telem_on_uncached) {
            if (auto* t = b70::minicpmo_vision_active_slice_cache_telemetry())
                *t = b70::MiniCpmOSliceCacheTelemetry{4, 1, 5, 2.5, true};
        }
    }
    minicpmo_vision::PlannedLayout plan_rgb_layout(int, int, int) { return {int(next_image.chunks.size()) * 4}; }
    minicpmo_vision::EncodedImage encode_rgb(const uint8_t*, int, int, bool, bool, int) {
        ++encode_rgb_calls; maybe_pollute(); return next_image;
    }
    minicpmo_vision::EncodedImage encode_rgb_to_device(const uint8_t*, int, int, float*, size_t, bool, bool, int) {
        ++encode_rgb_to_device_calls; maybe_pollute(); return next_image;
    }
    minicpmo_vision::EncodedImage encode_rgb_cached(const uint8_t*, int, int, float*, size_t, bool,
                                                   ::b70::minicpmo_slice_cache::PrecisionMode pmode,
                                                   uint64_t session_id, int max_slices,
                                                   b70::MiniCpmOSliceCacheTelemetry* telem, bool) {
        ++encode_rgb_cached_calls;
        last_cached_session = int(session_id);
        last_cached_max_slices = max_slices;
        last_pmode = int(pmode);
        if (telem) *telem = next_telem;
        return next_image;
    }
};

static bool has_no_slice_tokens(const std::string& s) {
    return s.find("slice_hits=") == std::string::npos &&
           s.find("slice_misses=") == std::string::npos &&
           s.find("slice_total=") == std::string::npos &&
           s.find("slice_cache_ms=") == std::string::npos;
}

struct MockGraph {
    Cfg cfg{};
    int tp = 1;
    static constexpr uint32_t picture_span = 1u << 20;
    static constexpr int kMiniCpmOVisionId = 7;
    QualityMode quality_mode = QualityMode::Lossless;
    float* picture_slab_ = nullptr;
    uint64_t picture_clock_ = 1;
    std::map<uint32_t, Pic> pics_;
    std::unique_ptr<MockEncoder> minicpmo_vision_ = std::make_unique<MockEncoder>();

    @MINICPMO_PRECISION_MODE@
    @MINICPMO_IDENTITY@
    static int canvas_spec_of(const minicpmo_vision::EncodedImage&) { return 0; }
    float* plan_picture_rows(size_t, std::vector<Pic*>&) { return nullptr; }
    void demote_slab_pictures(std::vector<Pic*>&) {}
    void trim_picture_host_cache() {}

    Pic& store_host_rows(uint32_t k, Pic pic, bool) { pics_[k] = std::move(pic); return pics_[k]; }
    Pic& publish_slab_rows(uint32_t k, Pic pic) { pics_[k] = std::move(pic); return pics_[k]; }
    Pic& refresh_slab_rows(Pic& existing, Pic pic) { existing = std::move(pic); return existing; }

    const Pic* find_host_rows(uint32_t ukey, const Pic& want, bool) {
        auto it = pics_.find(ukey);
        if (it == pics_.end()) return nullptr;
        if (it->second.raw_content != want.raw_content) throw std::invalid_argument("image-id-collision");
        if (it->second.max_slice_nums != want.max_slice_nums) throw std::invalid_argument("image-id-collision max_slices");
        if (it->second.projector_id != want.projector_id) return nullptr;
        it->second.used = ++picture_clock_;
        return &it->second;
    }

    @ADD_MINICPMO_PICTURE@
};

static void init_image(MockGraph& g) {
    minicpmo_vision::EncodedImage img;
    const int toks[3] = {2, 2, 4};
    for (int i = 0; i < 3; ++i) {
        minicpmo_vision::EncodedChunk c;
        c.n_tokens = toks[i];
        c.is_slice = (i > 0);
        c.embd.assign(size_t(toks[i]) * 4, 0.25f);
        img.chunks.push_back(c);
    }
    g.minicpmo_vision_->next_image = img;
}

int main() {
    MockGraph g;
    init_image(g);
    auto& enc = *g.minicpmo_vision_;

    // 1. Default (no scope): untouched uncached encode_rgb path, NO slice_hits= tokens on @@IMG.
    {
        std::string reply;
        g.add_minicpmo_picture(1, 64, 64, "a.rgb", reply);
        CHECK(enc.encode_rgb_calls == 1);
        CHECK(enc.encode_rgb_cached_calls == 0);
        CHECK(enc.encode_rgb_to_device_calls == 0);
        CHECK(reply.rfind("@@IMG 1 8 1000 ", 0) == 0);
        CHECK(reply.find(" chunks=2,2,4") != std::string::npos);
        CHECK(has_no_slice_tokens(reply));
    }

    // 2. Explicit slice_cache=0 scope: still untouched uncached path (even with session_id set to 0 by engine).
    {
        std::string reply;
        {
            b70::ScopedMiniCpmOVisionRequest scope(9, nullptr, false, 0, nullptr);
            g.add_minicpmo_picture(2, 64, 64, "b.rgb", reply);
        }
        CHECK(enc.encode_rgb_calls == 2);
        CHECK(enc.encode_rgb_cached_calls == 0);
        CHECK(has_no_slice_tokens(reply));
    }

    // 3. slice_cache=1 with active telemetry and total > 0: encode_rgb_cached used, all 4 tokens emitted.
    {
        std::string reply;
        b70::MiniCpmOSliceCacheTelemetry telem{};
        enc.next_telem = b70::MiniCpmOSliceCacheTelemetry{5, 2, 7, 1.25, true};
        {
            b70::ScopedMiniCpmOVisionRequest scope(4, nullptr, true, 1, &telem);
            g.add_minicpmo_picture(3, 64, 64, "c.rgb", reply);
        }
        CHECK(enc.encode_rgb_cached_calls == 1);
        CHECK(enc.last_cached_session == 1);
        CHECK(enc.last_cached_max_slices == 4);
        CHECK(telem.hits == 5 && telem.misses == 2 && telem.total == 7 && telem.active);
        CHECK(reply.find(" slice_hits=5 slice_misses=2 slice_total=7 slice_cache_ms=1.2500") != std::string::npos);

        // Whole-picture host-cache hit on repeat of same key & pixels with slice_cache=1:
        // cached == true never fabricates slice_hits=; emits @@IMG ... cached chunks=... WITHOUT any slice tokens,
        // even when the caller hands in stale pre-populated telemetry.
        const int cached_calls_before = enc.encode_rgb_cached_calls;
        telem = b70::MiniCpmOSliceCacheTelemetry{99, 99, 99, 9.5, true};
        {
            b70::ScopedMiniCpmOVisionRequest scope(4, nullptr, true, 1, &telem);
            g.add_minicpmo_picture(3, 64, 64, "c.rgb", reply);
        }
        CHECK(enc.encode_rgb_cached_calls == cached_calls_before);
        CHECK(reply.rfind("@@IMG 3 8 1000 ", 0) == 0);
        CHECK(reply.find(" cached chunks=2,2,4") != std::string::npos);
        CHECK(reply.find("slice_hits=") == std::string::npos);
        CHECK(has_no_slice_tokens(reply));
        CHECK(!telem.active && telem.total == 0);
    }

    // 4. slice_cache=1 but telemetry.active == false -> NO slice tokens.
    {
        std::string reply;
        enc.next_telem = b70::MiniCpmOSliceCacheTelemetry{0, 0, 0, 0.0, false};
        b70::MiniCpmOSliceCacheTelemetry telem{};
        {
            b70::ScopedMiniCpmOVisionRequest scope(9, nullptr, true, 1, &telem);
            g.add_minicpmo_picture(4, 64, 64, "d.rgb", reply);
        }
        CHECK(enc.encode_rgb_cached_calls == 2);
        CHECK(has_no_slice_tokens(reply));
    }

    // 5. slice_cache=1 with active == true but total == 0 -> NO slice tokens.
    {
        std::string reply;
        enc.next_telem = b70::MiniCpmOSliceCacheTelemetry{0, 0, 0, 0.0, true};
        b70::MiniCpmOSliceCacheTelemetry telem{};
        {
            b70::ScopedMiniCpmOVisionRequest scope(9, nullptr, true, 1, &telem);
            g.add_minicpmo_picture(5, 64, 64, "e.rgb", reply);
        }
        CHECK(has_no_slice_tokens(reply));
    }

    // 6. Whole-picture host-cache hit with slice_cache=0 -> NO slice tokens.
    {
        std::string reply;
        q35_vision::g_rgb_fill = 9;  // distinct pixels for fresh keys
        g.add_minicpmo_picture(6, 64, 64, "f.rgb", reply);
        CHECK(reply.find(" cached") == std::string::npos);
        g.add_minicpmo_picture(6, 64, 64, "f.rgb", reply);
        CHECK(reply.find(" cached") != std::string::npos);
        CHECK(has_no_slice_tokens(reply));
    }

    // 7. F7: stale *sc_telem is cleared on entry when use_slice_cache == false, and @@IMG telemetry requires use_slice_cache &&.
    {
        std::string reply;
        const int cached_before = enc.encode_rgb_cached_calls;
        const int plain_before = enc.encode_rgb_calls;

        // 7a. slice_cache flag false with non-null caller telemetry pre-filled with active counters.
        b70::MiniCpmOSliceCacheTelemetry stale{8, 2, 10, 3.25, true};
        {
            b70::ScopedMiniCpmOVisionRequest scope(9, nullptr, false, 0, &stale);
            g.add_minicpmo_picture(11, 64, 64, "j.rgb", reply);
        }
        CHECK(stale.hits == 0 && stale.misses == 0 && stale.total == 0 && stale.cache_ms == 0.0 && !stale.active);
        CHECK(reply.find(" chunks=2,2,4") != std::string::npos && has_no_slice_tokens(reply));

        // 7b. slice_cache flag true but session_id == 0 -> use_slice_cache == false (fail-closed): uncached encode, stale cleared.
        stale = b70::MiniCpmOSliceCacheTelemetry{8, 2, 10, 3.25, true};
        {
            b70::ScopedMiniCpmOVisionRequest scope(9, nullptr, true, 0, &stale);
            g.add_minicpmo_picture(12, 64, 64, "k.rgb", reply);
        }
        CHECK(stale.total == 0 && !stale.active);
        CHECK(enc.encode_rgb_cached_calls == cached_before);
        CHECK(enc.encode_rgb_calls == plain_before + 2);
        CHECK(has_no_slice_tokens(reply));

        // 7c. Even if uncached encode re-populates *sc_telem to active && total > 0, use_slice_cache == false must suppress it.
        b70::MiniCpmOSliceCacheTelemetry dirty{};
        enc.pollute_telem_on_uncached = true;
        {
            b70::ScopedMiniCpmOVisionRequest scope(9, nullptr, false, 0, &dirty);
            g.add_minicpmo_picture(13, 64, 64, "l.rgb", reply);
        }
        enc.pollute_telem_on_uncached = false;
        CHECK(dirty.active && dirty.total == 5);  // telemetry really became active+non-zero during call
        CHECK(has_no_slice_tokens(reply));
    }

    // 8. F3: whole-picture projector_id carries quality mode -> switching quality mode bypasses whole-picture host cache
    //    and passes the new PrecisionMode to encode_rgb_cached.
    {
        std::string reply;
        q35_vision::g_rgb_fill = 21;
        enc.next_telem = b70::MiniCpmOSliceCacheTelemetry{1, 2, 3, 0.75, true};
        b70::MiniCpmOSliceCacheTelemetry telem{};
        g.quality_mode = QualityMode::Lossless;
        {
            b70::ScopedMiniCpmOVisionRequest scope(4, nullptr, true, 1, &telem);
            g.add_minicpmo_picture(21, 64, 64, "m.rgb", reply);
        }
        CHECK(enc.last_pmode == int(b70::minicpmo_slice_cache::PrecisionMode::Lossless));
        const int after_lossless = enc.encode_rgb_cached_calls;
        {
            b70::ScopedMiniCpmOVisionRequest scope(4, nullptr, true, 1, &telem);
            g.add_minicpmo_picture(21, 64, 64, "m.rgb", reply);
        }
        CHECK(enc.encode_rgb_cached_calls == after_lossless && reply.find(" cached") != std::string::npos);
        CHECK(has_no_slice_tokens(reply));  // whole-picture hit never fabricates slice_hits=

        g.quality_mode = QualityMode::Speed;
        {
            b70::ScopedMiniCpmOVisionRequest scope(4, nullptr, true, 1, &telem);
            g.add_minicpmo_picture(21, 64, 64, "m.rgb", reply);
        }
        CHECK(enc.encode_rgb_cached_calls == after_lossless + 1);
        CHECK(enc.last_pmode == int(b70::minicpmo_slice_cache::PrecisionMode::Speed));
        CHECK(reply.find(" cached") == std::string::npos);
        CHECK(reply.find(" slice_hits=1 slice_misses=2 slice_total=3") != std::string::npos);
        g.quality_mode = QualityMode::Lossless;
    }

    std::printf("OK checks=%d\n", g_checks);
    return 0;
}
"""


def dispatch_prelude() -> str:
    d_clean = strip_comments(DISPATCH_H_PATH.read_text(encoding="utf-8"))
    qm = re.search(r"enum class QualityMode[^\{]*\{[^}]*\};", d_clean)
    tag = re.search(r"inline constexpr uint64_t kVitFastFp16IdentityTag = [^;]+;", d_clean)
    if not qm or not tag:
        raise AssertionError("QualityMode or kVitFastFp16IdentityTag not found in dispatch_m.hpp")
    fn = extract_block(d_clean, r"inline constexpr uint64_t vit_fast_fp16_identity\(uint64_t base\) noexcept")
    return f"{qm.group(0)}\nnamespace b70 {{\n{tag.group(0)}\n{fn}\n}}\n"


class TestGraphSliceCacheWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.graph_clean = strip_comments(GRAPH_PATH.read_text(encoding="utf-8"))

    def _picture_probe_code(self, graph_src: str) -> str:
        clean = strip_comments(graph_src)
        amp = extract_block(clean, r"void add_minicpmo_picture\(", "add_minicpmo_picture")
        pmode = extract_block(
            clean, r"static ::b70::minicpmo_slice_cache::PrecisionMode minicpmo_precision_mode\(QualityMode qm\) noexcept")
        ident = extract_block(clean, r"static constexpr uint64_t minicpmo_identity\(")
        return (GRAPH_PICTURE_PROBE
                .replace("@DISPATCH_PRELUDE@", dispatch_prelude())
                .replace("@MINICPMO_PRECISION_MODE@", pmode)
                .replace("@MINICPMO_IDENTITY@", ident)
                .replace("@ADD_MINICPMO_PICTURE@", amp))

    def test_graph_source_contracts(self) -> None:
        clean = self.graph_clean
        # F1 v2 wiring: constructor records shard metadata + tensor directory; attach hashes shards and hands digest to encoder.
        self.assertNotIn("model_identity_sha256", clean)
        self.assertIn("record_model_weights(gguf);", clean)
        self.assertLess(clean.index("record_model_weights(gguf);"), clean.index("void attach_minicpmo_vision("))
        rec = extract_block(clean, r"void record_model_weights\(const GGUFFile& gguf\)", "record_model_weights")
        self.assertIn("hash_tensor_directory(dir, gguf);", norm_ws(rec))
        self.assertIn("model_weight_shards_.push_back(", norm_ws(rec))

        attach = extract_block(clean, r"void attach_minicpmo_vision\(", "attach_minicpmo_vision")
        self.assertIn("ensure_model_weights_digest();", norm_ws(attach))
        self.assertIn("encoder->set_model_weights_sha256(model_weights_sha256_);", attach)
        self.assertLess(attach.index("ensure_model_weights_digest();"),
                        attach.index("encoder->set_model_weights_sha256(model_weights_sha256_);"))
        self.assertLess(attach.index("encoder->set_model_weights_sha256(model_weights_sha256_);"),
                        attach.index("minicpmo_vision_ = std::move(encoder);"))

        resets = list(re.finditer(r"void reset\(\) override", clean))
        self.assertEqual(len(resets), 1, "expected exactly one Qwen35Graph reset() override")
        reset_block = extract_block(clean, r"void reset\(\) override", "reset()")
        self.assertNotIn("slice_cache", reset_block)
        self.assertNotIn("clear_slice_cache", reset_block)
        self.assertNotIn("minicpmo_vision_", reset_block)
        self.assertNotIn("active_slice_cache_session_id_", reset_block)

        amp = extract_block(clean, r"void add_minicpmo_picture\(", "add_minicpmo_picture")
        an = norm_ws(amp)
        self.assertIn("const bool use_slice_cache = ::b70::minicpmo_vision_active_slice_cache() && sc_session != 0;", an)
        # F7: stale *sc_telem cleared on entry before any encode path.
        self.assertIn("if (sc_telem) *sc_telem = {};", an)
        self.assertLess(an.index("if (sc_telem) *sc_telem = {};"), an.index("minicpmo_vision_->encode_rgb_cached("))
        # Order assertions on the uncached-by-default ternary branches.
        i_cached = an.index("minicpmo_vision_->encode_rgb_cached(")
        i_todev = an.index("minicpmo_vision_->encode_rgb_to_device(", an.index("const auto enc = use_slice_cache"))
        i_enc = an.index("minicpmo_vision_->encode_rgb(", an.index("const auto enc = use_slice_cache"))
        self.assertLess(i_cached, i_todev)
        self.assertLess(i_todev, i_enc)

        # F3: projector identity and slice cache keys include precision mode derived from quality_mode.
        self.assertIn("pic.projector_id = minicpmo_identity(kMiniCpmOVisionId, fast, pmode);", an)
        self.assertIn("pmode, sc_session, eff_max_slices, sc_telem, false", an)

        # Telemetry gate: ONLY use_slice_cache && active && total > 0 emits all four slice_ fields.
        gate = "if (use_slice_cache && sc_telem && sc_telem->active && sc_telem->total > 0) {"
        self.assertIn(gate, an)
        self.assertIn('" slice_hits=%d slice_misses=%d slice_total=%d slice_cache_ms=%.4f"', an)
        self.assertLess(an.index(gate),
                        an.index('" slice_hits=%d slice_misses=%d slice_total=%d slice_cache_ms=%.4f"'))

        # F3: require_row_mode checks quality_mode for MiniCPM-o pictures.
        rrm = extract_block(clean, r"void require_row_mode\(uint32_t key, bool is_audio\) const", "require_row_mode")
        self.assertIn("minicpmo_identity(kMiniCpmOVisionId, fast, minicpmo_precision_mode(quality_mode))", norm_ws(rrm))

    def test_add_minicpmo_picture_compiled_probe(self) -> None:
        code = self._picture_probe_code(GRAPH_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            assert_probe_ok(self, code, Path(td), "graph_pic", FULL_INC)

    def _assert_graph_mutation_fails(self, old: str, new: str, tag: str, msg: str) -> None:
        raw = GRAPH_PATH.read_text(encoding="utf-8")
        self.assertEqual(raw.count(old), 1, f"expected 1 occurrence of {old!r}, got {raw.count(old)}")
        code = self._picture_probe_code(raw.replace(old, new))
        with tempfile.TemporaryDirectory() as td:
            comp, run = compile_and_run(code, Path(td), tag, FULL_INC)
            self.assertEqual(comp.returncode, 0, f"mutation should compile cleanly:\n{comp.stderr}")
            self.assertIsNotNone(run)
            assert run is not None
            self.assertNotEqual(run.returncode, 0, msg)

    def test_mutation_telemetry_emitted_without_active_total_gate(self) -> None:
        self._assert_graph_mutation_fails(
            "if (use_slice_cache && sc_telem && sc_telem->active && sc_telem->total > 0) {",
            "if (sc_telem) {",
            "mut_graph_gate",
            "graph probe must fail when inactive/zero-total telemetry emits slice_hits=",
        )

    def test_mutation_telemetry_gate_omits_use_slice_cache(self) -> None:
        self._assert_graph_mutation_fails(
            "if (use_slice_cache && sc_telem && sc_telem->active && sc_telem->total > 0) {",
            "if (sc_telem && sc_telem->active && sc_telem->total > 0) {",
            "mut_graph_use_sc",
            "F7: probe must fail when @@IMG telemetry gate omits use_slice_cache",
        )

    def test_mutation_stale_telemetry_not_cleared_on_entry(self) -> None:
        self._assert_graph_mutation_fails(
            "if (sc_telem) *sc_telem = {};",
            "(void)sc_telem;",
            "mut_graph_no_telem_clear",
            "F7: probe must fail when stale *sc_telem is not cleared on entry",
        )

    def test_mutation_projector_identity_ignores_quality_mode(self) -> None:
        self._assert_graph_mutation_fails(
            "pic.projector_id = minicpmo_identity(kMiniCpmOVisionId, fast, pmode);",
            "pic.projector_id = minicpmo_identity(kMiniCpmOVisionId, fast);",
            "mut_graph_ident_no_qm",
            "F3: probe must fail when picture rows omit quality-mode identity",
        )


F1_WEIGHTS_PROBE = r"""
#include "minicpmo_slice_cache.hpp"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

static int g_checks = 0;
#define CHECK(cond) do { ++g_checks; if (!(cond)) { std::fprintf(stderr, "CHECK failed line %d: %s\n", __LINE__, #cond); std::exit(1); } } while (0)

namespace b70 {

struct MockTensor {
    uint32_t n_dims = 2;
    uint64_t ne[4] = {16, 16, 1, 1};
    uint32_t type = 0;
    uint64_t offset = 0;
    size_t nbytes = 1024;
    const uint8_t* host_ptr = nullptr;
    const MappedFile* file_ptr = nullptr;
};

struct MockGGUF {
    MappedFile file;
    std::vector<std::unique_ptr<MappedFile>> extra_files;
    std::map<std::string, MockTensor> tensors;
    explicit MockGGUF(const std::string& p0) : file(p0) {
        MockTensor t0;
        t0.file_ptr = &file;
        t0.host_ptr = file.data;
        tensors.emplace("weight.a", t0);
    }
    MockGGUF(const MockGGUF&) = delete;
    MockGGUF& operator=(const MockGGUF&) = delete;
};

struct WeightDigestState {
    @FILE_IDENTITY_STRUCT@
    @WEIGHT_SHARD_STRUCT@
    std::vector<WeightShard> model_weight_shards_;
    ::b70::pckpt::Digest model_tensor_dir_sha256_{};
    ::b70::minicpmo_slice_cache::Digest model_weights_sha256_{};
    bool model_weights_digest_ready_ = false;

    @STAT_MAPPED_FILE@
    @HASH_WEIGHT_SHARDS@
    @RECORD_MODEL_WEIGHTS@
    @ENSURE_MODEL_WEIGHTS_DIGEST@
};

}  // namespace b70

using b70::MappedFile;
using b70::MockGGUF;
using b70::MockTensor;
using b70::WeightDigestState;

static void write_file(const std::string& p, size_t size, uint8_t seed) {
    std::vector<uint8_t> data(size);
    for (size_t i = 0; i < size; ++i) data[i] = uint8_t((i * 131u + seed) & 0xffu);
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
    f.close();
    if (!f) { std::fprintf(stderr, "write failed: %s\n", p.c_str()); std::exit(2); }
}

static void flip_byte(const std::string& p, size_t off) {
    std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
    f.seekg(std::streamoff(off));
    char c = 0;
    f.read(&c, 1);
    c = char(c ^ 0x5a);
    f.seekp(std::streamoff(off));
    f.write(&c, 1);
    f.close();
    if (!f) { std::fprintf(stderr, "flip failed\n"); std::exit(2); }
}

static WeightDigestState fresh_digest_paths(const std::string& p0, const std::string& p1, const std::string& p2) {
    MockGGUF g(p0);
    g.extra_files.push_back(std::make_unique<MappedFile>(p1));
    g.extra_files.push_back(std::make_unique<MappedFile>(p2));
    MockTensor t1;
    t1.file_ptr = g.extra_files[0].get();
    t1.host_ptr = g.extra_files[0]->data;
    t1.offset = 2048;
    g.tensors.emplace("weight.b", t1);
    WeightDigestState s;
    s.record_model_weights(g);
    s.ensure_model_weights_digest();
    return s;
}

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    if (argc != 2) { std::fprintf(stderr, "expected managed temp dir argv[1]\n"); return 2; }
    const fs::path dir(argv[1]);
    const std::string p0 = (dir / "m-00001.gguf").string();
    const std::string p1 = (dir / "m-00002.gguf").string();
    const std::string p2 = (dir / "m-00003.gguf").string();
    write_file(p0, 8192, 3);
    write_file(p1, 12288, 17);
    write_file(p2, 8192, 29);

    MockGGUF g(p0);
    g.extra_files.push_back(std::make_unique<MappedFile>(p1));
    g.extra_files.push_back(std::make_unique<MappedFile>(p2));
    MockTensor t1;
    t1.file_ptr = g.extra_files[0].get();
    t1.host_ptr = g.extra_files[0]->data;
    t1.offset = 2048;
    g.tensors.emplace("weight.b", t1);

    // 1. Primary + 2 extra shards recorded in order; lazy digest computed once and memoized.
    WeightDigestState s0;
    s0.record_model_weights(g);
    CHECK(!s0.model_weights_digest_ready_);
    CHECK(s0.model_weight_shards_.size() == 3);
    CHECK(s0.model_weight_shards_[0].path == p0 && s0.model_weight_shards_[1].path == p1 && s0.model_weight_shards_[2].path == p2);
    CHECK(s0.model_weight_shards_[1].id.size == 12288);
    s0.ensure_model_weights_digest();
    CHECK(s0.model_weights_digest_ready_);
    const auto d_base = s0.model_weights_sha256_;
    const auto dir_base = s0.model_tensor_dir_sha256_;
    s0.ensure_model_weights_digest();
    CHECK(s0.model_weights_sha256_ == d_base);

    WeightDigestState s_same = fresh_digest_paths(p0, p1, p2);
    CHECK(s_same.model_weights_sha256_ == d_base);

    // 2. F1: interior-byte mutation in EVERY shard position (first/middle/last shard, mid-page, not head/tail) changes digest.
    //    Restoring the byte restores the exact original digest (content-only hash, not mtime/size).
    struct MutPoint { const std::string* path; size_t off; };
    const MutPoint points[3] = {{&p0, 4096 + 123}, {&p1, 4096 + 77}, {&p2, 4096 + 900}};
    for (const auto& mp : points) {
        flip_byte(*mp.path, mp.off);
        WeightDigestState sm = fresh_digest_paths(p0, p1, p2);
        CHECK(sm.model_weights_sha256_ != d_base);
        CHECK(sm.model_tensor_dir_sha256_ == dir_base);  // tensor directory unchanged: shard bytes alone drove change
        flip_byte(*mp.path, mp.off);  // restore byte
        WeightDigestState sr = fresh_digest_paths(p0, p1, p2);
        CHECK(sr.model_weights_sha256_ == d_base);
    }

    // 3. Multi-shard order and shard count are bound into the digest.
    {
        WeightDigestState so;
        so.record_model_weights(g);
        std::swap(so.model_weight_shards_[1], so.model_weight_shards_[2]);
        so.ensure_model_weights_digest();
        CHECK(so.model_weights_sha256_ != d_base);

        WeightDigestState sc;
        sc.record_model_weights(g);
        sc.model_weight_shards_.pop_back();
        sc.ensure_model_weights_digest();
        CHECK(sc.model_weights_sha256_ != d_base);
    }

    // 4. F1: file resized AFTER record_model_weights -> ensure_model_weights_digest throws and stays not-ready.
    {
        WeightDigestState s_res;
        s_res.record_model_weights(g);
        fs::resize_file(p2, 8192 + 16);
        bool threw = false;
        try {
            s_res.ensure_model_weights_digest();
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("changed after it was loaded") != std::string::npos;
        }
        CHECK(threw);
        CHECK(!s_res.model_weights_digest_ready_);
        fs::resize_file(p2, 8192);
        CHECK(fresh_digest_paths(p0, p1, p2).model_weights_sha256_ == d_base);
    }

    // 5. F1: same-size unlink+rename replacement AFTER record_model_weights -> throws and stays not-ready.
    {
        const std::string p2_bak = (dir / "m-00003.bak").string();
        const std::string p2_alt = (dir / "m-00003.alt").string();
        fs::copy_file(p2, p2_bak, fs::copy_options::overwrite_existing);
        write_file(p2_alt, 8192, 99);
        WeightDigestState s_rep;
        s_rep.record_model_weights(g);
        fs::rename(p2_alt, p2);
        bool threw = false;
        try {
            s_rep.ensure_model_weights_digest();
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("changed after it was loaded") != std::string::npos;
        }
        CHECK(threw);
        CHECK(!s_rep.model_weights_digest_ready_);
        fs::rename(p2_bak, p2);
        CHECK(fresh_digest_paths(p0, p1, p2).model_weights_sha256_ == d_base);
    }

    // 6. F1: same-size in-place byte flip AFTER record_model_weights -> throws naming p1 and stays not-ready.
    {
        MockGGUF g_inp(p0);
        g_inp.extra_files.push_back(std::make_unique<MappedFile>(p1));
        g_inp.extra_files.push_back(std::make_unique<MappedFile>(p2));
        WeightDigestState s_inp;
        s_inp.record_model_weights(g_inp);
        flip_byte(p1, 4096 + 33);
        bool threw = false;
        try {
            s_inp.ensure_model_weights_digest();
        } catch (const std::runtime_error& e) {
            const std::string msg = e.what();
            threw = msg.find("changed after it was loaded") != std::string::npos &&
                    msg.find(p1) != std::string::npos;
        }
        CHECK(threw);
        CHECK(!s_inp.model_weights_digest_ready_);
        flip_byte(p1, 4096 + 33);
        CHECK(fresh_digest_paths(p0, p1, p2).model_weights_sha256_ == d_base);
    }

    // 7. F1: null extra_files shard is rejected by weights_shard_totals().
    {
        MockGGUF g_null(p0);
        g_null.extra_files.push_back(nullptr);
        WeightDigestState s_null;
        bool threw = false;
        try {
            s_null.record_model_weights(g_null);
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("invalid model weight shards") != std::string::npos;
        }
        CHECK(threw);
    }

    // 8. F1: shard missing after record_model_weights -> throws instead of hashing a partial model.
    {
        WeightDigestState s_miss;
        s_miss.record_model_weights(g);
        fs::remove(p1);
        bool threw = false;
        try {
            s_miss.ensure_model_weights_digest();
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(!s_miss.model_weights_digest_ready_);
    }

    std::printf("OK checks=%d\n", g_checks);
    return 0;
}
"""


class TestModelWeightsDigestF1(unittest.TestCase):
    def _probe_code(self, graph_src: str) -> str:
        clean = strip_comments(graph_src)
        fi = re.search(r"struct FileIdentity \{[^}]*\};", clean)
        self.assertIsNotNone(fi)
        assert fi is not None
        ws = re.search(r"struct WeightShard \{[^\n]*\};", clean)
        self.assertIsNotNone(ws)
        assert ws is not None
        smf = extract_block(clean, r"static bool stat_mapped_file\(", "stat_mapped_file")
        hws = "template <class WithShard>\n" + extract_block(
            clean, r"static ::b70::pckpt::Digest hash_weight_shards\(", "hash_weight_shards")
        rec = extract_block(clean, r"void record_model_weights\(const GGUFFile& gguf\)", "record_model_weights")
        rec = rec.replace("const GGUFFile& gguf", "const MockGGUF& gguf", 1)
        ens = extract_block(clean, r"void ensure_model_weights_digest\(\)", "ensure_model_weights_digest")
        return (F1_WEIGHTS_PROBE
                .replace("@FILE_IDENTITY_STRUCT@", fi.group(0))
                .replace("@WEIGHT_SHARD_STRUCT@", ws.group(0))
                .replace("@STAT_MAPPED_FILE@", smf)
                .replace("@HASH_WEIGHT_SHARDS@", hws)
                .replace("@RECORD_MODEL_WEIGHTS@", rec)
                .replace("@ENSURE_MODEL_WEIGHTS_DIGEST@", ens))

    def test_multi_shard_interior_mutation_compiled_probe(self) -> None:
        code = self._probe_code(GRAPH_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            fx_dir = Path(td) / "fx"
            fx_dir.mkdir()
            assert_probe_ok(self, code, Path(td), "weights_f1", FULL_INC, [str(fx_dir)])

    def _assert_mutation_fails(self, old: str, new: str, tag: str, msg: str) -> None:
        raw = GRAPH_PATH.read_text(encoding="utf-8")
        self.assertEqual(raw.count(old), 1, f"expected 1 occurrence of {old!r}, got {raw.count(old)}")
        code = self._probe_code(raw.replace(old, new))
        with tempfile.TemporaryDirectory() as td:
            fx_dir = Path(td) / "fx"
            fx_dir.mkdir()
            comp, run = compile_and_run(code, Path(td), tag, FULL_INC, [str(fx_dir)])
            self.assertEqual(comp.returncode, 0, f"mutation should compile cleanly:\n{comp.stderr}")
            self.assertIsNotNone(run)
            assert run is not None
            self.assertNotEqual(run.returncode, 0, msg)

    def test_mutation_only_primary_shard_hashed(self) -> None:
        self._assert_mutation_fails(
            "for (uint32_t i = 0; i < count; ++i)\n            with_shard(size_t(i),",
            "for (uint32_t i = 0; i < 1; ++i)\n            with_shard(size_t(i),",
            "mut_f1_one_shard",
            "F1: probe must fail when only shard 0 is hashed (extra shards ignored)",
        )

    def test_mutation_resized_shard_guard_removed(self) -> None:
        self._assert_mutation_fails(
            '                if (!stat_mapped_file(mf, before) || !(before == s.id))\n'
            '                    throw std::runtime_error("Qwen35Graph: the model file changed after it was loaded: " + s.path);',
            "                (void)before;",
            "mut_f1_resize_guard",
            "F1: probe must fail when shard file-identity guard is removed",
        )


F3_IDENTITY_PROBE = r"""
#include "minicpmo_slice_cache.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

static bool g_f3_fast = false;
namespace b70 {
inline bool vit_fast_fp16_enabled() noexcept { return g_f3_fast; }
}

@DISPATCH_PRELUDE@

static int g_checks = 0;
#define CHECK(cond) do { ++g_checks; if (!(cond)) { std::fprintf(stderr, "CHECK failed line %d: %s\n", __LINE__, #cond); std::exit(1); } } while (0)

struct RowModeHarness {
    QualityMode quality_mode = QualityMode::Lossless;
    struct Row { uint64_t projector_id = 0; };
    std::map<uint32_t, Row> pics_, auds_;
    std::unique_ptr<int> minicpmo_vision_ = std::make_unique<int>(1);
    std::unique_ptr<int> minicpmo_audio_;

    void require_picture_mode(uint32_t key) const { (void)pics_.at(key); }

    @K_VIS@
    @K_AUD@
    @MINICPMO_IDENTITY@
    @MINICPMO_PRECISION_MODE@
    @REQUIRE_ROW_MODE@
};

static bool expect_pic_stale(const RowModeHarness& h, uint32_t key) {
    try {
        h.require_row_mode(key, false);
    } catch (const std::invalid_argument& e) {
        return std::string(e.what()).find("picture-mode-stale") != std::string::npos;
    }
    return false;
}

static bool expect_aud_stale(const RowModeHarness& h, uint32_t key) {
    try {
        h.require_row_mode(key, true);
    } catch (const std::invalid_argument& e) {
        return std::string(e.what()).find("audio-mode-stale") != std::string::npos;
    }
    return false;
}

int main() {
    using PrecisionMode = b70::minicpmo_slice_cache::PrecisionMode;
    using QMode = QualityMode;
    const QMode qms[3] = {QMode::Lossless, QMode::Balanced, QMode::Speed};
    const PrecisionMode pms[3] = {PrecisionMode::Lossless, PrecisionMode::Balanced, PrecisionMode::Speed};

    // 1. PrecisionMode mapping is exact.
    for (int q = 0; q < 3; ++q) CHECK(RowModeHarness::minicpmo_precision_mode(qms[q]) == pms[q]);

    // 2. F3: minicpmo_identity distinguishes Lossless/Balanced/Speed even when fast_fp16 matches (and across fast flag).
    const uint64_t bases[2] = {RowModeHarness::kMiniCpmOVisionId, 0x123456789abcdef0ull};
    for (uint64_t base : bases) {
        uint64_t ids[6];
        int n = 0;
        for (int f = 0; f < 2; ++f)
            for (int q = 0; q < 3; ++q)
                ids[n++] = RowModeHarness::minicpmo_identity(base, f != 0, pms[q]);
        for (int i = 0; i < 6; ++i)
            for (int j = i + 1; j < 6; ++j)
                CHECK(ids[i] != ids[j]);
    }

    // 3. F3: require_row_mode checks quality_mode (and still fast_fp16) for MiniCPM-o picture rows.
    RowModeHarness h;
    for (int fast_i = 0; fast_i < 2; ++fast_i) {
        const bool fast = (fast_i != 0);
        g_f3_fast = fast;
        for (int q = 0; q < 3; ++q) {
            h.quality_mode = qms[q];
            h.pics_[7].projector_id = h.minicpmo_identity(h.kMiniCpmOVisionId, fast, h.minicpmo_precision_mode(qms[q]));
            h.require_row_mode(7, false);  // matching mode passes

            for (int q2 = 0; q2 < 3; ++q2) {
                if (q2 == q) continue;
                h.quality_mode = qms[q2];
                CHECK(expect_pic_stale(h, 7));  // quality_mode changed without re-register -> stale
            }
            h.quality_mode = qms[q];
            g_f3_fast = !fast;
            CHECK(expect_pic_stale(h, 7));  // fast_fp16 mismatch still stale
            g_f3_fast = fast;

            // Audio rows keep default (Lossless) identity and do NOT go stale on quality_mode changes.
            h.minicpmo_audio_ = std::make_unique<int>(1);
            h.auds_[9].projector_id = h.minicpmo_identity(h.kMiniCpmOAudioId, fast);
            h.quality_mode = qms[(q + 1) % 3];
            h.require_row_mode(9, true);
            h.auds_[9].projector_id ^= 1ull;
            CHECK(expect_aud_stale(h, 9));
            h.auds_[9].projector_id ^= 1ull;
        }
    }
    g_f3_fast = false;

    // 4. Non-MiniCPM-o fallback (minicpmo_vision_ null) still routes to require_picture_mode.
    h.minicpmo_vision_.reset();
    h.pics_[7].projector_id = 42;
    h.quality_mode = QualityMode::Speed;
    h.require_row_mode(7, false);

    std::printf("OK checks=%d\n", g_checks);
    return 0;
}
"""


class TestMinicpmoIdentityQualityModeF3(unittest.TestCase):
    def _probe_code(self, graph_src: str) -> str:
        clean = strip_comments(graph_src)
        kv = re.search(r"static constexpr uint64_t kMiniCpmOVisionId = [^;]+;", clean)
        ka = re.search(r"static constexpr uint64_t kMiniCpmOAudioId = [^;]+;", clean)
        self.assertIsNotNone(kv)
        self.assertIsNotNone(ka)
        assert kv and ka
        pmode = extract_block(
            clean, r"static ::b70::minicpmo_slice_cache::PrecisionMode minicpmo_precision_mode\(QualityMode qm\) noexcept")
        ident = extract_block(clean, r"static constexpr uint64_t minicpmo_identity\(")
        rrm = extract_block(clean, r"void require_row_mode\(uint32_t key, bool is_audio\) const")
        return (F3_IDENTITY_PROBE
                .replace("@DISPATCH_PRELUDE@", dispatch_prelude())
                .replace("@K_VIS@", kv.group(0))
                .replace("@K_AUD@", ka.group(0))
                .replace("@MINICPMO_IDENTITY@", ident)
                .replace("@MINICPMO_PRECISION_MODE@", pmode)
                .replace("@REQUIRE_ROW_MODE@", rrm))

    def test_identity_and_row_mode_compiled_probe(self) -> None:
        code = self._probe_code(GRAPH_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            assert_probe_ok(self, code, Path(td), "f3_ident", FULL_INC)

    def _assert_mutation_fails(self, old: str, new: str, tag: str, msg: str) -> None:
        raw = GRAPH_PATH.read_text(encoding="utf-8")
        self.assertEqual(raw.count(old), 1, f"expected 1 occurrence of {old!r}, got {raw.count(old)}")
        code = self._probe_code(raw.replace(old, new))
        with tempfile.TemporaryDirectory() as td:
            comp, run = compile_and_run(code, Path(td), tag, FULL_INC)
            self.assertEqual(comp.returncode, 0, f"mutation should compile cleanly:\n{comp.stderr}")
            self.assertIsNotNone(run)
            assert run is not None
            self.assertNotEqual(run.returncode, 0, msg)

    def test_mutation_identity_drops_precision_mode_tag(self) -> None:
        self._assert_mutation_fails(
            "return (fast ? ::b70::vit_fast_fp16_identity(base) : base) ^ (uint64_t(pmode) << 56);",
            "return (fast ? ::b70::vit_fast_fp16_identity(base) : base) ^ (uint64_t(pmode) * 0u);",
            "mut_f3_no_pmode_tag",
            "F3: probe must fail when minicpmo_identity omits PrecisionMode tag",
        )

    def test_mutation_require_row_mode_ignores_quality_mode(self) -> None:
        self._assert_mutation_fails(
            "minicpmo_identity(kMiniCpmOVisionId, fast, minicpmo_precision_mode(quality_mode))",
            "minicpmo_identity(kMiniCpmOVisionId, fast)",
            "mut_f3_rrm_no_qm",
            "F3: probe must fail when require_row_mode omits quality_mode",
        )


F2_SESSION_PROBE = r"""
#include "minicpmo_slice_cache.hpp"
#include "models/qwen35_tap.hpp"
#include "b70_cli_args.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace b70 {
inline int verify_wide_grf(int, int) { return 0; }
}

static int g_checks = 0;
#define CHECK(cond) do { ++g_checks; if (!(cond)) { std::fprintf(stderr, "CHECK failed line %d: %s\n", __LINE__, #cond); std::exit(1); } } while (0)

struct MockQ {
    void wait() {}
    void wait_and_throw() {}
    void memset(void*, int, size_t) {}
};

struct Qwen35Mtp {
    static constexpr int MAX_DRAFT = 8;
    int resets = 0;
    void reset(MockQ&) { ++resets; }
};

struct MockSliceEncoder {
    b70::minicpmo_slice_cache::MiniCpmOSliceCache cache_{
        b70::minicpmo_slice_cache::SliceCacheConfig{true, 16u * 1024u * 1024u, 1024u}};
    std::vector<uint64_t> invalidated;
    int clear_calls = 0;

    size_t invalidate_slice_cache_session(uint64_t session_id) {
        invalidated.push_back(session_id);
        return cache_.invalidate_session(session_id);
    }
    size_t clear_slice_cache() {
        ++clear_calls;
        return cache_.clear();
    }

    static b70::minicpmo_slice_cache::SliceCacheKey make_key(uint64_t session, uint64_t salt) {
        namespace sc = b70::minicpmo_slice_cache;
        sc::SliceCacheKey k;
        k.pixel_sha256 = sc::compute_slice_pixel_sha256(&salt, sizeof(salt));
        k.width = 56;
        k.height = 56;
        k.slice_kind = sc::SliceKind::Refined;
        k.precision_mode = sc::PrecisionMode::Lossless;
        k.fast_fp16 = false;
        k.proj_dim = 4;
        k.session_id = session;
        return k;
    }

    b70::minicpmo_slice_cache::CacheStatus put_item(uint64_t session, uint64_t salt) {
        b70::minicpmo_slice_cache::SliceCachePayload p;
        p.grid_x = 1; p.grid_y = 1; p.n_tokens = 1;
        p.embd.assign(4, float(salt));
        return cache_.put(make_key(session, salt), std::move(p));
    }

    bool has_item(uint64_t session, uint64_t salt) {
        b70::minicpmo_slice_cache::SliceCachePayload out;
        return cache_.lookup(make_key(session, salt), out) == b70::minicpmo_slice_cache::CacheStatus::Hit;
    }
};

struct OptBase {
    virtual ~OptBase() = default;
    virtual bool set_runtime_option(const std::string& key, int val) = 0;
    virtual void reset() {}
};

struct MockAllreduce {
    void enqueue_p2p_timeout(int, MockQ&) {}
    void reset_p2p_status() {}
};
struct MockMrope { void reset() {} };
struct MockCanvas { void reset(int) {} };
struct MockPartial { bool bound() const { return false; } void reset() {} void* cur() { return nullptr; } };
struct MockLayer { bool is_recurrent = false; void* conv_state = nullptr; void* ssm_state = nullptr; };
struct MockRank { std::vector<MockLayer> layers; MockPartial p2p_partial; void* d_partial = nullptr; void* qk_arrive = nullptr; };
struct MockDev { MockQ q; };
struct MockHc { int resets = 0; void on_reset() { ++resets; } };

struct MockGraph : OptBase {
    static constexpr size_t conv_dim_loc = 4, hv_local = 2, S = 4, H_k = 8;

    bool last_hidden_valid_ = false, last_logits_valid_ = false, last_prefill_had_picture_ = false, mtp_h_valid_ = false;
    bool tp_p2p_req = true;
    int cur_pos = 0;
    int tp = 1;
    MockMrope mrope_;
    MockCanvas canvas_planner_;
    std::vector<int> recurrent_snapshots_{5, 6};
    MockAllreduce allreduce;
    MockHc hc;
    size_t last_cut_len_ = 0;
    std::vector<MockDev> devs{1};
    std::vector<MockRank> ranks;
    uint32_t qk_storage_ = 0;
    std::unique_ptr<Qwen35Mtp> mtp_;
    int mtp_adapt_resets = 0;

    bool mtp_adaptive_ = false;
    bool dc_ready_ = false;
    int mtp_k_ = 0;
    std::unique_ptr<MockSliceEncoder> minicpmo_vision_ = std::make_unique<MockSliceEncoder>();
    uint64_t active_slice_cache_session_id_ = 1;

    MockGraph() {
        MockLayer layer;
        layer.is_recurrent = true;
        ranks.resize(1);
        ranks[0].layers.push_back(layer);
        ranks[0].qk_arrive = &qk_storage_;
    }

    void reset_mtp_adaptation() { ++mtp_adapt_resets; }
    void log_kv(const char*) {}

    @SET_RUNTIME_OPTION@
    @RESET_BODY@
};

static std::string run_engine_o(MockGraph& graph, uint64_t& vision_slice_cache_session_id,
                                const std::string& opt_name, const std::string& val_str) {
    struct MockCkpt { bool disarmed = false; void disarm() { disarmed = true; } } ckpt_storage;
    auto* ckpt = &ckpt_storage;
    bool wide_mtp_session = false;
    std::string cmd = "O";
    std::string key_arg = opt_name;
    std::string val_arg = val_str;
    std::vector<std::string_view> fields = {"O", key_arg, val_arg};
    std::string reply_text;
    auto reply = [&](const std::string& s) { reply_text = s; };
    auto failed = [&](const std::exception& e) { reply_text = std::string("EX:") + e.what(); };
    struct MockEng {
        MockGraph& g;
        bool set_runtime_option(const std::string& k, int v) { return g.set_runtime_option(k, v); }
    } eng{graph};

    for (int once = 0; once < 1; ++once) {
        @CMD_O_IF@
    }
    (void)ckpt;
    (void)vision_slice_cache_session_id;
    return reply_text;
}

static std::string run_engine_o(MockGraph& graph, uint64_t& session, const std::string& key, int val) {
    return run_engine_o(graph, session, key, std::to_string(val));
}

int main() {
    using b70::minicpmo_slice_cache::CacheStatus;
    MockGraph g;
    uint64_t engine_session = 1;  // matches worker initial value

    // 1. Default state + switch from session 1 to 2 invalidates ONLY old session 1, keeps others and new session's entries.
    CHECK(g.active_slice_cache_session_id_ == 1);
    CHECK(g.minicpmo_vision_->put_item(1, 11) == CacheStatus::Stored);
    CHECK(g.minicpmo_vision_->put_item(1, 12) == CacheStatus::Stored);
    CHECK(g.minicpmo_vision_->put_item(5, 55) == CacheStatus::Stored);

    CHECK(run_engine_o(g, engine_session, "slice_cache_session", 2) == "@@OK");
    CHECK(engine_session == 2 && g.active_slice_cache_session_id_ == 2);
    CHECK(!g.minicpmo_vision_->has_item(1, 11) && !g.minicpmo_vision_->has_item(1, 12));
    CHECK(g.minicpmo_vision_->invalidated.size() == 1 && g.minicpmo_vision_->invalidated[0] == 1);
    CHECK(g.minicpmo_vision_->has_item(5, 55));

    CHECK(g.minicpmo_vision_->put_item(2, 22) == CacheStatus::Stored);
    CHECK(run_engine_o(g, engine_session, "slice_cache_session", 2) == "@@OK");  // same session: no redundant invalidation
    CHECK(g.minicpmo_vision_->invalidated.size() == 1 && g.minicpmo_vision_->has_item(2, 22));

    CHECK(run_engine_o(g, engine_session, "slice_cache_session", 5) == "@@OK");
    CHECK(engine_session == 5 && g.active_slice_cache_session_id_ == 5);
    CHECK(!g.minicpmo_vision_->has_item(2, 22) && g.minicpmo_vision_->has_item(5, 55));

    // 2. Session 0 disables slice cache: switching 5 -> 0 invalidates old session 5, and session 0 keys are refused by cache.
    CHECK(run_engine_o(g, engine_session, "slice_cache_session", 0) == "@@OK");
    CHECK(engine_session == 0 && g.active_slice_cache_session_id_ == 0);
    CHECK(!g.minicpmo_vision_->has_item(5, 55));
    CHECK(g.minicpmo_vision_->put_item(0, 99) == CacheStatus::StatelessHttpRejected);
    CHECK(!g.minicpmo_vision_->has_item(0, 99));

    // 3. Switching FROM 0 -> 7 succeeds without calling invalidate_session(0).
    const size_t inv_count = g.minicpmo_vision_->invalidated.size();
    CHECK(run_engine_o(g, engine_session, "slice_cache_session", 7) == "@@OK");
    CHECK(engine_session == 7 && g.active_slice_cache_session_id_ == 7);
    CHECK(g.minicpmo_vision_->invalidated.size() == inv_count);

    // 4. F2: b70_engine cmd O updates vision_slice_cache_session_id ONLY when set_runtime_option returns true.
    // 4a. val < 0 rejected by real set_runtime_option -> engine session unchanged.
    CHECK(run_engine_o(g, engine_session, "slice_cache_session", -1) == "@@ERR bad_option");
    CHECK(engine_session == 7 && g.active_slice_cache_session_id_ == 7);
    // 4b. Non-numeric option value rejected before set_runtime_option.
    CHECK(run_engine_o(g, engine_session, "slice_cache_session", "abc") == "@@ERR bad_option");
    CHECK(engine_session == 7);
    // 4c. Unrelated failing option & 'lookup' alias -> session unchanged.
    CHECK(run_engine_o(g, engine_session, "mtp", 3) == "@@ERR bad_option");
    CHECK(run_engine_o(g, engine_session, "lookup", 1) == "@@ERR bad_option");
    CHECK(engine_session == 7);

    // 4d. Graph-side rejection of slice_cache_session (no encoder attached) must NOT change worker vision session id.
    auto saved_enc = std::move(g.minicpmo_vision_);
    g.minicpmo_vision_.reset();
    CHECK(run_engine_o(g, engine_session, "slice_cache_session", 77) == "@@ERR bad_option");
    CHECK(engine_session == 7);
    CHECK(run_engine_o(g, engine_session, "slice_cache_clear", 1) == "@@ERR bad_option");
    CHECK(engine_session == 7);
    g.minicpmo_vision_ = std::move(saved_enc);

    // 5. slice_cache_clear=1 clears whole cache but does NOT change the active session id.
    CHECK(g.minicpmo_vision_->put_item(7, 71) == CacheStatus::Stored);
    CHECK(g.minicpmo_vision_->put_item(7, 72) == CacheStatus::Stored);
    CHECK(g.minicpmo_vision_->put_item(9, 91) == CacheStatus::Stored);
    CHECK(run_engine_o(g, engine_session, "slice_cache_clear", 0) == "@@ERR bad_option");
    CHECK(g.minicpmo_vision_->cache_.stats().entry_count == 3);
    CHECK(run_engine_o(g, engine_session, "slice_cache_clear", 2) == "@@ERR bad_option");
    CHECK(g.minicpmo_vision_->cache_.stats().entry_count == 3);
    CHECK(run_engine_o(g, engine_session, "slice_cache_clear", 1) == "@@OK");
    CHECK(g.minicpmo_vision_->clear_calls == 1);
    CHECK(g.minicpmo_vision_->cache_.stats().entry_count == 0);
    CHECK(!g.minicpmo_vision_->has_item(7, 71) && !g.minicpmo_vision_->has_item(9, 91));
    CHECK(engine_session == 7 && g.active_slice_cache_session_id_ == 7);

    // 6. reset() preserves BOTH active_slice_cache_session_id_ and the slice cache (and its entries).
    CHECK(g.minicpmo_vision_->put_item(7, 700) == CacheStatus::Stored);
    auto* const enc_before = g.minicpmo_vision_.get();
    g.cur_pos = 123;
    g.last_hidden_valid_ = true;
    g.mtp_ = std::make_unique<Qwen35Mtp>();
    g.reset();
    CHECK(g.cur_pos == 0 && !g.last_hidden_valid_ && g.hc.resets == 1 && g.mtp_->resets == 1);  // reset really ran
    CHECK(g.active_slice_cache_session_id_ == 7);
    CHECK(g.minicpmo_vision_.get() == enc_before);
    CHECK(g.minicpmo_vision_->has_item(7, 700));

    // After reset(), worker session id still matches graph session and can switch cleanly.
    CHECK(run_engine_o(g, engine_session, "slice_cache_session", 8) == "@@OK");
    CHECK(engine_session == 8 && g.active_slice_cache_session_id_ == 8);
    CHECK(!g.minicpmo_vision_->has_item(7, 700));

    std::printf("OK checks=%d\n", g_checks);
    return 0;
}
"""


class TestSessionOptionAndResetF2(unittest.TestCase):
    def _probe_code(self, graph_src: str, engine_src: str) -> str:
        g_clean = strip_comments(graph_src)
        e_clean = strip_comments(engine_src)
        sro = extract_block(g_clean, r"bool set_runtime_option\(const std::string& key, int val\) override")
        rst = extract_block(g_clean, r"void reset\(\) override")
        o_block = extract_block(e_clean, r'else if \(cmd == "O"\)', "cmd O")
        o_if = "if" + o_block[len("else if"):]
        return (F2_SESSION_PROBE
                .replace("@SET_RUNTIME_OPTION@", sro)
                .replace("@RESET_BODY@", rst)
                .replace("@CMD_O_IF@", o_if))

    def _assert_mutation_fails(self, old: str, new: str, tag: str, msg: str, mutate_engine: bool) -> None:
        g_raw = GRAPH_PATH.read_text(encoding="utf-8")
        e_raw = ENGINE_PATH.read_text(encoding="utf-8")
        src = e_raw if mutate_engine else g_raw
        self.assertEqual(src.count(old), 1, f"expected 1 occurrence of {old!r}, got {src.count(old)}")
        if mutate_engine:
            e_raw = e_raw.replace(old, new)
        else:
            g_raw = g_raw.replace(old, new)
        code = self._probe_code(g_raw, e_raw)
        with tempfile.TemporaryDirectory() as td:
            comp, run = compile_and_run(code, Path(td), tag, FULL_INC)
            self.assertEqual(comp.returncode, 0, f"mutation should compile cleanly:\n{comp.stderr}")
            self.assertIsNotNone(run)
            assert run is not None
            self.assertNotEqual(run.returncode, 0, msg)

    def test_session_switch_invalidate_reset_and_engine_o_compiled_probe(self) -> None:
        code = self._probe_code(GRAPH_PATH.read_text(encoding="utf-8"), ENGINE_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            assert_probe_ok(self, code, Path(td), "f2_session", FULL_INC)

    def test_mutation_engine_o_updates_session_without_ok_gate(self) -> None:
        self._assert_mutation_fails(
            'if (ok && key == "slice_cache_session") vision_slice_cache_session_id = static_cast<uint64_t>(val);',
            'if (key == "slice_cache_session") vision_slice_cache_session_id = static_cast<uint64_t>(val);',
            "mut_f2_no_ok_gate",
            "F2: probe must fail when failed set_runtime_option still updates vision_slice_cache_session_id",
            True,
        )

    def test_mutation_engine_o_never_updates_session_id(self) -> None:
        self._assert_mutation_fails(
            'if (ok && key == "slice_cache_session") vision_slice_cache_session_id = static_cast<uint64_t>(val);',
            '(void)ok;',
            "mut_f2_no_session_update",
            "F2: probe must fail when O slice_cache_session never updates worker session id",
            True,
        )

    def test_mutation_session_switch_skips_old_invalidation(self) -> None:
        self._assert_mutation_fails(
            "minicpmo_vision_->invalidate_slice_cache_session(active_slice_cache_session_id_);",
            "(void)0;",
            "mut_f2_no_old_invalidate",
            "F2: probe must fail when switching session skips invalidating the old session",
            False,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
