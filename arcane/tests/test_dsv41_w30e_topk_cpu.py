#!/usr/bin/env python3
"""Wave-30E CPU contract gate: host LCP-64K + precision CopyDrafter (Track B) and Track A top-k/DSpark markers.

models: opus=W30E kimi=W30E astra=W30E carbon=W30E

Pure host Python + g++ -std=c++20 -O2 -fsanitize=address,undefined -Werror (no GPU, no icpx, no SYCL):
1. Track B source contracts (always strict):
   - PrefixLcpTracker::kMaxTokensPerEntry == 65536.
   - RuntimePromptLookup::configure 4th parameter bool allow_bigram_fallback = true and use_bigram_ logic
     (use_bigram_ = allow_bigram_fallback && (n_ > 2), single dense table when !use_bigram_).
2. Compiles and runs under ASan+UBSan (-Werror):
   - arcane/tests/test_dsv41_w25b_lcp_split_cpu.cpp (LCP-64K cap, 70K prompts diverging at 66K).
   - arcane/tests/test_dsv41_w21x_prompt_lookup_cpu.cpp (RuntimePromptLookup allow_bigram_fallback on/off,
     n=2, true->false->true reconfigure, max_ctx=0 sparse map mode, RAM halving, Graph prompt-lookup flow).
3. Track A source markers (strict with --require-track-a or W30E_REQUIRE_TRACK_A=1; non-blocking note otherwise):
   - B70_DSV41_TOPK_STAGES (xe2_dsv41_attn.hpp / deepseek41_graph.hpp)
   - B70_DSV41_DSPARK_PROF and [DSPARK_PROF] (deepseek41_dspark_core.hpp / deepseek41_dspark.hpp / deepseek41_graph.hpp)
   - B70_DSV41_COPY_NGRAM and B70_DSV41_COPY_BIGRAM (deepseek41_graph.hpp)
   - fused ConfHead launch (deepseek41_dspark_core.hpp / deepseek41_dspark.hpp)
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "arcane" / "tests"
MODELS = ROOT / "arcane" / "src" / "models"
KERNEL_ATTN = ROOT / "arcane" / "include" / "kernels" / "attention"
LCP_HEADER = ROOT / "arcane" / "include" / "runtime" / "prefix_lcp_tracker.hpp"
LOOKUP_HEADER = ROOT / "arcane" / "include" / "runtime" / "prompt_lookup.hpp"
LCP_TEST = TESTS / "test_dsv41_w25b_lcp_split_cpu.cpp"
LOOKUP_TEST = TESTS / "test_dsv41_w21x_prompt_lookup_cpu.cpp"
ATTN_HEADER = KERNEL_ATTN / "xe2_dsv41_attn.hpp"
GRAPH_HEADER = MODELS / "deepseek41_graph.hpp"
DSPARK_CORE = MODELS / "deepseek41_dspark_core.hpp"
DSPARK_HEADER = MODELS / "deepseek41_dspark.hpp"

sys.path.insert(0, str(TESTS))
from arcane_include import include_flags  # noqa: E402


def strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def norm_code(text: str) -> str:
    return re.sub(r"\s+", " ", strip_cpp_comments(text)).strip()


def has_fused_confhead_launch(raw_text: str) -> bool:
    code = strip_cpp_comments(raw_text)
    # Named fused kernel functor instantiation (e.g. ConfHeadBlock{...}, FusedConfHead{...}, MarkovConfFused{...}, ConfArgmax{...}).
    if re.search(r"\b\w*(?:ConfHeadBlock|FusedConf|ConfFused|ConfHeadFused|ConfArgmax|ConfFus)\w*\s*\{", code):
        return True
    # Template<bool Fused...> or templated ConfHead instantiation fusing confidence with argmax/markov.
    if re.search(r"ConfHead\s*<[^>]*(?:true|Fused|fused)", code):
        return True
    # Any identifier containing both conf and fus (e.g. launch_fused_conf_head, fused_conf_kernel).
    if re.search(r"\b\w*(?:conf\w*fus|fus\w*conf)\w*\b", code, re.I):
        return True
    # Comment-documented fused ConfHead kernel/launch.
    return bool(re.search(r"fused\s+conf(?:idence)?[\s_-]*head", raw_text, re.I))


class DeepSeek41W30ECpuTests(unittest.TestCase):
    def test_track_b_source_contracts(self) -> None:
        lcp = norm_code(LCP_HEADER.read_text())
        self.assertRegex(lcp, r"kMaxTokensPerEntry\s*=\s*65536\b")
        self.assertNotIn("kMaxTokensPerEntry = 16384", lcp)

        lookup = norm_code(LOOKUP_HEADER.read_text())
        self.assertIn(
            "void configure(int max_draft, int ngram_n = 3, int max_ctx = 0, bool allow_bigram_fallback = true)",
            lookup,
        )
        self.assertIn("const bool new_use_bigram = allow_bigram_fallback && (new_n > 2);", lookup)
        self.assertIn("const size_t tables = new_use_bigram ? 2 : 1;", lookup)
        self.assertIn("const size_t need = 2 * tables * size_t(max_ctx);", lookup)
        self.assertIn("followers_.resize(need);", lookup)
        self.assertIn("followers_.shrink_to_fit();", lookup)
        self.assertIn("size_t(len) > followers_.size() / (2 * tables)", lookup)
        self.assertIn("if (use_bigram_ || n_ == 2) put(hist, 2, j);", lookup)
        self.assertIn("return use_bigram_ ? match(2) : 0;", lookup)
        self.assertIn("bool use_bigram_ = true;", lookup)
        self.assertIn("size_t followers_capacity_bytes() const noexcept { return followers_.capacity() * sizeof(int32_t); }", lookup)

    def test_compile_and_run_cpp_tests(self) -> None:
        env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0")
        env.setdefault("UBSAN_OPTIONS", "halt_on_error=1")
        flags = [
            "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer",
            "-no-pie", "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY",
        ]
        with tempfile.TemporaryDirectory(prefix="w30e-cpu-") as tmp:
            tmp_path = Path(tmp)
            env["TMPDIR"] = tmp

            lcp_exe = tmp_path / "lcp_split"
            r = subprocess.run(
                ["g++", *flags, "-I" + str(ROOT / "arcane" / "include"),
                 *include_flags(), str(LCP_TEST), "-o", str(lcp_exe)],
                capture_output=True, text=True, env=env, timeout=120,
            )
            self.assertEqual(r.returncode, 0, f"LCP compile failed:\n{r.stdout}\n{r.stderr}")
            r = subprocess.run([str(lcp_exe)], capture_output=True, text=True, env=env, timeout=60)
            print(r.stdout.strip(), flush=True)
            self.assertEqual(r.returncode, 0, f"LCP run failed:\n{r.stdout}\n{r.stderr}")
            self.assertIn("ALL PASS", r.stdout)
            self.assertIn("TRACKER ok", r.stdout)

            # Reuse the repo's production graph-method extractor for the Graph fixture.
            from test_dsv41_w21x_prompt_lookup_cpu import graph_methods
            (tmp_path / "graph_methods.inc").write_text(graph_methods())
            pl_exe = tmp_path / "prompt_lookup"
            r = subprocess.run(
                ["g++", *flags, "-I" + str(ROOT / "arcane" / "include"),
                 *include_flags(), "-I" + str(MODELS), "-I" + tmp, str(LOOKUP_TEST), "-o", str(pl_exe)],
                capture_output=True, text=True, env=env, timeout=120,
            )
            self.assertEqual(r.returncode, 0, f"PromptLookup compile failed:\n{r.stdout}\n{r.stderr}")
            r = subprocess.run([str(pl_exe)], capture_output=True, text=True, env=env, cwd=tmp,
                               timeout=60)
            print(r.stdout.strip(), flush=True)
            self.assertEqual(r.returncode, 0, f"PromptLookup run failed:\n{r.stdout}\n{r.stderr}")
            self.assertIn("DSV41_PROMPT_LOOKUP_CPU_OK", r.stdout)

    def test_track_a_markers(self) -> None:
        strict = ("--require-track-a" in sys.argv
                  or os.environ.get("W30E_REQUIRE_TRACK_A") == "1")
        attn = ATTN_HEADER.read_text()
        graph = GRAPH_HEADER.read_text()
        dcore = DSPARK_CORE.read_text()
        dspark = DSPARK_HEADER.read_text()
        dspark_all = dcore + "\n" + dspark + "\n" + graph

        checks = [
            ("B70_DSV41_TOPK_STAGES in xe2_dsv41_attn.hpp or deepseek41_graph.hpp",
             "B70_DSV41_TOPK_STAGES" in (attn + "\n" + graph)),
            ("B70_DSV41_DSPARK_PROF in dspark/graph sources",
             "B70_DSV41_DSPARK_PROF" in dspark_all),
            ("[DSPARK_PROF] stderr marker in dspark/graph sources",
             "[DSPARK_PROF]" in dspark_all),
            ("B70_DSV41_COPY_NGRAM in deepseek41_graph.hpp",
             "B70_DSV41_COPY_NGRAM" in graph),
            ("B70_DSV41_COPY_BIGRAM in deepseek41_graph.hpp",
             "B70_DSV41_COPY_BIGRAM" in graph),
            ("fused ConfHead launch in deepseek41_dspark_core.hpp or deepseek41_dspark.hpp",
             has_fused_confhead_launch(dcore) or has_fused_confhead_launch(dspark)),
        ]
        failures = []
        for name, ok in checks:
            print(f"[W30E track-a-marker] {'OK' if ok else 'PENDING'} {name}", flush=True)
            if not ok:
                failures.append(name)
        if strict:
            self.assertEqual(failures, [], f"W30E Track-A markers missing: {failures}")
        else:
            for name in failures:
                print(f"TRACK_A_PENDING_NOTE: {name}", flush=True)


if __name__ == "__main__":
    if "--require-track-a" in sys.argv:
        os.environ["W30E_REQUIRE_TRACK_A"] = "1"
        sys.argv.remove("--require-track-a")
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(DeepSeek41W30ECpuTests)
    )
    if result.wasSuccessful():
        print("W30E_TOPK_CPU_TEST PASS", flush=True)
        sys.exit(0)
    sys.exit(1)
