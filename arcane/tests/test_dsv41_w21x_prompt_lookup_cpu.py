#!/usr/bin/env python3
"""Wave-21X DeepSeek lookup. Run graph methods with CPU buffers, then syntax-check both SYCL variants."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import ARCANE, include_flags

MODELS = ARCANE / "src/models"
GRAPH = MODELS / "deepseek41_graph.hpp"
SOURCE = Path(__file__).resolve().with_suffix(".cpp")


def graph_methods():
    """Compile production control flow against host test doubles for the device operations."""
    graph = GRAPH.read_text()
    methods = []
    for signature in (
        "bool dspark_on(", "void init_prompt_lookup(", "int mtp_draft_count(", "const char* spec_kind(",
        "bool supports_prompt_lookup(", "bool set_runtime_option(", "void check_chunk(", "void copy_window_rows(",
        "void commit_inputs(", "void commit_verified(", "static bool is_stop(", "int32_t forward_chunk(",
        "void decode_step_mtp(", "void begin_reset(", "void reset()", "void hc_after_restore(",
    ):
        start = graph.index("\n    " + signature)
        # Class methods have a four-space closing brace or fit on one line.
        end = graph.index("\n", start + 1)
        if not graph[start:end].endswith("}"):
            end = graph.index("\n    }", end) + len("\n    }")
        methods.append(graph[start:end].replace(" override", ""))
    return "\n".join(methods)


class PromptLookup(unittest.TestCase):
    def test_cpu(self):
        with tempfile.TemporaryDirectory(prefix="dsv41-w21x-cpu-") as tmp:
            env = dict(os.environ, TMPDIR=tmp)
            # LeakSanitizer's thread scan is unavailable under sandbox tracing. Keep ASan and UBSan enabled.
            env.setdefault("ASAN_OPTIONS", "detect_leaks=0")
            (Path(tmp) / "graph_methods.inc").write_text(graph_methods())
            exe = Path(tmp) / "lookup"
            subprocess.run([
                "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all", "-fno-omit-frame-pointer", "-no-pie", "-ffp-contract=off",
                "-DB70_SHARED_HOST_ONLY", *include_flags(), f"-I{MODELS}", f"-I{tmp}", SOURCE, "-o", exe,
            ], env=env, check=True)
            subprocess.run([exe], cwd=tmp, env=env, check=True)

    def syntax(self, name, *flags):
        with tempfile.TemporaryDirectory(prefix="dsv41-w21x-syntax-") as tmp:
            subprocess.run([
                "bash", "-c", 'source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1 && exec icpx "$@"',
                "syntax", "-fsycl", "-std=c++20", "-O2", "-Wall", "-Wextra", *flags, "-DB70_HAS_FP8_E5M2=1",
                *include_flags(), f"-I{ARCANE / 'src'}", "-fsyntax-only", MODELS / "mla_moe_tu.cpp",
            ], env=dict(os.environ, TMPDIR=tmp), check=True)
        print(f"MLA_MOE_{name}_SYNTAX_OK", flush=True)

    def test_syntax_bmg(self):
        self.syntax("BMG", "-Werror")

    def test_syntax_xelpg(self):
        self.syntax("XELPG", "-DB70_XE_LPG=1", "-Wno-unused-parameter")


if __name__ == "__main__":
    unittest.main(verbosity=2)
