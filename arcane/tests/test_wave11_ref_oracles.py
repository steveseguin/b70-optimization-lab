#!/usr/bin/env python3
"""Host-only build, sanitizer, freestanding, wire-layout, and 11A gates for Wave 11 Track 11B oracles."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
ARCANE_DIR = REPO_ROOT / "arcane"
INCLUDE_DIR = ARCANE_DIR / "include"
SRC_DIR = ARCANE_DIR / "src"
RUNTIME_INCLUDE_DIR = INCLUDE_DIR / "runtime"
REF_ORACLES_DIR = Path(__file__).resolve().parent / "ref_oracles"

KITS = (
    {
        "name": "k2_never_oom",
        "header": "k2_never_oom.h",
        "source": "k2_never_oom.c",
        "test_source": "test_k2_never_oom.c",
    },
    {
        "name": "h4_moe_planner",
        "header": "h4_moe_planner.h",
        "source": "h4_moe_planner.c",
        "test_source": "test_h4_moe_planner.c",
    },
    {
        "name": "k10_gpu_sampler",
        "header": "k10_gpu_sampler.h",
        "source": "k10_gpu_sampler.c",
        "test_source": "test_k10_gpu_sampler.c",
    },
)

STRICT_C99_FLAGS = (
    "-std=c99",
    "-O2",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-Wpedantic",
    "-Wshadow",
    "-ffp-contract=off",
)
SANITIZER_FLAGS = ("-fsanitize=address,undefined",)

FORBIDDEN_HEAP_SYMBOLS = {
    "malloc",
    "calloc",
    "realloc",
    "free",
    "aligned_alloc",
    "posix_memalign",
    "memalign",
    "valloc",
    "pvalloc",
    "strdup",
    "strndup",
}
ALLOWED_MEM_SYMBOLS = {"memset", "memcpy", "memmove", "memcmp"}
# libm entry points (C99 <math.h> functions, float/double/long double variants).
_LIBM_BASE_NAMES = (
    "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh",
    "cbrt", "ceil", "copysign", "cos", "cosh", "erf", "erfc",
    "exp", "exp2", "expm1", "fabs", "fdim", "floor", "fma",
    "fmax", "fmin", "fmod", "frexp", "hypot", "ilogb", "ldexp",
    "lgamma", "llrint", "llround", "log", "log10", "log1p", "log2",
    "logb", "lrint", "lround", "modf", "nan", "nearbyint", "nextafter",
    "nexttoward", "pow", "remainder", "remquo", "rint", "round",
    "scalbln", "scalbn", "sin", "sinh", "sqrt", "tan", "tanh",
    "tgamma", "trunc",
)
LIBM_SYMBOLS = {
    f"{name}{suffix}" for name in _LIBM_BASE_NAMES for suffix in ("", "f", "l")
}

MARKDOWN_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


class Wave11RefOraclesTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="wave11-ref-oracles-")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def run_cmd(
        self,
        cmd: list[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        timeout: int = 300,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            cmd,
            cwd=cwd or self.tmp,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def assert_cmd_ok(
        self,
        cmd: list[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        timeout: int = 300,
    ) -> subprocess.CompletedProcess[str]:
        proc = self.run_cmd(cmd, cwd=cwd, env=env, timeout=timeout)
        self.assertEqual(
            proc.returncode,
            0,
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}",
        )
        return proc

    def sanitizer_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update(
            {
                "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
                "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
            }
        )
        return env

    def kit_dir(self, kit: dict[str, str]) -> Path:
        return REF_ORACLES_DIR / kit["name"]

    def test_c99_asan_ubsan_suites(self) -> None:
        env = self.sanitizer_env()
        for kit in KITS:
            with self.subTest(kit=kit["name"]):
                kit_dir = self.kit_dir(kit)
                exe = self.tmp / f"test_{kit['name']}"
                try:
                    self.assert_cmd_ok(
                        [
                            "gcc",
                            *STRICT_C99_FLAGS,
                            *SANITIZER_FLAGS,
                            "-I",
                            str(RUNTIME_INCLUDE_DIR),
                            str(kit_dir / kit["source"]),
                            str(kit_dir / kit["test_source"]),
                            "-lm",
                            "-o",
                            str(exe),
                        ]
                    )
                    proc = self.assert_cmd_ok([str(exe)], env=env, timeout=300)
                    print(f"[{kit['name']}] {proc.stdout.strip()}")
                finally:
                    exe.unlink(missing_ok=True)

    def test_zero_heap_zero_libm_freestanding_symbols(self) -> None:
        for kit in KITS:
            with self.subTest(kit=kit["name"]):
                src = self.kit_dir(kit) / kit["source"]
                obj = self.tmp / f"{kit['name']}.o"
                try:
                    self.assert_cmd_ok(
                        [
                            "gcc",
                            "-std=c99",
                            "-O2",
                            "-fno-stack-protector",
                            "-I",
                            str(RUNTIME_INCLUDE_DIR),
                            "-c",
                            str(src),
                            "-o",
                            str(obj),
                        ]
                    )
                    nm = self.assert_cmd_ok(["nm", "-u", str(obj)])
                    undefined = [
                        line.split()[-1].split("@", 1)[0]
                        for line in nm.stdout.splitlines()
                        if line.split()
                    ]
                    undefined_set = set(undefined)
                    print(f"nm -u {kit['source']}.o: {sorted(undefined)}")
                    self.assertFalse(
                        undefined_set & FORBIDDEN_HEAP_SYMBOLS,
                        f"{kit['source']} references heap symbols: "
                        f"{sorted(undefined_set & FORBIDDEN_HEAP_SYMBOLS)}",
                    )
                    self.assertFalse(
                        undefined_set & LIBM_SYMBOLS,
                        f"{kit['source']} references libm symbols: "
                        f"{sorted(undefined_set & LIBM_SYMBOLS)}",
                    )
                    self.assertTrue(
                        undefined_set <= ALLOWED_MEM_SYMBOLS,
                        f"{kit['source']} has unexpected external symbols: "
                        f"{sorted(undefined_set - ALLOWED_MEM_SYMBOLS)}",
                    )
                finally:
                    obj.unlink(missing_ok=True)

    def test_k10_canonical_516b_wire_layout_and_no_dual_layout(self) -> None:
        header_text = (RUNTIME_INCLUDE_DIR / "k10_gpu_sampler.h").read_text(
            encoding="utf-8"
        )
        expected_macros = {
            "K10S_PACKET_BYTES": "516u",
            "K10S_PKT_OFF_TOKENS": "0u",
            "K10S_PKT_OFF_LOGITS": "256u",
            "K10S_PKT_OFF_META": "512u",
        }
        for macro, value in expected_macros.items():
            match = re.search(
                rf"^\s*#\s*define\s+{macro}\s+(\S+)", header_text, re.MULTILINE
            )
            self.assertIsNotNone(match, f"{macro} not defined in k10_gpu_sampler.h")
            self.assertEqual(match.group(1), value, f"{macro} value mismatch")

        # Also confirm the compiler agrees on numeric values and byte offsets.
        probe_src = self.tmp / "k10_layout_probe.c"
        probe_src.write_text(
            '#include "k10_gpu_sampler.h"\n'
            "int main(void) {\n"
            "    return (K10S_PACKET_BYTES == 516u && K10S_PKT_OFF_TOKENS == 0u &&\n"
            "            K10S_PKT_OFF_LOGITS == 256u && K10S_PKT_OFF_META == 512u) ? 0 : 1;\n"
            "}\n",
            encoding="utf-8",
        )
        probe_exe = self.tmp / "k10_layout_probe"
        try:
            self.assert_cmd_ok(
                [
                    "gcc",
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-I",
                    str(RUNTIME_INCLUDE_DIR),
                    str(probe_src),
                    "-o",
                    str(probe_exe),
                ]
            )
            self.assert_cmd_ok([str(probe_exe)])
        finally:
            probe_exe.unlink(missing_ok=True)

        # SamplerReadback516 (AoS dmtp layout) must never be introduced into include/ or src/.
        for tree in (INCLUDE_DIR, SRC_DIR):
            for path in tree.rglob("*"):
                if path.is_file():
                    data = path.read_bytes()
                    self.assertNotIn(
                        b"SamplerReadback516",
                        data,
                        f"SamplerReadback516 found in {path}",
                    )

    def test_track_11a_regression_guard(self) -> None:
        qwen4 = (SRC_DIR / "models" / "qwen4_graph.hpp").read_text(encoding="utf-8")
        self.assertNotIn("xe2_wide_splitk_gqa.hpp", qwen4)
        self.assertNotIn("ARC_WIDE_SPLITK_LOSSLESS", qwen4)
        self.assertIn('env_flag("B70_QWEN4_WIDE_QSA_SPLITK", true)', qwen4)
        self.assertIn("!wide_qsa_splitk || quality_mode == QualityMode::Lossless", qwen4)
        self.assertIn("wide_qsa_splitk && quality_mode != QualityMode::Lossless", qwen4)

        for name in ("dense_graph.hpp", "gemma4_graph.hpp"):
            text = (SRC_DIR / "models" / name).read_text(encoding="utf-8")
            self.assertIn('env_flag("ARC_WIDE_SPLITK_LOSSLESS", true)', text, name)

    def test_coupling_check_and_headers_not_in_src_tus(self) -> None:
        proc = self.assert_cmd_ok(
            ["python3", "tools/analyze_arcane_tu_coupling.py", "--check"],
            cwd=REPO_ROOT,
        )
        self.assertEqual(proc.returncode, 0)

        for kit in KITS:
            header = kit["header"]
            for path in SRC_DIR.rglob("*"):
                if path.is_file():
                    text = path.read_text(encoding="utf-8", errors="ignore")
                    self.assertNotRegex(
                        text,
                        rf"#\s*include\s*[<\"][^>\"]*{re.escape(header)}[>\"]",
                        f"{path} includes {header}",
                    )

        # README relative links (including ./<hdr>.h if present) must resolve.
        for kit in KITS:
            readme = self.kit_dir(kit) / "README.md"
            text = readme.read_text(encoding="utf-8")
            for match in MARKDOWN_LINK_RE.finditer(text):
                target = match.group(1).strip().split()[0].strip("<>")
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                rel_path = target.split("#", 1)[0]
                if not rel_path:
                    continue
                resolved = (readme.parent / rel_path).resolve()
                self.assertTrue(
                    resolved.exists(),
                    f"Broken relative link {target!r} in {readme} -> {resolved}",
                )


if __name__ == "__main__":
    unittest.main()
