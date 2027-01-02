#!/usr/bin/env python3
"""Host-only build, sanitizer, zero-heap, and C++20 smoke gates for Wave 8 oracles."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ARCANE_DIR = Path(__file__).resolve().parents[1]
INCLUDE_DIR = ARCANE_DIR / "include"
RUNTIME_INCLUDE_DIR = INCLUDE_DIR / "runtime"
REF_ORACLES_DIR = Path(__file__).resolve().parent / "ref_oracles"

FORBIDDEN_HEAP_SYMBOLS = {
    "malloc",
    "calloc",
    "realloc",
    "free",
    "aligned_alloc",
    "posix_memalign",
}

KITS = (
    {
        "name": "ikc_numerics",
        "header": "ikc_numerics_canary.h",
        "source": "ikc_numerics_canary.c",
        "test_source": "test_ikc_numerics_canary.c",
    },
    {
        "name": "loomkv_tilestream",
        "header": "loomkv_tilestream.h",
        "source": "loomkv_tilestream.c",
        "test_source": "test_loomkv_tilestream.c",
    },
    {
        "name": "plateautree_gdn",
        "header": "plateautree_gdn.h",
        "source": "plateautree_gdn.c",
        "test_source": "test_plateautree_gdn.c",
    },
    {
        "name": "hybrid_wc_ring",
        "header": "hybrid_wc_ring.h",
        "source": "hybrid_wc_ring.c",
        "test_source": "test_hybrid_wc_ring.c",
    },
    {
        "name": "bigrabbit_coda_vmm",
        "header": "vmm_pool_coda.h",
        "source": "vmm_pool_coda.c",
        "test_source": "test_vmm_pool_coda.c",
    },
)

STRICT_C99_FLAGS = (
    "-std=c99",
    "-O2",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-Wpedantic",
    "-ffp-contract=off",
)
SANITIZER_FLAGS = ("-fsanitize=address,undefined",)


class Wave8RefOraclesTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="wave8-ref-oracles-")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def run_cmd(
        self,
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout: int = 180,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            cmd,
            cwd=self.tmp,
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
        env: dict[str, str] | None = None,
        timeout: int = 180,
    ) -> subprocess.CompletedProcess[str]:
        proc = self.run_cmd(cmd, env=env, timeout=timeout)
        self.assertEqual(
            proc.returncode,
            0,
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}",
        )
        return proc

    def kit_dir(self, kit: dict[str, str]) -> Path:
        return REF_ORACLES_DIR / kit["name"]

    def test_object_files_have_no_heap_symbols(self) -> None:
        for kit in KITS:
            with self.subTest(kit=kit["name"]):
                src = self.kit_dir(kit) / kit["source"]
                obj = self.tmp / f"{kit['name']}.o"
                self.assert_cmd_ok(
                    [
                        "gcc",
                        *STRICT_C99_FLAGS,
                        "-I",
                        str(RUNTIME_INCLUDE_DIR),
                        "-c",
                        str(src),
                        "-o",
                        str(obj),
                    ]
                )
                nm = self.assert_cmd_ok(["nm", "-u", str(obj)])
                undefined = {
                    line.split()[-1].split("@", 1)[0]
                    for line in nm.stdout.splitlines()
                    if line.split()
                }
                found = undefined & FORBIDDEN_HEAP_SYMBOLS
                self.assertEqual(
                    found,
                    set(),
                    f"{kit['name']} references forbidden heap symbols: "
                    f"{sorted(found)}\n{nm.stdout}",
                )

    def test_c99_asan_ubsan_suites(self) -> None:
        env = dict(os.environ)
        env.update(
            {
                "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
                "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
            }
        )
        for kit in KITS:
            with self.subTest(kit=kit["name"]):
                kit_dir = self.kit_dir(kit)
                exe = self.tmp / f"test_{kit['name']}"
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
                self.assert_cmd_ok([str(exe)], env=env, timeout=300)

    def test_hybrid_wc_ring_mt_tsan(self) -> None:
        probe_src = self.tmp / "tsan_probe.c"
        probe_src.write_text("int main(void) { return 0; }\n", encoding="utf-8")
        probe_exe = self.tmp / "tsan_probe"
        probe_build = self.run_cmd(
            [
                "gcc",
                "-std=c11",
                "-fsanitize=thread",
                "-pthread",
                str(probe_src),
                "-o",
                str(probe_exe),
            ]
        )
        if probe_build.returncode != 0:
            self.skipTest(f"GCC -fsanitize=thread unavailable: {probe_build.stderr.strip()}")
        probe_run = self.run_cmd([str(probe_exe)], timeout=30)
        if probe_run.returncode != 0:
            self.skipTest(
                "TSan runtime unavailable in this environment: "
                f"{probe_run.stderr.strip()}"
            )

        kit_dir = REF_ORACLES_DIR / "hybrid_wc_ring"
        exe = self.tmp / "test_hybrid_wc_ring_mt"
        self.assert_cmd_ok(
            [
                "gcc",
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-ffp-contract=off",
                "-fsanitize=thread",
                "-pthread",
                "-I",
                str(RUNTIME_INCLUDE_DIR),
                str(kit_dir / "hybrid_wc_ring.c"),
                str(kit_dir / "test_hybrid_wc_ring_mt.c"),
                "-lm",
                "-o",
                str(exe),
            ]
        )
        env = dict(os.environ)
        env["TSAN_OPTIONS"] = "halt_on_error=1"
        self.assert_cmd_ok([str(exe)], env=env, timeout=120)

    def test_cpp20_headers_syntax_and_extern_c(self) -> None:
        smoke_src = self.tmp / "wave8_cpp20_smoke.cpp"
        lines = []
        for kit in KITS:
            header = RUNTIME_INCLUDE_DIR / kit["header"]
            self.assertIn(
                'extern "C"',
                header.read_text(encoding="utf-8"),
                f"{kit['header']} is missing its extern \"C\" guard",
            )
            lines.append(f'#include "runtime/{kit["header"]}"')
        smoke_src.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.assert_cmd_ok(
            [
                "g++",
                "-std=c++20",
                "-fsyntax-only",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(INCLUDE_DIR),
                str(smoke_src),
            ]
        )

    def test_k8_wide_mtp_batch_gate(self) -> None:
        probe_src = self.tmp / "k8_wide_mtp_gate_probe.c"
        probe_src.write_text(
            r"""
#include "plateautree_gdn.h"

#include <stdbool.h>
#include <stdint.h>

static int expect_wide(const ptg_wide_mtp_cfg_t *cfg, uint32_t batch, bool expected)
{
    ptg_wide_mtp_decision_t dec;
    if (ptg_wide_mtp_gate_check(batch, 0.0, false, cfg, &dec) != PTG_OK) {
        return 1;
    }
    return dec.allow_wide_mtp == expected ? 0 : 1;
}

int main(void)
{
    ptg_wide_mtp_cfg_t default_cfg;
    ptg_wide_mtp_cfg_t alt_cfg;

    ptg_wide_mtp_cfg_default(&default_cfg);
    if (default_cfg.max_wide_batch != 3u) return 1;
    if (PTG_WIDE_MTP_ALT_MAX_BATCH != 4u) return 2;

    alt_cfg = default_cfg;
    alt_cfg.max_wide_batch = PTG_WIDE_MTP_ALT_MAX_BATCH;

    if (expect_wide(&default_cfg, 3u, true) != 0) return 3;
    if (expect_wide(&default_cfg, 4u, false) != 0) return 4;
    if (expect_wide(&default_cfg, 5u, false) != 0) return 5;

    if (expect_wide(&alt_cfg, 4u, true) != 0) return 6;
    if (expect_wide(&alt_cfg, 5u, false) != 0) return 7;
    return 0;
}
""",
            encoding="utf-8",
        )
        kit_dir = REF_ORACLES_DIR / "plateautree_gdn"
        exe = self.tmp / "k8_wide_mtp_gate_probe"
        self.assert_cmd_ok(
            [
                "gcc",
                *STRICT_C99_FLAGS,
                *SANITIZER_FLAGS,
                "-I",
                str(RUNTIME_INCLUDE_DIR),
                str(kit_dir / "plateautree_gdn.c"),
                str(probe_src),
                "-lm",
                "-o",
                str(exe),
            ]
        )
        env = dict(os.environ)
        env.update(
            {
                "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
                "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
            }
        )
        self.assert_cmd_ok([str(exe)], env=env, timeout=60)


if __name__ == "__main__":
    unittest.main()
