#!/usr/bin/env python3
"""Host-only build, sanitizer, zero-heap, and C++20 smoke gates for Wave 9 oracles."""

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
        "name": "gguf_m2_compat",
        "header": "gguf_m2_compat.h",
        "source": "gguf_m2_compat.c",
        "test_source": "test_gguf_m2_compat.c",
    },
    {
        "name": "kvqsa_routing",
        "header": "kvqsa_routing.h",
        "source": "kvqsa_routing.c",
        "test_source": "test_kvqsa_routing.c",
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


class Wave9RefOraclesTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="wave9-ref-oracles-")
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

    def test_object_files_have_no_heap_symbols(self) -> None:
        for kit in KITS:
            with self.subTest(kit=kit["name"]):
                src = self.kit_dir(kit) / kit["source"]
                obj = self.tmp / f"{kit['name']}.o"
                self.assert_cmd_ok(
                    [
                        "gcc",
                        *STRICT_C99_FLAGS,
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
                if kit["name"] == "kvqsa_routing":
                    self.assertEqual(
                        undefined,
                        set(),
                        "kvqsa_routing.c (-fno-stack-protector) must have zero "
                        f"undefined external symbols, got {sorted(undefined)}",
                    )

    def test_c99_asan_ubsan_suites(self) -> None:
        env = self.sanitizer_env()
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

    def test_cpp20_headers_syntax_and_extern_c(self) -> None:
        smoke_src = self.tmp / "wave9_cpp20_smoke.cpp"
        lines = ['#include <cstddef>', '#include <cstdint>']
        for kit in KITS:
            header = RUNTIME_INCLUDE_DIR / kit["header"]
            self.assertIn(
                'extern "C"',
                header.read_text(encoding="utf-8"),
                f"{kit['header']} is missing its extern \"C\" guard",
            )
            lines.append(f'#include "runtime/{kit["header"]}"')
        lines.extend(
            [
                "int main() {",
                "    auto *gate_fn = &kvq_eval_gate;",
                "    auto *ptq_fn = &gm2_dequant_ptq1_0_block;",
                "    return (gate_fn != nullptr && ptq_fn != nullptr) ? 0 : 1;",
                "}",
            ]
        )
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

        objects = []
        for kit in KITS:
            obj = self.tmp / f"{kit['name']}_cpp_smoke.o"
            self.assert_cmd_ok(
                [
                    "gcc",
                    *STRICT_C99_FLAGS,
                    "-I",
                    str(RUNTIME_INCLUDE_DIR),
                    "-c",
                    str(self.kit_dir(kit) / kit["source"]),
                    "-o",
                    str(obj),
                ]
            )
            objects.append(str(obj))
        exe = self.tmp / "wave9_cpp20_smoke"
        self.assert_cmd_ok(
            [
                "g++",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(INCLUDE_DIR),
                str(smoke_src),
                *objects,
                "-lm",
                "-o",
                str(exe),
            ]
        )
        self.assert_cmd_ok([str(exe)])

    def test_k15_kvq_gate_policy(self) -> None:
        probe_src = self.tmp / "k15_kvq_gate_probe.c"
        probe_src.write_text(
            r"""
#include "kvqsa_routing.h"

int main(void)
{
    kvq_gate_cfg_t cfg = {
        .ctx_len = 32768u,
        .slot_count = 1u,
        .host_kv_active = 1u,
        .gpu_kv_1m_opt_in = 1u,
        .is_swa_layer = 0u,
        .is_recurrent_layer = 0u,
        .p_recent_tokens = 2048u,
        .working_blocks = 0u
    };
    kvq_gate_decision_t dec;

    if (kvq_eval_gate(&cfg, &dec) != KVQ_OK) return 1;
    if (dec.enabled != 0u) return 2;
    if (dec.reason != KVQ_GATE_OFF_CTX_BELOW_128K) return 3;

    cfg.p_recent_tokens = 2047u;
    if (kvq_eval_gate(&cfg, &dec) != KVQ_ERR_INVALID_P_RECENT) return 4;

    cfg.p_recent_tokens = 4097u;
    if (kvq_eval_gate(&cfg, &dec) != KVQ_ERR_INVALID_P_RECENT) return 5;

    return 0;
}
""",
            encoding="utf-8",
        )
        kit_dir = REF_ORACLES_DIR / "kvqsa_routing"
        exe = self.tmp / "k15_kvq_gate_probe"
        self.assert_cmd_ok(
            [
                "gcc",
                *STRICT_C99_FLAGS,
                *SANITIZER_FLAGS,
                "-I",
                str(RUNTIME_INCLUDE_DIR),
                str(kit_dir / "kvqsa_routing.c"),
                str(probe_src),
                "-lm",
                "-o",
                str(exe),
            ]
        )
        self.assert_cmd_ok([str(exe)], env=self.sanitizer_env(), timeout=60)

    def test_m2_ptq1_0_assumed_layout_fail_closed(self) -> None:
        probe_src = self.tmp / "m2_ptq1_0_fail_closed_probe.c"
        probe_src.write_text(
            r"""
#include "gguf_m2_compat.h"

#include <stdint.h>

int main(void)
{
    uint8_t src[GM2_BYTES_PTQ1_0] = {0};
    float dst[GM2_QK_PTQ1_0];
    uint32_t warnings = 0u;
    size_t i;

    if (GM2_GGML_PTQ1_0 != 143) return 1;
    for (i = 0u; i < GM2_QK_PTQ1_0; ++i) {
        dst[i] = -123.0f;
    }

    if (gm2_dequant_ptq1_0_block(src, sizeof(src), dst, GM2_QK_PTQ1_0,
                                 0, &warnings) != GM2_ERR_ASSUMED_LAYOUT_BLOCKED) {
        return 2;
    }
    for (i = 0u; i < GM2_QK_PTQ1_0; ++i) {
        if (dst[i] != -123.0f) return 3;
    }
    return 0;
}
""",
            encoding="utf-8",
        )
        kit_dir = REF_ORACLES_DIR / "gguf_m2_compat"
        exe = self.tmp / "m2_ptq1_0_fail_closed_probe"
        self.assert_cmd_ok(
            [
                "gcc",
                *STRICT_C99_FLAGS,
                *SANITIZER_FLAGS,
                "-I",
                str(RUNTIME_INCLUDE_DIR),
                str(kit_dir / "gguf_m2_compat.c"),
                str(probe_src),
                "-lm",
                "-o",
                str(exe),
            ]
        )
        self.assert_cmd_ok([str(exe)], env=self.sanitizer_env(), timeout=60)


if __name__ == "__main__":
    unittest.main()
