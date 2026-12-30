# SPDX-License-Identifier: Apache-2.0
"""OpenCL C 3.0 ocloc .bin zebin and .ze_info scan tests for the intel-xe profile.

Fixture tests run everywhere (pure CPU, no compiler or GPU required). Live ocloc
compile tests run automatically when ``ocloc`` is on PATH.
"""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "arcane/tests/fixtures/opencl_ocloc_26_44"
sys.path.insert(0, str(REPO_ROOT / "tools"))

from ikc import cli  # noqa: E402

_INTEL_XE = cli.profile("intel-xe")

_CLEAN_CL = """\
__kernel void cl30_clean(__global const float* a, __global const float* b, __global float* out, int n) {
    int i = get_global_id(0);
    if (i < n) out[i] = a[i] + b[i];
}
"""

_SCRATCH_CL = """\
__kernel void cl30_scratch(__global const float* a, __global float* out, int idx, int n) {
    int gid = get_global_id(0);
    if (gid >= n) return;
    float buf[32];
    for (int i = 0; i < 32; ++i) buf[i] = a[(gid + i) % n];
    out[gid] = buf[idx & 31];
}
"""


def _spill_cl() -> str:
    n = 160
    lines = [
        "__attribute__((intel_reqd_sub_group_size(32)))",
        "__kernel void cl30_spill(__global const float* a, __global float* out, int n) {",
        "    int gid = get_global_id(0);",
        "    if (gid >= n) return;",
    ]
    for i in range(n):
        lines.append(f"    float v{i} = a[(gid + {i}) % n] * {1.0 + i * 0.01:.4f}f;")
    for r in range(3):
        for i in range(n):
            j, k = (i + 31) % n, (i + 73) % n
            lines.append(f"    v{i} = fma(v{i}, v{j}, v{k}) + a[(gid + {i + r * 17}) % n];")
    lines.append("    out[gid] = " + " + ".join(f"v{i}" for i in range(n)) + ";")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _run_pyz_scan(pyz: Path, artifact: Path, *, as_json: bool = False) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-I", "-S", str(pyz), "scan", "--profile", "intel-xe", str(artifact)]
    if as_json:
        cmd.append("--json")
    return subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)


class OpenClZeInfoFixtureTests(unittest.TestCase):
    def test_clean_fixture_passes(self):
        code, row = _INTEL_XE.probe((FIXTURES / "clean.ze_info").read_bytes())
        self.assertEqual(code, 0)
        self.assertEqual(row["status"], "pass")
        self.assertEqual(row["violations"], 0)
        self.assertEqual(row["scratch_warnings"], 0)
        v = row["variants"][0]
        self.assertEqual(v["name"], "cl30_clean")
        self.assertEqual(v["simd_size"], 32)
        self.assertEqual(v["grf_count"], 128)
        self.assertFalse(v["thread_buffer"])

    def test_scratch_only_fixture_warns_not_fails(self):
        code, row = _INTEL_XE.probe((FIXTURES / "scratch.ze_info").read_bytes())
        self.assertEqual(code, 0)
        self.assertEqual(row["status"], "warn")
        self.assertEqual(row["violations"], 0)
        self.assertEqual(row["scratch_warnings"], 1)
        v = row["variants"][0]
        self.assertEqual(v["name"], "cl30_scratch")
        self.assertEqual(v["private_bytes"], 4096)
        self.assertTrue(v["thread_buffer"])
        self.assertIsNone(v["spill_bytes"])

    def test_spill_fixture_fails(self):
        code, row = _INTEL_XE.probe((FIXTURES / "spill.ze_info").read_bytes())
        self.assertEqual(code, 1)
        self.assertEqual(row["status"], "fail")
        self.assertEqual(row["violations"], 1)
        v = row["variants"][0]
        self.assertEqual(v["name"], "cl30_spill")
        self.assertGreater(v["spill_bytes"], 0)
        self.assertTrue(v["thread_buffer"])

    def test_jit_dump_fixture_passes(self):
        code, row = _INTEL_XE.probe((FIXTURES / "jit_dump.ze_info").read_bytes())
        self.assertEqual(code, 0)
        self.assertEqual(row["status"], "pass")
        self.assertEqual(row["violations"], 0)
        self.assertEqual(row["scratch_warnings"], 0)
        v = row["variants"][0]
        self.assertEqual(v["name"], "jit_add")
        self.assertEqual(v["simd_size"], 32)
        self.assertEqual(v["grf_count"], 128)
        self.assertFalse(v["thread_buffer"])


@unittest.skipUnless(shutil.which("ocloc"), "ocloc not installed")
class LiveOpenClOclocZebinScanTests(unittest.TestCase):
    def _compile_cl(self, tmp: Path, stem: str, source: str, extra: str = "") -> tuple[Path, str]:
        cl = tmp / f"{stem}.cl"
        cl.write_text(source, encoding="utf-8")
        proc = subprocess.run(
            ["ocloc", "compile", "-file", str(cl), "-device", "bmg_g31",
             "-options", f"-cl-std=CL3.0 {extra}".strip(),
             "-output", stem, "-output_no_suffix", "-out_dir", str(tmp)],
            capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        bin_path = tmp / f"{stem}.bin"
        self.assertTrue(bin_path.is_file(), f"missing {bin_path}")
        return bin_path, proc.stdout + proc.stderr

    def test_live_ocloc_clean_scratch_spill_via_ikc_pyz(self):
        with tempfile.TemporaryDirectory(prefix="ikc_cl30_") as td:
            tmp = Path(td)
            pyz = tmp / "ikc.pyz"
            subprocess.check_call(
                [sys.executable, "-B", str(REPO_ROOT / "tools/ikc/build_pyz.py"), "--out", str(pyz)],
                timeout=30,
            )
            clean_bin, _ = self._compile_cl(tmp, "clean", _CLEAN_CL)
            scratch_bin, _ = self._compile_cl(tmp, "scratch", _SCRATCH_CL)
            spill_bin, spill_log = self._compile_cl(
                tmp, "spill", _spill_cl(), "-cl-intel-128-GRF-per-thread"
            )
            self.assertIn("spilled around", spill_log)

            # Clean: exit 0, PASS
            r_clean_txt = _run_pyz_scan(pyz, clean_bin, as_json=False)
            self.assertEqual(r_clean_txt.returncode, 0, r_clean_txt.stdout + r_clean_txt.stderr)
            self.assertTrue(r_clean_txt.stdout.startswith("PASS [intel-xe]"), r_clean_txt.stdout)
            r_clean_json = _run_pyz_scan(pyz, clean_bin, as_json=True)
            self.assertEqual(r_clean_json.returncode, 0)
            self.assertEqual(json.loads(r_clean_json.stdout)["status"], "pass")

            # Scratch-only: exit 0, WARN
            r_scratch_txt = _run_pyz_scan(pyz, scratch_bin, as_json=False)
            self.assertEqual(r_scratch_txt.returncode, 0, r_scratch_txt.stdout + r_scratch_txt.stderr)
            self.assertTrue(r_scratch_txt.stdout.startswith("WARN [intel-xe]"), r_scratch_txt.stdout)
            self.assertIn("cl30_scratch", r_scratch_txt.stdout)
            r_scratch_json = _run_pyz_scan(pyz, scratch_bin, as_json=True)
            self.assertEqual(r_scratch_json.returncode, 0)
            sj = json.loads(r_scratch_json.stdout)
            self.assertEqual(sj["status"], "warn")
            self.assertEqual(sj["scratch_warnings"], 1)

            # Spilling: exit 1, FAIL + offender named
            r_spill_txt = _run_pyz_scan(pyz, spill_bin, as_json=False)
            self.assertEqual(r_spill_txt.returncode, 1, r_spill_txt.stdout + r_spill_txt.stderr)
            self.assertTrue(r_spill_txt.stdout.startswith("FAIL [intel-xe]"), r_spill_txt.stdout)
            self.assertIn("cl30_spill", r_spill_txt.stdout)
            r_spill_json = _run_pyz_scan(pyz, spill_bin, as_json=True)
            self.assertEqual(r_spill_json.returncode, 1)
            spj = json.loads(r_spill_json.stdout)
            self.assertEqual(spj["status"], "fail")
            self.assertGreater(spj["variants"][0]["spill_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
