# SPDX-License-Identifier: Apache-2.0
"""Tests for IKC v2 MIT-0 pure C99 zero-allocation SDK and SARIF 2.1.0 / badge reporting."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
PYZ = ROOT / "ikc" / "ikc.pyz"
REF_DIR = ROOT / "spec" / "ikc" / "reference"
SDK_FILES = (
    REF_DIR / "ikc_core.h",
    REF_DIR / "ikc_conformance.h",
    REF_DIR / "ikc_selftest.c",
)
SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"
HEAP_TOKENS = re.compile(r"\b(?:malloc|calloc|realloc|free)\b")
COLOR_HEX = {
    "brightgreen": "#4c1",
    "yellow": "#dfb317",
    "red": "#e05d44",
}


def run_pyz(*args, cwd=None, stdin_text=None):
    env = dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(
        [sys.executable, "-I", "-S", str(PYZ), *args],
        cwd=cwd or ROOT,
        env=env,
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=30,
    )


def find_msvc_vcvars():
    if os.name != "nt":
        return None
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / (
        r"Microsoft Visual Studio\Installer\vswhere.exe"
    )
    if not vswhere.is_file():
        return None
    proc = subprocess.run(
        [str(vswhere), "-latest", "-property", "installationPath"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    install = proc.stdout.strip()
    if not install:
        return None
    vcvars = Path(install) / r"VC\Auxiliary\Build\vcvars64.bat"
    return vcvars if vcvars.is_file() else None


class TestIkcV2C99Sdk(unittest.TestCase):
    def test_mit0_headers_zero_heap_and_vendor_neutral(self):
        policy = json.loads((ROOT / "tools/ikc/bindings/lint_policy.json").read_text(encoding="utf-8"))
        banned = [
            re.compile(
                (r"(?<!\w)" if not w.startswith(".") else "")
                + re.escape(w)
                + (r"(?!\w)" if not w.endswith("_") else ""),
                re.I,
            )
            for w in policy["tokens"]
        ]
        for path in SDK_FILES:
            self.assertTrue(path.is_file(), f"missing SDK file: {path}")
            text = path.read_text(encoding="utf-8")
            first_line = text.splitlines()[0]
            self.assertEqual(first_line, "/* SPDX-License-Identifier: MIT-0 */", str(path))
            heap_hits = HEAP_TOKENS.findall(text)
            self.assertEqual(heap_hits, [], f"heap allocation token(s) in {path}: {heap_hits}")
            for pat in banned:
                hit = pat.search(text)
                self.assertIsNone(hit, f"banned vendor token {hit[0] if hit else ''!r} in {path}")

    def test_compile_and_run_selftest_host_only_no_fma(self):
        src = REF_DIR / "ikc_selftest.c"
        with tempfile.TemporaryDirectory(prefix="ikc-sdk-") as tmp:
            tmp_path = Path(tmp)
            cc = shutil.which("gcc") or shutil.which("clang")
            if cc and os.name != "nt":
                for tag, extra_flags in (
                    ("host_nofma", ["-DIKC_HOST_ONLY", "-DIKC_NO_FMA", "-ffp-contract=off"]),
                    ("default", []),
                ):
                    exe = tmp_path / f"ikc_selftest_{tag}"
                    comp = subprocess.run(
                        [cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
                         *extra_flags, str(src), "-o", str(exe), "-lm"],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    self.assertEqual(comp.returncode, 0, comp.stdout + comp.stderr)
                    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=15)
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                    self.assertIn("fails=0", run.stdout)
            else:
                vcvars = find_msvc_vcvars()
                if vcvars is None:
                    self.skipTest("no gcc/clang or MSVC compiler available")
                for tag, extra_flags in (
                    ("host_nofma", "/DIKC_HOST_ONLY /DIKC_NO_FMA"),
                    ("default", ""),
                ):
                    exe = tmp_path / f"ikc_selftest_{tag}.exe"
                    obj = tmp_path / f"ikc_selftest_{tag}.obj"
                    bat = tmp_path / f"build_{tag}.bat"
                    bat.write_text(
                        "@echo off\r\n"
                        f'call "{vcvars}" >nul || exit /b %errorlevel%\r\n'
                        f'cl /nologo /std:c11 /O2 /W4 /WX /fp:precise {extra_flags} '
                        f'"{src}" /Fe:"{exe}" /Fo:"{obj}" || exit /b %errorlevel%\r\n'
                        f'"{exe}"\r\n',
                        encoding="utf-8",
                    )
                    proc = subprocess.run(
                        ["cmd", "/c", str(bat)],
                        capture_output=True,
                        text=True,
                        timeout=45,
                    )
                    self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                    self.assertIn("fails=0", proc.stdout)

    def test_subgroup_reduce_canary_api_and_selftest_coverage(self):
        conformance_h = (REF_DIR / "ikc_conformance.h").read_text(encoding="utf-8")
        selftest_c = (REF_DIR / "ikc_selftest.c").read_text(encoding="utf-8")
        self.assertIn("ikc_expected_subgroup_canary_sum", conformance_h)
        self.assertIn("ikc_eval_subgroup_reduce_canary_f32", conformance_h)
        self.assertIn("528.0f", conformance_h)
        self.assertIn("136.0f", conformance_h)
        self.assertIn("3661.0 (PAL,LC)", conformance_h)
        self.assertIn("gfx1200", conformance_h)
        self.assertIn("test_subgroup_reduce_canary", selftest_c)
        self.assertIn("2080.0f", selftest_c)


class TestIkcSarifAndBadge(unittest.TestCase):
    def assert_valid_sarif(self, doc, expected_levels=None, allow_empty=False):
        self.assertEqual(doc.get("$schema"), SARIF_SCHEMA)
        self.assertEqual(doc.get("version"), "2.1.0")
        runs = doc.get("runs")
        self.assertIsInstance(runs, list)
        self.assertEqual(len(runs), 1)
        driver = runs[0]["tool"]["driver"]
        self.assertEqual(driver.get("name"), "IKC")
        self.assertIsInstance(driver.get("version"), str)
        self.assertTrue(driver["version"])
        rules = driver.get("rules")
        self.assertIsInstance(rules, list)
        self.assertTrue(rules, "SARIF driver.rules must be non-empty")
        rule_ids = set()
        for rule in rules:
            self.assertIn("id", rule)
            self.assertTrue(rule["shortDescription"]["text"])
            rule_ids.add(rule["id"])
        results = runs[0].get("results")
        self.assertIsInstance(results, list)
        if not allow_empty and expected_levels is not None:
            self.assertEqual(len(results), len(expected_levels), results)
        for item in results:
            self.assertIn(item["ruleId"], rule_ids)
            self.assertIn(item["level"], ("error", "warning", "note"))
            self.assertTrue(item["message"]["text"])
            loc = item["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
            self.assertTrue(loc)
        if expected_levels is not None:
            self.assertEqual([r["level"] for r in results], expected_levels)

    def assert_valid_badge_json(self, doc, expected_color):
        self.assertEqual(doc.get("schemaVersion"), 1)
        self.assertEqual(doc.get("label"), "IKC")
        self.assertIsInstance(doc.get("message"), str)
        self.assertTrue(doc["message"])
        self.assertEqual(doc.get("color"), expected_color)
        return doc["message"]

    def assert_valid_badge_svg(self, text, expected_color, expected_substr):
        root = ET.fromstring(text)
        self.assertTrue(root.tag.endswith("svg"))
        self.assertIn("IKC", text)
        self.assertIn(expected_substr, text)
        self.assertIn(COLOR_HEX[expected_color], text)

    def test_check_demo_sarif_and_badges_file_and_stdout(self):
        with tempfile.TemporaryDirectory(prefix="ikc-rep-") as tmp:
            tdir = Path(tmp)
            sarif_p = tdir / "demo.sarif"
            badge_json_p = tdir / "badge.json"
            badge_svg_p = tdir / "badge.svg"
            res = run_pyz(
                "check", "--demo",
                "--sarif", str(sarif_p),
                "--badge", str(badge_json_p),
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assert_valid_sarif(json.loads(sarif_p.read_text(encoding="utf-8")), [])
            msg = self.assert_valid_badge_json(json.loads(badge_json_p.read_text(encoding="utf-8")), "brightgreen")

            res_svg = run_pyz("check", "--demo", "--badge", str(badge_svg_p))
            self.assertEqual(res_svg.returncode, 0, res_svg.stdout + res_svg.stderr)
            self.assert_valid_badge_svg(badge_svg_p.read_text(encoding="utf-8"), "brightgreen", msg)

            res_sarif_stdout = run_pyz("check", "--demo", "--sarif", "-")
            self.assertEqual(res_sarif_stdout.returncode, 0, res_sarif_stdout.stderr)
            self.assert_valid_sarif(json.loads(res_sarif_stdout.stdout), [])

            res_badge_stdout = run_pyz("check", "--demo", "--badge", "-")
            self.assertEqual(res_badge_stdout.returncode, 0, res_badge_stdout.stderr)
            self.assert_valid_badge_json(json.loads(res_badge_stdout.stdout), "brightgreen")

            res_badge_svg_stdout = run_pyz("check", "--demo", "--badge", "-", "--badge-format", "svg")
            self.assertEqual(res_badge_svg_stdout.returncode, 0, res_badge_svg_stdout.stderr)
            self.assert_valid_badge_svg(res_badge_svg_stdout.stdout, "brightgreen", "pass")

            res_conflict = run_pyz("check", "--demo", "--sarif", "-", "--badge", "-")
            self.assertNotEqual(res_conflict.returncode, 0)

    def test_scan_pass_warn_fail_and_unsupported(self):
        with tempfile.TemporaryDirectory(prefix="ikc-scan-") as tmp:
            tdir = Path(tmp)
            sarif_p = tdir / "scan.sarif"
            badge_p = tdir / "scan.badge.json"
            svg_p = tdir / "scan.badge.svg"

            # PASS
            r_ok = run_pyz(
                "scan", "--log", "-", "--profile", "intel-xe",
                "--sarif", str(sarif_p), "--badge", str(badge_p),
                stdin_text="Build succeeded.\n",
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
            self.assert_valid_sarif(json.loads(sarif_p.read_text(encoding="utf-8")), [])
            self.assert_valid_badge_json(json.loads(badge_p.read_text(encoding="utf-8")), "brightgreen")

            # WARN (scratch memory usage)
            r_warn = run_pyz(
                "scan", "--log", "-", "--profile", "intel-xe",
                "--sarif", str(sarif_p), "--badge", str(svg_p),
                stdin_text=(
                    "Compilation from IR - skipping loading of FCL\n"
                    "Kernel gdn_recurrence: SIMD16, 128 GRFs, spill_bytes=0, scratch_size=2048\n"
                    "Build succeeded.\n"
                ),
            )
            self.assertEqual(r_warn.returncode, 0, r_warn.stdout + r_warn.stderr)
            wsarif = json.loads(sarif_p.read_text(encoding="utf-8"))
            self.assert_valid_sarif(wsarif, ["warning"])
            self.assertEqual(wsarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]["startLine"], 2)
            self.assert_valid_badge_svg(svg_p.read_text(encoding="utf-8"), "yellow", "warn")

            # FAIL (spill)
            r_fail = run_pyz(
                "scan", "--log", "-", "--profile", "intel-xe",
                "--sarif", str(sarif_p), "--badge", str(badge_p),
                stdin_text=(
                    "Compilation from IR - skipping loading of FCL\n"
                    "warning: kernel 'mla_decode_bad' spilled around 128 bytes (SIMD16, GRF=256)\n"
                    "Build succeeded.\n"
                ),
            )
            self.assertEqual(r_fail.returncode, 1, r_fail.stdout + r_fail.stderr)
            fsarif = json.loads(sarif_p.read_text(encoding="utf-8"))
            self.assert_valid_sarif(fsarif, ["error"])
            self.assertEqual(fsarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]["startLine"], 2)
            self.assert_valid_badge_json(json.loads(badge_p.read_text(encoding="utf-8")), "red")

            # UNSUPPORTED (SPIR-V passed to vulkan profile)
            spv = tdir / "dummy.spv"
            spv.write_bytes(b"\x03\x02\x23\x07" + b"\x00" * 64)
            r_unsup = run_pyz(
                "scan", str(spv), "--profile", "vulkan",
                "--sarif", str(sarif_p), "--badge", str(badge_p),
            )
            self.assertEqual(r_unsup.returncode, 5, r_unsup.stdout + r_unsup.stderr)
            self.assert_valid_sarif(json.loads(sarif_p.read_text(encoding="utf-8")), ["warning"])
            msg = self.assert_valid_badge_json(json.loads(badge_p.read_text(encoding="utf-8")), "yellow")
            self.assertEqual(msg, "unsupported")

    def test_layout_oracle_verify_and_compare_sarif_and_badge(self):
        with tempfile.TemporaryDirectory(prefix="ikc-gates-") as tmp:
            tdir = Path(tmp)
            sarif_p = tdir / "gate.sarif"
            badge_p = tdir / "gate.json"
            svg_p = tdir / "gate.svg"

            r_layout = run_pyz(
                "check-layout", "ikc:layout/q8_0-planar@1",
                "--sarif", str(sarif_p), "--badge", str(badge_p),
            )
            self.assertEqual(r_layout.returncode, 0, r_layout.stdout + r_layout.stderr)
            self.assert_valid_sarif(json.loads(sarif_p.read_text(encoding="utf-8")), [])
            self.assert_valid_badge_json(json.loads(badge_p.read_text(encoding="utf-8")), "brightgreen")

            r_oracle = run_pyz(
                "check-oracle", "q8_0_planar_gemv_exact_v0",
                "--sarif", str(sarif_p), "--badge", str(svg_p),
            )
            self.assertEqual(r_oracle.returncode, 0, r_oracle.stdout + r_oracle.stderr)
            self.assert_valid_sarif(json.loads(sarif_p.read_text(encoding="utf-8")), [])
            self.assert_valid_badge_svg(svg_p.read_text(encoding="utf-8"), "brightgreen", "pass")

            bad_runner = tdir / "fail_runner.py"
            bad_runner.write_text("import sys; sys.exit(2)\n", encoding="utf-8")
            cmd = f'"{sys.executable}" "{bad_runner}"'
            r_verify = run_pyz("verify", "--cmd", cmd, "--sarif", str(sarif_p), "--badge", str(svg_p))
            self.assertEqual(r_verify.returncode, 1, r_verify.stdout + r_verify.stderr)
            vsarif = json.loads(sarif_p.read_text(encoding="utf-8"))
            self.assert_valid_sarif(vsarif, allow_empty=False)
            self.assertGreater(len(vsarif["runs"][0]["results"]), 0)
            self.assertTrue(all(r["level"] == "error" for r in vsarif["runs"][0]["results"]))
            self.assert_valid_badge_svg(svg_p.read_text(encoding="utf-8"), "red", "fail")

            # Compare clean vs warn and clean vs fail
            base_p = tdir / "base.json"
            warn_p = tdir / "warn.json"
            fail_p = tdir / "fail.json"
            base_p.write_text(json.dumps({"profile_id": "intel-xe", "status": "pass", "spills": 0, "scratch_warnings": 0}))
            warn_p.write_text(json.dumps({"profile_id": "intel-xe", "status": "warn", "spills": 0, "scratch_warnings": 1}))
            fail_p.write_text(json.dumps({"profile_id": "intel-xe", "status": "fail", "spills": 2, "scratch_warnings": 0}))

            r_cw = run_pyz("compare", str(base_p), str(warn_p), "--sarif", str(sarif_p), "--badge", str(badge_p))
            self.assertEqual(r_cw.returncode, 0, r_cw.stdout + r_cw.stderr)
            self.assert_valid_sarif(json.loads(sarif_p.read_text(encoding="utf-8")), ["warning"])
            self.assert_valid_badge_json(json.loads(badge_p.read_text(encoding="utf-8")), "yellow")

            r_cf = run_pyz("compare", str(base_p), str(fail_p), "--json", "--sarif", str(sarif_p), "--badge", str(badge_p))
            self.assertEqual(r_cf.returncode, 1, r_cf.stdout + r_cf.stderr)
            self.assert_valid_sarif(json.loads(sarif_p.read_text(encoding="utf-8")), ["error"])
            self.assert_valid_badge_json(json.loads(badge_p.read_text(encoding="utf-8")), "red")


if __name__ == "__main__":
    unittest.main(verbosity=2)
