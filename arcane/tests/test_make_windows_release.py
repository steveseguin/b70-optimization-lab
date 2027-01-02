# SPDX-License-Identifier: Apache-2.0
"""Tests for arcane/scripts/make_windows_release.ps1 and the Gemma 4 IKC blueprint (Wave HH)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "arcane" / "scripts" / "make_windows_release.ps1"
GEMMA4_BLUEPRINT = ROOT / "spec" / "ikc" / "blueprints" / "gemma4_ple_swa_v0.md"
LINT_POLICY = ROOT / "tools" / "ikc" / "bindings" / "lint_policy.json"

REQUIRED_SERVE_MODULES = (
    "universal_server.py",
    "audio_helper_server.py",
    "tts_helper_server.py",
    "host_ram.py",
    "residency.py",
    "ws_stdlib.py",
    "realtime_bridge.py",
    "vision_shm_ring.py",
    "omni_vision_policy.py",
    "connect_exporters.py",
)

CORE_DLLS = (
    "sycl9.dll",
    "libmmd.dll",
    "ur_win_proxy_loader.dll",
    "umf.dll",
    "libhwloc-15.dll",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _seed_build_dir(build_dir: Path, dlls: tuple[str, ...], *, include_tokenizer: bool = True) -> None:
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "arcane.exe").write_bytes(b"MZ\x90\x00" + b"ARCANE_STUB" * 16)
    if include_tokenizer:
        (build_dir / "arcane_tokenizer.exe").write_bytes(b"MZ\x90\x00" + b"TOK_STUB" * 8)
    for name in dlls:
        (build_dir / name).write_bytes(b"MZ\x90\x00" + name.encode("ascii"))
    (build_dir / "arcane-build-provenance.json").write_text(
        json.dumps({"aot_target": "intel_gpu_bmg_g31", "xe_lpg": False}, indent=2),
        encoding="utf-8",
    )


def _run_packager(build_dir: Path, out_dir: Path, *extra: str) -> subprocess.CompletedProcess:
    ps = shutil.which("powershell") or shutil.which("pwsh")
    assert ps is not None
    cmd = [
        ps, "-NoProfile", "-ExecutionPolicy", "Bypass",
        "-File", str(SCRIPT),
        "-BuildDir", str(build_dir),
        "-OutDir", str(out_dir),
        "-Version", "v2.11-universal",
        *extra,
    ]
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=60, check=False)


class TestMakeWindowsReleaseScriptStatic(unittest.TestCase):
    def test_script_and_gemma4_blueprint_exist_and_vendor_neutral(self):
        self.assertTrue(SCRIPT.is_file(), f"missing {SCRIPT}")
        script_text = SCRIPT.read_text(encoding="utf-8")
        for mod in REQUIRED_SERVE_MODULES:
            self.assertIn(mod, script_text, f"make_windows_release.ps1 missing serve module {mod}")
        self.assertIn("ur_loader_shared.dll", script_text)
        self.assertIn("ur_adapter_level_zero.dll", script_text)
        self.assertIn("VerifyBarePath", script_text)

        self.assertTrue(GEMMA4_BLUEPRINT.is_file(), f"missing {GEMMA4_BLUEPRINT}")
        bp_text = GEMMA4_BLUEPRINT.read_text(encoding="utf-8")
        self.assertIn("SPDX-License-Identifier: MIT-0", bp_text.splitlines()[0])
        policy = json.loads(LINT_POLICY.read_text(encoding="utf-8"))
        lower = bp_text.lower()
        for token in policy["tokens"]:
            self.assertNotIn(token.lower(), lower, f"banned vendor token {token!r} in {GEMMA4_BLUEPRINT}")


@unittest.skipUnless(os.name == "nt" and (shutil.which("powershell") or shutil.which("pwsh")),
                     "Windows PowerShell required")
class TestMakeWindowsReleaseExecution(unittest.TestCase):
    def test_oneapi_2026_3_package_manifest_sha256_and_9_serve_modules(self):
        with tempfile.TemporaryDirectory(prefix="arcane-winrel-263-") as td:
            bdir = Path(td) / "build"
            odir = Path(td) / "out"
            _seed_build_dir(bdir, (*CORE_DLLS, "ur_loader_shared.dll"))

            proc = _run_packager(bdir, odir)
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)

            pkg = "arcane-v2.11-universal-bmg_g31-win64-x86_64"
            zpath = odir / f"{pkg}.zip"
            self.assertTrue(zpath.is_file(), f"missing {zpath}")
            self.assertTrue((odir / "manifest.json").is_file())
            self.assertTrue((odir / "SHA256SUMS.txt").is_file())

            # Verify sidecar SHA256SUMS.txt matches zip + manifest.json
            sidecar_lines = [ln for ln in (odir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if ln]
            sidecar_map = {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in sidecar_lines}
            self.assertEqual(sidecar_map[f"{pkg}.zip"], _sha256_bytes(zpath.read_bytes()))
            self.assertEqual(sidecar_map["manifest.json"], _sha256_bytes((odir / "manifest.json").read_bytes()))

            # Inspect ZIP entries, manifest.json, and internal SHA256SUMS.txt
            with zipfile.ZipFile(zpath, "r") as zf:
                names = set(zf.namelist())
                manifest = json.loads(zf.read(f"{pkg}/manifest.json").decode("utf-8"))
                self.assertEqual(manifest["os"], "windows-x64")
                self.assertEqual(manifest["gpu_target"], "intel_gpu_bmg_g31")
                self.assertEqual(manifest["oneapi_runtime_mode"], "oneapi-2026.3+")
                self.assertTrue(manifest["sycl_bundled"])
                self.assertEqual(len(manifest["runtime_dlls"]), 6)
                self.assertIn("ur_loader_shared.dll", manifest["runtime_dlls"])
                for mod in REQUIRED_SERVE_MODULES:
                    self.assertIn(f"{pkg}/serve/{mod}", names)
                # Non-embed mode remains 100% backwards-compatible (no python/, cli/, tools/, b70-cli.cmd).
                self.assertFalse(any(n.startswith(f"{pkg}/python/") for n in names))
                self.assertFalse(any(n.startswith(f"{pkg}/cli/") for n in names))
                self.assertFalse(any(n.startswith(f"{pkg}/tools/") for n in names))
                self.assertNotIn(f"{pkg}/b70-cli.cmd", names)

                # Every internal SHA256SUMS.txt line must verify against ZIP member bytes
                sums = [ln for ln in zf.read(f"{pkg}/SHA256SUMS.txt").decode("utf-8").splitlines() if ln]
                self.assertGreaterEqual(len(sums), 18)
                for ln in sums:
                    digest, rel = ln.split("  ", 1)
                    self.assertEqual(_sha256_bytes(zf.read(f"{pkg}/{rel}")), digest, rel)

                # Every manifest binary & runtime DLL digest must match ZIP member bytes
                for section in ("binaries", "runtime_dlls", "server"):
                    for key, info in manifest[section].items():
                        rel = info["path"]
                        raw = zf.read(f"{pkg}/{rel}")
                        self.assertEqual(len(raw), info["bytes"], f"{section}.{key}")
                        self.assertEqual(_sha256_bytes(raw), info["sha256"], f"{section}.{key}")

    def test_oneapi_2026_2_split_ur_adapters_supported(self):
        with tempfile.TemporaryDirectory(prefix="arcane-winrel-262-") as td:
            bdir = Path(td) / "build"
            odir = Path(td) / "out"
            _seed_build_dir(bdir, (*CORE_DLLS, "ur_adapter_level_zero.dll", "ur_adapter_level_zero_v2.dll"))

            proc = _run_packager(bdir, odir)
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            manifest = json.loads((odir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["oneapi_runtime_mode"], "oneapi-2026.0-2026.2")
            self.assertEqual(len(manifest["runtime_dlls"]), 7)
            self.assertIn("ur_adapter_level_zero.dll", manifest["runtime_dlls"])
            self.assertIn("ur_adapter_level_zero_v2.dll", manifest["runtime_dlls"])

    def test_fail_closed_on_missing_mixed_or_zero_byte_dlls_and_missing_tokenizer(self):
        # 1) Mixed stale UR DLLs (ur_loader_shared.dll + ur_adapter_level_zero.dll)
        with tempfile.TemporaryDirectory(prefix="arcane-winrel-mix-") as td:
            bdir, odir = Path(td) / "build", Path(td) / "out"
            _seed_build_dir(bdir, (*CORE_DLLS, "ur_loader_shared.dll", "ur_adapter_level_zero.dll"))
            proc = _run_packager(bdir, odir)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("mixed UR runtime", proc.stdout + proc.stderr)

        # 2) Missing UR DLLs altogether
        with tempfile.TemporaryDirectory(prefix="arcane-winrel-nour-") as td:
            bdir, odir = Path(td) / "build", Path(td) / "out"
            _seed_build_dir(bdir, CORE_DLLS)
            proc = _run_packager(bdir, odir)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("ur_loader_shared.dll", proc.stdout + proc.stderr)

        # 3) Zero-byte DLL (broken symlink)
        with tempfile.TemporaryDirectory(prefix="arcane-winrel-zero-") as td:
            bdir, odir = Path(td) / "build", Path(td) / "out"
            _seed_build_dir(bdir, (*CORE_DLLS, "ur_loader_shared.dll"))
            (bdir / "umf.dll").write_bytes(b"")
            proc = _run_packager(bdir, odir)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("empty (0 bytes)", proc.stdout + proc.stderr)

        # 4) Missing arcane_tokenizer.exe
        with tempfile.TemporaryDirectory(prefix="arcane-winrel-notok-") as td:
            bdir, odir = Path(td) / "build", Path(td) / "out"
            _seed_build_dir(bdir, (*CORE_DLLS, "ur_loader_shared.dll"), include_tokenizer=False)
            proc = _run_packager(bdir, odir)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("arcane_tokenizer.exe", proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
