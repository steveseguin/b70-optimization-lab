# SPDX-License-Identifier: Apache-2.0
"""Tests for arcane/scripts/smoke_windows_release.ps1 (Windows 11 B70 qualification harness)."""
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
SCRIPT = ROOT / "arcane" / "scripts" / "smoke_windows_release.ps1"
SERVE_DIR = ROOT / "arcane" / "serve"

SERVE_MODULES = (
    "universal_server.py",
    "audio_helper_server.py",
    "tts_helper_server.py",
    "host_ram.py",
    "residency.py",
    "ws_stdlib.py",
    "realtime_bridge.py",
    "vision_shm_ring.py",
    "omni_vision_policy.py",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _build_synthetic_win11_zip(zip_path: Path, *, tamper_sha: bool = False) -> None:
    top = "arcane-v2.11-universal-bmg_g31-win64-x86_64"
    py_path = Path(shutil.which("python") or shutil.which("python3") or "").resolve()
    files: dict[str, bytes] = {
        "bin/arcane.exe": py_path.read_bytes(),
        "bin/arcane_tokenizer.exe": b"MZ-TOK",
        "bin/libmmd.dll": b"LIBMMD",
        "bin/sycl9.dll": b"SYCL9",
        "bin/ur_win_proxy_loader.dll": b"UR_PROXY",
        "bin/ur_loader_shared.dll": b"UR_SHARED",
        "bin/umf.dll": b"UMF",
        "bin/libhwloc-15.dll": b"HWLOC",
        "README.md": b"# Synthetic Win11 Release Bundle\n",
    }
    # Stage python3*.dll & vcruntime140*.dll beside synthetic bin/arcane.exe so bare-PATH --help works.
    for pat in ("python3*.dll", "vcruntime140*.dll"):
        for dll in py_path.parent.glob(pat):
            if dll.is_file():
                files[f"bin/{dll.name}"] = dll.read_bytes()
    for mod in SERVE_MODULES:
        files[f"serve/{mod}"] = (SERVE_DIR / mod).read_bytes()

    manifest = {
        "format": "b70-runtime-release-v1",
        "release": "arcane-v2.11-universal",
        "tag": "arcane-v2.11-universal",
        "gpu_target": "intel_gpu_bmg_g31",
        "gpu_target_name": "bmg_g31",
        "oneapi_runtime_mode": "oneapi-2026.3+",
        "binaries": {
            "engine": {
                "path": "bin/arcane.exe",
                "bytes": len(files["bin/arcane.exe"]),
                "sha256": _sha256_bytes(files["bin/arcane.exe"]),
            }
        },
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")

    sum_lines = []
    for rel in sorted(files):
        digest = _sha256_bytes(files[rel])
        if tamper_sha and rel == "README.md":
            digest = "0" * 64
        sum_lines.append(f"{digest}  {rel}\n")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, blob in files.items():
            zf.writestr(f"{top}/{rel}", blob)
        zf.writestr(f"{top}/SHA256SUMS.txt", "".join(sum_lines).encode("utf-8"))


class TestSmokeWindowsReleaseScript(unittest.TestCase):
    def test_script_exists_and_declares_required_contract(self):
        self.assertTrue(SCRIPT.is_file(), f"missing {SCRIPT}")
        text = SCRIPT.read_text(encoding="utf-8")
        for token in (
            "$ReleaseZip",
            "$ModelPath",
            "$MockEngineDryRun",
            "$OutJson",
            "SHA256SUMS.txt",
            "manifest.json",
            "C:\\Windows\\System32;C:\\Windows",
            "/health",
            "/v1/models",
            "/v1/messages",
            "/v1/responses",
            "/v1/chat/completions",
            "response.output_text.delta",
            "response.completed",
            "temp_pruned",
            "orphans",
        ):
            self.assertIn(token, text, f"missing contract token {token!r}")

    @unittest.skipUnless(os.name == "nt", "Windows PowerShell execution test runs on Windows")
    def test_mock_engine_dry_run_end_to_end_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory(prefix="smoke_win11_test_") as td:
            tdir = Path(td)
            good_zip = tdir / "good.zip"
            bad_zip = tdir / "tampered.zip"
            out_json = tdir / "receipt.json"
            _build_synthetic_win11_zip(good_zip, tamper_sha=False)
            _build_synthetic_win11_zip(bad_zip, tamper_sha=True)

            # 1) Full end-to-end -MockEngineDryRun passes all 5 HTTP endpoints, 0 orphans, temp pruned.
            res = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(SCRIPT),
                    "-ReleaseZip",
                    str(good_zip),
                    "-MockEngineDryRun",
                    "-OutJson",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
            receipt = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(receipt["ok"], receipt)
            self.assertEqual(receipt["mode"], "mock_engine_dry_run")
            self.assertTrue(receipt["manifest_verified"])
            self.assertGreaterEqual(receipt["sha256sums_verified"], 18)
            self.assertEqual(receipt["bare_path_engine_rc"], 0)
            self.assertEqual(receipt["orphans"], 0)
            self.assertTrue(receipt["temp_pruned"])
            self.assertIsNotNone(receipt["load_s"])
            self.assertIsNotNone(receipt["ttft_ms"])
            self.assertIsNotNone(receipt["tok_per_s"])
            for ep in ("health", "models", "messages", "responses_non_stream", "responses_sse", "chat_completions"):
                self.assertTrue(receipt["checks"][ep]["ok"], f"endpoint {ep} failed: {receipt}")

            # 2) Tampered SHA256SUMS.txt fails closed (rc=1) and still prunes temp dir.
            res_bad = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(SCRIPT),
                    "-ReleaseZip",
                    str(bad_zip),
                    "-MockEngineDryRun",
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(res_bad.returncode, 1, res_bad.stdout + res_bad.stderr)
            bad_doc = json.loads(res_bad.stdout)
            self.assertFalse(bad_doc["ok"])
            self.assertIn("SHA256SUMS.txt mismatch", bad_doc["error"])
            self.assertTrue(bad_doc["temp_pruned"])


if __name__ == "__main__":
    unittest.main()
