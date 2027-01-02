# SPDX-License-Identifier: Apache-2.0
"""Tests for arcane/scripts/make_windows_release.ps1 zero-Python / embeddable Python support."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "arcane" / "scripts" / "make_windows_release.ps1"

CORE_DLLS = (
    "sycl9.dll",
    "libmmd.dll",
    "ur_win_proxy_loader.dll",
    "ur_loader_shared.dll",
    "umf.dll",
    "libhwloc-15.dll",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _seed_build_dir(build_dir: Path) -> None:
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "arcane.exe").write_bytes(b"MZ\x90\x00" + b"ARCANE_STUB" * 16)
    (build_dir / "arcane_tokenizer.exe").write_bytes(b"MZ\x90\x00" + b"TOK_STUB" * 8)
    for name in CORE_DLLS:
        (build_dir / name).write_bytes(b"MZ\x90\x00" + name.encode("ascii"))
    (build_dir / "arcane-build-provenance.json").write_text(
        json.dumps({"aot_target": "intel_gpu_bmg_g31", "xe_lpg": False}, indent=2),
        encoding="utf-8",
    )


def _make_zip(zip_path: Path, entries: dict[str, bytes]) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, data in entries.items():
            zf.writestr(rel, data)


def _run_packager(
    build_dir: Path,
    out_dir: Path,
    *extra: str,
    version: str | None = None,
) -> subprocess.CompletedProcess[str]:
    ps = shutil.which("powershell") or shutil.which("pwsh")
    assert ps is not None
    cmd = [
        ps,
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(SCRIPT),
        "-BuildDir",
        str(build_dir),
        "-OutDir",
        str(out_dir),
    ]
    if version is not None:
        cmd.extend(["-Version", version])
    cmd.extend(extra)
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120, check=False)


def _bare_windows_env(extra_path: str = "") -> dict[str, str]:
    sysroot = os.environ.get("SystemRoot", r"C:\Windows")
    path = f"{sysroot}\\System32;{sysroot}"
    if extra_path:
        path = f"{extra_path};{path}"
    env = {"SystemRoot": sysroot, "PATH": path, "PATHEXT": ".COM;.EXE;.BAT;.CMD"}
    if "TEMP" in os.environ:
        env["TEMP"] = os.environ["TEMP"]
    if "TMP" in os.environ:
        env["TMP"] = os.environ["TMP"]
    return env


def _run_cmd_launcher(launcher: Path, args: list[str], *, env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess[str]:
    cmd_exe = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "cmd.exe"
    return subprocess.run(
        [str(cmd_exe), "/d", "/c", str(launcher), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


class TestWinEmbedPythonStatic(unittest.TestCase):
    def test_v212_default_and_embed_python_contract(self):
        text = SCRIPT.read_text(encoding="utf-8")
        for token in (
            "[string]$Version = 'v2.12-universal'",
            "[string]$EmbedPythonZip = ''",
            "[string]$EmbedPythonSha256 = ''",
            "arcane-serve.cmd",
            r"python\python.exe",
            "where python",
            "where py",
            "-I -B",
            "--engine-bin",
            "python_bundled",
            "python_runtime",
            "10/10 Linux v2.12 parity",
            "connect_exporters.py",
            "b70-cli.cmd",
            "../serve",
            "../cli",
            "../tools",
            "tools/contrib_kit.ps1",
            "tools/gguf_security_preflight.py",
            "PYTHONUTF8=1",
            "PYTHONIOENCODING=utf-8",
            "B70_CLI_NAME=b70-cli.cmd",
            "For HTTP /ui",
            "exit /b 2",
        ):
            self.assertIn(token, text, f"missing contract token {token!r} in {SCRIPT}")
        self.assertNotIn("Linux v2.11 parity", text)


@unittest.skipUnless(os.name == "nt" and (shutil.which("powershell") or shutil.which("pwsh")),
                     "Windows PowerShell required")
class TestWinEmbedPythonPackaging(unittest.TestCase):
    def test_default_v212_without_embed_has_launcher_and_python_bundled_false(self):
        with tempfile.TemporaryDirectory(prefix="arcane-noembed-") as td:
            bdir = Path(td) / "build"
            odir = Path(td) / "out"
            _seed_build_dir(bdir)

            proc = _run_packager(bdir, odir)
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)

            pkg = "arcane-v2.12-universal-bmg_g31-win64-x86_64"
            zpath = odir / f"{pkg}.zip"
            self.assertTrue(zpath.is_file(), f"missing {zpath}")

            with zipfile.ZipFile(zpath, "r") as zf:
                names = set(zf.namelist())
                self.assertIn(f"{pkg}/arcane-serve.cmd", names)
                self.assertFalse(any(n.startswith(f"{pkg}/python/") for n in names))

                cmd_bytes = zf.read(f"{pkg}/arcane-serve.cmd")
                self.assertIn(b"\r\n", cmd_bytes)
                cmd_text = cmd_bytes.decode("ascii")
                self.assertIn(r"%ARCANE_ROOT%python\python.exe", cmd_text)
                self.assertIn("--engine-bin", cmd_text)
                self.assertIn("exit /b 2", cmd_text)

                manifest = json.loads(zf.read(f"{pkg}/manifest.json").decode("utf-8"))
                self.assertEqual(manifest["version"], "v2.12-universal")
                self.assertFalse(manifest["python_bundled"])
                self.assertNotIn("python_runtime", manifest)
                self.assertEqual(manifest["launcher"]["path"], "arcane-serve.cmd")
                self.assertEqual(manifest["launcher"]["sha256"], _sha256_bytes(cmd_bytes))

                sums = [ln for ln in zf.read(f"{pkg}/SHA256SUMS.txt").decode("utf-8").splitlines() if ln]
                sum_map = {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in sums}
                self.assertEqual(sum_map["arcane-serve.cmd"], _sha256_bytes(cmd_bytes))
                for rel, digest in sum_map.items():
                    self.assertEqual(_sha256_bytes(zf.read(f"{pkg}/{rel}")), digest, rel)

    def test_embed_python_zip_bundles_all_files_updates_manifest_and_sha256sums(self):
        with tempfile.TemporaryDirectory(prefix="arcane-embed-") as td:
            bdir = Path(td) / "build"
            odir = Path(td) / "out"
            pyzip = Path(td) / "synthetic-python-embed.zip"
            _seed_build_dir(bdir)

            embed_files = {
                "python.exe": b"MZ\x90\x00SYNTH_PY",
                "python312._pth": b"python312.zip\r\n.\r\n",
                "python312.zip": b"PK\x05\x06" + b"\x00" * 18,
                "DLLs/sample.pyd": b"MZ\x90\x00PYD",
            }
            _make_zip(pyzip, embed_files)
            pyzip_sha = _sha256_bytes(pyzip.read_bytes())

            proc = _run_packager(
                bdir,
                odir,
                "-EmbedPythonZip",
                str(pyzip),
                "-EmbedPythonSha256",
                pyzip_sha.upper(),
                "-SkipPillow",
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)

            pkg = "arcane-v2.12-universal-bmg_g31-win64-x86_64"
            zpath = odir / f"{pkg}.zip"
            with zipfile.ZipFile(zpath, "r") as zf:
                manifest = json.loads(zf.read(f"{pkg}/manifest.json").decode("utf-8"))
                self.assertTrue(manifest["python_bundled"])
                self.assertIn("bundled Windows embeddable Python", manifest["python_deps"])
                pr = manifest["python_runtime"]
                self.assertEqual(pr["path"], "python/python.exe")
                self.assertEqual(pr["source_zip"], pyzip.name)
                self.assertEqual(pr["source_sha256"], pyzip_sha)
                self.assertEqual(pr["files"], len(embed_files))
                patched_pth = b"python312.zip\r\n.\r\n../serve\r\n../cli\r\n../tools\r\n"
                expected_embed = dict(embed_files)
                expected_embed["python312._pth"] = patched_pth
                self.assertEqual(pr["total_bytes"], sum(len(v) for v in expected_embed.values()))

                # Unified portable ZIP includes cli/b70, cli/b70_cli/*.py, b70-cli.cmd, and tools/.
                names = set(zf.namelist())
                self.assertIn(f"{pkg}/b70-cli.cmd", names)
                self.assertIn(f"{pkg}/cli/b70", names)
                self.assertIn(f"{pkg}/tools/contrib_kit.ps1", names)
                self.assertIn(f"{pkg}/tools/gguf_security_preflight.py", names)
                expected_cli_py = sorted(p.name for p in (ROOT / "cli" / "b70_cli").glob("*.py"))
                self.assertGreater(len(expected_cli_py), 0)
                for py_name in expected_cli_py:
                    self.assertIn(f"{pkg}/cli/b70_cli/{py_name}", names)
                self.assertEqual(manifest["cli_launcher"]["path"], "b70-cli.cmd")
                self.assertEqual(manifest["cli_bundle"]["modules"], len(expected_cli_py))
                self.assertEqual(
                    manifest["tools_bundle"]["files"],
                    ["tools/contrib_kit.ps1", "tools/gguf_security_preflight.py"],
                )
                cli_cmd_bytes = zf.read(f"{pkg}/b70-cli.cmd")
                self.assertIn(b"\r\n", cli_cmd_bytes)
                self.assertIn(b"cli\\b70", cli_cmd_bytes)
                self.assertIn(b'set "PYTHONUTF8=1"', cli_cmd_bytes)
                self.assertIn(b'set "PYTHONIOENCODING=utf-8"', cli_cmd_bytes)
                self.assertIn(b'set "B70_CLI_NAME=b70-cli.cmd"', cli_cmd_bytes)

                sums = [ln for ln in zf.read(f"{pkg}/SHA256SUMS.txt").decode("utf-8").splitlines() if ln]
                sum_map = {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in sums}
                for rel, raw in expected_embed.items():
                    pkg_rel = f"python/{rel}"
                    self.assertIn(pkg_rel, sum_map, f"missing {pkg_rel} in SHA256SUMS.txt")
                    self.assertEqual(zf.read(f"{pkg}/{pkg_rel}"), raw, pkg_rel)
                    self.assertEqual(sum_map[pkg_rel], _sha256_bytes(raw), pkg_rel)
                for rel, digest in sum_map.items():
                    self.assertEqual(_sha256_bytes(zf.read(f"{pkg}/{rel}")), digest, rel)

    def test_embed_python_fail_closed_validation(self):
        with tempfile.TemporaryDirectory(prefix="arcane-embed-bad-") as td:
            bdir = Path(td) / "build"
            odir = Path(td) / "out"
            _seed_build_dir(bdir)

            # 1) -EmbedPythonSha256 without -EmbedPythonZip
            proc = _run_packager(bdir, odir, "-EmbedPythonSha256", "0" * 64)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("-EmbedPythonSha256 requires -EmbedPythonZip", proc.stdout + proc.stderr)

            # 2) SHA-256 mismatch
            good_zip = Path(td) / "good.zip"
            _make_zip(good_zip, {"python.exe": b"MZ\x90\x00PY"})
            proc = _run_packager(bdir, odir, "-EmbedPythonZip", str(good_zip), "-EmbedPythonSha256", "a" * 64)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("SHA-256 mismatch", proc.stdout + proc.stderr)

            # 3) Missing python.exe
            nopy_zip = Path(td) / "nopy.zip"
            _make_zip(nopy_zip, {"python312._pth": b".\r\n"})
            proc = _run_packager(bdir, odir, "-EmbedPythonZip", str(nopy_zip))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("missing non-empty top-level python.exe", proc.stdout + proc.stderr)

            # 4) ZipSlip path traversal rejected
            slip_zip = Path(td) / "slip.zip"
            _make_zip(slip_zip, {"python.exe": b"MZ", "../evil.txt": b"boom"})
            proc = _run_packager(bdir, odir, "-EmbedPythonZip", str(slip_zip))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Unsafe path segment", proc.stdout + proc.stderr)

            # 5) Duplicate normalized entry rejected
            dup_zip = Path(td) / "dup.zip"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with zipfile.ZipFile(dup_zip, "w") as zf:
                    zf.writestr("python.exe", b"MZ1")
                    zf.writestr("sub/a.txt", b"1")
                    zf.writestr("sub\\a.txt", b"2")
            proc = _run_packager(bdir, odir, "-EmbedPythonZip", str(dup_zip), "-SkipPillow")
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Duplicate entry", proc.stdout + proc.stderr)

            # 6) -EmbedPillowWheel requires -EmbedPythonZip, conflicts with -SkipPillow, rejects non-.whl & ZipSlip
            good_whl = Path(td) / "pillow-13.1.0-cp312-cp312-win_amd64.whl"
            _make_zip(good_whl, {"PIL/__init__.py": b"__version__='13.1.0'\n"})
            proc = _run_packager(bdir, odir, "-EmbedPillowWheel", str(good_whl))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("-EmbedPillowWheel requires -EmbedPythonZip", proc.stdout + proc.stderr)

            proc = _run_packager(bdir, odir, "-EmbedPythonZip", str(good_zip), "-EmbedPillowWheel", str(good_whl), "-SkipPillow")
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("cannot be combined with -SkipPillow", proc.stdout + proc.stderr)

            bad_ext = Path(td) / "pillow.zip"
            _make_zip(bad_ext, {"PIL/__init__.py": b"x"})
            proc = _run_packager(bdir, odir, "-EmbedPythonZip", str(good_zip), "-EmbedPillowWheel", str(bad_ext))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Expected a .whl file", proc.stdout + proc.stderr)

            slip_whl = Path(td) / "pillow-bad-cp312-cp312-win_amd64.whl"
            _make_zip(slip_whl, {"../evil.py": b"boom"})
            proc = _run_packager(bdir, odir, "-EmbedPythonZip", str(good_zip), "-EmbedPillowWheel", str(slip_whl))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Unsafe path segment in Pillow wheel", proc.stdout + proc.stderr)

    def test_embed_pillow_wheel_explicit_and_sibling_autodiscovery(self):
        with tempfile.TemporaryDirectory(prefix="arcane-pillow-") as td:
            bdir = Path(td) / "build"
            odir = Path(td) / "out"
            pyzip = Path(td) / "synthetic-python-embed.zip"
            whl = Path(td) / "pillow-13.1.0-cp312-cp312-win_amd64.whl"
            _seed_build_dir(bdir)
            embed_files = {
                "python.exe": b"MZ\x90\x00SYNTH_PY",
                "python312._pth": b"python312.zip\r\n.\r\n",
                "python312.zip": b"PK\x05\x06" + b"\x00" * 18,
            }
            whl_files = {
                "PIL/__init__.py": b"__version__ = '13.1.0'\n",
                "PIL/Image.py": b"# stub\n",
                "pillow-13.1.0.dist-info/METADATA": b"Name: pillow\nVersion: 13.1.0\n",
            }
            _make_zip(pyzip, embed_files)
            _make_zip(whl, whl_files)
            whl_sha = _sha256_bytes(whl.read_bytes())

            # Test sibling auto-discovery (no -EmbedPillowWheel flag passed!)
            proc = _run_packager(bdir, odir, "-EmbedPythonZip", str(pyzip))
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)

            pkg = "arcane-v2.12-universal-bmg_g31-win64-x86_64"
            with zipfile.ZipFile(odir / f"{pkg}.zip", "r") as zf:
                manifest = json.loads(zf.read(f"{pkg}/manifest.json").decode("utf-8"))
                self.assertIn("Pillow", manifest["python_deps"])
                pr = manifest["python_runtime"]
                self.assertEqual(pr["files"], len(embed_files) + len(whl_files))
                pil_meta = pr["pillow"]
                self.assertEqual(pil_meta["source_wheel"], whl.name)
                self.assertEqual(pil_meta["source_sha256"], whl_sha)
                self.assertEqual(pil_meta["site_packages"], "python/Lib/site-packages")
                self.assertEqual(pil_meta["files"], len(whl_files))
                self.assertEqual(
                    zf.read(f"{pkg}/python/python312._pth"),
                    b"python312.zip\r\n.\r\n../serve\r\n../cli\r\n../tools\r\nLib/site-packages\r\n",
                )
                for rel, raw in whl_files.items():
                    self.assertEqual(zf.read(f"{pkg}/python/Lib/site-packages/{rel}"), raw)
                sums = [ln for ln in zf.read(f"{pkg}/SHA256SUMS.txt").decode("utf-8").splitlines() if ln]
                sum_map = {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in sums}
                for rel, raw in whl_files.items():
                    self.assertEqual(sum_map[f"python/Lib/site-packages/{rel}"], _sha256_bytes(raw))

    def test_arcane_serve_cmd_resolution_and_bare_path_exit_2(self):
        with tempfile.TemporaryDirectory(prefix="arcane-cmd-") as td:
            tdir = Path(td)
            bdir = tdir / "build"
            odir = tdir / "out"
            _seed_build_dir(bdir)

            proc = _run_packager(bdir, odir)
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)

            pkg = "arcane-v2.12-universal-bmg_g31-win64-x86_64"
            with zipfile.ZipFile(odir / f"{pkg}.zip", "r") as zf:
                cmd_bytes = zf.read(f"{pkg}/arcane-serve.cmd")

            # Prepare a lightweight synthetic extracted directory.
            ext = tdir / "app"
            (ext / "bin").mkdir(parents=True)
            (ext / "serve").mkdir(parents=True)
            launcher = ext / "arcane-serve.cmd"
            launcher.write_bytes(cmd_bytes)
            (ext / "bin" / "arcane.exe").write_bytes(b"stub")
            (ext / "serve" / "universal_server.py").write_text(
                "import json, sys\nprint('PY_OK', json.dumps(sys.argv[1:]))\n",
                encoding="utf-8",
            )

            # 1) Bare PATH with no bundled python -> exit 2 with actionable guidance.
            res_none = _run_cmd_launcher(launcher, ["--port", "8123"], env=_bare_windows_env(), cwd=ext)
            self.assertEqual(res_none.returncode, 2, res_none.stdout + res_none.stderr)
            self.assertIn("arcane.exe CLI works without Python", res_none.stderr)
            self.assertIn("/ui", res_none.stderr)
            self.assertIn("/v1/models", res_none.stderr)

            # 2) Fallback to `python` on PATH when bundled python is absent.
            fake_bin = tdir / "fake_py_bin"
            fake_bin.mkdir()
            (fake_bin / "python.cmd").write_text(
                "@echo off\r\necho SYS_PYTHON %*\r\nexit /b 0\r\n",
                encoding="utf-8",
            )
            res_py = _run_cmd_launcher(
                launcher,
                ["--port", "8123", "--model", "m.gguf"],
                env=_bare_windows_env(str(fake_bin)),
                cwd=ext,
            )
            self.assertEqual(res_py.returncode, 0, res_py.stdout + res_py.stderr)
            self.assertIn("SYS_PYTHON -I -B", res_py.stdout)
            self.assertIn("--engine-bin", res_py.stdout)
            self.assertIn("--port 8123 --model m.gguf", res_py.stdout)

            # 3) Fallback to `py` launcher when `python` is absent.
            fake_pyl = tdir / "fake_pyl_bin"
            fake_pyl.mkdir()
            (fake_pyl / "py.cmd").write_text(
                "@echo off\r\necho SYS_PY_LAUNCHER %*\r\nexit /b 0\r\n",
                encoding="utf-8",
            )
            res_pyl = _run_cmd_launcher(
                launcher,
                ["--port", "8124"],
                env=_bare_windows_env(str(fake_pyl)),
                cwd=ext,
            )
            self.assertEqual(res_pyl.returncode, 0, res_pyl.stdout + res_pyl.stderr)
            self.assertIn("SYS_PY_LAUNCHER -3 -I -B", res_pyl.stdout)
            self.assertIn("--port 8124", res_pyl.stdout)

            # 4) Bundled python\python.exe wins over system PATH under bare PATH.
            py_src = Path(sys.executable).resolve()
            py_dir = ext / "python"
            py_dir.mkdir()
            shutil.copy2(py_src, py_dir / "python.exe")
            for pat in ("python3*.dll", "vcruntime140*.dll"):
                for dll in py_src.parent.glob(pat):
                    if dll.is_file():
                        shutil.copy2(dll, py_dir / dll.name)
            pth = py_dir / f"python{sys.version_info.major}{sys.version_info.minor}._pth"
            base = Path(sys.base_prefix)
            pth.write_text(f".\r\n{base / 'Lib'}\r\n{base / 'DLLs'}\r\n", encoding="utf-8")

            res_bundled = _run_cmd_launcher(
                launcher,
                ["--port", "8125"],
                env=_bare_windows_env(str(fake_bin)),
                cwd=ext,
            )
            self.assertEqual(res_bundled.returncode, 0, res_bundled.stdout + res_bundled.stderr)
            self.assertIn("PY_OK ", res_bundled.stdout)
            self.assertNotIn("SYS_PYTHON", res_bundled.stdout)
            bundled_argv = json.loads(res_bundled.stdout.split("PY_OK ", 1)[1].strip())
            self.assertEqual(
                bundled_argv,
                ["--engine-bin", str(ext / "bin" / "arcane.exe"), "--port", "8125"],
            )


if __name__ == "__main__":
    unittest.main()
