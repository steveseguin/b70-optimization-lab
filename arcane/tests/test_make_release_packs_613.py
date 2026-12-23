#!/usr/bin/env python3
"""Offline CPU-only tests for #613 dynamic-pack handling in release tarballs."""

import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[2]
DYN_MARKER = b"B70_PACK_DIR must be an absolute directory without '..'"
PACK_NAMES = [
    "libarcane_qwen4.so", "libarcane_qwen35.so", "libarcane_lfm3.so",
    "libarcane_muse.so", "libarcane_other_models.so", "libarcane_mla_moe.so",
    "libarcane_inkling2.so", "libarcane_common.so",
]
ABI_ID = "a" * 64


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class MakeReleaseDynamicPacksTest(unittest.TestCase):
    def make_fixture(self, kind: str, *, dynamic: bool = True, with_packs: bool = True):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        script_rel = ("arcane/scripts/make-release.sh" if kind == "univ"
                      else "scripts/make-b70-runtime-release.sh")
        script = root / "scripts" / Path(script_rel).name
        script.parent.mkdir(parents=True)
        shutil.copy2(REPO / script_rel, script)

        # Minimal serve/ tree so both scripts pass py_compile / --help offline.
        if kind == "univ":
            (root / "serve").mkdir()
            shutil.copy2(REPO / "arcane/serve/universal_server.py",
                         root / "serve/universal_server.py")
        else:
            serve = root / "arcane/serve"
            (serve / "examples").mkdir(parents=True)
            shutil.copy2(REPO / "arcane/serve/universal_server.py",
                         serve / "universal_server.py")
            for helper in ("audio_helper_server.py", "tts_helper_server.py"):
                (serve / helper).write_text("HELPER = 1\n", encoding="utf-8")
            (serve / "examples/tts_browser_demo.html").write_text("<p>demo</p>\n", encoding="utf-8")
            share = root / "arcane/share"
            share.mkdir()
            (share / "dsp-vocab-freq.txt").write_text("0 1\n", encoding="utf-8")

        ink = root / "ink"
        (ink / "lib").mkdir(parents=True)
        (ink / "server.py").write_text("SERVER = 1\n", encoding="utf-8")
        for lib in ("libsycl.so.9", "libur_adapter_level_zero.so.0"):
            (ink / "lib" / lib).write_bytes(b"stub-lib\n")

        bin_dir = root / "build"
        bin_dir.mkdir()
        engine = bin_dir / ("b70_engine" if kind == "univ" else "arcane-engine")
        body = b"#!/bin/sh\nexit 0\n"
        if dynamic:
            body += b"# " + DYN_MARKER + b"\n# abi_id=" + ABI_ID.encode() + b"\n"
        engine.write_bytes(body)
        engine.chmod(0o755)

        if with_packs:
            packs = bin_dir / "packs"
            packs.mkdir()
            lines = [f"abi_id={ABI_ID}"]
            for name in PACK_NAMES:
                data = b"fixture-pack:" + name.encode() + b"\n"
                p = packs / name
                p.write_bytes(data)
                p.chmod(0o755)
                lines.append(f"{name} {sha256(data)}")
            (packs / "packs.manifest").write_text("\n".join(lines) + "\n", encoding="ascii")

        # Stand-in ldd so packaging never probes host driver libraries.
        tools = root / "tools"
        tools.mkdir()
        ldd = tools / "ldd"
        ldd.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        ldd.chmod(0o755)
        return root, script, engine, ink, tools

    def run_script(self, kind, script, engine, ink, tools, *, extra_env=None):
        out = script.parent.parent / f"out-{len(list(script.parent.parent.glob('out-*')))}"
        if kind == "univ":
            args = ["--engine-bin", str(engine), "--out-dir", str(out)]
            cp_override = """
cp() {
  if [[ "${1:-}" == "-L" && "${2:-}" == /opt/intel/oneapi/* ]]; then
    printf 'stub-lib\\n' > "$3"
    return 0
  fi
  command cp "$@"
}
"""
        else:
            args = ["--univ-bin", str(engine), "--ink-dir", str(ink), "--out-dir", str(out)]
            cp_override = """
cp() {
  if [[ "${1:-}" == "-L" && "${2:-}" == /opt/intel/oneapi/* ]]; then
    printf 'stub-lib\\n' > "$3"
    return 0
  fi
  command cp "$@"
}
"""
        harness = (
            f"export PATH={shlex.quote(str(tools))}:\"$PATH\"\n"
            + cp_override
            + 'source "$0"\n'
        )
        env = dict(os.environ, **(extra_env or {}))
        proc = subprocess.run(["bash", "-c", harness, str(script), *args],
                              env=env, capture_output=True, text=True, timeout=60)
        return proc, out

    @staticmethod
    def read_archive(out: Path):
        archives = list(out.glob("*.tar.gz"))
        assert len(archives) == 1, archives
        with tarfile.open(archives[0], "r:gz") as tar:
            files = {m.name: tar.extractfile(m).read()
                     for m in tar.getmembers() if m.isfile()}
        root_name = next(iter(files)).split("/", 1)[0]
        prefix = root_name + "/"
        return ({k[len(prefix):]: v for k, v in files.items() if k.startswith(prefix)},
                prefix)

    def assert_bundled_packs(self, files):
        expected = {"bin/packs/packs.manifest", *(f"bin/packs/{n}" for n in PACK_NAMES)}
        actual = {k for k in files if k.startswith("bin/packs/")}
        self.assertEqual(actual, expected)
        manifest_lines = files["bin/packs/packs.manifest"].decode("ascii").splitlines()
        self.assertEqual(manifest_lines[0], f"abi_id={ABI_ID}")
        sums = {}
        for line in files["SHA256SUMS.txt"].decode().splitlines():
            digest, rel = line.split("  ", 1)
            sums[rel] = digest
        for line in manifest_lines[1:]:
            name, digest = line.split(" ")
            rel = f"bin/packs/{name}"
            self.assertEqual(sha256(files[rel]), digest)
            self.assertEqual(sums[rel], digest)

    def test_dynamic_missing_packs_dir_fails_both_scripts(self):
        for kind in ("univ", "unified"):
            with self.subTest(kind=kind):
                root, script, engine, ink, tools = self.make_fixture(kind, with_packs=False)
                proc, out = self.run_script(kind, script, engine, ink, tools)
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("dynamic-pack", proc.stderr)
                self.assertIn("missing packs/ directory", proc.stderr)
                self.assertEqual(list(out.glob("*.tar.gz")), [])

    def test_dynamic_invalid_packs_fail_packaging(self):
        def corrupt_hash(packs):
            target = packs / PACK_NAMES[0]
            target.write_bytes(target.read_bytes() + b"corrupt")

        def drop_library(packs):
            (packs / PACK_NAMES[3]).unlink()

        def wrong_abi(packs):
            m = packs / "packs.manifest"
            m.write_text(m.read_text().replace(f"abi_id={ABI_ID}", f"abi_id={'b' * 64}"), encoding="ascii")

        def symlink_library(packs):
            target = packs / PACK_NAMES[1]
            real = packs / "real-copy.so"
            target.rename(real)
            target.symlink_to(real.name)

        for label, corrupt in (("hash", corrupt_hash), ("missing_lib", drop_library),
                               ("wrong_abi", wrong_abi), ("symlink", symlink_library)):
            with self.subTest(case=label):
                root, script, engine, ink, tools = self.make_fixture("univ", with_packs=True)
                corrupt(root / "build/packs")
                proc, out = self.run_script("univ", script, engine, ink, tools)
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("ERROR: dynamic-pack release pack check failed", proc.stderr)
                self.assertEqual(list(out.glob("*.tar.gz")), [])

    def test_dynamic_valid_packs_bundled_into_bin_packs(self):
        for kind in ("univ", "unified"):
            with self.subTest(kind=kind):
                root, script, engine, ink, tools = self.make_fixture(kind, with_packs=True)
                proc, out = self.run_script(kind, script, engine, ink, tools)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("Dynamic packs verified", proc.stdout)
                files, _ = self.read_archive(out)
                self.assert_bundled_packs(files)
                manifest = json.loads(files["manifest.json"])
                self.assertEqual(manifest["engine"], "b70-universal" if kind == "univ" else "arcane")

    def test_static_binary_unchanged_even_with_sibling_packs(self):
        for kind in ("univ", "unified"):
            with self.subTest(kind=kind):
                root, script, engine, ink, tools = self.make_fixture(
                    kind, dynamic=False, with_packs=False)
                # A stray/corrupt sibling packs/ must not trigger dynamic handling for static builds.
                stray = engine.parent / "packs"
                stray.mkdir()
                (stray / "packs.manifest").write_text("garbage\n", encoding="ascii")
                proc, out = self.run_script(kind, script, engine, ink, tools)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                files, _ = self.read_archive(out)
                rel_bin = "bin/b70_engine" if kind == "univ" else "bin/arcane"
                self.assertEqual(files[rel_bin], engine.read_bytes())
                self.assertFalse(any(k.startswith("bin/packs/") for k in files))
                self.assertNotIn("Dynamic packs verified", proc.stdout)

    def test_archive_verification_rejects_dropped_pack_even_with_clean_sums(self):
        """Post-extraction pack check catches a missing pack that SHA256SUMS.txt omits."""
        for kind in ("univ", "unified"):
            with self.subTest(kind=kind):
                root, script, engine, ink, tools = self.make_fixture(kind, with_packs=True)
                real_tar = shutil.which("tar")
                self.assertIsNotNone(real_tar)
                wrapper = tools / "tar"
                wrapper.write_text(f"""#!{shutil.which('python3')}
import io, os, subprocess, sys, tarfile
args = sys.argv[1:]
rc = subprocess.call([{real_tar!r}, *args])
if rc != 0 or '-czf' not in args:
    sys.exit(rc)
tar_path = args[args.index('-czf') + 1]
with tarfile.open(tar_path, 'r:gz') as tf:
    members = [(m, tf.extractfile(m).read() if m.isfile() else None) for m in tf.getmembers()]
drop = '/bin/packs/' + {PACK_NAMES[-1]!r}
out = io.BytesIO()
with tarfile.open(fileobj=out, mode='w:gz') as tf:
    for m, data in members:
        if m.name.endswith(drop):
            continue
        if m.name.endswith('/SHA256SUMS.txt'):
            data = b''.join(line for line in data.splitlines(keepends=True)
                            if not line.decode().endswith('  bin/packs/{PACK_NAMES[-1]}\\n'))
            m.size = len(data)
        tf.addfile(m, io.BytesIO(data) if data is not None else None)
with open(tar_path, 'wb') as f:
    f.write(out.getvalue())
sys.exit(0)
""", encoding="utf-8")
                wrapper.chmod(0o755)
                proc, out = self.run_script(kind, script, engine, ink, tools)
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn(f"missing regular pack library {PACK_NAMES[-1]}", proc.stderr)


if __name__ == "__main__":
    unittest.main()
