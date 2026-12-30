#!/usr/bin/env python3
"""Offline CPU-only tests for arcane-voice, residency.py, and Studio config bundling in release scripts."""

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
SERVE_MODULES = ("host_ram.py", "residency.py", "ws_stdlib.py", "realtime_bridge.py")
STUDIO_EXAMPLES = ("arcane-studio.example.json", "arcane-studio.phase3.example.json")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class MakeReleaseVoiceAndResidencyTest(unittest.TestCase):
    def make_fixture(
        self,
        kind: str,
        *,
        with_sibling_voice: bool = False,
        with_serve_modules: tuple[str, ...] = SERVE_MODULES,
        with_studio_examples: bool = True,
        with_licenses: bool = True,
    ):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)

        script_rel = (
            "arcane/scripts/make-release.sh"
            if kind == "univ"
            else "scripts/make-b70-runtime-release.sh"
        )
        script = root / "scripts" / Path(script_rel).name
        script.parent.mkdir(parents=True)
        shutil.copy2(REPO / script_rel, script)

        eng_root = root if kind == "univ" else (root / "arcane")
        serve = eng_root / "serve"
        (serve / "examples").mkdir(parents=True)
        shutil.copy2(REPO / "arcane/serve/universal_server.py", serve / "universal_server.py")
        for helper in ("audio_helper_server.py", "tts_helper_server.py"):
            (serve / helper).write_text("HELPER = 1\n", encoding="utf-8")
        for mod in with_serve_modules:
            shutil.copy2(REPO / "arcane/serve" / mod, serve / mod)
        (serve / "examples/tts_browser_demo.html").write_text("<p>demo</p>\n", encoding="utf-8")
        if with_studio_examples:
            for ex in STUDIO_EXAMPLES:
                shutil.copy2(REPO / "arcane/serve/examples" / ex, serve / "examples" / ex)

        share = eng_root / "share"
        share.mkdir(parents=True, exist_ok=True)
        (share / "dsp-vocab-freq.txt").write_text("0 1\n", encoding="utf-8")

        if with_licenses:
            voice_src = eng_root / "voice"
            voice_src.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / "arcane/voice/LICENSES.md", voice_src / "LICENSES.md")

        ink = root / "ink"
        (ink / "lib").mkdir(parents=True)
        (ink / "server.py").write_text("SERVER = 1\n", encoding="utf-8")
        for lib in ("libsycl.so.9", "libur_adapter_level_zero.so.0"):
            (ink / "lib" / lib).write_bytes(b"stub-lib\n")

        bin_dir = root / "build"
        bin_dir.mkdir()
        engine = bin_dir / ("b70_engine" if kind == "univ" else "arcane-engine")
        engine.write_bytes(b"#!/bin/sh\nexit 0\n")
        engine.chmod(0o755)

        if with_sibling_voice:
            voice = bin_dir / "arcane-voice"
            voice.write_bytes(b"#!/bin/sh\necho 'arcane-voice sibling stub'\nexit 0\n")
            voice.chmod(0o755)

        tools = root / "tools"
        tools.mkdir()
        ldd = tools / "ldd"
        ldd.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        ldd.chmod(0o755)
        return root, script, engine, ink, tools

    def run_script(self, kind, script, engine, ink, tools, *, extra_args=()):
        out = script.parent.parent / f"out-{len(list(script.parent.parent.glob('out-*')))}"
        if kind == "univ":
            args = ["--engine-bin", str(engine), "--out-dir", str(out), *extra_args]
        else:
            args = ["--univ-bin", str(engine), "--ink-dir", str(ink), "--out-dir", str(out), *extra_args]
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
        proc = subprocess.run(
            ["bash", "-c", harness, str(script), *args],
            env=dict(os.environ),
            capture_output=True,
            text=True,
            timeout=60,
        )
        return proc, out

    @staticmethod
    def read_archive(out: Path):
        archives = list(out.glob("*.tar.gz"))
        assert len(archives) == 1, archives
        with tarfile.open(archives[0], "r:gz") as tar:
            files = {
                m.name: tar.extractfile(m).read()
                for m in tar.getmembers()
                if m.isfile()
            }
        root_name = next(iter(files)).split("/", 1)[0]
        prefix = root_name + "/"
        return {k[len(prefix):]: v for k, v in files.items() if k.startswith(prefix)}

    def test_sibling_voice_and_residency_bundled_both_scripts(self):
        for kind in ("univ", "unified"):
            with self.subTest(kind=kind):
                root, script, engine, ink, tools = self.make_fixture(kind, with_sibling_voice=True)
                proc, out = self.run_script(kind, script, engine, ink, tools)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                files = self.read_archive(out)
                self.assertIn("bin/arcane-voice", files)
                self.assertIn(b"arcane-voice sibling stub", files["bin/arcane-voice"])
                self.assertIn("share/ARCANE-VOICE-LICENSES.md", files)
                for mod in SERVE_MODULES:
                    self.assertIn(f"serve/{mod}", files)
                for ex in STUDIO_EXAMPLES:
                    self.assertIn(f"serve/examples/{ex}", files)

                manifest = json.loads(files["manifest.json"])
                if kind == "univ":
                    self.assertIs(manifest["arcane_voice"], True)
                    self.assertIs(manifest["studio_residency"], True)
                    self.assertIs(manifest["realtime_bridge"], True)
                else:
                    uni = manifest["backends"]["arcane-universal"]
                    self.assertIs(uni["arcane_voice"], True)
                    self.assertIs(uni["studio_residency"], True)
                    self.assertIs(uni["realtime_bridge"], True)
                self.assertEqual(manifest["binaries"]["voice"]["path"], "bin/arcane-voice")
                self.assertEqual(manifest["binaries"]["voice"]["sha256"], sha256(files["bin/arcane-voice"]))
                self.assertEqual(manifest["server"]["residency"]["path"], "serve/residency.py")
                self.assertEqual(manifest["server"]["host_ram"]["path"], "serve/host_ram.py")
                self.assertEqual(manifest["server"]["ws_stdlib"]["path"], "serve/ws_stdlib.py")
                self.assertEqual(manifest["server"]["realtime_bridge"]["path"], "serve/realtime_bridge.py")
                self.assertEqual(
                    manifest["server"]["studio_phase3_example"]["path"],
                    "serve/examples/arcane-studio.phase3.example.json",
                )
                self.assertEqual(
                    manifest["server"]["voice_licenses"]["path"],
                    "share/ARCANE-VOICE-LICENSES.md",
                )

    def test_explicit_voice_bin_overrides_and_missing_fails(self):
        for kind in ("univ", "unified"):
            with self.subTest(kind=kind):
                root, script, engine, ink, tools = self.make_fixture(kind, with_sibling_voice=True)
                explicit = root / "custom-arcane-voice"
                explicit.write_bytes(b"#!/bin/sh\necho 'explicit custom voice'\nexit 0\n")
                explicit.chmod(0o755)
                proc, out = self.run_script(
                    kind, script, engine, ink, tools, extra_args=("--voice-bin", str(explicit))
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                files = self.read_archive(out)
                self.assertEqual(files["bin/arcane-voice"], explicit.read_bytes())

                proc_bad, out_bad = self.run_script(
                    kind,
                    script,
                    engine,
                    ink,
                    tools,
                    extra_args=("--voice-bin", str(root / "does-not-exist")),
                )
                self.assertNotEqual(proc_bad.returncode, 0, proc_bad.stdout + proc_bad.stderr)
                self.assertIn("missing --voice-bin", proc_bad.stderr)
                self.assertEqual(list(out_bad.glob("*.tar.gz")), [])

    def test_engine_only_skips_voice_cleanly(self):
        for kind in ("univ", "unified"):
            with self.subTest(kind=kind):
                root, script, engine, ink, tools = self.make_fixture(kind, with_sibling_voice=False)
                proc, out = self.run_script(kind, script, engine, ink, tools)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("SKIPPED bin/arcane-voice", proc.stdout)
                files = self.read_archive(out)
                self.assertNotIn("bin/arcane-voice", files)
                self.assertNotIn("share/ARCANE-VOICE-LICENSES.md", files)
                manifest = json.loads(files["manifest.json"])
                if kind == "univ":
                    self.assertIs(manifest["arcane_voice"], False)
                else:
                    self.assertIs(manifest["backends"]["arcane-universal"]["arcane_voice"], False)
                self.assertNotIn("voice", manifest["binaries"])

    def test_missing_serve_module_dependency_fails_packaging(self):
        for missing, expected_msg in (
            ("host_ram.py", "serve/residency.py requires serve/host_ram.py"),
            ("ws_stdlib.py", "serve/realtime_bridge.py requires serve/ws_stdlib.py"),
        ):
            for kind in ("univ", "unified"):
                with self.subTest(kind=kind, missing=missing):
                    mods = tuple(m for m in SERVE_MODULES if m != missing)
                    root, script, engine, ink, tools = self.make_fixture(
                        kind, with_serve_modules=mods
                    )
                    proc, out = self.run_script(kind, script, engine, ink, tools)
                    self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                    self.assertIn(expected_msg, proc.stderr)
                    self.assertEqual(list(out.glob("*.tar.gz")), [])

    def test_broken_voice_binary_fails_post_extract_smoke_check(self):
        for kind in ("univ", "unified"):
            with self.subTest(kind=kind):
                root, script, engine, ink, tools = self.make_fixture(kind, with_sibling_voice=False)
                broken = root / "broken-voice"
                broken.write_bytes(b"#!/bin/sh\necho 'broken voice' >&2\nexit 1\n")
                broken.chmod(0o755)
                proc, _out = self.run_script(
                    kind, script, engine, ink, tools, extra_args=("--voice-bin", str(broken))
                )
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
