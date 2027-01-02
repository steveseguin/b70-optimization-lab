#!/usr/bin/env python3
"""Offline CPU-only tests for arcane-voice, residency.py, and Studio config bundling in release scripts."""

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[2]
SERVE_MODULES = (
    "host_ram.py",
    "residency.py",
    "ws_stdlib.py",
    "realtime_bridge.py",
    "vision_shm_ring.py",
    "omni_vision_policy.py",
    "connect_exporters.py",
)
STUDIO_EXAMPLES = ("arcane-studio.example.json", "arcane-studio.phase3.example.json")


def _extract_sibling_serve_imports(py_path: Path, sibling_stems: set[str]) -> set[str]:
    """Parse a Python module's AST and return sibling arcane/serve module stems it imports."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] in sibling_stems:
                    found.add(parts[0])
                elif len(parts) >= 3 and parts[0] == "arcane" and parts[1] == "serve" and parts[2] in sibling_stems:
                    found.add(parts[2])
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0:
                if mod:
                    top = mod.split(".")[0]
                    if top in sibling_stems:
                        found.add(top)
                for alias in node.names:
                    if alias.name in sibling_stems:
                        found.add(alias.name)
            else:
                parts = mod.split(".") if mod else []
                if parts and parts[0] in sibling_stems:
                    found.add(parts[0])
                if len(parts) >= 2 and parts[0] == "arcane" and parts[1] == "serve":
                    if len(parts) >= 3 and parts[2] in sibling_stems:
                        found.add(parts[2])
                    for alias in node.names:
                        if alias.name in sibling_stems:
                            found.add(alias.name)
        elif isinstance(node, ast.Call):
            fn = node.func
            is_imp = (
                (isinstance(fn, ast.Attribute) and fn.attr == "import_module")
                or (isinstance(fn, ast.Name) and fn.id == "import_module")
            )
            if is_imp and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                raw = node.args[0].value.lstrip(".")
                parts = raw.split(".") if raw else []
                if len(parts) == 1 and parts[0] in sibling_stems:
                    found.add(parts[0])
                elif len(parts) >= 3 and parts[0] == "arcane" and parts[1] == "serve" and parts[2] in sibling_stems:
                    found.add(parts[2])
    found.discard(py_path.stem)
    return found


def _discover_transitive_serve_modules(serve_dir: Path, roots: tuple[str, ...]) -> set[str]:
    sibling_stems = {p.stem for p in serve_dir.glob("*.py") if not p.stem.startswith("test_")}
    visited: set[str] = set()
    queue = [Path(r).stem for r in roots]
    discovered: set[str] = set()
    while queue:
        stem = queue.pop(0)
        if stem in visited:
            continue
        visited.add(stem)
        py_path = serve_dir / f"{stem}.py"
        if not py_path.is_file():
            continue
        for dep in sorted(_extract_sibling_serve_imports(py_path, sibling_stems)):
            discovered.add(dep)
            if dep not in visited:
                queue.append(dep)
    return discovered


def _parse_manifest_literal_lists(script_text: str) -> dict[str, list[str]]:
    """Extract constant string lists assigned to manifest dict keys inside embedded Python."""
    heredocs = re.findall(r"<<'PY'\n(.*?)\nPY", script_text, flags=re.S)
    lists: dict[str, list[str]] = {}
    for code in heredocs:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for key_node, val_node in zip(node.keys, node.values):
                    if (
                        isinstance(key_node, ast.Constant)
                        and isinstance(key_node.value, str)
                        and isinstance(val_node, ast.List)
                        and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in val_node.elts)
                    ):
                        lists[key_node.value] = [e.value for e in val_node.elts]
    return lists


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
            shutil.copy2(REPO / "arcane/serve" / helper, serve / helper)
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
                    self.assertIs(manifest["vision_shm_ring"], True)
                    self.assertIs(manifest["omni_vision_policy"], True)
                    self.assertIn("nemochonk", manifest["gguf_architectures"])
                    self.assertIn("minicpm5", manifest["vision_architectures"])
                else:
                    uni = manifest["backends"]["arcane-universal"]
                    self.assertIs(uni["arcane_voice"], True)
                    self.assertIs(uni["studio_residency"], True)
                    self.assertIs(uni["realtime_bridge"], True)
                    self.assertIs(uni["vision_shm_ring"], True)
                    self.assertIs(uni["omni_vision_policy"], True)
                    self.assertIn("nemochonk", uni["architectures"])
                    self.assertIn("minicpm5", uni["vision_architectures"])
                self.assertEqual(manifest["binaries"]["voice"]["path"], "bin/arcane-voice")
                self.assertEqual(manifest["binaries"]["voice"]["sha256"], sha256(files["bin/arcane-voice"]))
                for mod in SERVE_MODULES:
                    stem = Path(mod).stem
                    self.assertEqual(manifest["server"][stem]["path"], f"serve/{mod}")
                    self.assertEqual(manifest["server"][stem]["sha256"], sha256(files[f"serve/{mod}"]))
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

    def test_ast_serve_imports_bundled_by_both_release_scripts(self):
        """Every sibling arcane/serve/*.py imported by universal_server or realtime_bridge must be bundled."""
        serve_dir = REPO / "arcane" / "serve"
        discovered = _discover_transitive_serve_modules(
            serve_dir, ("universal_server.py", "realtime_bridge.py")
        )
        self.assertTrue(discovered, "expected non-empty sibling serve import closure")
        self.assertTrue(
            {"host_ram", "residency", "ws_stdlib", "realtime_bridge", "vision_shm_ring", "omni_vision_policy"}
            <= discovered,
            f"unexpected discovered serve closure: {sorted(discovered)}",
        )
        self.assertEqual(
            {Path(m).stem for m in SERVE_MODULES},
            discovered,
            "SERVE_MODULES in test_make_release_voice_residency_cpu.py drifted from AST closure",
        )

        for script_rel in ("arcane/scripts/make-release.sh", "scripts/make-b70-runtime-release.sh"):
            with self.subTest(script=script_rel):
                text = (REPO / script_rel).read_text(encoding="utf-8")
                helper_loops = re.findall(r"for helper_mod in ([^;]+);", text)
                self.assertGreaterEqual(
                    len(helper_loops),
                    2,
                    f"{script_rel}: expected staging + post-extract helper_mod loops",
                )
                import_tuples = re.findall(r"for mod_name in \(([^)]+)\):", text)
                expected_import_loops = 2 if script_rel.endswith("make-release.sh") else 1
                self.assertGreaterEqual(
                    len(import_tuples),
                    expected_import_loops,
                    f"{script_rel}: expected isolated import verification loop(s)",
                )
                for stem in sorted(discovered):
                    mod_file = f"{stem}.py"
                    for idx, loop_items in enumerate(helper_loops):
                        self.assertIn(
                            mod_file,
                            loop_items.split(),
                            f"{script_rel}: helper_mod loop #{idx} missing {mod_file}",
                        )
                    for idx, tup in enumerate(import_tuples):
                        names = re.findall(r'"([^"]+)"', tup)
                        self.assertIn(
                            stem,
                            names,
                            f"{script_rel}: import verification tuple #{idx} missing {stem}",
                        )
                    self.assertIn(
                        f'finfo("serve/{mod_file}")',
                        text,
                        f"{script_rel}: manifest.json server dict missing serve/{mod_file}",
                    )

    def test_manifest_architectures_complete_in_both_release_scripts(self):
        """Manifest architecture lists include nemochonk and minicpm5 vision without version drift."""
        univ_lists = _parse_manifest_literal_lists(
            (REPO / "arcane/scripts/make-release.sh").read_text(encoding="utf-8")
        )
        self.assertIn("nemochonk", univ_lists.get("gguf_architectures", []))
        self.assertIn("minicpm5", univ_lists.get("vision_architectures", []))

        unified_lists = _parse_manifest_literal_lists(
            (REPO / "scripts/make-b70-runtime-release.sh").read_text(encoding="utf-8")
        )
        self.assertIn("nemochonk", unified_lists.get("architectures", []))
        self.assertIn("minicpm5", unified_lists.get("vision_architectures", []))

    def test_isolated_extracted_bundle_imports_universal_server_and_voice_bridge(self):
        """Extract generated tarballs outside the repo and verify universal_server + lazy _voice_bridge() import."""
        for kind in ("univ", "unified"):
            with self.subTest(kind=kind):
                _root, script, engine, ink, tools = self.make_fixture(kind, with_sibling_voice=True)
                proc, out = self.run_script(kind, script, engine, ink, tools)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                archives = list(out.glob("*.tar.gz"))
                self.assertEqual(len(archives), 1, archives)

                with tempfile.TemporaryDirectory() as extract_dir:
                    with tarfile.open(archives[0], "r:gz") as tar:
                        try:
                            tar.extractall(extract_dir, filter="data")
                        except TypeError:
                            tar.extractall(extract_dir)
                    pkg_dirs = [p for p in Path(extract_dir).iterdir() if p.is_dir()]
                    self.assertEqual(len(pkg_dirs), 1, pkg_dirs)
                    serve_dir = pkg_dirs[0] / "serve"
                    for mod in ("universal_server.py", *SERVE_MODULES):
                        self.assertTrue((serve_dir / mod).is_file(), f"missing extracted serve/{mod}")

                    probe = """
import importlib, sys
from pathlib import Path
serve_dir = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(serve_dir))
us = importlib.import_module("universal_server")
assert Path(us.__file__).resolve().parent == serve_dir, us.__file__
ws_mod, bridge_mod = us._voice_bridge()
assert Path(ws_mod.__file__).resolve().parent == serve_dir, ws_mod.__file__
assert Path(bridge_mod.__file__).resolve().parent == serve_dir, bridge_mod.__file__
assert callable(bridge_mod.serve_realtime)
for name in ("host_ram", "residency", "ws_stdlib", "realtime_bridge", "vision_shm_ring", "omni_vision_policy"):
    m = importlib.import_module(name)
    assert Path(m.__file__).resolve().parent == serve_dir, m.__file__
ov = importlib.import_module("omni_vision_policy")
assert hasattr(ov, "OmniVideoStreamSession")
print("ISOLATED_BUNDLE_IMPORT_OK")
"""
                    res = subprocess.run(
                        ["python3", "-I", "-B", "-c", probe, str(serve_dir)],
                        cwd=extract_dir,
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                    self.assertIn("ISOLATED_BUNDLE_IMPORT_OK", res.stdout)

    def test_wave_fi_isolated_v211_serve_helpers_and_cli_install_contract(self):
        """Wave FI: verify install-b70.sh module completeness + isolated python3 -I -B serve & CLI bundle contracts."""
        # 1) scripts/install-b70.sh `modules=(...)` must match EVERY cli/b70_cli/*.py file 1-to-1!
        cli_pkg = REPO / "cli" / "b70_cli"
        disk_cli_mods = sorted(p.name for p in cli_pkg.glob("*.py"))
        installer_text = (REPO / "scripts" / "install-b70.sh").read_text(encoding="utf-8")
        m_mods = re.search(r"modules=\(([^)]+)\)", installer_text)
        self.assertIsNotNone(m_mods, "install-b70.sh missing modules=(...) array")
        listed_cli_mods = sorted(m_mods.group(1).split())
        self.assertEqual(
            listed_cli_mods,
            disk_cli_mods,
            f"scripts/install-b70.sh modules=(...) drifted from cli/b70_cli/*.py: {listed_cli_mods} != {disk_cli_mods}",
        )

        # 2) Build & extract univ release tarball outside repo AND stage isolated CLI outside repo,
        #    then verify python3 -I -B imports EVERY bundled serve/*.py + EVERY b70_cli/*.py + #804 host_ram lookup!
        _root, script, engine, ink, tools = self.make_fixture("univ", with_sibling_voice=True)
        proc, out = self.run_script("univ", script, engine, ink, tools)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        archives = list(out.glob("*.tar.gz"))
        self.assertEqual(len(archives), 1, archives)

        with tempfile.TemporaryDirectory() as iso_root:
            iso = Path(iso_root)
            extract_dir = iso / "bundle"
            extract_dir.mkdir()
            with tarfile.open(archives[0], "r:gz") as tar:
                try:
                    tar.extractall(extract_dir, filter="data")
                except TypeError:
                    tar.extractall(extract_dir)
            pkg_dirs = [p for p in extract_dir.iterdir() if p.is_dir()]
            self.assertEqual(len(pkg_dirs), 1, pkg_dirs)
            serve_dir = pkg_dirs[0] / "serve"

            # Stage CLI outside repo exactly like install-b70.sh does.
            iso_cli = iso / "cli_gen"
            iso_pkg = iso_cli / "b70_cli"
            iso_pkg.mkdir(parents=True)
            shutil.copy2(REPO / "cli" / "b70", iso_cli / "b70")
            for mod_name in listed_cli_mods:
                shutil.copy2(cli_pkg / mod_name, iso_pkg / mod_name)

            probe = """
import importlib, sys
from pathlib import Path

serve_dir = Path(sys.argv[1]).resolve()
cli_dir = Path(sys.argv[2]).resolve()
cli_mods = sys.argv[3:]

# A. Isolated serve/*.py imports & v2.11 contracts from extracted tarball
sys.path.insert(0, str(serve_dir))
for name in (
    "universal_server",
    "audio_helper_server",
    "tts_helper_server",
    "host_ram",
    "residency",
    "ws_stdlib",
    "realtime_bridge",
    "vision_shm_ring",
    "omni_vision_policy",
):
    m = importlib.import_module(name)
    assert Path(m.__file__).resolve().parent == serve_dir, (name, m.__file__)

hr = importlib.import_module("host_ram")
assert callable(hr.normalize_host_cache_env)
assert callable(hr._parse_c_strtoll_base10)
us = importlib.import_module("universal_server")
assert callable(us._build_worker_proc_env)

# B. Isolated cli/b70_cli/*.py imports from non-repo staging dir + tarball host_ram resolution
sys.path.insert(0, str(cli_dir))
for fname in cli_mods:
    stem = Path(fname).stem
    mod_id = "b70_cli" if stem == "__init__" else f"b70_cli.{stem}"
    cm = importlib.import_module(mod_id)
    assert Path(cm.__file__).resolve().parent == (cli_dir / "b70_cli"), (mod_id, cm.__file__)

planner = importlib.import_module("b70_cli.planner")
# Remove serve_dir from sys.path and cached host_ram to prove _load_host_ram_module resolves tarball cleanly!
sys.modules.pop("host_ram", None)
sys.path = [p for p in sys.path if Path(p).resolve() != serve_dir]
hr2 = planner._load_host_ram_module(serve_dir=serve_dir)
assert hr2 is not None and Path(hr2.__file__).resolve().parent == serve_dir, hr2
plan = hr2.plan_multi_replica_host_cache(6, {"B70_HOST_CACHE_MB": " +448"}, mem_available_mib=4096, mem_total_mib=15360)
assert plan.per_replica_cap_mib == 448 and plan.cap_source == "user_explicit", plan
print("ISOLATED_V211_SERVE_AND_CLI_OK")
"""
            res = subprocess.run(
                ["python3", "-I", "-B", "-c", probe, str(serve_dir), str(iso_cli), *listed_cli_mods],
                cwd=str(iso),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("ISOLATED_V211_SERVE_AND_CLI_OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
