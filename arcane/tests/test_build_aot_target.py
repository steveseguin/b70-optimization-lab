#!/usr/bin/env python3
"""Exercise the real Arcane build wrapper without a oneAPI install or GPU."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ENGINE = Path(__file__).resolve().parents[1]
G31 = "intel_gpu_bmg_g31"
G21 = "intel_gpu_bmg_g21"
# inkling2, qwen4, qwen35, lfm3, other_models, mla_moe, muse, nemochonk and the host-only CLI main.
N_TUS = 9

MOCK = """#!/usr/bin/env python3
import json, os, pathlib, shutil, sys
a = sys.argv[1:]
if a == ["--version"]:
    print("fixed test driver")
    sys.exit(0)
with open(os.environ["ARGV_LOG"], "a") as f:
    f.write(json.dumps([a, shutil.which("ocloc")]) + "\\n")
out = pathlib.Path(a[a.index("-o") + 1])
out.write_text("fake")
out.chmod(0o755)
if "-c" in a:
    src = a[a.index("-c") + 1]
    flag = "-MQ" if "-MQ" in a else ("-MT" if "-MT" in a else None)
    target = a[a.index(flag) + 1] if flag else str(out)
    pathlib.Path(a[a.index("-MF") + 1]).write_text(f"{target}: {src}\\n")
"""


class BuildAotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="arcane-aot-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = {k: v for k, v in os.environ.items() if not k.startswith("B70_")}
        for path in (
            "scripts/build.sh", "src/models/inkling2_tu.cpp", "src/models/qwen4_tu.cpp",
            "src/models/qwen35_tu.cpp", "src/models/lfm3_tu.cpp",
            "src/models/other_models_tu.cpp", "src/models/mla_moe_tu.cpp", "src/models/muse_tu.cpp",
            "src/models/nemochonk_tu.cpp", "tools/b70_engine.cpp",
            "bin/icpx", "neo/bin/ocloc",
        ):
            dst = self.root / path
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text((ENGINE / path).read_text() if path == "scripts/build.sh" else "")
        (self.root / "neo/root/usr/local/lib").mkdir(parents=True)
        for path, content in {
            "bin/icpx": MOCK, "neo/bin/ocloc": "#!/bin/sh\necho test-ocloc",
            "bin/awk": "#!/bin/sh\necho 15",
        }.items():
            file = self.root / path
            file.write_text(content)
            file.chmod(0o755)
        self.env = dict(
            env, SETVARS_COMPLETED="1", ARGV_LOG=str(self.root / "args.jsonl"),
            PATH=str(self.root / "bin") + ":" + env.get("PATH", os.defpath),
            TMPDIR=str(self.root), B70_NEO2644_DIR=str(self.root / "neo"), B70_COMPILE_JOBS="1",
        )

    def build(self, *, expected_code=0, **options):
        log = Path(self.env["ARGV_LOG"])
        log.unlink(missing_ok=True)
        p = subprocess.run(
            ["bash", "scripts/build.sh", "output/test-engine"], cwd=self.root,
            env=self.env | options, text=True, capture_output=True, timeout=15,
        )
        self.assertEqual(p.returncode, expected_code, p.stdout + p.stderr)
        data = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return data, p

    def check_target(self, data, target, compile_count):
        self.assertEqual(sum("-c" in args for args, _ in data), compile_count)
        self.assertEqual(sum("-c" not in args for args, _ in data), 1)
        for args, _ in data:
            self.assertEqual([a for a in args if a.startswith("-fsycl-targets")],
                             [f"-fsycl-targets={target}"])

    def test_default_g31_argv_and_staged_toolchain(self):
        data, p = self.build(B70_CFLAGS="-DUSER_DEV_TEST")
        self.check_target(data, G31, N_TUS)
        for args, ocloc in data:
            self.assertEqual("-DUSER_DEV_TEST" in args, "-c" in args)
            self.assertEqual(ocloc, str(self.root / "neo/bin/ocloc"))
        self.assertTrue((self.root / "output/obj/inkling2_tu.o").is_file())
        self.assertTrue((self.root / "output/obj/mla_moe_tu.o").is_file())
        self.assertIn(G31, p.stdout)

    def test_g21_argv_objects_and_toolchain_opt_in(self):
        data, p = self.build(B70_AOT_TARGET=G21)
        self.check_target(data, G21, N_TUS)
        self.assertNotIn("Using userspace ocloc", p.stdout)
        self.assertTrue((self.root / "output/obj-g21/inkling2_tu.o").is_file())
        self.assertFalse((self.root / "output/obj").exists())
        data, p = self.build(B70_AOT_TARGET=G21, B70_USE_NEO2644_OCLOC="1")
        self.check_target(data, G21, N_TUS)
        self.assertIn("Using userspace ocloc", p.stdout)

    def test_additional_targets_reach_compile_and_link(self):
        for name, targets, objdir in [
            ("intel_gpu_lnl_m", "intel_gpu_lnl_m", "obj-lnl"),
            ("xe2_fat", f"{G31},{G21}", "obj-xe2-fat"),
            ("spir64", "spir64", "obj-spir64"),
        ]:
            with self.subTest(target=name):
                data, log = self.build(B70_AOT_TARGET=name, B70_USE_NEO2644_OCLOC="1")
                self.check_target(data, targets, N_TUS)
                self.assertTrue((self.root / "output" / objdir / "qwen35_tu.o").is_file())
                self.assertEqual("Using userspace ocloc" in log.stdout, name != "spir64")

    def test_reuse_stamp_never_crosses_targets_even_in_shared_dir(self):
        common = dict(B70_OBJ_DIR="shared", B70_REUSE_OBJ="1", B70_USE_NEO2644_OCLOC="0")
        for target, count in [(G31, N_TUS), (G31, 0), (G21, N_TUS), (G21, 0), (G31, N_TUS)]:
            data, _ = self.build(B70_AOT_TARGET=target, **common)
            self.check_target(data, target, count)

    def test_rejects_unknown_or_compile_only_target_before_outputs(self):
        for options, diagnostic in [
            (dict(B70_AOT_TARGET="intel_gpu_unknown"), "unsupported B70_AOT_TARGET"),
            (dict(B70_CFLAGS=f"-fsycl-targets={G21}"), "use B70_AOT_TARGET"),
            (dict(B70_CFLAGS=f"-fsycl-targets {G21}"), "use B70_AOT_TARGET"),
        ]:
            data, p = self.build(expected_code=2, **options)
            self.assertFalse(data)
            self.assertFalse((self.root / "output").exists())
            self.assertIn(diagnostic, p.stderr)


if __name__ == "__main__":
    unittest.main()
