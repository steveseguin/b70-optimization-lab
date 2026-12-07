import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
COMPILER = """#!{python}
import os
from pathlib import Path
import subprocess
import sys

args = sys.argv[1:]
if args == ["--version"]:
    print("icpx test shim")
elif "-M" in args:
    if os.environ.get("BROKEN_DEPS"):
        print("invalid dependency rule")
    else:
        sys.exit(subprocess.call([os.environ["TEST_GXX"], "-M", "-MT", "arcane-cache-deps", args[-1]]))
else:
    output = Path(args[args.index("-o") + 1])
    if "-c" in args:
        source = args[args.index("-c") + 1]
        with open(os.environ["COMPILE_LOG"], "a") as log:
            print(Path(source).name, file=log)
        output.write_text("fake object from " + source)
        if os.environ.get("FAIL_COMPILE"):
            sys.exit(4)
    else:
        output.write_text("#!/bin/sh\\nexit 0\\n")
        output.chmod(0o755)
"""


@unittest.skipUnless(shutil.which("g++") and shutil.which("bash"), "requires g++ and bash")
class ObjectCacheTest(unittest.TestCase):
    def test_build_entrypoint_revalidates_reuse(self):
        with tempfile.TemporaryDirectory(prefix="arcane cache ") as tmp:
            root = Path(tmp)
            scripts = root / "engine/scripts"
            scripts.mkdir(parents=True)
            for name in ("build.sh", "aot-cache-key.py"):
                shutil.copyfile(HERE / name, scripts / name)
            deep = root / "engine/src/a/b/c/d/e/header.hpp"
            deep.parent.mkdir(parents=True)
            deep.write_text("#define VALUE 1\n")
            src = root / "engine/tools/b70_engine.cpp"
            src.parent.mkdir()
            src.write_text('#include "../src/a/b/c/d/e/header.hpp"\n')
            icpx = root / "first/icpx"
            icpx.parent.mkdir()
            icpx.write_text(COMPILER.format(python=sys.executable))
            icpx.chmod(0o755)
            awk = icpx.with_name("awk")
            awk.write_text("#!/bin/sh\necho 16\n")  # Irrelevant host memory prerequisite.
            awk.chmod(0o755)
            log = root / "compile.log"
            out = root / "out/arcane"
            backend = root / "aot backend.so"
            backend.write_bytes(b"backend 1")
            manifest = root / "toolchain manifest"
            manifest.write_text(f"# AOT backend\n{backend}\n")
            env = dict(os.environ, B70_REUSE_OBJ="1", B70_NO_INKLING="1", B70_CFLAGS="",
                       SETVARS_COMPLETED="1", B70_OBJ_DIR=str(out.parent / "obj"),
                       B70_AOT_TOOLCHAIN_MANIFEST=str(manifest),
                       PATH=str(icpx.parent) + os.pathsep + os.environ["PATH"],
                       COMPILE_LOG=str(log), TEST_GXX=shutil.which("g++"), TMPDIR=str(root))
            env.pop("FAIL_COMPILE", None)
            env.pop("BROKEN_DEPS", None)

            def run(count, status=0, **env_extra):
                log.write_text("")
                result = subprocess.run(
                    ["bash", str(scripts / "build.sh"), str(out)], cwd=root, text=True,
                    capture_output=True, check=False, env=dict(env, **env_extra),
                )
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertEqual(len(log.read_text().splitlines()), count, result.stdout)

            run(1)
            run(0)
            times = backend.stat()
            backend.write_bytes(b"backend 2")
            os.utime(backend, ns=(times.st_atime_ns, times.st_mtime_ns))
            run(1)  # Backend-only change behind an unchanged compiler/depfile.
            run(0)
            for invalid in ("", "relative-manifest", str(root / "missing-manifest")):
                run(1, B70_AOT_TOOLCHAIN_MANIFEST=invalid)
                self.assertFalse(any(out.parent.glob("obj/*.arcane-cache")))
            manifest.write_text("# empty\n")
            run(1)
            self.assertFalse(any(out.parent.glob("obj/*.arcane-cache")))
            manifest.write_text(f"{backend}\n")
            backend.unlink()
            run(1)
            self.assertFalse(any(out.parent.glob("obj/*.arcane-cache")))
            backend.write_bytes(b"backend 2")
            run(1)
            run(0)
            run(1, B70_CFLAGS="-DFOR_CACHE_TEST=1")
            run(0, B70_CFLAGS="-DFOR_CACHE_TEST=1")
            run(1)
            other = root / "second/icpx"
            other.parent.mkdir()
            shutil.copy2(icpx, other)
            run(1, PATH=str(other.parent) + os.pathsep + env["PATH"])
            run(1)
            times = deep.stat()
            deep.write_text("#define VALUE 2\n")
            os.utime(deep, ns=(times.st_atime_ns, times.st_mtime_ns))
            run(1)
            run(0)
            deep.unlink()
            run(1)  # Dependency scan failed: never keep the prior stamp.
            self.assertFalse(any(out.parent.glob("obj/*.arcane-cache")))
            deep.write_text("#define VALUE 3\n")
            run(1)
            run(1, BROKEN_DEPS="1")
            self.assertFalse(any(out.parent.glob("obj/*.arcane-cache")))
            run(1)
            run(1, status=4, B70_CFLAGS="-DFOR_CACHE_TEST=2", FAIL_COMPILE="1")
            self.assertFalse(any(out.parent.glob("obj/*.arcane-cache")))
            run(1)
            run(0)
            (out.parent / "obj/b70_engine_main_noink.o").write_text("modified")
            run(1)
            run(1, B70_REUSE_OBJ="0")
            self.assertFalse(any(out.parent.glob("obj/*.arcane-cache")))


if __name__ == "__main__":
    unittest.main()
