"""Build a disposable Windows Xe-LPG Qwen4-35B text worker for Desktop tests.

Run in a oneAPI / VS x64 shell with ocloc on PATH. Pass the directory of a
freshly staged build_windows.ps1 -XeLpg build and a NEW scratch directory.
No CMake target, installed worker, manifest or source file is changed. Run
check_xe_lpg_qwen4_chat.py before pointing Desktop at the private worker.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap

from build_xe_lpg_qwen4_probe import GRAPH, HERE, prepare

STAGED_GRAPH = "605363e09212e4fd05373762cba572e78a1b4be9dd544cb22ff338cbcded0839"
COPIES = {"qservice.cpp": "tools/b70_engine.cpp", "test_engine.hpp": "src/engine.hpp",
          "test_pipe.hpp": "include/loaders/tokenizer_pipe.hpp"}


def sources(work):
    prepare(HERE.parent, work, staging_study=True)
    if hashlib.sha256((work / GRAPH).read_bytes()).hexdigest() != STAGED_GRAPH:
        raise ValueError("Review the new staged probe before exposing it to Desktop")
    for name, rel in COPIES.items():
        (work / name).write_bytes((HERE.parent / rel).read_bytes().replace(b"\r\n", b"\n"))
    patch = (HERE / "qwen4_xe1_chat.patch").read_bytes().replace(b"\r\n", b"\n")
    subprocess.run(["git", "apply", "--no-index", "--whitespace=error-all", "-"],
                   input=patch, cwd=work, check=True)
    probe = (HERE / "test_xe_lpg_qwen4_probe.cpp").read_text(encoding="utf-8")
    # Share the standalone probe's SIMD-only settings.
    switches = probe[probe.index("        for (const char *k"):probe.index("        using clock")]
    cli = work / "qservice.cpp"
    marker = "    // XE1_PROBE_SWITCHES\n"
    source = cli.read_text(encoding="utf-8")
    if source.count(marker) != 1 or "B70_MOE_XMX" not in switches:
        raise ValueError("Review the test switches")
    cli.write_bytes(source.replace(marker, textwrap.indent(textwrap.dedent(switches), "    ")).encode("utf-8"))
    factory = '''#include "model_factories.hpp"
#include "qwen4_wide_cache_api.hpp"
#include "qwen4_xe1_probe.hpp"

namespace b70 {
std::unique_ptr<ModelGraphBase> make_qwen4_graph_gguf(
    const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit, bool q8kv, int draft, int slots,
    const AdaptiveMtpConfig& mtp, const std::string& df, int k) {
    return std::make_unique<Qwen4Graph>(gguf, cards, ctx_limit, q8kv, draft, slots, mtp, df, k);
}
}
'''
    (work / "qfactory.cpp").write_bytes(factory.encode("utf-8"))


def build_worker(build, output, work, extra_images=()):
    root = HERE.parent
    commands = json.loads((build / "compile_commands.json").read_text(encoding="utf-8"))
    tool = root / "tools/b70_engine.cpp"
    command, = [c["command"] for c in commands if Path(c["file"]) == tool]
    flags, separator, _ = command.partition(" /Fo")
    required = {"-DB70_XE_LPG=1", "-fsycl-targets=spir64", "/fp:precise", "/clang:-ffp-contract=off",
                "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"}
    if not separator or not required.issubset(flags.split()) or not (build / "arcane.exe").is_file():
        raise ValueError("Expected a completed Windows Xe-LPG build from this checkout")
    flags += f' -DB70_QWEN4_XE1_PROBE=1 /I"{root}/src/models" /I"{root}/tools" /I"{root}/src"'
    for name in ("qservice", "qfactory"):
        subprocess.run(flags + f" /Fo{name}.obj -c {name}.cpp", check=True, cwd=work)
    # Reuse the three unmodified Xe-LPG objects. Link entirely inside scratch.
    objects = [build / "CMakeFiles/b70_engine.dir/src/models" / (n + "_tu.cpp.obj")
               for n in ("other_models", "lfm3", "muse")]
    subprocess.run(["icx", "-fsycl", "-fsycl-targets=spir64", "/fp:precise", "/clang:-ffp-contract=off",
                    "-Wno-overriding-option", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt",
                    "-fsycl-device-code-split=per_kernel", "-fsycl-max-parallel-link-jobs=4",
                    *objects, "qservice.obj", "qfactory.obj", "clang_rt.builtins-x86_64.lib",
                    "kernel32.lib", "user32.lib", "advapi32.lib", "shell32.lib", "ole32.lib",
                    "/Fe:arcane.exe"], cwd=work, check=True)
    subprocess.run([sys.executable, "-B", HERE / "check_xe_lpg_images.py", "arcane.exe",
                    "--qwen4-chat", *[arg for pattern in extra_images for arg in ("--match", pattern)],
                    "--json", "images.json"], cwd=work, check=True)
    output.mkdir(parents=True)
    for path in [work / "arcane.exe", work / "images.json", *build.glob("*.dll")]:
        shutil.copyfile(path, output / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "win32" or args.output_dir.exists():
        parser.error("Use Windows and a new output directory")
    with tempfile.TemporaryDirectory(prefix="qwen4-chat-") as folder:
        sources(Path(folder))
        build_worker(args.build_dir.resolve(strict=True), args.output_dir.resolve(), Path(folder))
