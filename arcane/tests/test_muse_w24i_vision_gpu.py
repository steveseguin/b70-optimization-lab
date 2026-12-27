#!/usr/bin/env python3
"""Wave-24I Muse native ViT CI contracts and optional Card-5 standalone gate."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import ARCANE, include_flags  # noqa: E402
from arcane_zeinfo import scan  # noqa: E402

ROOT = ARCANE.parent
SOURCE = Path(__file__).resolve().with_suffix(".cpp")
MODELS = ARCANE / "src/models"
WORK = Path(os.environ.get("W24I_WORK", "/tmp/w24i_vis_a"))
MMPROJ = Path("/mnt/fast-ai/llm-models/Muse-Glimmer-1.5-30B-GGUF/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf")
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
FLAGS = ["-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wno-overriding-option",
         "-Wno-unused-command-line-argument", "-ffp-contract=off", *include_flags()]
SYCL = ["-fsycl", "-fsycl-targets=spir64_gen", "-Xs", "-device bmg", "-fp-model=precise",
        "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|"
                    r"(?:dev)?coredump(?! has been deleted)|job timed out|timed out job|job timeout", re.I)
NEW_KERNELS = ("GemmXmx", "GemmSimt", "LayerNormKernel", "PatchifyKernel", "GatherKernel",
               "PixelShuffleKernel", "Rope2dKernel", "SegmentAttentionSimt", "SegmentAttentionXmx")


def run(cmd, env=None, timeout=180, log=None):
    proc = subprocess.run([str(x) for x in cmd], cwd=ROOT, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    print(proc.stdout, end="", flush=True)
    if log:
        with log.open("a") as f:
            f.write(proc.stdout)
    proc.check_returncode()
    return proc.stdout


def no_engine_processes():
    for name in ("b70_engine", "arcane"):
        proc = subprocess.run(["pgrep", "-x", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if proc.returncode == 0:
            raise AssertionError(f"{name} running; Card-5 standalone refused")
        if proc.returncode != 1:
            raise AssertionError(f"pgrep {name} failed: {proc.returncode}")


def gpu_env():
    neo = Path("/mnt/fast-ai/neo-26.44/root")
    env = os.environ.copy()
    setvars = Path("/opt/intel/oneapi/setvars.sh")
    if setvars.exists():
        proc = subprocess.run(["bash", "-c", f"source {setvars} --force >/dev/null 2>&1 && env -0"],
                              capture_output=True, timeout=60)
        if proc.returncode:
            raise AssertionError(f"setvars.sh failed: {proc.stderr.decode(errors='replace')}")
        for item in proc.stdout.split(b"\0"):
            if b"=" in item:
                key, value = item.split(b"=", 1)
                env[key.decode()] = value.decode()
    libs = [str(neo / "usr/lib/x86_64-linux-gnu"), str(neo / "usr/local/lib"),
            "/opt/intel/oneapi/compiler/latest/lib"]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env.update(LD_LIBRARY_PATH=os.pathsep.join(libs), ZES_ENABLE_SYSMAN="1", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
               SYCL_UR_USE_LEVEL_ZERO_V2="1", UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD="1",
               ZE_ENABLE_ALT_DRIVERS=str(neo / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
               ZE_AFFINITY_MASK="5", ONEAPI_DEVICE_SELECTOR="level_zero:gpu",
               B70_PROF="0", B70_LOG_DEVICE="0")
    env.pop("B70_VIT_FAST_FP16", None)  # the test switches the live mode atomically
    return env


def journal(*args):
    proc = subprocess.run(["journalctl", "-k", "--no-pager", *args], capture_output=True, text=True, timeout=60)
    if proc.returncode:
        raise AssertionError(proc.stderr)
    return proc.stdout


def audit(binary):
    text = run([sys.executable, "-B", ARCANE / "tests/arcane_zeinfo.py", binary])
    report = json.loads(text[text.index("{"):text.rindex("}") + 1])
    found = {name: 0 for name in NEW_KERNELS}
    bad = []
    for block in re.split(rb"\n  - name:\s*", binary.read_bytes())[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace")
        key = next((k for k in NEW_KERNELS if k in name), None)
        if not key or "muse" not in name or b"\n    execution_env:" not in block:
            continue
        info = block.split(b"\0", 1)[0]
        found[key] += 1
        expected_simd = 1 if key in ("GemmXmx", "SegmentAttentionXmx") else 16
        if not re.search(rb"\bgrf_count:\s*128\b", info) or \
                not re.search(rb"\bsimd_size:\s*" + str(expected_simd).encode() + rb"\b", info):
            bad.append((name, f"grf128/simd{expected_simd}"))
        if re.search(rb"\b(?:spill|private|scratch)(?:_mem(?:ory)?)?_size:\s*[1-9]", info) or \
                b"per_thread_memory_buffers:" in info:
            bad.append((name, "spill/private/scratch/ptmb"))
    missing = [key for key, count in found.items() if not count]
    if missing or bad:
        raise AssertionError(f"new kernel audit missing={missing} bad={bad}")
    spills = [r for r in report["spill_kernels"] if "muse" in r["name"] and any(k in r["name"] for k in NEW_KERNELS)]
    if spills:
        raise AssertionError(f"new kernel spills: {spills}")
    print(f"W24I_ZEINFO_PASS new_entries={sum(found.values())} kinds={found} spills=0 "
          f"whole_binary_kernels={report['kernels']}", flush=True)


def gpu_main():
    no_engine_processes()
    WORK.mkdir(parents=True, exist_ok=True)
    exe = WORK / "test_muse_w24i_vision_gpu"
    log = WORK / "gpu.log"
    log.write_text("")
    setup = "source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1 && " if Path("/opt/intel/oneapi/setvars.sh").exists() else ""
    run(["bash", "-c", setup + 'exec "$@"', "compile", ICPX, *FLAGS, *SYCL, f"-I{MODELS}", SOURCE,
         "-ldl", "-o", exe], timeout=1800, log=log)
    audit(exe)
    cursors = re.findall(r"^-- cursor: (\S+)$", journal("-n", "1", "--show-cursor"), re.M)
    if len(cursors) != 1:
        raise AssertionError("expected kernel journal cursor")
    try:
        no_engine_processes()
        synthetic = run(["timeout", "900", exe, "--synthetic"], env=gpu_env(), timeout=960, log=log)
        if synthetic.count("SYNTHETIC_W24I_PASS") != 3:
            raise AssertionError("synthetic XMX-lossless/XMX-balanced/SIMT markers missing")
        no_engine_processes()
        real = run(["timeout", "1800", exe, "--real", MMPROJ], env=gpu_env(), timeout=1860, log=log)
        if real.count("REAL_BENCH") != 9 or "REAL_W24I_PASS" not in real:
            raise AssertionError("real 3-size x 3-mode benchmark incomplete")
    finally:
        faults = [line for line in journal("--after-cursor", cursors[0]).splitlines() if FAULTS.search(line)]
        print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
        with log.open("a") as f:
            f.write(f"TOTAL_NEW_GPU_FAULTS={len(faults)}\n")
        if faults:
            raise AssertionError(f"GPU faults: {faults}")
    print(f"W24I_GPU_PASS log={log}", flush=True)


class HostContracts(unittest.TestCase):
    def test_host_decode_sha_geometry_and_lookup(self):
        WORK.mkdir(parents=True, exist_ok=True)
        exe = WORK / "host_gate"
        run(["g++", *FLAGS, "-DB70_SHARED_HOST_ONLY=1", f"-I{MODELS}", SOURCE, "-o", exe])
        output = run([exe])
        self.assertIn("HOST_W24I_VISION_PASS", output)

    def test_source_contracts(self):
        vision = (MODELS / "muse_glimmer_vision.hpp").read_text()
        graph = (MODELS / "muse_glimmer_graph.hpp").read_text()
        tu = (MODELS / "muse_tu.cpp").read_text()
        self.assertNotIn('#include "kernels/dpas/xe2_vit_ops.hpp"', vision)
        self.assertNotIn('#include "xe2_gemv.hpp"', vision)
        encode = vision.split("    int encode(const uint8_t*", 1)[1].split("\n    const std::array", 1)[0]
        self.assertNotIn("launch_rmsnorm", encode)
        self.assertNotIn("detail::layer_norm", encode.split("detail::gemm(q,mm2", 1)[1])
        self.assertIn("sum_temporal_patch_conv", vision)
        self.assertIn("B70_VIT_XMX", vision)
        self.assertIn("vit_fast_fp16_enabled", vision)
        self.assertIn("metadata_ints(max_patches)", vision)
        self.assertIn("(r == 0 ? vision_reserve_ : 0)", graph)
        self.assertIn("vision_->device_bytes() != vision_reserve_", graph)
        self.assertIn("B70_MUSE_VISION_PATH", tu)
        self.assertIn("kPictureTokenId0 = 1 << 29", graph)
        self.assertIn("kPictureId0 = muse::hc_plan::kPictureTokenId0", graph)
        self.assertIn("sanitize_lookup_token", graph)
        self.assertIn("valid_lookup_proposal", graph)
        self.assertIn("queue.wait_and_throw();\n            }\n            launch_rmsnorm(queue, a.x, nullptr", graph)
        self.assertIn("#ifdef B70_XE_LPG", vision)
        self.assertNotIn("size_t(n) * n", vision.split("struct SegmentAttention", 1)[1])

    def test_bmg_syntax(self):
        if not Path(ICPX).exists() and not shutil.which("icpx"):
            self.skipTest("SKIPPED oneAPI unavailable")
        setup = "source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1 && " if Path("/opt/intel/oneapi/setvars.sh").exists() else ""
        command = setup + 'exec icpx "$@"'
        run(["bash", "-c", command, "syntax", "-fsycl", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
             "-fsycl-targets=intel_gpu_bmg_g31", "-DB70_HAS_FP8_E5M2=1", *include_flags(),
             f"-I{ARCANE / 'src'}", "-fsyntax-only", MODELS / "muse_tu.cpp"], timeout=600)
        print("MUSE_W24I_BMG_SYNTAX_OK", flush=True)


if __name__ == "__main__":
    if "--gpu" in sys.argv:
        sys.argv.remove("--gpu")
        if len(sys.argv) != 1:
            raise SystemExit("usage: test_muse_w24i_vision_gpu.py [--gpu]")
        gpu_main()
    else:
        unittest.main(verbosity=2)
