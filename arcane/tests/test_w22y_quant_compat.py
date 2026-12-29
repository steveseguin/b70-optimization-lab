#!/usr/bin/env python3
"""Wave-22Y Track B: Universal dequant_row, 21-format embed lookup, MXFP4/Q5_0 GEMM/MoE, and graph quant compat.

--check (default, under 30 s, no GPU):
  - Source contracts across ggml_types.hpp, xe2_iquant_gguf.hpp, xe2_gemv.hpp, and the widened model graphs.
  - Host -O2 and ASan/UBSan builds of test_w22y_quant_compat.cpp (-DB70_SHARED_HOST_ONLY=1, verbatim Dsv41 predicates).
  - icpx -fsyntax-only (-DW22Y_SYNTAX_LIGHT=1) for BMG-G31 and Xe-LPG (-DB70_XE_LPG=1).

--gpu adds on one masked card (W22Y_CARD=5 by default, or 4; never cards 0-3):
  - JIT spir64 GPU gate covering all 21 embed-lookup types, 10 GEMM types (+ VerifyScope M=6 vs M=1 memcmp=0),
    and 10 MoE SwiGLU/GeGLU types across M=1,6,64 (exact & fast).
  - .ze_info audit across all JIT binaries in SYCL_CACHE_DIR (0 spill/private/scratch, no per-thread buffers,
    EmbedLookupKernel grf=128).
  - Kernel journal check (TOTAL_NEW_GPU_FAULTS=0).
  - icpx -fsyntax-only on all unified TUs + b70_engine.cpp.
"""
import concurrent.futures
from hashlib import sha256
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags  # noqa: E402

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
ARCANE = SOURCE.parents[1]
GGUF = ARCANE / "include/loaders/ggml_types.hpp"
IQUANT = ARCANE / "include/kernels/quant/xe2_iquant_gguf.hpp"
GEMV = ARCANE / "include/kernels/dpas/xe2_gemv.hpp"
DSV41 = ARCANE / "src/models/deepseek41_graph.hpp"
DSV41_HITS = ARCANE / "src/models/deepseek41_moe_hits.hpp"
LFM3 = ARCANE / "src/models/lfm3_graph.hpp"
GEMMA4 = ARCANE / "src/models/gemma4_graph.hpp"
DENSE = ARCANE / "src/models/dense_graph.hpp"
MODELS_DIR = ARCANE / "src/models"
ENGINE = ARCANE / "tools/b70_engine.cpp"

ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
NEO = Path("/mnt/fast-ai/neo-26.44/root")
SCRATCH = Path("/mnt/fast-ai/tmp/w22y" if os.access("/mnt/fast-ai/tmp", os.W_OK) else tempfile.gettempdir())
WARN = ["-Wall", "-Wextra", "-Werror", "-Wno-null-character"]
SYCL = ["-fsycl", "-std=c++20", "-O2", *WARN, "-Wno-overriding-option", "-Wno-unused-command-line-argument",
        "-fp-model=precise", "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt",
        *include_flags()]
TARGETS = {"BMG-G31": ["-fsycl-targets=spir64_gen", "-Xs", "-device bmg-g31"],
           "Xe-LPG": ["-fsycl-targets=spir64_gen", "-Xs", "-device mtl-u", "-DB70_XE_LPG=1"]}
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|(?:dev)?coredump(?! has been "
                    r"deleted)|job timed out|timed out job|job timeout", re.I)
PCI = {"4": "0000:a3:00.0", "5": "0000:e3:00.0"}
GPU = "--gpu" in sys.argv
for flag in ("--gpu", "--check"):
    while flag in sys.argv:
        sys.argv.remove(flag)


def run(cmd, env=None, cwd=None, timeout=900):
    p = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=timeout)
    print(p.stdout, end="", flush=True)
    p.check_returncode()
    return p.stdout


def compiler_env(directory, card=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("B70_") and k != "ONEAPI_DEVICE_SELECTOR"}
    env["TMPDIR"] = str(directory)
    comp = Path(ICPX).resolve().parents[1]
    libs = [str(comp / "lib"), str(comp.parents[1] / "umf/latest/lib")]
    if card is not None:
        if NEO.is_dir():
            libs = [str(NEO / "usr/lib/x86_64-linux-gnu"), str(NEO / "usr/local/lib"), *libs]
            env["ZE_ENABLE_ALT_DRIVERS"] = str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1")
        cache = Path(directory) / "jit-cache"
        env.update(ZE_AFFINITY_MASK=card, ONEAPI_DEVICE_SELECTOR="level_zero:0", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
                   ZES_ENABLE_SYSMAN="1", SYCL_UR_USE_LEVEL_ZERO_V2="1", UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD="1",
                   SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache), SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0",
                   B70_PROF="0")
    if os.environ.get("LD_LIBRARY_PATH"):
        libs.append(os.environ["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
    return env


def extract_dsv41_predicates():
    hits = DSV41_HITS.read_text()
    graph = DSV41.read_text()
    s1 = hits.index("inline constexpr bool dsv41_hits_iquant_supported")
    e1 = hits.index("\n}", s1) + 2
    s2 = graph.index("inline const char* type_name(uint32_t t)")
    e2 = graph.index("\ninline std::string shape_str(", s2)
    return hits[s1:e1] + "\n\n" + graph[s2:e2] + "\n"


def journal(*args):
    p = subprocess.run(["journalctl", "-k", "--no-pager", *args], text=True, capture_output=True, timeout=60)
    if p.returncode:
        raise AssertionError(p.stderr)
    return p.stdout


def audit_zeinfo(cache):
    total_kernels, embed_kernels = 0, 0
    for path in Path(cache).rglob("*.bin"):
        blob = path.read_bytes()
        if b".ze_info" not in blob:
            continue
        for block in re.split(rb"\n  - name:\s*", blob)[1:]:
            info = block.split(b"\0", 1)[0]
            name = info.split(b"\n", 1)[0].strip()
            if b"execution_env:" not in info:
                continue
            total_kernels += 1
            vals = {k.decode(): int(v) for k, v in
                    re.findall(rb"\b((?:spill|private|scratch)\w*?_size|grf_count):\s*(\d+)", info)}
            bad = [f"{k}={v}" for k, v in vals.items() if k != "grf_count" and v]
            if b"per_thread_memory_buffers:" in info:
                bad.append("per_thread_memory_buffers")
            if b"EmbedLookupKernel" in name:
                embed_kernels += 1
                if vals.get("grf_count") != 128:
                    bad.append(f"grf_count={vals.get('grf_count')}")
            if bad:
                raise AssertionError(f"{name!r}: {bad}")
    if total_kernels < 10 or embed_kernels < 1:
        raise AssertionError(f"missing audited JIT kernels (total={total_kernels}, embed={embed_kernels})")
    print(f"ZEINFO_PASS total_kernels={total_kernels} embed_kernels={embed_kernels} "
          f"(grf=128) spill=0 private=0 scratch=0 ptmb=0", flush=True)


class W22YQuantCompat(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w22y-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_source_contract(self):
        gguf, iquant, gemv = GGUF.read_text(), IQUANT.read_text(), GEMV.read_text()
        dsv41, lfm3, gemma4, dense = DSV41.read_text(), LFM3.read_text(), GEMMA4.read_text(), DENSE.read_text()

        def norm(t):
            return re.sub(r"\s+", " ", t)

        def has(text, snippet):
            self.assertIn(norm(snippet), norm(text), f"missing snippet: {snippet!r}")

        for tok in ("GGML_MXFP4", "GGML_MXFP8", "GGML_Q5_0", "GGML_Q2_K", "GGML_Q3_K",
                    "GGML_IQ1_S", "GGML_IQ1_M", "GGML_IQ2_XXS", "GGML_IQ2_XS", "GGML_IQ2_S",
                    "GGML_IQ3_XXS", "GGML_IQ3_S"):
            has(gguf, f"case {tok}:")
        for helper in ("e8m0_half", "mxfp4_weight", "iq1m_weight", "iq2xxs_weight", "iq2xs_weight",
                       "iq2s_weight", "iq3xxs_weight", "iq3s_weight"):
            self.assertIn(helper, iquant + gguf)
        has(gemv, "bool is_embed_lookup_supported(uint32_t wtype)")
        has(gemv, "struct EmbedLookupKernel")
        has(gemv, "grf_size<128>")
        has(gemv, "GGML_MXFP4")
        has(dsv41, "default: return ggml_type_name(t);")
        has(dsv41, "inline constexpr bool dense_stays_raw_in_xmx(uint32_t t)")
        has(dsv41, "DevWeight embed_table(const TensorInfo& t)")
        has(dsv41, "L.embed_table(emb)")
        has(lfm3, "case GGML_MXFP4:")
        has(gemma4, "case GGML_IQ4_NL: case GGML_IQ4_XS: case GGML_MXFP4:")
        has(dense, "case GGML_IQ4_NL: case GGML_IQ4_XS: case GGML_MXFP4:")
        print("SOURCE_CONTRACT_OK", flush=True)

    def test_iquant_tables_match_upstream(self):
        # ggml-common.h at llama.cpp b12588 (184862801a8747ca9fc0a84501419581aa9d37aa).
        # Hash unsigned entries in source order at their declared width, little-endian.
        # Keep this independent of the decoder and its shared tables, and offline.
        expected = {
            "kmask_iq2xs": (8, 1,
                "5ac9831b2e30eb285ef34f8501620f878432d5c04331ad1ae47f977a83ba41a5"),
            "ksigns_iq2xs": (128, 1,
                "a76742a603f8beca5212ecce0f1f02f11a4887fd2f7c8b15aca0ea3eb3380c31"),
            "iq2xxs_grid": (256, 8,
                "05826b5d3e472a3a78f196be62ac78acf81df0f909626e12ab9fa2a5d490dd54"),
            "iq2xs_grid": (512, 8,
                "06e47aaca60b4dc1d9b5a3f34540437058a6b142b4d7a59d5ded769b4d1bf1de"),
            "iq2s_grid": (1024, 8,
                "e1aa1473412b0552c2174c30ef22ab4073f6a181b85a17056e8249bd2932fd88"),
            "iq3xxs_grid": (256, 4,
                "46e35f5a997efdee6c99ce57854c8a0d4f0ff8ca57e5e8a60c0793ea580acf5d"),
            "iq3s_grid": (512, 4,
                "bd1af4945a1717c65610b0284e4628b9a1ba3b306fae3a06f6e5f597356e349f"),
            "iq1s_grid": (2048, 8,
                "07540ffc1aeaf6ad4d97e96b0fcc765aae39671d4ae4a27bbd0e796fde167c6a"),
        }
        source = GGUF.read_text()
        for name, (count, width, digest) in expected.items():
            with self.subTest(table=name):
                match = re.search(rf"\b{name}\s*\[\d+\]\s*=\s*\{{(.*?)\}}\s*;", source, re.S)
                self.assertIsNotNone(match, f"missing lookup table {name}")
                initializer = re.sub(r"//[^\n]*|/\*.*?\*/", "", match[1], flags=re.S)
                values = [int(value.strip().rstrip("uUlL"), 0)
                          for value in initializer.split(",") if value.strip()]
                self.assertEqual(len(values), count)
                actual = sha256(b"".join(value.to_bytes(width, "little") for value in values)).hexdigest()
                self.assertEqual(actual, digest)

    def test_check(self):
        pred = self.root / "w22y_dsv41_pred.inc"
        pred.write_text(extract_dsv41_predicates())
        host, asan = self.root / "w22y_host", self.root / "w22y_asan"
        env = compiler_env(self.root)
        gxx = ["g++", "-std=c++20", *WARN, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1",
               f'-DW22Y_DSV41_PRED="{pred}"', *include_flags()]
        jobs = {"host-O2": [*gxx, "-O2", SOURCE, "-o", host],
                "host-asan-ubsan": [*gxx, "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                                    "-fno-omit-frame-pointer", SOURCE, "-o", asan]}
        if Path(ICPX).is_file():
            for name, target in TARGETS.items():
                jobs[name] = [ICPX, *SYCL, *target, "-DW22Y_SYNTAX_LIGHT=1", "-fsyntax-only", SOURCE]
        else:
            print("SKIPPED icpx syntax checks (oneAPI unavailable)", flush=True)
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = {n: pool.submit(run, c, env, self.root, 300) for n, c in jobs.items()}
            for n, f in futures.items():
                f.result()
                print("OFFLINE_PASS", n, flush=True)
        for exe, extra in ((host, {}), (asan, {"ASAN_OPTIONS": "detect_leaks=1:abort_on_error=1"})):
            out = run([exe], dict(env, **extra), self.root, 120)
            for marker in ("E8M0_PASS", "MXFP8_PASS", "DEQ_PASS formats=12", "EMBED_HOST_PASS types=21",
                           "DSV41_PRED_PASS", "ALL PASS"):
                self.assertIn(marker, out)
        print(f"W22Y_CHECK_PASS seconds={time.monotonic() - t0:.1f}", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED GPU gate (use --gpu)")
    def test_gpu(self):
        card = os.environ.get("W22Y_CARD", os.environ.get("ZE_AFFINITY_MASK", "5"))
        if card not in PCI:
            raise AssertionError("W22Y_CARD must be 4 or 5 (cards 0-3 stay untouched)")
        for proc in ("b70_engine", "arcane"):
            if subprocess.run(["pgrep", "-x", proc], capture_output=True).returncode == 0:
                raise AssertionError(f"{proc} is running: the GPU gate needs an idle card")
        pred = self.root / "w22y_dsv41_pred.inc"
        pred.write_text(extract_dsv41_predicates())
        exe = self.root / "w22y_gpu"
        t0 = time.monotonic()
        run([ICPX, *SYCL, "-fsycl-targets=spir64", "-fsycl-device-code-split=per_kernel", "-DTEST_GPU_MODE=1",
             f'-DW22Y_DSV41_PRED="{pred}"', SOURCE, "-o", exe], compiler_env(self.root), self.root, 1500)
        print(f"JIT binary built in {time.monotonic() - t0:.0f} s; physical Card {card} PCI {PCI[card]}", flush=True)
        env = compiler_env(self.root, card)
        c0 = journal("-n", "1", "--show-cursor").partition("-- cursor: ")[2].strip()
        if not c0:
            raise AssertionError("missing kernel journal cursor")
        try:
            out = run([exe], env, self.root, 1800)
        finally:
            faults = [s for s in journal("--after-cursor", c0).splitlines() if FAULTS.search(s)]
            for s in faults:
                print("FAULT:", s, flush=True)
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            if faults:
                raise AssertionError("new GPU fault lines")
        for marker in ("EMBED_PASS types=21", "GEMM_PASS types=10 M=1,4,8,64 verify_rows=6",
                       "MOE_PASS types=10 acts=2 policies=2 M=1,6,64", "GPU_PASS", "ALL PASS"):
            self.assertIn(marker, out)
        audit_zeinfo(Path(env["SYCL_CACHE_DIR"]))
        print("W22Y_GPU_PASS", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED TU syntax checks (use --gpu)")
    def test_tu_syntax(self):
        env = compiler_env(self.root)
        flags = [ICPX, "-fsycl", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter",
                 "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off", "-foffload-fp32-prec-div",
                 "-foffload-fp32-prec-sqrt", *include_flags(), f"-I{MODELS_DIR}", "-fsyntax-only"]
        checks = [
            (MODELS_DIR / "mla_moe_tu.cpp", "BMG-G31", ["-fsycl-targets=intel_gpu_bmg_g31"]),
            (MODELS_DIR / "mla_moe_tu.cpp", "Xe-LPG", ["-fsycl-targets=intel_gpu_lnl_m", "-DB70_XE_LPG=1"]),
            (MODELS_DIR / "other_models_tu.cpp", "BMG-G31", ["-fsycl-targets=intel_gpu_bmg_g31"]),
            (MODELS_DIR / "other_models_tu.cpp", "Xe-LPG", ["-fsycl-targets=intel_gpu_lnl_m", "-DB70_XE_LPG=1"]),
            (MODELS_DIR / "lfm3_tu.cpp", "BMG-G31", ["-fsycl-targets=intel_gpu_bmg_g31"]),
            (MODELS_DIR / "lfm3_tu.cpp", "Xe-LPG", ["-fsycl-targets=intel_gpu_lnl_m", "-DB70_XE_LPG=1"]),
            (MODELS_DIR / "qwen4_tu.cpp", "BMG-G31", ["-fsycl-targets=intel_gpu_bmg_g31"]),
            (MODELS_DIR / "qwen35_tu.cpp", "BMG-G31", ["-fsycl-targets=intel_gpu_bmg_g31"]),
            (ENGINE, "BMG-G31", ["-fsycl-targets=intel_gpu_bmg_g31"]),
        ]
        for src, name, target in checks:
            t0 = time.monotonic()
            run([*flags, *target, src], env, self.root, 900)
            print(f"TU_SYNTAX_OK {src.name} {name} seconds={time.monotonic() - t0:.0f}", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
