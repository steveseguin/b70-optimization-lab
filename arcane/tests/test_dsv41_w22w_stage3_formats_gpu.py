#!/usr/bin/env python3
"""Wave-22W: Issue #505 (one DeepSeek-V4.1 EP P2P policy) and the Stage 3 UD-Q3_K_XL formats.

--check (default, under 30 s, no GPU): the source contract the C++ route model and the CLI rely on, the host test
(-DB70_SHARED_HOST_ONLY) with g++ -O2 and with ASan/UBSan, and icpx -fsyntax-only of the MXFP4 entry points the graph
calls for BMG-G31 and Xe-LPG (-DB70_XE_LPG=1).

--gpu adds, on one masked card (W22W_CARD=5 by default, or 4; never cards 0-3): the JIT spir64 GPU gate (all six
routed-expert combinations at M = 1, 4, 6, 16, 64 with unsorted hits in Lossless and Balanced, and the verbatim
W22W-BF16-DENSE region of deepseek41_graph.hpp), a .ze_info audit of the MXFP4 kernels (GRF 128, no spill, private,
scratch or per-thread buffers), a kernel-journal fault check, and -fsyntax-only of mla_moe_tu.cpp (BMG-G31, Xe-LPG)
and tools/b70_engine.cpp. Long jobs: run it from a systemd user unit (AGENTS.md).
"""
import concurrent.futures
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
GRAPH = ARCANE / "src/models/deepseek41_graph.hpp"
ENGINE = ARCANE / "tools/b70_engine.cpp"
MLA_TU = ARCANE / "src/models/mla_moe_tu.cpp"
MXFP4_MOE = ARCANE / "include/kernels/moe/xe2_dsv41_mxfp4_moe.hpp"
POLICY = ARCANE / "include/runtime/dsv41_ep_p2p_policy.hpp"
EP = ARCANE / "include/runtime/dsv41_ep.hpp"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
NEO = Path("/mnt/fast-ai/neo-26.44/root")
SCRATCH = Path("/mnt/fast-ai/tmp/w22w" if os.access("/mnt/fast-ai/tmp", os.W_OK) else tempfile.gettempdir())
BEGIN, END = "// W22W-BF16-DENSE-BEGIN", "// W22W-BF16-DENSE-END"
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
        if NEO.is_dir():   # the engine's NEO 26.44 userspace (as test_dsv41_w22t_mxfp4_moe_gpu.py)
            libs = [str(NEO / "usr/lib/x86_64-linux-gnu"), str(NEO / "usr/local/lib"), *libs]
            env["ZE_ENABLE_ALT_DRIVERS"] = str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1")
        else:
            print("NOTE NEO 26.44 userspace missing: system Level Zero driver", flush=True)
        cache = Path(directory) / "jit-cache"
        env.update(ZE_AFFINITY_MASK=card, ONEAPI_DEVICE_SELECTOR="level_zero:0", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
                   ZES_ENABLE_SYSMAN="1", SYCL_UR_USE_LEVEL_ZERO_V2="1", UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD="1",
                   SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache), SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0",
                   B70_PROF="0")
    if os.environ.get("LD_LIBRARY_PATH"):
        libs.append(os.environ["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
    return env


def bf16_region(text):
    begin, end = text.find(BEGIN), text.find(END)
    if begin < 0 or end < begin or text.count(BEGIN) != 1 or text.count(END) != 1:
        raise AssertionError("exactly one W22W-BF16-DENSE region expected in deepseek41_graph.hpp")
    return text[begin:end + len(END)] + "\n"


def journal(*args):
    p = subprocess.run(["journalctl", "-k", "--no-pager", *args], text=True, capture_output=True, timeout=60)
    if p.returncode:
        raise AssertionError(p.stderr)
    return p.stdout


def audit(cache):
    """Every MXFP4 MoE kernel the run JIT-compiled: GRF 128, no spill / private / scratch, no per-thread buffers."""
    seen, other = set(), 0
    for path in Path(cache).rglob("*.bin"):
        blob = path.read_bytes()
        if b".ze_info" not in blob:
            continue
        for block in re.split(rb"\n  - name:\s*", blob)[1:]:
            info = block.split(b"\0", 1)[0]
            name = info.split(b"\n", 1)[0].strip()
            if b"execution_env:" not in info:
                continue
            if b"dsv41_mxfp4_moe" not in name:
                other += 1
                continue
            vals = {k.decode(): int(v) for k, v in
                    re.findall(rb"\b((?:spill|private|scratch)\w*?_size|grf_count):\s*(\d+)", info)}
            bad = [f"{k}={v}" for k, v in vals.items() if (k == "grf_count" and v != 128) or (k != "grf_count" and v)]
            if vals.get("grf_count") != 128:
                bad.append("missing_grf128")
            if b"per_thread_memory_buffers:" in info:
                bad.append("per_thread_memory_buffers")
            if bad:
                raise AssertionError(f"{name!r}: {bad}")
            seen.add(name)
    kinds = {k for k in ("LosslessKernelILi8ELb0E", "LosslessKernelILi8ELb1E", "DpasKernelILb0E", "DpasKernelILb1E")
             if any(k.encode() in n for n in seen)}
    if len(kinds) != 4:
        raise AssertionError(f"MXFP4 MoE kernels missing from the JIT cache: {sorted(kinds)} of {len(seen)} entries")
    print(f"ZEINFO_PASS mxfp4_moe_kernels={len(seen)} (lossless gate_up/down, dpas gate_up/down) grf=128 spill=0 "
          f"private=0 scratch=0 ptmb=0; other_jit_kernels={other} (not audited here)", flush=True)


class W22WStage3Formats(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w22w-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_source_contract(self):
        g, e, mx = GRAPH.read_text(), ENGINE.read_text(), MXFP4_MOE.read_text()
        ep, pol = EP.read_text(), POLICY.read_text()
        flat = {}

        def norm(text):
            if id(text) not in flat:
                flat[id(text)] = re.sub(r"\s+", " ", text)
            return flat[id(text)]

        def has(text, snippet):   # whitespace-insensitive, short failure message
            self.assertTrue(re.sub(r"\s+", " ", snippet) in norm(text), f"source contract: {snippet!r}")

        def matches(text, pattern):
            self.assertTrue(re.search(pattern, text), f"source contract: /{pattern}/")

        def lacks(text, snippet):
            self.assertTrue(snippet not in text, f"source contract: {snippet!r} must be absent")
        # Issue #505: one SYCL-free resolver, used by the engine before --print-dispatch and by the graph first.
        self.assertFalse(re.search(r"#include\s*<sycl|#include\s*\"(?:device|platform|dsv41_ep)\.hpp\"", pol))
        has(ep, '#include "dsv41_ep_p2p_policy.hpp"')
        lacks(ep, "enum class EpP2pMode")
        has(e, '#include "../include/runtime/dsv41_ep_p2p_policy.hpp"')
        has(e, "resolve_dsv41_ep_p2p_mode(p2p_explicit, p2p_enabled, "
                      "std::getenv(\"B70_DSV41_EP_P2P\"))")
        has(e, " ep_p2p=%s")
        # Resolved before the generic (non-Inkling) DISPATCH line, so --print-dispatch shows the mode a launch uses.
        self.assertTrue(0 < e.find("resolve_dsv41_ep_p2p_mode(") < e.rfind("const char* p2p_str"),
                        "source contract: the EP mode is resolved before the DISPATCH line")
        has(g, 'ep_p2p_mode_ = dsv41_ep::resolve_dsv41_ep_p2p_mode(false, env_flag("B70_TP_P2P", true), '
                      'std::getenv("B70_DSV41_EP_P2P"));')
        lacks(g, "ep_p2p_mode_from_env()")
        # BF16 dense: accepted, never widened on upload except by f32(), dispatched before every quantized branch.
        has(g, "return t == GGML_Q8_0 || t == GGML_Q6_K || t == GGML_Q5_K || t == GGML_BF16;")
        self.assertEqual(len(re.findall(r"read_upload_bytes\([^;]*t\.type == GGML_BF16\)", g)), 1)
        matches(g, r"inline void project_dense\([^{]*\{\s*if \(w\.type == GGML_BF16\) \{[^}]*"
                            r"project_dense_bf16\(q, w\.type, w\.ptr, w\.N, w\.K, x, y, M, "
                            r"xmx_packed && bf16_dense_xmx_enabled\(\)\);\s*return;")
        region = bf16_region(g)
        has(region, 'env_flag("B70_DSV41_BF16_DENSE_XMX", true)')
        # The routed-expert route the C++ model copies (run_local_experts_bank_mode, default flags).
        for line in ("return dsv41_hits_iquant_supported(t) || t == GGML_IQ3_S || t == GGML_MXFP4;",
                     "const bool independent = independent_hits(M) || mxfp4_down;",
                     "const bool fuse = independent && fused_routed_hits &&\n"
                     "                          e.gate.type == e.up.type && can_fuse_type(e.gate.type);",
                     "const bool fuse_down = fuse && can_fuse_type(e.down.type);",
                     "const bool dpas_bank = bank_xmx_packed && dsv41_moe_dpas::is_dsv41_dpas_type(e.gate.type);",
                     "const bool dpas_fused_fallback = dpas_bank && !dpas_down && !mxfp4_down && independent && "
                     "fused_routed_hits &&",
                     "const bool needs_scale = !mxfp4_down && (dpas_bank ? (!dpas_down && !dpas_fused_fallback) : "
                     "!fuse_down);",
                     "launch_gate_up(pack, slice, rk.ex_a_batch + size_t(base) * kFf);",
                     "run_mxfp4_experts(b, M, rank, e, hits, n_hits, x, out, true, bank_xmx_packed);",
                     "run_mxfp4_experts(b, M, rank, e, hits, n_hits, x, out, false, true);",
                     "run_mxfp4_experts(b, M, rank, e, hits, n_hits, x, out, false, false);",
                     "const bool use_slm_a = moe_use_slm_a(e.gate.type, e.down.type, M);",
                     "return moe_dpas_slm_a_ && M >= 16 && !moe_s32_fast_iq2xs(gu, dn, M);",
                     'bool moe_s32_fast_ = env_flag("B70_DSV41_MOE_S32_FAST", true);',
                     "bool balanced_mode_ = false, balanced_fused_hits = true;",
                     'bool moe_dpas_slm_a_ = env_flag("B70_DSV41_MOE_DPAS_SLM_A", true);',
                     'bool moe_m16_rc4_ = env_flag("B70_DSV41_MOE_DPAS_RC4", true);',
                     'bool moe_dpas_rc4_ = env_flag("B70_DSV41_MOE_DPAS_RC4", false);',
                     "mxm::build_mxfp4_moe_sorted_plan_by(",
                     "mxm::upload_mxfp4_moe_plan(q, rk.mxfp4_plan, cap, rk.mxfp4_meta, rk.mxfp4_meta_bytes,",
                     "mxm::run_mxfp4_moe_bank(q, dpas, gate_up_mxfp4, e.gate.ptr, e.gate.expert_bytes, e.up.ptr, "
                     "e.up.expert_bytes,",
                     "scan_mxfp4_experts(gguf);",
                     '#include "xe2_dsv41_mxfp4_moe.hpp"'):
            has(g, line)
        has(mx, "M, gate_up_mxfp4 ? nullptr : d.perm, d.perm);")
        has(mx, 'throw std::invalid_argument("mxfp4_moe: gate/up reads x[hit_tok[h]]; act_row_map must be null");')
        # B70_DSV41_VRAM_CAP_MIB: parsed in the constructor, applied to the preflight before placement and Tier-0.
        has(g, 'vram_cap_mib_ = dsv41_ep::parse_dsv41_vram_cap_mib(std::getenv("B70_DSV41_VRAM_CAP_MIB"), '
                      'int(cards.size()));')
        matches(g, r"auto rep = preflight_cards\(\);\s*if \(!rep\.ok\)[^\n]*\n\s*apply_vram_cap\(rep\);")
        has(g, "[DeepSeek41] B70_DSV41_VRAM_CAP_MIB active:")
        has(g, "const dsv41_ep::Dsv41PlanCosts costs = measured_plan_costs(gguf, n);")
        has(g, "list the largest card last in --cards")
        print("SOURCE_CONTRACT_OK", flush=True)

    def test_check(self):
        host, asan = self.root / "host", self.root / "asan"
        env = compiler_env(self.root)
        gxx = ["g++", "-std=c++20", *WARN, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1", *include_flags()]
        jobs = {"host-O2": [*gxx, "-O2", SOURCE, "-o", host],
                "host-asan-ubsan": [*gxx, "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                                    "-fno-omit-frame-pointer", SOURCE, "-o", asan]}
        if Path(ICPX).is_file():
            for name, target in TARGETS.items():
                jobs[name] = [ICPX, *SYCL, *target, "-DW22W_SYNTAX_LIGHT=1", "-fsyntax-only", SOURCE]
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
            self.assertIn("HOST checks=", out)
            self.assertIn("ALL PASS", out)
        print(f"W22W_CHECK_PASS seconds={time.monotonic() - t0:.1f}", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED GPU gate (use --gpu)")
    def test_gpu(self):
        card = os.environ.get("W22W_CARD", "5")
        if card not in PCI:
            raise AssertionError("W22W_CARD must be 4 or 5 (cards 0-3 stay untouched)")
        for proc in ("b70_engine", "arcane"):
            if subprocess.run(["pgrep", "-x", proc], capture_output=True).returncode == 0:
                raise AssertionError(f"{proc} is running: the GPU gate needs an idle card")
        region = self.root / "w22w_bf16_region.inc"
        region.write_text(bf16_region(GRAPH.read_text()))
        exe = self.root / "w22w_gpu"
        t0 = time.monotonic()
        run([ICPX, *SYCL, "-fsycl-targets=spir64", "-fsycl-device-code-split=per_kernel", "-DTEST_GPU_MODE=1",
             f'-DW22W_BF16_REGION="{region}"', SOURCE, "-o", exe], compiler_env(self.root), self.root, 1500)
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
        for marker in ("MOE_PASS combos=6 modes=2", "BF16_PASS shapes=5", "GPU_PASS", "ALL PASS"):
            self.assertIn(marker, out)
        self.assertEqual(len(re.findall(r"^MOE .* rows_vs_M1 memcmp=0", out, re.M)), 6 * 2 * 5)
        self.assertEqual(len(re.findall(r"^MOE .*Lossless.* mxfp4_vs_cpu memcmp=0$", out, re.M)), 3 * 5)
        audit(Path(env["SYCL_CACHE_DIR"]))
        print("W22W_GPU_PASS", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED mla_moe_tu.cpp / b70_engine.cpp syntax (use --gpu)")
    def test_tu_syntax(self):
        env = compiler_env(self.root)
        flags = [ICPX, "-fsycl", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter",
                 "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off", "-foffload-fp32-prec-div",
                 "-foffload-fp32-prec-sqrt", *include_flags(), f"-I{MLA_TU.parent}", "-fsyntax-only"]
        for name, target in (("BMG-G31", ["-fsycl-targets=intel_gpu_bmg_g31"]),
                             ("Xe-LPG", ["-fsycl-targets=intel_gpu_lnl_m", "-DB70_XE_LPG=1"])):
            t0 = time.monotonic()
            run([*flags, *target, MLA_TU], env, self.root, 900)
            print(f"TU_SYNTAX_OK mla_moe_tu.cpp {name} seconds={time.monotonic() - t0:.0f}", flush=True)
        run([*flags, "-fsycl-targets=intel_gpu_bmg_g31", ENGINE], env, self.root, 600)
        print("TU_SYNTAX_OK tools/b70_engine.cpp BMG-G31", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
