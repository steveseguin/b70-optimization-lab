#!/usr/bin/env python3
"""Wave-23E Track B: Gemma-4 E4B bounded SWA ring gate (#242) + batched VMM reset (#231).

Default (offline, no GPU):
  * other_models_tu.cpp -fsyntax-only for bmg-g31 (AOT) and -DB70_XE_LPG=1 (spir64);
  * g++ ASan/UBSan host build of the .cpp: E4B address model (W=512, cap=1024, 20 SWA ring owners, 18 shared-KV
    readers of which 15 SWA) over 24 schedules at 16K/32K (requests M=1/255/256/511/512/513/1023/1024/1025, mixed,
    ring-max chunks, short rewinds), rewind / oversize / poison-rewind refusals, the POISON_OLD stale-row predicate vs
    the kernel's own row mapping, and the REAL Gemma4Graph::reset() + report_swa_ring_vmm() + VmmKvPool
    release_slot/release_all_slots/unmap_to (extracted from source) against a fake queue + driver;
  * source wiring (opt-in env gates, fences, poison placement before attention, reset ordering).
--gpu (Card 5 ONLY: ONEAPI_DEVICE_SELECTOR=level_zero:5 with PCI order, PCI BDF asserted, Neo 26.44): AOT bmg-g31
  test build, .ze_info audit of Gemma4SwaPoisonKernel + Gemma4SwaMirrorKernel (grf 128, simd 16, spill / private /
  scratch 0, no per-thread memory buffers), FP16 + Q8_0 owner + shared-reader 0-ULP parity vs linear K/V with
  POISON_OLD off / nan / finite over two 5201-token sequences, ring-content audit, a live-row negative control that
  must FAIL, TOTAL_NEW_GPU_FAULTS=0 (journalctl -k -b).
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags  # noqa: E402

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
ARCANE = Path(__file__).resolve().parents[1]
MODELS = ARCANE / "src/models"
RING = MODELS / "gemma4_swa_kv_ring.hpp"
GRAPH = MODELS / "gemma4_graph.hpp"
VMM = ARCANE / "include/runtime/xe2_vmm_kv.hpp"
PLATFORM = ARCANE / "include/runtime/platform.hpp"
TU = MODELS / "other_models_tu.cpp"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
NEO_ROOT = Path("/mnt/fast-ai/neo-26.44")
NEO = NEO_ROOT / "root"
SCRATCH = (Path("/mnt/fast-ai/tmp/w23e_b") if os.access("/mnt/fast-ai/tmp", os.W_OK)
           else Path(tempfile.gettempdir()) / "w23e_b")
CARD = "5"
CARD_BDF = "0000:e3:00.0"   # card 5 in PCI order (03, 23, 43, 83, a3, e3)
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter", *include_flags(), f"-I{MODELS}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt", "-fsycl-device-code-split=per_kernel"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|(?:dev)?coredump(?! has been deleted)|"
                    r"job timed out|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
for flag in ("--gpu", "--check"):
    if flag in sys.argv:
        sys.argv.remove(flag)


def run(cmd, env=None, timeout=900, check=True):
    out = subprocess.run([str(c) for c in cmd], env=env, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=timeout)
    print(out.stdout, end="", flush=True)
    if check:
        out.check_returncode()
    return out.stdout


def scratch_env():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    return dict(os.environ, TMPDIR=str(SCRATCH))


def extract(text, begin, end):
    pos = text.index(begin)
    return text[pos:text.index(end, pos)]


def journal_faults():
    out = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat"], text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    if out.returncode:
        raise AssertionError(f"cannot read kernel journal: {out.stderr.strip()}")
    return [line for line in out.stdout.splitlines() if FAULTS.search(line)]


def card_env():
    env = scratch_env()
    for k in ("ZE_AFFINITY_MASK", "B70_GEMMA4_SWA_KV_RING", "B70_GEMMA4_SWA_RING_POISON_OLD"):
        env.pop(k, None)
    libs = [str(NEO / "usr/local/lib"), str(NEO / "usr/lib/x86_64-linux-gnu")]
    compiler = Path(ICPX).resolve().parents[1]
    libs += [str(compiler / "lib"), str(compiler.parents[1] / "umf/latest/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
    env.update(ONEAPI_DEVICE_SELECTOR=f"level_zero:{CARD}", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", ZES_ENABLE_SYSMAN="1",
               ZE_ENABLE_ALT_DRIVERS=str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
               SYCL_CACHE_PERSISTENT="0", W23E_EXPECT_BDF=CARD_BDF)
    return env


class Check(unittest.TestCase):
    def test_tu_syntax_bmg(self):
        if not Path(ICPX).is_file():
            self.skipTest("oneAPI icpx not installed")
        run([ICPX, *FLAGS, "-fsycl", "-Wno-overriding-option", *AOT, "-fsyntax-only", TU], env=scratch_env())

    def test_tu_syntax_xe_lpg(self):
        if not Path(ICPX).is_file():
            self.skipTest("oneAPI icpx not installed")
        run([ICPX, *FLAGS, "-DB70_XE_LPG=1", "-fsycl", "-Wno-overriding-option", "-fsycl-targets=spir64",
             "-fsyntax-only", TU], env=scratch_env())

    def test_host_e4b_and_reset_asan_ubsan(self):
        env = scratch_env()
        inc = SCRATCH / "inc"
        inc.mkdir(parents=True, exist_ok=True)
        vmm, graph, plat = VMM.read_text(), GRAPH.read_text(), PLATFORM.read_text()
        parts = {
            "w23e_vmm_lock.inc": extract(vmm, "        void require_available() const", "        State(sycl::queue"),
            "w23e_vmm_unmap.inc": extract(vmm, "        void unmap_to(", "        size_t trim("),
            "w23e_vmm_release.inc": extract(vmm, "    size_t release_slot(", "    size_t shrink_free_pool("),
            "w23e_vmm_group.inc": extract(graph, "    struct VmmGroup {", "    std::map<size_t, VmmGroup> vmm_groups;"),
            "w23e_reset.inc": extract(graph, "    void reset() override {", "    bool set_quality_mode("),
            "w23e_report.inc": extract(graph, "    void report_swa_ring_vmm(const char* when) const {",
                                       "    void prepare_kv_append("),
            "w23e_env_flag.inc": extract(plat, "inline bool env_flag(const char* name", "\n}\n") + "\n}\n",
        }
        for name, text in parts.items():
            (inc / name).write_text(text)
        self.assertIn("release_all_slots", parts["w23e_reset.inc"])
        exe = SCRATCH / "w23e_host"
        run(["g++", "-std=c++20", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter",
             "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-DW23E_HOST", "-DW23E_RESET_HARNESS",
             "-DB70_HAS_L0_BCS_INTEROP", f"-I{inc}", f"-I{MODELS}", SOURCE, "-o", exe], env=env)
        env = dict(env, ASAN_OPTIONS=os.environ.get("ASAN_OPTIONS", "abort_on_error=1"),
                   UBSAN_OPTIONS=os.environ.get("UBSAN_OPTIONS", "print_stacktrace=1"))
        for k in ("B70_GEMMA4_SWA_KV_RING", "B70_GEMMA4_SWA_RING_POISON_OLD", "B70_GEMMA4_BATCH_VMM_RESET"):
            env.pop(k, None)
        out = run([exe], env=env, timeout=1800)
        self.assertIn("E4B schedules=24 layers=42 swa_ring_owners=20 shared_kv_readers=18 swa_shared_readers=15", out)
        self.assertEqual(len(re.findall(r"^SCHED .* ok$", out, re.M)), 24)
        self.assertIn("RESET cases=36 PASS", out)
        self.assertIn("HOST PASS", out)

    def test_source_wiring(self):
        g, r = GRAPH.read_text(), RING.read_text()
        # #231: default-on batched reset, committed cleared before the first unmap, legacy path kept for A/B.
        body = extract(g, "    void reset() override {", "    bool set_quality_mode(")
        self.assertIn('const bool batch_vmm_reset = env_flag("B70_GEMMA4_BATCH_VMM_RESET", true);', body)
        batched = extract(body, "if (batch_vmm_reset) {", "} else {")
        self.assertLess(batched.index("vmm_committed.fill(0);"), batched.index("release_all_slots();"))
        self.assertNotIn("wait_and_throw", batched)
        legacy = extract(body, "} else {", "#endif")
        self.assertLess(legacy.index("dev.q.wait_and_throw();"), legacy.index("vmm_committed.fill(0);"))
        self.assertIn("group.pool->release_slot(i);", legacy)
        # #242: Gemma 4's ring is on by default with every fence; poison is test-only and sits between write and attention.
        self.assertNotIn("getenv", r)
        self.assertIn('std::getenv("B70_GEMMA4_SWA_KV_RING")', g)
        self.assertIn('std::getenv("B70_GEMMA4_SWA_RING_POISON_OLD")', g)
        for needle in ("slots outside 1..64", "TP > 1 not supported", "slot context <= ring rows (no saving)",
                       "lost window rows", "reads poisoned rows below"):
            self.assertIn(needle, r)
        for needle in ("if (swa_ring_.active && lw.is_swa) continue;   // Issue #242: ring owners stay static",
                       "ti.swa_ring_cap = swa_ring_.active ? swa_ring_.cap : 0;", "gemma4uv image prefill is not supported",
                       "Gemma4 host KV cache is not supported",
                       'if (swa_ring_.active || vmm_stats_) report_swa_ring_vmm("startup");',
                       'if (swa_ring_.active || vmm_stats_) report_swa_ring_vmm("reset");',
                       'env_flag("B70_GEMMA4_VMM_STATS", false)'):
            self.assertIn(needle, g, needle)
        self.assertIn("if (swa_ring_.poison == b70::gemma4_ring::PoisonOld::Off) return;", g)
        for write, attn in (("launch_kv_write_wide_ring_q8(", "launch_gqa_attn_ring_auto<false, true>("),
                            ("launch_kv_write_ring_q8(", "launch_linearize_ring_f16(")):
            self.assertIn("poison_swa_ring(q, kv_src, ", extract(g, write, attn))
        kernels = re.findall(r"^struct (Gemma4\w+Kernel) \{(.*?)^\};", r, re.M | re.S)
        self.assertEqual(len(kernels), 7)
        props = extract(r, "inline auto kernel_properties() {", "\n}")
        for name, body in kernels:   # every kernel asks for 128 GRF and SIMD16
            for k in ("grf_size<128>", "sub_group_size<16>"):
                self.assertIn(k, props if "return kernel_properties();" in body else body, name)


def ze_info_audit(exe, kernel):
    blob = Path(exe).read_bytes()
    info = [m.group(0).decode(errors="replace") for m in
            re.finditer(rb"name:\s*[^\n]*" + kernel.encode() + rb"[^\n]*\n(?:[ \t-][^\n]*\n){0,40}", blob)]
    entries = 0
    for text in info:
        if "execution_env" not in text:
            continue
        entries += 1
        assert re.search(r"grf_count:\s*128\b", text), f"{kernel}: grf != 128"
        assert re.search(r"simd_size:\s*16\b", text), f"{kernel}: simd != 16"
        assert "per_thread_memory_buffers" not in text.split("payload_arguments")[0], f"{kernel}: ptmb"
        for key in ("spill_size", "private_memory_size", "scratch_memory_size"):   # zeinfo omits zero values
            m = re.search(key + r":\s*(\d+)", text)
            assert not m or int(m.group(1)) == 0, f"{kernel}: {key}={m.group(1) if m else 0}"
    assert entries > 0, f"no .ze_info execution_env entry for {kernel}"
    print(f".ze_info {kernel}: entries={entries} grf=128 simd=16 spill=0 private=0 scratch=0 ptmb=0", flush=True)


class Gpu(unittest.TestCase):
    @unittest.skipUnless(GPU, "SKIPPED Card-5 AOT build, .ze_info audit, 0-ULP parity + poison gate (use --gpu)")
    def test_card5(self):
        env = card_env()
        exe = SCRATCH / "w23e_gpu"
        if not exe.exists() or exe.stat().st_mtime < max(SOURCE.stat().st_mtime, RING.stat().st_mtime):
            run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=env, timeout=2400)
        for kernel in ("Gemma4SwaPoisonKernel", "Gemma4SwaMirrorKernel"):
            ze_info_audit(exe, kernel)
        before = journal_faults()
        out = run([exe], env=env, timeout=1200)
        self.assertIn(f"pci={CARD_BDF}", out)
        self.assertIn("PASS 0-ULP", out)
        for mode in ("off", "nan", "finite"):
            for kv in ("f16", "q8"):
                self.assertRegex(out, rf"PARITY {kv} poison={mode} .* mismatches=0 nan_outputs=0 .* audit_bad_units=0")
        neg = run([exe, "--neg-live"], env=env, timeout=1200, check=False)
        self.assertIn("NEG_LIVE", neg)
        self.assertIn("FAIL (expected)", neg, "negative control: poisoning a live row must break parity")
        after = journal_faults()
        new = after[len(before):] if after[:len(before)] == before else after
        for line in new:
            print("NEW FAULT LINE:", line, flush=True)
        print(f"TOTAL_NEW_GPU_FAULTS={len(new)}", flush=True)
        self.assertEqual(len(new), 0)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-5 AOT build, .ze_info audit, parity and poison gate need --gpu", flush=True)
    unittest.main(verbosity=2)
