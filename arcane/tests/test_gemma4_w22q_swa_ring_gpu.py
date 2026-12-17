#!/usr/bin/env python3
"""Issue #242 (Wave-22Q): Gemma-4 mirrored SWA K/V ring (B70_GEMMA4_SWA_KV_RING=1, opt-in).

Default (--check, offline, no GPU):
  * other_models_tu.cpp -fsyntax-only for bmg-g31 (AOT) and -DB70_XE_LPG=1 (spir64);
  * host address model under ASan/UBSan (g++): every call of a chunk schedule maps the window [lo, pos0+M) to
    physical rows inside [0, 2*cap), each read row holds the expected logical position after write + mirror,
    the base pointer is never shifted, and a deep rewind is refused;
  * source wiring in gemma4_graph.hpp (env gate, refusals, VMM exclusion, translated pos at write + attention).
--gpu (Card 4): AOT build, .ze_info for Gemma4SwaMirrorKernel (spill/private/scratch 0), FP16 + Q8_0 0-ULP
  parity vs linear K/V through the unchanged launch_gqa_attn_impl, fresh-process ABBA, TOTAL_NEW_GPU_FAULTS=0.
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
MODELS = Path(__file__).resolve().parents[1] / "src/models"
RING = MODELS / "gemma4_swa_kv_ring.hpp"
GRAPH = MODELS / "gemma4_graph.hpp"
TU = MODELS / "other_models_tu.cpp"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
SCRATCH = (Path("/mnt/fast-ai/tmp/w22q") if os.access("/mnt/fast-ai/tmp", os.W_OK)
           else Path(tempfile.gettempdir()) / "w22q")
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
CARD = os.environ.get("W22Q_CARD", "4")

HOST_MODEL = r"""
#define B70_GEMMA4_RING_HOST_ONLY 1
#include "gemma4_swa_kv_ring.hpp"
#include <cstdio>
#include <cstdint>
namespace R = b70::gemma4_ring;
static_assert(R::ring_cap(512) == 1024 && R::ring_rows(512) == 2048);
static_assert(R::ring_cap(1024) == 2048 && R::ring_rows(1024) == 4096);
static_assert(R::ring_max_m(512) == 513 && R::ring_cap(512) % 128 == 0);
static_assert(R::ring_cap(R::kMaxRingWindow + 1) == 0);
static_assert(!R::ring_span_ok(INT32_MAX, 2, 512, 1024));
int run(int W, int ctx) {
    const int cap = R::ring_cap(W), rows = 2 * cap;
    long long* ring = new long long[rows];            // raw: ASan catches any row outside [0, 2*cap)
    for (int i = 0; i < rows; ++i) ring[i] = -1;
    R::Config c; c.active = true; c.window = W; c.cap = cap;
    // Also exercise small pos0 repeated calls where lo clamps to 0 (hw=11 -> translate(10, 1)).
    R::Config multi; multi.active = true; multi.window = W; multi.cap = cap;
    if (R::translate(multi, 0, 10) != 0 || R::translate(multi, 10, 1) != 10 || R::translate(multi, 10, 1) != 10) {
        delete[] ring;
        return 1;
    }
    const int ms[] = {R::ring_max_m(W), 1, 7, 300, 2, 8, 33, 64, 128, 5, 1, 255, 256, 257};
    int pos = 0, calls = 0, k = 0;
    while (pos < ctx) {
        int M = ms[k++ % 14]; if (M > ctx - pos) M = ctx - pos;
        const int rp = R::translate(c, pos, M);
        const int shift = pos - rp;
        if (shift % cap != 0 || shift % 128 != 0 || rp < 0) return 1;
        for (int m = 0; m < M; ++m) ring[rp + m] = pos + m;                    // launch_kv_write at rp, base unshifted
        for (int m = 0; m < M; ++m) { const int r = rp + m; ring[r < cap ? r + cap : r - cap] = ring[r]; }  // mirror
        for (int m = 0; m < M; ++m) {                                           // every reader: [q+1-W, q] clamped at 0
            const long long qp = pos + m, qr = rp + m;
            const long long lo = qp + 1 - W > 0 ? qp + 1 - W : 0, lor = qr + 1 - W > 0 ? qr + 1 - W : 0;
            if (lo - shift != lor) { std::printf("clamp mismatch pos=%d m=%d\n", pos, m); return 1; }
            if ((qp + 1 - lo) != (qr + 1 - lor)) return 1;                       // window length (split-K/straddle)
            for (long long kk = lor; kk <= qr; ++kk)
                if (ring[kk] != kk + shift) { std::printf("row %lld holds %lld want %lld\n", kk, ring[kk], kk + shift); return 1; }
        }
        pos += M; ++calls;
    }
    bool threw = false;
    try { (void)R::translate(c, pos - cap, 1); } catch (...) { threw = true; }
    bool threw_m = false;
    try { R::Config d = c; (void)R::translate(d, pos, R::ring_max_m(W) + 1); } catch (...) { threw_m = true; }
    setenv("B70_GEMMA4_SWA_KV_RING", "false", 1);
    const bool off_false = !R::env_enabled();
    setenv("B70_GEMMA4_SWA_KV_RING", "off", 1);
    const bool off_word = !R::env_enabled();
    setenv("B70_GEMMA4_SWA_KV_RING", "1", 1);
    const bool on_one = R::env_enabled();
    unsetenv("B70_GEMMA4_SWA_KV_RING");
    const bool align_refused = !R::decide(W, 1, 1, 16384, false).active;
    delete[] ring;
    std::printf("W=%d ctx=%d cap=%d calls=%d deep_rewind_refused=%d oversize_m_refused=%d env_ok=%d\n",
                W, ctx, cap, calls, threw, threw_m, (off_false && off_word && on_one && align_refused) ? 1 : 0);
    return (threw && threw_m && off_false && off_word && on_one && align_refused) ? 0 : 1;
}
int main() { return run(512, 9000) | run(1024, 12000) | run(512, 600); }
"""


def run(cmd, env=None, timeout=900):
    out = subprocess.run([str(c) for c in cmd], env=env, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=timeout)
    print(out.stdout, end="", flush=True)
    out.check_returncode()
    return out.stdout


def journal_faults():
    try:
        out = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat"], text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60).stdout
    except Exception:
        return 0
    return sum(1 for line in out.splitlines() if FAULTS.search(line))


class Check(unittest.TestCase):
    def test_tu_syntax_bmg(self):
        run([ICPX, *FLAGS, "-fsycl", "-Wno-overriding-option", *AOT, "-fsyntax-only", TU])

    def test_tu_syntax_xe_lpg(self):
        run([ICPX, *FLAGS, "-DB70_XE_LPG=1", "-fsycl", "-Wno-overriding-option", "-fsycl-targets=spir64",
             "-fsyntax-only", TU])

    def test_host_address_model_asan_ubsan(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        src, exe = SCRATCH / "ring_host_model.cpp", SCRATCH / "ring_host_model"
        src.write_text(HOST_MODEL)
        run(["g++", "-std=c++20", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined",
             "-fno-sanitize-recover=all", f"-I{MODELS}", src, "-o", exe])
        env = dict(os.environ, ASAN_OPTIONS="detect_leaks=1:abort_on_error=1")
        out = run([exe], env=env)
        self.assertIn("deep_rewind_refused=1", out)
        self.assertIn("env_ok=1", out)

    def test_graph_wiring(self):
        g = GRAPH.read_text()
        r = RING.read_text()
        self.assertIn('B70_GEMMA4_SWA_KV_RING', r)
        self.assertIn("swa_ring_ = b70::gemma4_ring::decide(cfg.swa_window, wide_slots, tp, slot_ctx, swa_kv_aligned32);\n        init_vmm_kv();", g)
        for needle in ("if (swa_ring_.active && lw.is_swa) continue;   // Issue #242: ring owners stay static",
                       "not supported with B70_GEMMA4_SWA_KV_RING=1\");\n", "Gemma-4 MTP drafting is not supported",
                       "gemma4uv image prefill is not supported", "Gemma4 host KV cache is not supported",
                       "Host prefix cache disabled while B70_GEMMA4_SWA_KV_RING=1 is active",
                       "Gemma4 wide K/V path is not supported", "M, kv_pos0, lw.n_kv_heads, lw.head_dim);",
                       "rk.d_attn, M, kv_pos0, n_heads"):
            self.assertIn(needle, g, needle)
        self.assertEqual(g.count("rk.d_attn, M, kv_pos0, n_heads"), 2)
        self.assertEqual(g.count("M, kv_pos0, lw.n_kv_heads, lw.head_dim);"), 2)
        self.assertNotIn("kv_pos0", g.split("launch_rope(q, rk.d_k")[1].split(";")[0])   # RoPE keeps true pos0
        for k in ("grf_size<128>", "sub_group_size<16>"):
            self.assertIn(k, r)


class Gpu(unittest.TestCase):
    @unittest.skipUnless(GPU, "SKIPPED Card-4 AOT, .ze_info, 0-ULP parity and ABBA (use --gpu)")
    def test_card4(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        exe = SCRATCH / "ring_test"
        if not exe.exists() or exe.stat().st_mtime < max(SOURCE.stat().st_mtime, RING.stat().st_mtime):
            run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], timeout=1800)
        # .ze_info: the mirror kernel must not spill or use private/scratch memory.
        blob = exe.read_bytes()
        i = blob.find(b"Gemma4SwaMirrorKernel")
        self.assertGreaterEqual(i, 0, "mirror kernel not in binary")
        info = [m.group(0).decode() for m in re.finditer(rb"name:\s*[^\n]*Gemma4SwaMirrorKernel[^\n]*\n(?:[ \t-][^\n]*\n){0,40}", blob)]
        self.assertTrue(info, "no .ze_info entry for Gemma4SwaMirrorKernel")
        for text in info:
            if "execution_env" not in text:
                continue
            self.assertRegex(text, r"grf_count:\s*128\b")
            self.assertRegex(text, r"simd_size:\s*16\b")
            self.assertNotIn("per_thread_memory_buffers", text.split("payload_arguments")[0])
            for key in ("spill_size", "private_memory_size", "scratch_memory_size"):   # zeinfo omits zero values
                m = re.search(key + r":\s*(\d+)", text)
                if m:
                    self.assertEqual(int(m.group(1)), 0, f"{key} != 0")
        print(f".ze_info mirror entries: {len(info)}", flush=True)
        before = journal_faults()
        env = dict(os.environ, ZE_AFFINITY_MASK=CARD, ONEAPI_DEVICE_SELECTOR="level_zero:0",
                   ZE_ENABLE_PCI_ID_DEVICE_ORDER="1")
        out = run([exe], env=env, timeout=900)
        self.assertIn("PASS 0-ULP", out)
        neg = subprocess.run([str(exe), "--no-mirror"], env=env, text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=900).stdout
        print(neg, end="", flush=True)
        self.assertIn("FAIL", neg, "negative control: parity must fail without the mirror")
        for _ in range(2):   # fresh-process ABBA
            run([exe, "--bench"], env=env, timeout=900)
        new = journal_faults() - before
        print(f"TOTAL_NEW_GPU_FAULTS={new}", flush=True)
        self.assertEqual(new, 0)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-4 AOT, .ze_info, parity and ABBA need --gpu", flush=True)
    unittest.main(verbosity=2)
