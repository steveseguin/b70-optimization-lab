#!/usr/bin/env python3
"""Issue #499 (Wave-22R): Qwen4 wide-mode slot_ctx without the 131072 cap (up to --ctx / checkpoint max_ctx).

Default (--check, offline, no GPU):
  * qwen4_tu.cpp -fsyntax-only for bmg-g31 (AOT) and -DB70_XE_LPG=1 (spir64);
  * host model under ASan/UBSan (g++): the real configure_slot_context() body (extracted from qwen4_graph.hpp)
    for slots 1..64 and contexts up to 1,048,576, plus qwen4_wide_ctx::extent() used by alloc_layer_kv,
    init_vmm_kv (stride, static_bytes) checked against __int128 for the VMM / kernel offsets at
    wide_slots=8, slot_ctx=1M (element offsets > 2^31 without signed wrap);
  * source wiring: no 131072 clamp in qwen4_graph.hpp or universal_server.py, extent() at every KV extent.
--gpu (Card 4): AOT build, .ze_info (GqaFlashDecode256WideKernel grf 128 / simd 16, no spill/private/scratch in
  any kernel), 0-ULP parity of the unchanged wide K/V write + attention kernels at > 2^31 element offsets on a
  Level Zero VMM reservation of 8 x 1M rows (only slots 7 and 3 backed) vs linear single-slot references,
  TOTAL_NEW_GPU_FAULTS=0. Do not alias one physical page at several VAs: NEO 26.x accepts the map but the GPU
  page-faults on the extra VAs (Card 4, 2026-12-17, evidence /mnt/fast-ai/tmp/w22r/evidence).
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
GRAPH = MODELS / "qwen4_graph.hpp"
HELPER = MODELS / "qwen4_wide_ctx.hpp"
SERVER = ARCANE / "serve/universal_server.py"
TU = MODELS / "qwen4_tu.cpp"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
SCRATCH = (Path("/mnt/fast-ai/tmp/w22r") if os.access("/mnt/fast-ai/tmp", os.W_OK)
           else Path(tempfile.gettempdir()) / "w22r")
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
CARD = os.environ.get("W22R_CARD", "4")


def method(source, signature):
    begin = source.index("    " + signature)
    return source[begin:source.index("\n    }\n", begin)] + "\n    }\n"


HOST_MODEL = r"""
#include "qwen4_wide_ctx.hpp"
#include <algorithm>
#include <cassert>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
namespace b70 {
inline int env_int(const char* n, int d) { const char* v = std::getenv(n); return v ? std::atoi(v) : d; }
struct G {
    int max_ctx = 8192, slot_ctx = 8192, wide_slots = 1, top_k = 2048, kpool = 4;
    bool qsa_can_trigger = false;
@configure@
};
}  // namespace b70
using namespace b70;
using u128 = unsigned __int128;
static long checks = 0;
#define CHECK(c) do { ++checks; if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); std::exit(1); } } while (0)

int resolve(const char* env, int ctx, int slots) {
    if (env) setenv("B70_WIDE_SLOT_CTX", env, 1); else unsetenv("B70_WIDE_SLOT_CTX");
    G g; g.max_ctx = ctx; g.wide_slots = slots;
    g.configure_slot_context();
    CHECK(g.slot_ctx == g.max_ctx);
    return g.slot_ctx;
}

int main() {
    // configure_slot_context: honored up to max_ctx, clamped above it, top_k default, no 131072 cap.
    for (int slots : {2, 4, 8, 16, 64})
        for (int ctx : {4096, 131072, 262144, 524288, 1048576})
            for (int want : {2048, 131072, 131073, 262144, 524288, 1048576}) {
                const std::string s = std::to_string(want);
                CHECK(resolve(s.c_str(), ctx, slots) == std::min(ctx, want));
                CHECK(resolve(nullptr, ctx, slots) == std::min(ctx, 2048));
            }
    CHECK(resolve("1048576", 1048576, 1) == 1048576);   // single slot ignores the wide env
    for (const char* bad : {"0", "-1", "", "abc", "1e6", "+8", " 8", "8 ", "2147483648", "131072x"}) {
        bool threw = false;
        try { resolve(bad, 262144, 8); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
    }
    unsetenv("B70_WIDE_SLOT_CTX");

    // K/V extents as alloc_layer_kv / init_vmm_kv / ensure_vmm_kv_rank and the wide kernels compute them.
    size_t max_elems = 0, max_static = 0;
    for (int slots : {1, 2, 8, 64})
        for (int ctx : {2048, 131072, 262144, 1048576})
            for (int kvh : {1, 2, 4})
                for (bool q8 : {false, true}) {
                    const size_t dim = size_t(kvh) * 256, row = dim * (q8 ? 1 : 2), sc = q8 ? dim / 32 * 2 : 0;
                    const size_t elems = qwen4_wide_ctx::extent(slots, ctx, dim);
                    CHECK((u128)elems == (u128)slots * ctx * dim);
                    size_t static_bytes = 0;
                    for (int l = 0; l < 11; ++l) static_bytes += 2 * qwen4_wide_ctx::extent(slots, ctx, row + sc);
                    CHECK((u128)static_bytes == (u128)22 * slots * ctx * (row + sc));
                    const size_t stride = qwen4_wide_ctx::extent(1, ctx, row);
                    CHECK((u128)stride * slots == (u128)qwen4_wide_ctx::extent(slots, ctx, row));
                    if (ctx >= 1048576) CHECK(stride % (2u << 20) == 0);   // independent per-slot VMM slots
                    // Highest kernel element offset: (slot * slot_ctx + pos) * kv_dim + c, in size_t.
                    const size_t pos_global = size_t(slots - 1) * size_t(ctx) + size_t(ctx - 1);
                    const size_t last = pos_global * dim + (dim - 1);
                    CHECK((u128)last == ((u128)(slots - 1) * ctx + (ctx - 1)) * dim + dim - 1);
                    CHECK(last < elems);
                    CHECK(pos_global * (dim / 32) + dim / 32 - 1 < elems / 32);   // Q8 scale index
                    // ensure_vmm_kv_rank (one flat VMM slot): needed = (slot * slot_ctx + end_pos) * row.
                    const size_t needed = (size_t(slots - 1) * size_t(ctx) + size_t(ctx)) * row;
                    CHECK(needed == qwen4_wide_ctx::extent(slots, ctx, row));
                    max_elems = std::max(max_elems, elems);
                    max_static = std::max(max_static, static_bytes);
                }
    const size_t big = qwen4_wide_ctx::extent(8, 1048576, 512);
    CHECK(big == (size_t(1) << 32) && big > (size_t(1) << 31));
    bool threw = false;
    try { (void)qwen4_wide_ctx::extent(0, 1048576, 512); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { (void)qwen4_wide_ctx::extent(64, 1048576, size_t(1) << 40); } catch (const std::overflow_error&) { threw = true; }
    CHECK(threw);
    std::printf("HOST_OK checks=%ld max_elems=%zu (>2^31) max_static_bytes=%zu slots8_ctx1M_kv512_elems=%zu\n",
                checks, max_elems, max_static, big);
    return 0;
}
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

    def test_host_model_asan_ubsan(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        src, exe = SCRATCH / "wide_ctx_host.cpp", SCRATCH / "wide_ctx_host"
        src.write_text(HOST_MODEL.replace("@configure@", method(GRAPH.read_text(), "void configure_slot_context(")))
        run(["g++", "-std=c++20", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined",
             "-fno-sanitize-recover=all", f"-I{MODELS}", src, "-o", exe])
        out = run([exe], env=dict(os.environ, ASAN_OPTIONS="detect_leaks=1:abort_on_error=1"))
        self.assertIn("HOST_OK", out)

    def test_source_wiring(self):
        g = GRAPH.read_text()
        body = method(g, "void configure_slot_context(")
        self.assertNotIn("131072", body)
        self.assertIn("max_ctx = std::min(max_ctx, wide_ctx_env > 0 ? wide_ctx_env : top_k);", body)
        server_py = re.sub(
            r'_BUILTIN_WEB_UI_HTML\s*=\s*r?""".*?"""',
            "",
            SERVER.read_text(),
            flags=re.DOTALL,
        )
        self.assertNotIn("131072", server_py)
        self.assertIn('#include "qwen4_wide_ctx.hpp"', g)
        for needle in ("static_bytes += 2 * qwen4_wide_ctx::extent(wide_slots, slot_ctx, row + scale_row);",
                       "const size_t stride = qwen4_wide_ctx::extent(1, slot_ctx, max_row);",
                       "const size_t elems = qwen4_wide_ctx::extent(wide_slots, slot_ctx,"):
            self.assertIn(needle, g, needle)
        self.assertIn("const size_t base = static_cast<size_t>(slots[span.first]) * slot_ctx * kv_dim_loc;", g)
        self.assertIn("const size_t start = n == 1 ? static_cast<size_t>(slot) * slot_ctx : 0;", g)


class Gpu(unittest.TestCase):
    @unittest.skipUnless(GPU, "SKIPPED Card-4 AOT, .ze_info and 0-ULP high-offset parity (use --gpu)")
    def test_card4(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        exe = SCRATCH / "wide_ctx_test"
        if not exe.exists() or exe.stat().st_mtime < max(SOURCE.stat().st_mtime, HELPER.stat().st_mtime):
            run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], timeout=1800)
        blob = exe.read_bytes()
        entries = [m.group(0).decode(errors="replace")
                   for m in re.finditer(rb"- name:\s*[^\n]+\n(?:[ \t][^\n]*\n)*", blob)]
        entries = [e for e in entries if "execution_env" in e]
        self.assertTrue(entries, "no .ze_info kernel entries")
        wide = [e for e in entries if "GqaFlashDecode256WideKernel" in e.splitlines()[0]]
        self.assertGreaterEqual(len(wide), 4, "GqaFlashDecode256WideKernel<f16/q8, 8/4> .ze_info entries")
        for text in wide:
            self.assertRegex(text, r"grf_count:\s*128\b")
            self.assertRegex(text, r"simd_size:\s*16\b")
        for text in entries:
            for key in ("spill_size", "private_memory_size", "scratch_memory_size", "per_thread_memory_buffers"):   # zeinfo omits zero values
                m = re.search(key + r":\s*(\d+)", text)
                if m:
                    self.assertEqual(int(m.group(1)), 0, f"{key} != 0 in {text.splitlines()[0]}")
        print(f".ze_info kernels={len(entries)} GqaFlashDecode256WideKernel={len(wide)} grf=128 simd=16 "
              f"spill/private/scratch/ptmb=0", flush=True)
        before = journal_faults()
        env = dict(os.environ, ZE_AFFINITY_MASK=CARD, ONEAPI_DEVICE_SELECTOR="level_zero:0",
                   ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", ZES_ENABLE_SYSMAN="1")
        out = run([exe], env=env, timeout=600)
        self.assertIn("ALL PASS 0-ULP", out)
        self.assertNotIn("FAIL", out)
        new = journal_faults() - before
        print(f"TOTAL_NEW_GPU_FAULTS={new}", flush=True)
        self.assertEqual(new, 0)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-4 AOT, .ze_info and high-offset parity need --gpu", flush=True)
    unittest.main(verbosity=2)
