#!/usr/bin/env python3
"""Issue #242: the SWA K/V rings of gemma4_swa_kv_ring.hpp. Gemma 4 runs the circular one (gemma4_ring::native, W + 256
rows per slot, on by default); the mirrored one of Wave-22Q (gemma4_ring) is now Muse Glimmer's only.

Default (--check, offline, no GPU):
  * other_models_tu.cpp -fsyntax-only for bmg-g31 (AOT) and -DB70_XE_LPG=1 (spir64);
  * host address model under ASan/UBSan (g++): every call of a chunk schedule maps the window [lo, pos0+M) to
    physical rows inside [0, 2*cap), each read row holds the expected logical position after write + mirror,
    the base pointer is never shifted, and a deep rewind is refused; the circular ring over interleaved slots: every
    live row through read_span(), the linearize order, the stale run, per-slot rewind marks and decide();
  * source wiring in gemma4_graph.hpp (default on, env parsed in the graph, refusals, VMM exclusion, per-slot planes).
--gpu (Card 4, the mirrored ring only): AOT build, .ze_info for Gemma4SwaMirrorKernel (spill/private/scratch 0), FP16 + Q8_0 0-ULP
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
#include <algorithm>
#include <cstdio>
#include <cstdint>
namespace R = b70::gemma4_ring;
namespace N = R::native;
static_assert(N::ring_cap(1024) == 1280 && N::ring_rows(1024) == 1280 && N::ring_max_m(1024, 1280) == 257);
static_assert(N::ring_cap(512) == 768 && N::ring_cap(0) == 0 && N::ring_cap(R::kMaxRingWindow + 1) == 0);
static_assert(N::ring_row(1280, 1280) == 0 && N::ring_row(0xffffffffu, 1280) == 0xffffffffu % 1280 && N::ring_row(5, 0) == 0);
static_assert(!N::read_span(INT32_MAX, 2, 512, 768).ok && !N::read_span(5000, 258, 1024, 1280).ok && N::read_span(5000, 257, 1024, 1280).ok);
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
    delete[] ring;
    std::printf("W=%d ctx=%d cap=%d calls=%d deep_rewind_refused=%d oversize_m_refused=%d\n", W, ctx, cap, calls, threw, threw_m);
    return (threw && threw_m) ? 0 : 1;
}
template <class F> bool throws(F f) { try { f(); } catch (const std::exception&) { return true; } return false; }
// The circular ring: `slots` sequences interleaved over one plane, each at its own pace, with short rewinds and restarts.
int run_native(int W, int ctx, int slots) {
    const int cap = N::ring_cap(W);
    long long* ring = new long long[size_t(slots) * cap];   // raw: ASan catches any row outside the plane
    for (int i = 0; i < slots * cap; ++i) ring[i] = -1;
    N::Config c = N::decide(true, R::PoisonOld::Off, W, slots, 1, ctx);
    if (!c.active || c.rows() != cap || c.slots != slots) { delete[] ring; return 1; }
    int* len = new int[slots]();
    const int ms[] = {256, 1, 7, 255, 2, 1, 33, 64, 128, 1, 256, 1, 1};
    long calls = 0, wraps = 0, rewinds = 0;
    auto fail = [&](const char* what, int s, int p, int M) { std::printf("NATIVE FAIL %s slot=%d pos0=%d M=%d\n", what, s, p, M); delete[] ring; delete[] len; return 1; };
    for (int k = 0; k < 400 * slots; ++k) {
        const int s = (k * 7) % slots;
        if (k % 97 == 96) len[s] = 0;                                                  // the slot starts a new sequence
        if (k % 11 == 10 && len[s] > W + 300) { len[s] -= 1 + k % 3; ++rewinds; }      // a few rows back
        int M = ms[(k * 5 + s) % 13]; if (M > ctx - len[s]) { len[s] = 0; }
        const int p = len[s], end = p + M;
        // once per layer, as well as once per pass, is allowed
        const int row = N::translate(c, s, p, M);
        if (N::translate(c, s, p, M) != row || row != p % cap) return fail("translate", s, p, M);
        long long* plane = ring + size_t(s) * cap;
        for (int m = 0; m < M; ++m) plane[(row + m) % cap] = (long long)s * 1000000 + p + m;
        const N::ReadSpan r = N::read_span(p, M, W, cap);
        if (!r.ok || r.lo != R::live_lo(p, W) || r.lo + r.len != end || r.len > W + M - 1) return fail("span", s, p, M);
        for (int i = 0; i < r.len; ++i)                                                // linearize order: row i of the scratch
            if (plane[(r.row + i) % cap] != (long long)s * 1000000 + r.lo + i) return fail("live row", s, p, M);
        if (!r.wraps && (r.direct_pos0 - p) % cap != 0) return fail("direct shift", s, p, M);
        if (!r.wraps && (r.direct_pos0 + M > cap || r.lo - p + r.direct_pos0 != r.row)) return fail("direct span", s, p, M);
        // Both rebased positions keep every query's window length: split-K routing, splits and clamps stay those of linear K/V.
        for (const int rp : {p - r.lo, r.wraps ? p - r.lo : r.direct_pos0})
            for (int m = 0; m < M; ++m)
                if (std::min(p + m + 1, W) != std::min(rp + m + 1, W) || R::live_lo(p + m, W) - p != R::live_lo(rp + m, W) - rp)
                    return fail("window", s, p, M);
        const R::StaleSpan st = N::stale_span(p, M, W, cap);
        if (st.stale != cap - r.len) return fail("stale count", s, p, M);
        for (int i = 0; i < st.stale; ++i) {
            const int q = N::stale_row(i, st.first, cap);
            if (q < 0 || q >= cap || !R::row_is_stale(q, p, M, W, cap)) return fail("stale row", s, p, M);
        }
        len[s] = end; ++calls; wraps += r.wraps;
    }
    // Rewind marks are per slot, and a legal short rewind does not forget what the rows above it have overwritten.
    N::Config d = N::decide(true, R::PoisonOld::Off, W, slots, 1, ctx);
    const int top = 3 * cap, last = slots - 1;
    for (int p = 0; p < top; p += 128) (void)N::translate(d, last, p, 128);
    const int deepest = d.hw[size_t(last)] - cap + W - 1;   // lowest position whose whole window is still there
    bool ok = throws([&] { (void)N::translate(d, last, deepest - 1, 1); });
    ok &= !throws([&] { d.rewind_slot(last, deepest); (void)N::translate(d, last, deepest, 1); });
    ok &= throws([&] { d.rewind_slot(last, deepest - 1); (void)N::translate(d, last, deepest - 1, 1); });
    ok &= slots == 1 || (d.hw[0] == 0 && !throws([&] { (void)N::translate(d, 0, 0, 1); (void)N::translate(d, 0, 1, 1); }));
    ok &= throws([&] { (void)N::translate(d, slots, 0, 1); }) && throws([&] { (void)N::translate(d, -1, 0, 1); });
    ok &= throws([&] { (void)N::translate(d, last, top, N::ring_max_m(W, cap) + 1); });
    d.rewind_slot(last, 0);
    ok &= d.hw[size_t(last)] == 0 && !throws([&] { (void)N::translate(d, last, 0, 256); });
    d.reset();
    for (int h : d.hw) ok &= h == 0;
    const auto off = R::PoisonOld::Off;
    ok &= N::parse_ring_on(nullptr) && N::parse_ring_on("") && N::parse_ring_on("1") && N::parse_ring_on("on") &&
          !N::parse_ring_on("0") && !N::parse_ring_on("False") && !N::parse_ring_on("OFF");
    ok &= !N::decide(false, off, W, 1, 1, 16384).active && N::decide(true, off, W, 64, 1, 16384).active &&
          !N::decide(true, off, W, 65, 1, 16384).active && !N::decide(true, off, W, 0, 1, 16384).active &&
          !N::decide(true, off, W, 1, 2, 16384).active && !N::decide(true, off, W, 1, 1, cap).active &&
          !N::decide(true, off, W, 1, 1, 16384, false).active && !N::decide(true, off, W, 1, 1, 16384, true, false).active &&
          !N::decide(true, off, W, 1, 1, 16384, true, true, false).active;
    std::printf("NATIVE W=%d cap=%d slots=%d calls=%ld wraps=%ld rewinds=%ld policy_ok=%d\n", W, cap, slots, calls, wraps, rewinds, ok ? 1 : 0);
    delete[] ring; delete[] len;
    return ok && wraps > 0 ? 0 : 1;
}
int main() {
    return run(512, 9000) | run(1024, 12000) | run(512, 600) |
           run_native(1024, 4096, 1) | run_native(1024, 4096, 12) | run_native(512, 8192, 16) | run_native(1024, 4096, 64);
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

    def test_host_address_model_asan_ubsan(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        src, exe = SCRATCH / "ring_host_model.cpp", SCRATCH / "ring_host_model"
        src.write_text(HOST_MODEL)
        run(["g++", "-std=c++20", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined",
             "-fno-sanitize-recover=all", f"-I{MODELS}", src, "-o", exe])
        env = dict(os.environ, ASAN_OPTIONS="detect_leaks=1:abort_on_error=1")
        out = run([exe], env=env)
        self.assertIn("deep_rewind_refused=1", out)
        self.assertEqual(len(re.findall(r"^NATIVE W=.* policy_ok=1$", out, re.M)), 4)
        self.assertNotIn("FAIL", out)

    def test_graph_wiring(self):
        g = GRAPH.read_text()
        r = RING.read_text()
        self.assertNotIn("getenv", r)
        self.assertIn('native::parse_ring_on(std::getenv("B70_GEMMA4_SWA_KV_RING")),', g)   # unset: on
        self.assertIn("swa_kv_aligned32, swa_head_dim_ok, all_queues_in_order());\n        init_vmm_kv();", g)
        for needle in ("if (swa_ring_.active && lw.is_swa) continue;   // Issue #242: ring owners stay static",
                       "set B70_GEMMA4_SWA_KV_RING=0", "ti.swa_ring_cap = swa_ring_.active ? swa_ring_.cap : 0;",
                       "gemma4uv image prefill is not supported", "Gemma4 host KV cache is not supported",
                       "Host prefix cache disabled while B70_GEMMA4_SWA_KV_RING=1 is active",
                       "static_cast<size_t>(wide_slots) * static_cast<size_t>(kv_slot_rows(lw))",
                       "rk.d_attn, M, kv_pos0, n_heads"):
            self.assertIn(needle, g, needle)
        self.assertEqual(g.count("rk.d_attn, M, kv_pos0, n_heads"), 2)
        self.assertNotIn("launch_mirror", g)
        for fn in ("launch_kv_write_ring_", "launch_kv_write_wide_ring_", "launch_linearize_ring_"):
            self.assertEqual((g.count(fn + "f16("), g.count(fn + "q8(")), (1, 1), fn)
        # A skipped attention (last_write_only) is not linearized for.
        self.assertLess(g.index("if (last_write_only) return;"), g.index("launch_linearize_ring_f16("))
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
