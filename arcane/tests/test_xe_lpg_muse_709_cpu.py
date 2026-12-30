"""CPU verification for #709 (Windows Xe-LPG Muse R2 narrow K/V selective guard & receipt)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
WINDOWS_DIR = REPO_ROOT / "arcane" / "windows"
if str(WINDOWS_DIR) not in sys.path:
    sys.path.insert(0, str(WINDOWS_DIR))

import summarize_muse


class XeLpgMuse709CpuTest(unittest.TestCase):
    def test_selective_r2_guard_and_g31_isolation_present(self):
        tiles_hdr = (REPO_ROOT / "arcane/include/kernels/dpas/xe_lpg_muse_tiles.hpp").read_text(encoding="utf-8")
        # Must refuse inclusion outside Windows Xe-LPG device builds (protects Linux & G31/B70).
        self.assertIn("#if !defined(_WIN32) || !defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)", tiles_hdr)
        self.assertIn('#error "Select these kernels only in the Windows Xe-LPG worker"', tiles_hdr)
        # Must retain the #709 narrow K/V fallback for M in {16, 17, 32} behind B70_XE_LPG_MUSE_SELECTIVE_R2.
        self.assertIn("#if defined(_WIN32) && defined(B70_XE_LPG) && defined(B70_XE_LPG_MUSE_SELECTIVE_R2)", tiles_hdr)
        self.assertIn("if (w.N == 256 && w.K == 6656 && (m == 16 || m == 17 || m == 32))", tiles_hdr)

        cmake = (REPO_ROOT / "arcane/CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("B70_XE_LPG_MUSE_SELECTIVE_R2=1", cmake)
        self.assertIn("src/models/muse_tu.cpp", cmake)

    def test_receipt_709_consistency_and_gates(self):
        receipt_path = REPO_ROOT / "results/xelpg-muse-709-r2-narrow-kv.json"
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
        self.assertEqual(data["issue"], 709)
        self.assertEqual(data["gpu"]["pci_id"], "8086:7d67")
        self.assertEqual(data["faults"]["windows_event_log_gpu_whea_crash_count"], 0)
        self.assertEqual(data["faults"]["orphan_processes"], 0)
        self.assertEqual(data["policy"]["narrow_kv_fallback_widths"], [16, 17, 32])

        probe = data["probe_summary"]
        self.assertEqual(probe["total_shapes"], 36)
        self.assertEqual(probe["total_blocks_retained"], 36 * 48)
        self.assertEqual(probe["invalid_timer_blocks"], 0)
        self.assertEqual(probe["bitwise_raw_and_guard_buffers_checked"], 7200)
        self.assertEqual(probe["bitwise_mismatches"], 0)

        by_key = {(r["tensor"], r["M"]): r for r in probe["rows"]}
        # M=16 and M=17 narrow K/V fail the 0.99 confidence floor and stay guarded.
        for tensor in ("attn_k", "attn_v"):
            self.assertLess(by_key[(tensor, 16)]["lo95"], 0.99)
            self.assertLess(by_key[(tensor, 17)]["lo95"], 0.99)
            # M=31, 155, 256 narrow K/V decisively clear the 0.99 floor.
            for m in (31, 155, 256):
                self.assertGreaterEqual(by_key[(tensor, m)]["lo95"], 0.99)

        # E2E ABBA parity and prefill speedup preserved across P16, P32, and P159 chat.
        for key, min_speedup in (("p16", 1.20), ("p32", 1.25), ("p159_chat", 1.25)):
            entry = data["e2e_abba"][key]
            self.assertTrue(entry["all_arms_identical"])
            self.assertEqual(len(entry["output_sha256"]), 64)
            self.assertEqual(len({t["sha256"] for t in entry["trials"]}), 1)
            self.assertGreaterEqual(entry["mean_prefill_speedup"], min_speedup)

    def test_summarize_muse_abba_math_and_timer_wrap_drop(self):
        # Build 4 synthetic probe CSVs with 36 shapes, 12 ABBA/BAAB blocks each,
        # injecting one invalid negative timer in one block to confirm clean block drop.
        shapes = [
            ("blk.0.attn_k.weight", 256, 6656),
            ("blk.0.attn_v.weight", 256, 6656),
            ("blk.0.attn_q.weight", 4096, 6656),
            ("blk.0.attn_output.weight", 6656, 4096),
            ("blk.0.ffn_gate.weight", 19968, 6656),
            ("blk.0.ffn_down.weight", 6656, 19968),
        ]
        widths = (16, 17, 31, 32, 155, 256)
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for seed in range(4):
                p = Path(tmp) / f"sample-{seed}.csv"
                with p.open("w", newline="", encoding="utf-8") as fh:
                    w = csv.writer(fh)
                    w.writerow(["tensor", "N", "K", "M", "step", "arm", "calls", "device_us", "wall_us"])
                    for tname, n, k in shapes:
                        for m in widths:
                            for step in range(-2, 48):
                                r2 = bool(((step + 2) ^ (seed & 1)) if step < 0
                                          else ((step % 4 in (1, 2)) ^ ((seed + step // 4) & 1)))
                                calls = 4 if (step >= 0 and n == 256) else 1
                                base_us = 200.0 + seed * 2.0
                                r2_us = (250.0 if (n == 256 and m == 16) else 160.0) + seed * 2.0
                                dev_us = r2_us if r2 else base_us
                                if seed == 0 and tname == "blk.0.ffn_down.weight" and m == 155 and step == 0:
                                    dev_us = -1.0  # simulated timer wrap drops that 4-step block
                                w.writerow([tname, n, k, m, step, "R2" if r2 else "base", calls,
                                            f"{dev_us:.4f}", f"{abs(dev_us) + 10.0:.4f}"])
                paths.append(p)
            rows = list(summarize_muse.summary(paths))
        self.assertEqual(len(rows), 36)
        by_key = {(r[0], r[3]): r for r in rows}
        self.assertEqual(by_key[("ffn_down", 155)][4], 47)  # 1 wrapped block dropped cleanly
        self.assertEqual(by_key[("attn_k", 16)][4], 48)
        self.assertLess(by_key[("attn_k", 16)][7], 0.85)  # base 200 / R2 250 = 0.80
        self.assertGreater(by_key[("attn_q", 32)][7], 1.20)  # base 200 / R2 160 = 1.25


if __name__ == "__main__":
    unittest.main()
