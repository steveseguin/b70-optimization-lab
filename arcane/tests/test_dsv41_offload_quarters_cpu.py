#!/usr/bin/env python3
"""Run the Linux expert reader without SYCL. Include sanitizers and concurrent submissions."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from arcane_include import ARCANE
from verify_dsv41_cold_cache import check_split_reads, draft_activity


class ReadAccountingTests(unittest.TestCase):
    def test_draft_counters(self):
        line = ("DSpark offload-aware p_min: Tier-0 share 0.650 -> lossless 0.550000012 balanced 0.550000012 "
                "cum_p_min 0 min_nd 1 (B70_DSV41_OFFLOAD_AUTO_PMIN=0 disables)\n"
                "spec dspark(k=5): 2 verify steps, 9 drafted, {} accepted (88.9%), 5.0 tokens/step, "
                "0 empty drafts (0 reject)")
        base = draft_activity(line.format(8))
        self.assertEqual(base["dspark"]["accepted"], 8)
        self.assertEqual(base["dspark"], draft_activity(line.replace("0.650", "0.648").format(8))["dspark"])
        self.assertNotEqual(base["dspark"], draft_activity(line.replace("min_nd 1", "min_nd 0").format(8))["dspark"])
        for count in (0, 9):
            self.assertEqual(draft_activity(line.format(count), scored=False)["dspark"]["accepted"], count)
            with self.assertRaises(ValueError):
                draft_activity(line.format(count))
        for bad in ("", line.format(10), line.replace("9 drafted", "11 drafted").format(1),
                    line.replace("0 reject", "1 reject").format(2), (line * 2).format(1, 1)):
            with self.assertRaises(ValueError):
                draft_activity(bad, scored=False)

    def test_read_accounting(self):
        def stream(*, placement=17, extra=0, hits=100):
            return dict(placement=[placement], reads=[dict(resident_hits=hits, staged_hits=60, staged_experts=20,
                                                          direct_reads=60 + extra, direct_mib=180.0)])

        def line(count=0, delta=0):
            return f"offload rank 0: hits 100 direct_bytes={180 * 2**20 + delta} quartered={count}\n"

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counter"
            path.write_text(line())
            ref = stream()
            check_split_reads(path, ref, ref, False)
            path.write_text(line(2))
            check_split_reads(path, stream(extra=18), ref, True)
            bad = [(line(2), {}, True), (line(), {}, True), (line(1), {"extra": 9}, False),
                   (line(2), {"extra": 18, "placement": 20}, True), (line(2), {"extra": 18, "hits": 99}, True),
                   (line(2, 1), {"extra": 18}, True), (line(21), {"extra": 189}, True),
                   (line(2) * 2, {"extra": 18}, True), ("", {}, False)]
            for text, options, enabled in bad:
                path.write_text(text)
                with self.subTest(text=text, options=options), self.assertRaises(RuntimeError):
                    check_split_reads(path, stream(**options), ref, enabled)


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux direct IO")
class OffloadQuarterTests(unittest.TestCase):
    def check(self, flags):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "test"
            subprocess.run(["g++", "-std=c++20", "-pthread", "-Wall", "-Wextra", "-Werror", *flags,
                            "-I", ARCANE / "include/runtime", Path(__file__).with_suffix(".cpp"), "-o", exe],
                           check=True, timeout=180)
            subprocess.run([exe, Path(tmp) / "shard"], timeout=60, check=True,
                           env=dict(os.environ, UBSAN_OPTIONS="halt_on_error=1"))

    def test_optimized(self):
        self.check(["-O2"])

    def test_sanitizers(self):
        self.check(["-O1", "-fno-omit-frame-pointer", "-fno-pie", "-no-pie", "-fsanitize=address,undefined"])


if __name__ == "__main__":
    unittest.main()
