#!/usr/bin/env python3
"""Issue #288. Run with python3 -B arcane/tests/test_sparse_sampler_288.py.

Runs optimized and ASan/UBSan CPU tests. Opt into single-device simulated TP
with B70_TEST_SYCL_DEVICE=level_zero:gpu or a specific selector such as level_zero:5.
"""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
DEVICE = os.environ.get("B70_TEST_SYCL_DEVICE")


def build_and_run(*, sanitize=False, gpu=False):
    with tempfile.TemporaryDirectory(prefix="sparse-288-") as directory:
        exe = Path(directory) / "sampler"
        env = dict(os.environ, TMPDIR=directory)
        command = ["icpx" if gpu else "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror"]
        if gpu:
            command += ["-fsycl", "-Wno-overriding-option", "-fp-model=precise",
                        "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
            # Preserve a caller's single-card selection on a shared host.
            selected = env.get("ONEAPI_DEVICE_SELECTOR", "")
            if DEVICE != "level_zero:gpu" or not re.fullmatch(r"level_zero:\d+", selected):
                env["ONEAPI_DEVICE_SELECTOR"] = DEVICE
        else:
            command += ["-DB70_SHARED_HOST_ONLY", "-ffp-contract=off"]
        if sanitize:
            command += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                        "-fno-omit-frame-pointer"]
        subprocess.run([*command, *include_flags(), str(SOURCE), "-o", str(exe)], cwd=directory, env=env,
                       check=True, timeout=300)
        args = ["--gpu"] if gpu else ["--cpu", "--histogram"]
        result = subprocess.run([str(exe), *args], cwd=directory, env=env,
                                text=True, stdout=subprocess.PIPE, timeout=300)
        print(result.stdout, end="", flush=True)
        result.check_returncode()
        return result.stdout


class SparseSampler288(unittest.TestCase):
    def check_cpu(self, output):
        match = re.search(r"^CPU comparisons=(\d+) failures=0 dead_singletons=([1-9]\d*) paths((?: \d+){6})$",
                          output, re.MULTILINE)
        self.assertIsNotNone(match)
        comparisons = int(match[1])
        self.assertGreaterEqual(comparisons, 7740)
        paths = list(map(int, match[3].split()))
        self.assertGreater(min(paths), 0)
        self.assertEqual(sum(paths), comparisons)

        for schema in ("json_object", "search_flights", "classification"):
            with self.subTest(schema=schema):
                row = re.search(rf"^allowed_count schema={schema}((?: \d+)+)$", output, re.MULTILINE)
                self.assertIsNotNone(row)
                counts = sorted(map(int, row[1].split()))
                n = len(counts)
                self.assertGreater(counts[0], 0)
                self.assertLessEqual(counts[-1], 248320)
                expected = f"HIST schema={schema} steps={n}"
                for limit in (2, 8, 32, 128, 256):
                    expected += f" <={limit}={sum(x <= limit for x in counts)}"
                expected += f" >256={sum(x > 256 for x in counts)}"
                for p in (50, 95):
                    expected += f" p{p}={counts[(n * p - 1) // 100]}"
                expected += f" min={counts[0]} max={counts[-1]}"
                self.assertIn(expected, output.splitlines())

    def test_cpu(self):
        self.check_cpu(build_and_run())

    def test_sanitizers(self):
        self.check_cpu(build_and_run(sanitize=True))

    @unittest.skipUnless(DEVICE, "SKIPPED GPU (set B70_TEST_SYCL_DEVICE to opt in)")
    def test_gpu(self):
        output = build_and_run(gpu=True)
        self.assertRegex(output, r"GPU comparisons=[1-9]\d* prod_comparisons=[1-9]\d* failures=0")
        cases = re.findall(r"^BENCH B=(\d+) TP=(\d+) N=(\d+) mode=(\w+)", output, re.MULTILINE)
        self.assertCountEqual(cases, [
            (str(b), str(tp), str(n), mode)
            for b in (1, 8) for tp in (1, 2, 4) for n in (0, 1, 2, 8, 32, 128, 256)
            for mode in ("greedy", "gumbel", "min_p_rep", "top_p", "top_k_p_min_rep_ban")
        ])


if __name__ == "__main__":
    unittest.main(verbosity=2)
