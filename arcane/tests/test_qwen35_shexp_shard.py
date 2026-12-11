#!/usr/bin/env python3
"""CPU gates for Qwen35 shared-expert ownership, scratch, and FFN arithmetic."""

import math
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_wave15i_ple_fuse_mrope_mtp import method


GRAPH = Path(__file__).resolve().parents[1] / "src/models/qwen35_graph.hpp"
FLOAT = struct.Struct("=f")


def f32(value):
    return FLOAT.unpack(FLOAT.pack(value))[0]


def dot(weights, inputs):
    acc = 0.0
    for w, x in zip(weights, inputs, strict=True):
        acc = f32(acc + f32(w * x))
    return acc


def project(weights, inputs):
    return [dot(w, x) for x in inputs for w in weights]


def swiglu(gates, ups, tokens, width):
    result = []
    for m in range(tokens):
        for i in range(width):
            if ups is None:  # fused_gate_up: each token has one [gate; up] row
                base = m * 2 * width + i
                g, u = gates[base], gates[base + width]
            else:
                base = m * width + i
                g, u = gates[base], ups[base]
            silu = f32(g / f32(1.0 + f32(math.exp(-g))))
            result.append(f32(silu * u))
    return result


class Qwen35SharedExpert(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Compile the graph's actual ownership helpers and d_gate sizing expression.
        graph = GRAPH.read_text()
        scratch = re.search(r"\bgate_ff\s*=\s*(std::max\([^;]+\));", graph).group(1)
        driver = "\n".join([
            "#include <algorithm>\n#include <cstdlib>\n#include <iostream>",
            method(graph, "static int shared_expert_ways("),
            method(graph, "static int shared_expert_index("),
            """
            int main(int, char** argv) {
                const int tp = std::atoi(argv[1]), sff_full = std::atoi(argv[2]);
                const int ways = shared_expert_ways(tp, sff_full, std::atoi(argv[3]), std::atoi(argv[4]));
                const int ff_local = std::atoi(argv[5]), shexp_ff_loc_max = sff_full / ways;
                const int scratch_ff = std::max(ff_local, shexp_ff_loc_max);
                const bool any_fused_gu = std::atoi(argv[6]), any_fused_shexp_gu = std::atoi(argv[7]);
                const int gate_ff = """ + scratch + """;
                std::cout << ways << ' ' << gate_ff;
                for (int r = 0; r < tp; ++r) std::cout << ' ' << shared_expert_index(r, tp, ways);
            }
            """,
        ])
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.probe = Path(tmp.name) / "probe"
        subprocess.run(["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fno-fast-math",
                        "-ffp-contract=off", "-x", "c++", "-", "-o", cls.probe],
                       input=driver, text=True, check=True)

    def plan(self, tp, block, *, width=512, shard=True, dense=512, fuse_dense=False, fuse_shared=True):
        args = (tp, width, block, int(shard), dense, int(fuse_dense), int(fuse_shared))
        output = subprocess.check_output([self.probe, *map(str, args)], text=True)
        ways, gate_ff, *indices = map(int, output.split())
        return ways, gate_ff, indices

    def test_owner_indices_and_scratch(self):
        for tp, block, expected in [
            (1, 256, [0]), (2, 256, [0, 1]), (4, 256, [0, -1, 1, -1]),  # Q4_K
            (1, 32, [0]), (2, 32, [0, 1]), (4, 32, [0, 1, 2, 3]),        # Q8_0
        ]:
            with self.subTest(tp=tp, block=block):
                ways, gate_ff, indices = self.plan(tp, block, dense=512 // tp)
                self.assertEqual(indices, expected)
                self.assertEqual(ways, sum(i >= 0 for i in expected))
                self.assertGreaterEqual(gate_ff, 2 * (512 // ways))
        self.assertEqual(self.plan(4, 256, shard=False), (1, 1024, [0, -1, -1, -1]))
        self.assertEqual(self.plan(4, 256, width=768)[::2], (1, [0, -1, -1, -1]))
        self.assertGreaterEqual(self.plan(4, 32, dense=896, fuse_dense=True)[1], 1792)
        self.assertGreaterEqual(self.plan(2, 256, dense=768, fuse_shared=False)[1], 768)

    def test_stacked_activation_and_gated_down_sum(self):
        tokens, embd, width = 3, 8, 512
        rng = random.Random(1635)

        def matrix(rows, cols):
            return [[f32(rng.uniform(-0.5, 0.5)) for _ in range(cols)] for _ in range(rows)]

        x = matrix(tokens, embd)
        gate, up, down = matrix(width, embd), matrix(width, embd), matrix(embd, width)
        gate_inp = matrix(1, embd)[0]
        split = swiglu(project(gate, x), project(up, x), tokens, width)
        routed = [matrix(tokens, embd) for _ in range(2)]
        partials = []
        for tp in (1, 2):
            ways, _, indices = self.plan(tp, 256)
            n = width // ways
            for r, idx in enumerate(indices):
                start = idx * n
                rows = slice(start, start + n)
                stacked = project(gate[rows] + up[rows], x)
                act = swiglu(stacked, None, tokens, n)
                for m in range(tokens):
                    local = act[m * n:(m + 1) * n]
                    ref = split[m * width + start:m * width + start + n]
                    self.assertEqual(struct.pack(f"={n}f", *local), struct.pack(f"={n}f", *ref))
                if tp == 2:
                    part = []
                    for m, xm in enumerate(x):
                        sig = f32(1 / f32(1 + f32(math.exp(-dot(gate_inp, xm)))))
                        local = act[m * n:(m + 1) * n]
                        for e in range(embd):
                            part.append(f32(routed[r][m][e] + f32(sig * dot(down[e][rows], local))))
                    partials.append(part)

        for m, xm in enumerate(x):
            sig = 1 / (1 + math.exp(-math.fsum(w * v for w, v in zip(gate_inp, xm))))
            full = split[m * width:(m + 1) * width]
            for e in range(embd):
                ref = routed[0][m][e] + routed[1][m][e] + sig * math.fsum(w * v for w, v in zip(down[e], full))
                i = m * embd + e
                reduced = f32(partials[0][i] + partials[1][i])
                self.assertTrue(math.isclose(reduced, ref, rel_tol=2e-6, abs_tol=5e-7),
                                f"token {m}, output {e}: {reduced} vs {ref}")


if __name__ == "__main__":
    unittest.main()
