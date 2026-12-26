#!/usr/bin/env python3
"""Wave-21S Track A: DeepSeek-V4.1-Flash causal-cone prefill (B70_DSV41_CAUSAL_CONE_PREFILL), CPU only.

The W21S-CONE region of deepseek41_graph.hpp is compiled verbatim into the C++ oracle (-O2 and ASan+UBSan). Source
checks pin what the oracle models: the graph constants, the KV / indexer source lists, the cone guards and the
dsv41_prefill width contract, and the window staging rules of the MLA attention kernels. The two mla_moe_tu.cpp
syntax targets (Xe2 BMG and Xe-LPG) run when icpx is installed and print SKIPPED otherwise. No GPU work.
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
ARCANE = SOURCE.parents[1]
GRAPH = ARCANE / "src/models/deepseek41_graph.hpp"
MLA_TU = ARCANE / "src/models/mla_moe_tu.cpp"
ATTN = ARCANE / "include/kernels/attention"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
BEGIN, END = "// W21S-CONE-BEGIN", "// W21S-CONE-END"


def cone_region(text):
    begin, end = text.find(BEGIN), text.find(END)
    if begin < 0 or end < begin or text.count(BEGIN) != 1 or text.count(END) != 1:
        raise AssertionError("exactly one W21S-CONE region expected in deepseek41_graph.hpp")
    return text[begin:end + len(END)] + "\n"


def compiler_env(env):
    compiler = Path(ICPX).resolve().parents[1]
    libs = [str(compiler / "lib"), str(compiler.parents[1] / "umf/latest/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
    return env


class DeepSeek41Wave21SCausalConeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = GRAPH.read_text()

    def test_source_contract(self):
        g = self.graph
        for pattern in (r"kLayers = 40\b", r"kSwa = 128\b", r"kCandSource = 20;", r"kTapLayer0 = 37;"):
            self.assertRegex(g, pattern)
        self.assertIn('"attention.kv_source_layers") != std::vector<int64_t>{2, 8, 14, 20}', g)
        self.assertIn('"attention.indexer.source_layers") != std::vector<int64_t>{2, 8, 14, 20, 24, 28, 32, 36}', g)
        self.assertIn('env_flag("B70_DSV41_CAUSAL_CONE_PREFILL", true)', g)
        self.assertIn("if (verify || head_rows || tap_rows_ || !causal_cone_prefill_ || cone_width_ <= 0 || "
                      "M != cone_width_)", g)
        self.assertRegex(g, r"float\* direct_streams = nullptr;")
        self.assertRegex(g, r"const float\* const handed = std::exchange\(direct_streams, nullptr\);")
        self.assertRegex(g, r"for \(int il = 0; il < n_blocks; \+\+il\) \{\s*"
                            r"//[^\n]*\n\s*const bool allow_next_attn_fusion = !post_only_at_cut \|\| "
                            r"il \+ 1 < n_blocks;\s*attn_collapsed = run_block\(blocks\[size_t\(il\)\], "
                            r"M, pos0, attn_collapsed, allow_next_attn_fusion,\s*attn_mixed,\s*"
                            r"il \+ 1 < n_blocks \? blocks\[size_t\(il \+ 1\)\]\.owner : -1,\s*direct_streams\);")
        self.assertIn('env_flag("B70_DSV41_ROW_CONE_POST_ONLY", false)', g)
        self.assertIn("row_cone_post_only_, ep6_fast_ && !speed_mode_ && use_row_cone(),", g)
        self.assertIn("M, n_blocks, head_rows, tap_rows_, verify);", g)
        self.assertIn("const bool fuse_next_attn = allow_next_attn_fusion && hc_fuse_post_collapse_", g)
        self.assertEqual(g.count("cone_width_ = int(width);"), 1)
        self.assertIn("g.cone_width_ = 0;", g)
        self.assertIn("causal_cone_pf=%d", g)
        self.assertIn('env_flag("B70_DSV41_ROW_CONE_PREFILL", true)', g)
        self.assertIn("!causal_cone_prefill_ || !row_cone_prefill_ || balanced_mode_ || !row_invariant", g)
        self.assertIn("return ep6_fast_ || (offload_row_cone_ && cold_offload());", g)
        self.assertRegex(g, r"cone_ramp256_enabled\(\s*cone_ramp256_setting_, \(!ep6_fast_ && use_row_cone\(\)\) \|\| "
                            r"\(balanced_mode_ && bal_row_cone_ready\(\)\)\);")
        self.assertIn('env_flag("B70_DSV41_OFFLOAD_ROW_CONE", true)', g)
        self.assertIn("offload_active_ && !xeh_loaded_ && !xeh_observed_", g)
        self.assertRegex(g, r"bool cold_offload\(\) const noexcept \{\s+#if defined\(B70_DSV41_HAS_EXPERT_TIER\)"
                            r"\s+return [^;]+;\s*#else\s*return false;\s*#endif")
        self.assertIn("(n_ranks_ == 2 || n_ranks_ == 4)", g)
        self.assertIn("return row_cone_blocks(prefill_future_tokens_);", g)
        # Per-pass state the cone relies on being rebuilt every run_forward.
        self.assertRegex(g, r"k_sel\.fill\(0\);\s*last_k_blk = 0;\s*last_commit20 = \{\};")
        # Every window kernel stages prev = min(pos0, 127) ring rows, reads len = min(128, pos + 1) rows per query
        # and writes back the last min(M, 128) rows: the oracle's model.
        kernels = ("xe2_dsv41_attn.hpp", "xe2_dsv41_mla_dpas.hpp", "xe2_dsv41_mla_qtile.hpp",
                   "xe2_dsv41_lossless_mla_fast.hpp")
        for name in kernels:
            k = (ATTN / name).read_text()
            self.assertIn("const int prev = std::min(pos0, kSwa - 1);", k, name)
            self.assertIn("const int retained = std::min(M, kSwa);", k, name)
            self.assertTrue("sycl::min(kSwa, pos + 1)" in k or "(pos + 1 < kSwa) ? (pos + 1) : kSwa" in k, name)
        print("SOURCE_CONTRACT_OK", flush=True)

    def build_and_run(self, flags):
        with tempfile.TemporaryDirectory(prefix="dsv41-w21s-cone-", dir=os.environ.get("TMPDIR")) as tmp:
            region = Path(tmp) / "cone_region.inc"
            region.write_text(cone_region(self.graph))
            binary = Path(tmp) / SOURCE.stem
            subprocess.run(["g++", "-std=c++20", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", *flags,
                            f'-DW21S_CONE_REGION="{region}"', str(SOURCE), "-o", str(binary)], check=True)
            out = subprocess.run([str(binary)], check=True, capture_output=True, text=True, timeout=1800).stdout
        print(out, end="", flush=True)
        self.assertRegex(out, r"CPU checks=\d+ failures=0")
        self.assertIn("ROW_CONE_POST_ONLY_GATE checks=640", out)
        self.assertIn("ALL PASS", out)
        return out

    def test_cold_row_policy(self):
        """Run the graph's three selectors with and without the Linux offload backend."""
        start = self.graph.index("    bool cold_offload() const noexcept")
        end = self.graph.index("    // Blocks this pass runs:", start)
        ready = self.graph.index("    bool bal_row_cone_ready() const noexcept", end)
        ready_end = self.graph.index("    // Serial parity probe.", ready)
        code = """
#include "deepseek41_speed_cone.hpp"
#include <cassert>
using namespace b70;
struct Policy {
    bool offload_active_, xeh_loaded_, xeh_observed_, ep6_fast_, causal_cone_prefill_,
         row_cone_prefill_, balanced_mode_, row_invariant, offload_row_cone_, bal_row_cone_;
    int n_ranks_, cone_ramp256_setting_;
""" + self.graph[start:end] + self.graph[ready:ready_end] + """
};
int main() {
    for (int n = 1; n <= 8; ++n) {
        for (int i = 0; i < 1024; ++i) {
            auto bit = [i](int b) { return (i & (1 << b)) != 0; };
            Policy p{bit(0), bit(1), bit(2), bit(3), bit(4), bit(5), bit(6), bit(7), bit(8), bit(9), n, -1};
            bool cold = false;
#ifdef B70_DSV41_HAS_EXPERT_TIER
            cold = (n == 2 || n == 4) && p.offload_active_ && !p.xeh_loaded_ && !p.xeh_observed_;
#endif
            const bool allowed = p.row_invariant && !p.balanced_mode_ && p.causal_cone_prefill_ && p.row_cone_prefill_;
            const bool row = allowed && (p.ep6_fast_ || (cold && p.offload_row_cone_));
            assert(p.cold_offload() == cold && p.use_row_cone() == row);
            const bool bal = p.balanced_mode_ && p.bal_row_cone_ && p.causal_cone_prefill_ && p.row_cone_prefill_ &&
                             (!p.offload_active_ || (cold && p.offload_row_cone_));
            assert((p.balanced_mode_ && p.bal_row_cone_ready()) == bal && !(row && bal));
            assert(p.use_cone_ramp256() == ((!row || p.ep6_fast_) && !bal));
            for (int override_value : {0, 1}) {
                p.cone_ramp256_setting_ = override_value;
                assert(p.use_cone_ramp256() == (override_value != 0));
            }
        }
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "policy"
            for flags in ([], ["-DB70_DSV41_HAS_EXPERT_TIER=1"]):
                subprocess.run(["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *flags,
                                "-I", ARCANE / "include/runtime", "-x", "c++", "-", "-o", binary],
                               input=code, text=True, check=True, timeout=60)
                subprocess.run([binary], check=True, timeout=30)

    def test_optimized(self):
        out = self.build_and_run(["-O2"])
        rows = re.findall(r"^ORACLE policy=(\S+)\s+ffn=(\S+)\s+scenarios=(\d+) mismatches=(\d+)$", out, re.M)
        got = {(p, f): (int(n), int(m)) for p, f, n, m in rows}
        for key in (("cone", "independent"), ("cone", "coupled"), ("overrun", "independent"),
                    ("overrun", "coupled"), ("row_cone", "independent")):
            self.assertGreater(got[key][0], 0, key)
            self.assertEqual(got[key][1], 0, key)
        self.assertGreater(got[("row_cone", "coupled")][1], 0)
        self.assertGreater(got[("row_cone+1", "independent")][1], 0)
        self.assertGreater(got[("cone-1", "coupled")][1], 0)

    def test_address_undefined(self):
        self.build_and_run(["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                            "-fno-sanitize-recover=undefined"])

    def syntax(self, target, define=None):
        if not Path(ICPX).exists():
            print(f"SKIPPED icpx syntax {target}: icpx not found", flush=True)
            self.skipTest("icpx not found")
        with tempfile.TemporaryDirectory(prefix="dsv41-w21s-syntax-", dir=os.environ.get("TMPDIR")) as directory:
            cmd = [ICPX, "-fsycl", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter",
                   "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off", *include_flags(), "-O2",
                   "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt", f"-I{MLA_TU.parent}",
                   f"-fsycl-targets={target}", "-fsyntax-only"]
            if define:
                cmd.append(define)
            cmd.append(str(MLA_TU))
            subprocess.run(cmd, cwd=directory, env=compiler_env(dict(os.environ, TMPDIR=directory)), check=True,
                           timeout=1800)

    def test_syntax_xe2(self):
        self.syntax("intel_gpu_bmg_g31")
        print("XE2_SYNTAX_OK source=mla_moe_tu.cpp", flush=True)

    def test_syntax_xe_lpg(self):
        self.syntax("intel_gpu_lnl_m", "-DB70_XE_LPG=1")
        print("XELPG_SYNTAX_OK source=mla_moe_tu.cpp define=B70_XE_LPG=1", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
