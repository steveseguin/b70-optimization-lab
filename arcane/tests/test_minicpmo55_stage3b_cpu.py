#!/usr/bin/env python3
"""Wave-75M3B host-only CPU unit tests (g++ / Python, zero SYCL/GPU device code).

Verifies:
  1. qwen35_dense_prefill_fast.hpp is env-free (ZERO getenv/env_flag/env_int/env_str/std::getenv calls)
     and guards device code behind B70_XE_LPG / B70_SHARED_HOST_ONLY.
  2. Compiles and runs a C++20 -DB70_SHARED_HOST_ONLY probe against
     b70::qwen35::dense_pf::{DensePrefillTeamPlan,RawTeamArgs,raw_team_ok,team_width,aligned_ptr}:
     valid Q4_K / Q6_K, 2-byte aligned odd Q6_K ptr, unaligned Q4_K, non-compact prefix,
     n%16 != 0, K%256 != 0, Mpad < M, null sx for Q4_K vs Q6_K, overflow width.
  3. Source-level contract checks on qwen35_graph.hpp (formatting-tolerant regexes):
     B70_QWEN35_DENSE_PF_TEAM (default 1), B70_QWEN35_DENSE_PF_1PLANE, Lossless forced false
     in dense_pf_1plane_active(), hc_key().quality_mode includes dense_pf_1plane_active(),
     and tp==1 & !verify_mode_on() & M>=32 team guard.
"""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ARCANE = Path(__file__).resolve().parents[1]
GRAPH_PATH = ARCANE / "src/models/qwen35_graph.hpp"
HEADER_PATH = ARCANE / "src/models/qwen35_dense_prefill_fast.hpp"
CXX = os.environ.get("CXX_HOST", "g++")


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def brace_body(text: str, pattern: str) -> str:
    m = re.search(pattern, text)
    if not m:
        raise AssertionError(f"declaration not found: {pattern}")
    open_pos = text.find("{", m.start())
    if open_pos < 0:
        raise AssertionError(f"opening brace not found after: {pattern}")
    depth = 0
    for i in range(open_pos, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[open_pos + 1:i]
    raise AssertionError(f"unbalanced braces for: {pattern}")


PROBE_SRC = r"""
#include "src/models/qwen35_dense_prefill_fast.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "probe line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

using bf_t = sycl::ext::oneapi::bfloat16;
using b70::qwen35::dense_pf::DensePrefillTeamPlan;
using b70::qwen35::dense_pf::RawTeamArgs;
using b70::qwen35::dense_pf::raw_team_ok;
using b70::qwen35::dense_pf::team_width;
using b70::qwen35::dense_pf::aligned_ptr;

int main() {
    const int kQ4 = int(b70::GGML_Q4_K);
    const int kQ6 = int(b70::GGML_Q6_K);
    const int kQ8 = int(b70::GGML_Q8_0);

    alignas(256) uint8_t wbuf[65536];
    alignas(256) uint8_t pbuf[65536];
    alignas(64) float y0[4096], y1[4096], y2[4096], y3[4096], sx[4096];

    DensePrefillTeamPlan plan;
    CHECK(plan.enabled == true && plan.one_plane == false && plan.min_m == 32);

    // Valid compact 2-matrix Q4_K base.
    RawTeamArgs a;
    a.w0 = wbuf; a.y0 = y0; a.n0 = 8192;
    a.w1 = wbuf; a.y1 = y1; a.n1 = 4096;
    a.K = 2048; a.M = 64; a.Mpad = 64;
    a.P = reinterpret_cast<bf_t*>(pbuf); a.sx = sx;

    CHECK(team_width(a) == 12288);
    CHECK(raw_team_ok(kQ4, a, false));
    CHECK(raw_team_ok(kQ4, a, true));
    CHECK(raw_team_ok(kQ4, a));

    // Valid 4-matrix compact prefix & team_width.
    RawTeamArgs a4 = a;
    a4.w2 = wbuf; a4.y2 = y2; a4.n2 = 32;
    a4.w3 = wbuf; a4.y3 = y3; a4.n3 = 32;
    CHECK(team_width(a4) == 12352);
    CHECK(raw_team_ok(kQ4, a4));

    // Valid Q6_K (null sx allowed).
    RawTeamArgs a6 = a;
    a6.sx = nullptr;
    CHECK(raw_team_ok(kQ6, a6, false));

    // Both Q4_K and Q6_K matrix bases require 4-byte alignment (odd 210 B Q6_K rows inside a matrix remain valid).
    const uint8_t* odd2 = wbuf + 2;
    CHECK(aligned_ptr(odd2, 2) && !aligned_ptr(odd2, 4));
    RawTeamArgs a6_odd = a6; a6_odd.w0 = odd2;
    CHECK(!raw_team_ok(kQ6, a6_odd));

    RawTeamArgs a_u4 = a; a_u4.w0 = wbuf + 2;
    CHECK(!raw_team_ok(kQ4, a_u4));
    a_u4.w0 = wbuf + 1;
    CHECK(!raw_team_ok(kQ4, a_u4));
    CHECK(aligned_ptr(wbuf, 64) && !aligned_ptr(wbuf + 4, 64));
    CHECK(!aligned_ptr(nullptr, 16));

    // Non-compact prefix: empty slot 0 with active slot 1, and hole at slot 1 with active slot 2.
    RawTeamArgs a_nc0 = a; a_nc0.w0 = nullptr; a_nc0.y0 = nullptr; a_nc0.n0 = 0;
    CHECK(!raw_team_ok(kQ4, a_nc0));
    RawTeamArgs a_nc1 = a4; a_nc1.w1 = nullptr; a_nc1.y1 = nullptr; a_nc1.n1 = 0;
    CHECK(!raw_team_ok(kQ4, a_nc1));
    RawTeamArgs a_part = a; a_part.w1 = nullptr;   // n1 != 0 but null weight
    CHECK(!raw_team_ok(kQ4, a_part));

    // n % 16 != 0, K % 256 != 0, Mpad < M.
    RawTeamArgs a_n = a; a_n.n0 = 8192 + 8;
    CHECK(!raw_team_ok(kQ4, a_n));
    RawTeamArgs a_k = a; a_k.K = 2048 + 32;
    CHECK(!raw_team_ok(kQ4, a_k));
    RawTeamArgs a_mp = a; a_mp.M = 64; a_mp.Mpad = 32;
    CHECK(!raw_team_ok(kQ4, a_mp));

    // Null sx: rejected for Q4_K (needs dmin sums), allowed for Q6_K.
    RawTeamArgs a_sx = a; a_sx.sx = nullptr;
    CHECK(!raw_team_ok(kQ4, a_sx));
    CHECK(raw_team_ok(kQ6, a_sx));

    // Overflow / excessive width: team_width sums in 64-bit without int overflow, raw_team_ok rejects.
    RawTeamArgs a_ov = a4; a_ov.n0 = 0x40000000; a_ov.n1 = 0x40000000;
    CHECK(team_width(a_ov) == int64_t(0x80000000LL) + a4.n2 + a4.n3);
    CHECK(!raw_team_ok(kQ4, a_ov));
    RawTeamArgs a_ov2 = a; a_ov2.n0 = 0x7ffffff0;
    CHECK(!raw_team_ok(kQ4, a_ov2));

    // Unsupported wtype and null P.
    CHECK(!raw_team_ok(kQ8, a));
    RawTeamArgs a_np = a; a_np.P = nullptr;
    CHECK(!raw_team_ok(kQ4, a_np));

    std::printf("dense_pf host probe OK\n");
    return 0;
}
"""


class Stage3BHostTests(unittest.TestCase):
    def test_header_env_free_and_guards(self):
        raw = HEADER_PATH.read_text(encoding="utf-8")
        code = strip_comments(raw)
        for pat in (r"\bgetenv\s*\(", r"\benv_flag\s*\(", r"\benv_int\s*\(",
                    r"\benv_str\s*\(", r"\bstd::getenv\s*\("):
            self.assertIsNone(re.search(pat, code), f"forbidden env call matching {pat} in {HEADER_PATH.name}")
        self.assertIn("B70_SHARED_HOST_ONLY", code)
        self.assertIn("B70_XE_LPG", code)
        self.assertRegex(code, r"namespace\s+b70::qwen35::dense_pf\s*\{")

    def test_host_cpp20_shared_host_only_probe(self):
        with tempfile.TemporaryDirectory(prefix="mco55_s3b_cpu_") as td:
            bin_path = Path(td) / "probe"
            cmd = [
                CXX, "-std=c++20", "-DB70_SHARED_HOST_ONLY", "-O2", "-Wall", "-Wextra",
                "-I", str(ARCANE), "-I", str(ARCANE / "include"),
                "-x", "c++", "-", "-o", str(bin_path),
            ]
            comp = subprocess.run(cmd, input=PROBE_SRC, text=True, capture_output=True, timeout=90)
            self.assertEqual(comp.returncode, 0, comp.stderr)
            proc = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=30, env={})
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_graph_env_switches_lossless_and_hc_key(self):
        code = strip_comments(GRAPH_PATH.read_text(encoding="utf-8"))
        self.assertRegex(code, r'env_flag\s*\(\s*"B70_QWEN35_DENSE_PF_TEAM"\s*,\s*(?:true|1)\s*\)')
        self.assertRegex(code, r'env_flag\s*\(\s*"B70_QWEN35_DENSE_PF_1PLANE"\s*,')
        self.assertIn("qwen35_dense_prefill_fast.hpp", code)

        one_plane_body = brace_body(
            code, r"dense_pf_1plane_active\s*\(\s*\)\s*(?:const\s*)?(?:noexcept\s*)?\{")
        self.assertRegex(one_plane_body, r"Lossless")
        self.assertRegex(one_plane_body, r"quality_mode")
        self.assertRegex(one_plane_body, r"1plane")

        hc_body = brace_body(code, r"\bhc_key\s*\(\s*\)\s*const\b")
        self.assertRegex(hc_body, r"quality_mode")
        self.assertRegex(hc_body, r"dense_pf_1plane_active\s*\(\s*\)")

    def test_graph_tp_verify_m_guards(self):
        code = strip_comments(GRAPH_PATH.read_text(encoding="utf-8"))
        # Guard must be present either directly in the function launching try_launch_raw_team
        # or in dense_pf_team_active() which that function checks before launching.
        m_call = re.search(r"\btry_launch_raw_team\s*\(", code)
        self.assertIsNotNone(m_call, "qwen35_graph.hpp must call try_launch_raw_team")
        pos = m_call.start()
        start = code.rfind("\n    bool ", 0, pos)
        self.assertGreaterEqual(start, 0, "enclosing launcher function not found")

        def block_after(from_idx: int) -> str:
            open_pos = code.find("{", from_idx)
            self.assertGreaterEqual(open_pos, 0)
            depth = 0
            for i in range(open_pos, len(code)):
                if code[i] == "{":
                    depth += 1
                elif code[i] == "}":
                    depth -= 1
                    if depth == 0:
                        return code[open_pos + 1:i]
            self.fail("unbalanced braces in graph header")

        launch_fn = block_after(start)
        self.assertIn("try_launch_raw_team", launch_fn)

        active_fn = ""
        m_active = re.search(r"dense_pf_team_active\s*\(\s*int\s+M\s*\)", code)
        if m_active:
            active_fn = block_after(m_active.end())

        combined = launch_fn + "\n" + active_fn
        self.assertRegex(combined, r"dense_pf_team_active\s*\(\s*M\s*\)|dense_pf_team_enabled")
        self.assertTrue(
            re.search(r"tp\s*==\s*1", combined) or re.search(r"tp\s*!=\s*1", combined),
            "team path must be restricted to tp==1",
        )
        self.assertRegex(combined, r"!\s*verify_mode_on\s*\(\s*\)|verify_mode_on\s*\(\s*\)\s*\)")
        self.assertTrue(
            re.search(r"\bM\s*>=\s*32\b", combined) or re.search(r"\bM\s*<\s*32\b", combined)
            or re.search(r"32\s*<=\s*M\b", combined),
            "team path must require M >= 32",
        )


if __name__ == "__main__":
    unittest.main()
