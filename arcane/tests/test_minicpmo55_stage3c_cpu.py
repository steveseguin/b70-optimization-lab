#!/usr/bin/env python3
"""Wave-75M3C host-only CPU unit tests (g++ / Python, zero SYCL/GPU device code).

Verifies:
  1. qwen35_dense_prefill_fast.hpp stays env-free (ZERO getenv/env_flag/env_int/env_str/std::getenv calls)
     and guards device code behind B70_XE_LPG / B70_SHARED_HOST_ONLY.
  2. Compiles and runs a C++20 -DB70_SHARED_HOST_ONLY probe against
     b70::qwen35::dense_pf::{team_type, raw_weight_alignment, raw_row_bytes, RawTeamArgs, raw_team_ok, team_width}:
     GGML_Q6_K_P team_type / 64B alignment / 1680 B row bytes at K=2048; 64B vs 32/16/4/2B-aligned
     weight pointers in every slot; sx == nullptr accepted for Q6_K_P for both one_plane=false/true;
     N < 16, N % 16 != 0, K < 256, K % 256 != 0 rejected; overflow / excessive shapes rejected;
     compact prefix enforcement (n1 == 0 with n2 != 0 etc.); valid 2- and 4-matrix compact prefixes.
  3. Source-level contract checks on qwen35_graph.hpp (formatting-tolerant):
     B70_QWEN35_DENSE_PF_Q6KP default true (1); launch_dense_pf_team admits GGML_Q6_K_P only when
     Q6_K_P team path is enabled/active (dense_pf_q6kp_enabled or dense_pf_q6kp_active());
     GDN prefill {qkv} team fallback runs AFTER {z, alpha, beta} team succeeds, reusing DensePfSplit
     without an intervening clear(), before the non-team wqkv fallback;
     Lossless forces dense_pf_1plane_active() false; hc_key() distinguishes dense_pf_q6kp_active()
     when dense_pf_1plane_active() is true.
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


def matching_brace(text: str, open_pos: int) -> int:
    if open_pos < 0 or text[open_pos] != "{":
        raise AssertionError("open_pos does not point at '{'")
    depth = 0
    for i in range(open_pos, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    raise AssertionError("unbalanced braces")


def brace_body(text: str, pattern: str) -> str:
    m = re.search(pattern, text)
    if not m:
        raise AssertionError(f"declaration not found: {pattern}")
    open_pos = text.find("{", m.start())
    if open_pos < 0:
        raise AssertionError(f"opening brace not found after: {pattern}")
    close_pos = matching_brace(text, open_pos)
    return text[open_pos + 1:close_pos]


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
using b70::qwen35::dense_pf::team_type;
using b70::qwen35::dense_pf::raw_weight_alignment;
using b70::qwen35::dense_pf::raw_row_bytes;
using b70::qwen35::dense_pf::aligned_ptr;

int main() {
    const int kQ4 = int(b70::GGML_Q4_K);
    const int kQ6 = int(b70::GGML_Q6_K);
    const int kQ6KP = int(b70::GGML_Q6_K_P);
    const int kQ8 = int(b70::GGML_Q8_0);

    // Type identity, alignment and row-byte contracts.
    CHECK(team_type(kQ6KP));
    CHECK(team_type(kQ4) && team_type(kQ6));
    CHECK(!team_type(kQ8) && !team_type(-1));
    CHECK(raw_weight_alignment(kQ6KP) == 64u);
    CHECK(raw_row_bytes(kQ6KP, 2048) == 1680);   // 8 blocks * 210 B
    CHECK(raw_row_bytes(kQ6KP, 256) == 210);
    CHECK(raw_row_bytes(kQ6KP, 4096) == 3360);

    alignas(64) uint8_t wbuf[131072];
    alignas(64) uint8_t pbuf[131072];
    alignas(64) float y0[8192], y1[8192], y2[8192], y3[8192], sx[8192];
    CHECK(reinterpret_cast<uintptr_t>(wbuf) % 64 == 0);
    CHECK(reinterpret_cast<uintptr_t>(pbuf) % 64 == 0);

    RawTeamArgs base;
    base.w0 = wbuf; base.y0 = y0; base.n0 = 8192;
    base.K = 2048; base.M = 64; base.Mpad = 64;
    base.P = reinterpret_cast<bf_t*>(pbuf);
    base.sx = nullptr;
    base.add_to_y = false;

    for (int op = 0; op < 2; ++op) {
        const bool one_plane = (op == 1);
        CHECK(raw_team_ok(kQ6KP, base, one_plane));   // sx == nullptr accepted

        // Additional positive boundary shapes (K=256/512/768, N=16, 16+16 pair, ragged M=33/257).
        for (int k : {256, 512, 768}) {
            RawTeamArgs ks = base; ks.K = k; ks.n0 = 16;
            CHECK(raw_team_ok(kQ6KP, ks, one_plane));
        }
        {
            RawTeamArgs p16 = base; p16.K = 512; p16.n0 = 16;
            p16.w1 = wbuf + 64; p16.y1 = y1; p16.n1 = 16;
            CHECK(raw_team_ok(kQ6KP, p16, one_plane));
        }
        for (std::pair<int, int> mp : {std::pair{33, 48}, std::pair{257, 272}}) {
            RawTeamArgs rm = base; rm.M = mp.first; rm.Mpad = mp.second;
            CHECK(raw_team_ok(kQ6KP, rm, one_plane));
        }

        DensePrefillTeamPlan plan;
        plan.one_plane = one_plane;
        CHECK(raw_team_ok(kQ6KP, base, plan));
        plan.enabled = false;
        CHECK(!raw_team_ok(kQ6KP, base, plan));
        plan.enabled = true;

        RawTeamArgs with_sx = base; with_sx.sx = sx;
        CHECK(raw_team_ok(kQ6KP, with_sx, one_plane));
        RawTeamArgs add_y = base; add_y.add_to_y = true;
        CHECK(raw_team_ok(kQ6KP, add_y, one_plane));

        // Weight base alignment: 64B passes, 32B/16B/4B/2B/1B rejected.
        RawTeamArgs t = base;
        t.w0 = wbuf + 64;
        CHECK(raw_team_ok(kQ6KP, t, one_plane));
        const uintptr_t bad_off[] = {32u, 16u, 4u, 2u, 1u};
        for (uintptr_t off : bad_off) {
            t = base; t.w0 = wbuf + off;
            CHECK(!raw_team_ok(kQ6KP, t, one_plane));
        }

        // N < 16 and N % 16 != 0.
        t = base; t.n0 = 8;
        CHECK(!raw_team_ok(kQ6KP, t, one_plane));
        t = base; t.n0 = 0;   // slot 0 must be a non-empty matrix
        CHECK(!raw_team_ok(kQ6KP, t, one_plane));
        t = base; t.n0 = 8192 + 8;
        CHECK(!raw_team_ok(kQ6KP, t, one_plane));
        t = base; t.n0 = 24;
        CHECK(!raw_team_ok(kQ6KP, t, one_plane));

        // K < 256 and K % 256 != 0.
        t = base; t.K = 128;
        CHECK(!raw_team_ok(kQ6KP, t, one_plane));
        t = base; t.K = 255;
        CHECK(!raw_team_ok(kQ6KP, t, one_plane));
        t = base; t.K = 0;
        CHECK(!raw_team_ok(kQ6KP, t, one_plane));
        t = base; t.K = 2048 + 64;
        CHECK(!raw_team_ok(kQ6KP, t, one_plane));
        t = base; t.K = 257;
        CHECK(!raw_team_ok(kQ6KP, t, one_plane));

        // Overflow / excessive shapes: N * nb * 210 overflow surface, width overflow, pitch limits.
        t = base; t.n0 = 0x7ffffff0;
        CHECK(!raw_team_ok(kQ6KP, t, one_plane));
        t = base; t.n0 = 0x40000000;
        CHECK(!raw_team_ok(kQ6KP, t, one_plane));
        t = base; t.K = (1 << 23) + 256;   // K > kMaxSurfaceBytes / 2
        CHECK(!raw_team_ok(kQ6KP, t, one_plane));
        t = base; t.K = 1 << 30;
        CHECK(!raw_team_ok(kQ6KP, t, one_plane));
        t = base; t.Mpad = (1 << 24) + 16;
        CHECK(!raw_team_ok(kQ6KP, t, one_plane));
        t = base; t.M = 64; t.Mpad = 32;   // Mpad < M
        CHECK(!raw_team_ok(kQ6KP, t, one_plane));
        t = base; t.Mpad = 65;             // Mpad % 16 != 0
        CHECK(!raw_team_ok(kQ6KP, t, one_plane));

        // Mpad * K overflow guard (planes*2 multiplier) and P alignment.
        t = base; t.P = nullptr;
        CHECK(!raw_team_ok(kQ6KP, t, one_plane));
        t = base; t.P = reinterpret_cast<bf_t*>(pbuf + 2);
        CHECK(!raw_team_ok(kQ6KP, t, one_plane));

        // y must be 64B-aligned.
        t = base; t.y0 = y0 + 1;
        CHECK(!raw_team_ok(kQ6KP, t, one_plane));

        // Compact prefix enforcement.
        RawTeamArgs nc = base;
        nc.w1 = wbuf; nc.y1 = y1; nc.n1 = 0;
        nc.w2 = wbuf; nc.y2 = y2; nc.n2 = 256;   // n1 == 0 with n2 != 0
        CHECK(!raw_team_ok(kQ6KP, nc, one_plane));

        nc = base;
        nc.n0 = 0; nc.w0 = nullptr; nc.y0 = nullptr;
        nc.w1 = wbuf; nc.y1 = y1; nc.n1 = 512;   // hole at slot 0
        CHECK(!raw_team_ok(kQ6KP, nc, one_plane));

        nc = base;
        nc.w1 = wbuf; nc.y1 = y1; nc.n1 = 512;
        nc.w2 = wbuf; nc.y2 = y2; nc.n2 = 0;
        nc.w3 = wbuf; nc.y3 = y3; nc.n3 = 128;   // n2 == 0 with n3 != 0
        CHECK(!raw_team_ok(kQ6KP, nc, one_plane));

        // Valid compact prefixes: 2-matrix pair and 4-matrix team, plus per-slot alignment checks.
        RawTeamArgs pair = base;
        pair.w1 = wbuf; pair.y1 = y1; pair.n1 = 256;
        pair.n0 = 512;
        CHECK(team_width(pair) == 768);
        CHECK(raw_team_ok(kQ6KP, pair, one_plane));
        pair.w1 = wbuf + 32;
        CHECK(!raw_team_ok(kQ6KP, pair, one_plane));
        pair.w1 = wbuf + 64;
        CHECK(raw_team_ok(kQ6KP, pair, one_plane));

        RawTeamArgs a4 = pair;
        a4.w2 = wbuf; a4.y2 = y2; a4.n2 = 128;
        a4.w3 = wbuf; a4.y3 = y3; a4.n3 = 64;
        CHECK(team_width(a4) == 960);
        CHECK(raw_team_ok(kQ6KP, a4, one_plane));
        a4.w2 = wbuf + 32;
        CHECK(!raw_team_ok(kQ6KP, a4, one_plane));
        a4.w2 = wbuf;
        a4.w3 = wbuf + 16;
        CHECK(!raw_team_ok(kQ6KP, a4, one_plane));

        // Overflowing sum of n0..n3 must be evaluated in 64-bit and rejected.
        RawTeamArgs wov = a4;
        wov.n0 = 0x40000000; wov.n1 = 0x40000000; wov.n2 = 0; wov.n3 = 0;
        CHECK(team_width(wov) == int64_t(0x80000000LL));
        CHECK(!raw_team_ok(kQ6KP, wov, one_plane));

        // Q4_K / Q6_K behavior unchanged by Q6_K_P's 64B rule (still 4B-aligned).
        RawTeamArgs a4k = base; a4k.sx = sx;
        a4k.w0 = wbuf + 4;
        CHECK(raw_team_ok(kQ4, a4k, one_plane));
        a4k.sx = nullptr;
        CHECK(raw_team_ok(kQ6, a4k, one_plane));
    }

    std::printf("dense_pf Q6_K_P host probe OK\n");
    return 0;
}
"""


class Stage3CHostTests(unittest.TestCase):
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
        with tempfile.TemporaryDirectory(prefix="mco55_s3c_cpu_") as td:
            bin_path = Path(td) / "probe"
            cmd = [
                CXX, "-std=c++20", "-DB70_SHARED_HOST_ONLY", "-O2", "-Wall", "-Wextra",
                "-I", str(ARCANE / "include"),
                "-I", str(ARCANE / "include/loaders"),
                "-I", str(ARCANE / "include/runtime"),
                "-I", str(ARCANE),
                "-x", "c++", "-", "-o", str(bin_path),
            ]
            comp = subprocess.run(cmd, input=PROBE_SRC, text=True, capture_output=True, timeout=90)
            self.assertEqual(comp.returncode, 0, comp.stderr)
            proc = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=30, env={})
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_graph_q6kp_env_switch_default_true(self):
        code = strip_comments(GRAPH_PATH.read_text(encoding="utf-8"))
        self.assertRegex(
            code,
            r'env_flag\s*\(\s*"B70_QWEN35_DENSE_PF_Q6KP"\s*,\s*(?:true|1)\s*\)',
            "B70_QWEN35_DENSE_PF_Q6KP must be an env_flag defaulting to true (1)",
        )
        self.assertIn("qwen35_dense_prefill_fast.hpp", code)

    def test_launch_dense_pf_team_accepts_q6kp_only_when_enabled(self):
        code = strip_comments(GRAPH_PATH.read_text(encoding="utf-8"))
        body = brace_body(code, r"\blaunch_dense_pf_team\s*\(")
        self.assertIn("GGML_Q6_K_P", body, "launch_dense_pf_team must mention GGML_Q6_K_P")

        # Find guard statements returning false that mention GGML_Q6_K_P; Q6_K_P must be gated
        # by dense_pf_q6kp_enabled / dense_pf_q6kp_active() rather than allowed unconditionally.
        guards = re.findall(r"if\s*\(([^;{}]*)\)\s*return\s+false\s*;", body, flags=re.S)
        q6kp_guards = [g for g in guards if "GGML_Q6_K_P" in g]
        self.assertTrue(q6kp_guards, "expected a type guard referencing GGML_Q6_K_P in launch_dense_pf_team")
        gated = [
            g for g in q6kp_guards
            if re.search(r"dense_pf_q6kp(?:_enabled|_active)", g)
            and re.search(r"GGML_Q6_K_P\s*&&\s*dense_pf_q6kp", g)
        ]
        self.assertTrue(
            gated,
            f"GGML_Q6_K_P must be accepted only under dense_pf_q6kp gate; guards seen: {q6kp_guards}",
        )
        # No guard may unconditionally reject Q6_K_P together with allowed types without a q6kp switch.
        for g in q6kp_guards:
            self.assertIn("dense_pf_q6kp", g, f"Q6_K_P guard lacks q6kp env gate: {g}")

    def test_gdn_prefill_fallback_tries_qkv_team_after_zab(self):
        code = strip_comments(GRAPH_PATH.read_text(encoding="utf-8"))
        m_zab = re.search(
            r"launch_dense_pf_team\s*\(\s*q\s*,\s*split\s*,\s*\{\s*z\s*,\s*alpha\s*,\s*beta\s*\}",
            code,
        )
        self.assertIsNotNone(m_zab, "GDN {z, alpha, beta} team fallback call not found")

        # The {z, alpha, beta} fallback must itself sit inside an if (...) { ... } condition block.
        if_matches = [im for im in re.finditer(r"\bif\s*\(", code[:m_zab.start()])]
        enclosing_if = None
        for im in reversed(if_matches[-12:]):
            open_paren = code.find("(", im.start())
            # Find matching ')' for this if's condition.
            depth = 0
            close_paren = -1
            for i in range(open_paren, min(len(code), m_zab.end() + 800)):
                if code[i] == "(":
                    depth += 1
                elif code[i] == ")":
                    depth -= 1
                    if depth == 0:
                        close_paren = i
                        break
            if close_paren < 0:
                continue
            open_brace = code.find("{", close_paren)
            if open_brace < 0:
                continue
            close_brace = matching_brace(code, open_brace)
            if open_paren < m_zab.start() and m_zab.end() < close_paren and close_brace > m_zab.end():
                enclosing_if = (im.start(), close_paren, open_brace, close_brace)
                break
        self.assertIsNotNone(enclosing_if, "{z, alpha, beta} team call must be guarded by an if (...) condition")
        cond_text = code[enclosing_if[0]:enclosing_if[1] + 1]
        block_body = code[enclosing_if[2]:enclosing_if[3]]
        self.assertIn("launch_dense_pf_team", cond_text, "{z, alpha, beta} team call must be the success condition")

        # Inside that success block: a {qkv} team launch gated on GGML_Q6_K_P reusing `split`,
        # followed by exactly one conditional launch_prism_gemm fallback for wqkv, and then split.clear().
        m_qkv = re.search(
            r"if\s*\(\s*!\s*\(\s*lw\.wqkv\.type\s*==\s*GGML_Q6_K_P\s*&&\s*"
            r"launch_dense_pf_team\s*\(\s*q\s*,\s*split\s*,\s*\{\s*qkv\s*\}\s*,[^)]*\)\s*\)\s*\)",
            block_body,
            flags=re.S,
        )
        self.assertIsNotNone(
            m_qkv,
            "success block of {z, alpha, beta} must gate {qkv} team retry on lw.wqkv.type == GGML_Q6_K_P",
        )
        self.assertNotIn(
            "split.clear()", block_body[:m_qkv.start()],
            "DensePfSplit must be reused between {z, alpha, beta} and {qkv} without clear()",
        )
        fbs = list(re.finditer(r"\blaunch_prism_gemm\s*\([^;]*\blw\.wqkv\b[^;]*;", block_body))
        self.assertEqual(len(fbs), 1, f"expected exactly one conditional wqkv fallback, found {len(fbs)}")
        self.assertEqual(
            block_body[m_qkv.end():fbs[0].start()].strip(), "",
            "wqkv fallback must be the immediate body of the negated {qkv} team condition",
        )
        self.assertIn(
            "split.clear()", code[enclosing_if[3]:enclosing_if[3] + 120],
            "DensePfSplit must be cleared right after the {z, alpha, beta} + {qkv} block",
        )

    def test_lossless_forces_1plane_false_and_hc_key_distinguishes_q6kp(self):
        code = strip_comments(GRAPH_PATH.read_text(encoding="utf-8"))
        one_plane_body = brace_body(
            code, r"dense_pf_1plane_active\s*\(\s*\)\s*(?:const\s*)?(?:noexcept\s*)?\{")
        self.assertRegex(
            one_plane_body,
            r"return\s+dense_pf_team_enabled\s*&&\s*dense_pf_1plane_enabled\s*&&\s*"
            r"quality_mode\s*!=\s*QualityMode::Lossless\s*;",
            "dense_pf_1plane_active() must strictly exclude QualityMode::Lossless",
        )
        q6kp_body = brace_body(
            code, r"dense_pf_q6kp_active\s*\(\s*\)\s*(?:const\s*)?(?:noexcept\s*)?\{")
        self.assertRegex(
            q6kp_body,
            r"return\s+dense_pf_team_enabled\s*&&\s*dense_pf_q6kp_enabled\s*;",
            "dense_pf_q6kp_active() must require both dense_pf_team_enabled and dense_pf_q6kp_enabled",
        )

        hc_body = brace_body(code, r"\bhc_key\s*\(\s*\)\s*const\b")
        self.assertRegex(
            hc_body,
            r"if\s*\(\s*dense_pf_1plane_active\s*\(\s*\)\s*&&\s*dense_pf_q6kp_active\s*\(\s*\)\s*\)\s*"
            r"key\.quality_mode\s*\|=\s*4\s*;",
            "hc_key() must set distinct bit 4 strictly when both 1P and Q6_K_P are active",
        )


if __name__ == "__main__":
    unittest.main()
