#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""Unit and live-smoke tests for Wave-73D1-B (IKC Phase 2D Part 1) tooling.

CPU-only: no GPU access, no compiler invocations, no model servers.
Covers Astra xhigh findings P1-1..P1-10 and P2-1..P2-4:
- Unmeasured arithmetic oracles fail conformance=True / check --static with
  'unmeasured registered oracle' while non-conformance g0-validate passes 7/7.
- Literal reference_impl_bindings symbols for all 16 new oracles.
- Header-verified MoE/attention types, layouts and activation dtypes, and
  per-path scratch accounting.
- Scanner reachability gate, namespace/alias qualified matching, C++14 digit
  separator + raw string lexing, and plain UTF-8 path outputs under results/.
- Exact share formulas, fail-closed bucket/G2 credit, GraphProf cand_prof1
  validation, ledger separation, provenance preservation, and drift-proof
  in-memory regeneration of both checked-in result JSONs.
"""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
REG_DIR = ROOT / "arcane/include/kernels/registry"
GATE = ROOT / "arcane/tests/arcane_kernel_gate.py"
UNMEASURED = "declared_limit_unmeasured"
CONFORMANCE_MSG = "unmeasured registered oracle"

NEW_16_ORACLE_IDS = frozenset({
    "q8_0_planar_v0_gguf_bytes_identity",
    "q8_planar_gemm_fp16_dpas_v0",
    "xe2_dense_kquant_iq4xs_dpas_m8",
    "xe2_iq12_moe_dpas_m8",
    "xe2_iq3_moe_dpas_m8",
    "xe2_kquant_moe_dpas_m8",
    "xe2_gguf_moe_fast",
    "xe2_df2_attn",
    "xe2_gqa_splitk",
    "xe2_fa2_esimd",
    "xe2_gqa_fa_xmx_ext",
    "xe2_qsa_score_fast",
    "xe2_qsa_sparse_fast",
    "xe2_gdn_xmx",
    "xe2_ops_shared_attn_ssm_slice",
    "xe2_gemv_shared_proj_slice",
})
ARITHMETIC_15_IDS = NEW_16_ORACLE_IDS - {"q8_0_planar_v0_gguf_bytes_identity"}
BOUNDS_KEYS = ("rel_l2", "max_abs", "rel_l2_bound", "max_abs_bound", "error_bound")


def _load_module(name, rel_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


scanner = _load_module("ikc_scan_direct_consumers", "tools/ikc/bindings/scan_direct_consumers.py")
ledgers_mod = _load_module("ikc_build_phase2_ledgers", "tools/ikc/bindings/build_phase2_ledgers.py")
sys.path.insert(0, str(ROOT / "tools"))
from ikc import cli, lint_core  # noqa: E402

contracts = cli.profile("intel-xe").contracts


def _strip_cpp_for_symbol_test(text: str) -> str:
    """Independent comment/string/preprocessor stripper for symbol checks."""
    out = []
    i, n = 0, len(text)
    while i < n:
        if text.startswith("//", i):
            j = text.find("\n", i + 2)
            j = n if j == -1 else j
            out.append(" " * (j - i))
            i = j
            continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j == -1 else j + 2
            out.append("".join(c if c == "\n" else " " for c in text[i:j]))
            i = j
            continue
        m = re.match(r'(?:u8|u|U|L)?R"([^\s()\\]{0,16})\(', text[i:]) if text[i] in "uULR" else None
        if m:
            delim = ")" + m.group(1) + '"'
            j = text.find(delim, i + m.end())
            j = n if j == -1 else j + len(delim)
            out.append("".join(c if c == "\n" else " " for c in text[i:j]))
            i = j
            continue
        if text[i] in ('"', "'"):
            q = text[i]
            j = i + 1
            out.append(" ")
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    out.append("  " if text[j + 1] != "\n" else " \n")
                    j += 2
                    continue
                out.append("\n" if text[j] == "\n" else " ")
                j += 1
                if text[j - 1] == q:
                    break
            i = j
            continue
        out.append(text[i])
        i += 1
    stripped = "".join(out)
    lines = []
    skip = False
    for line in stripped.splitlines(True):
        if skip or line.lstrip().startswith("#"):
            skip = line.rstrip("\r\n").endswith("\\")
            lines.append("".join(c if c == "\n" else " " for c in line))
        else:
            skip = False
            lines.append(line)
    return "".join(lines)


def symbol_is_declared_in_header(symbol: str, header_text: str) -> bool:
    """Literal declared function/struct/class identifier check (no pseudo symbols)."""
    if not isinstance(symbol, str) or not re.fullmatch(r"[A-Za-z_]\w*", symbol):
        return False
    code = _strip_cpp_for_symbol_test(header_text)
    if re.search(r"\b(?:struct|class)\s+" + re.escape(symbol) + r"\b", code):
        return True
    for m in re.finditer(r"\b" + re.escape(symbol) + r"\s*\(", code):
        open_p = code.index("(", m.start())
        depth = 0
        close_p = None
        for i in range(open_p, len(code)):
            if code[i] == "(":
                depth += 1
            elif code[i] == ")":
                depth -= 1
                if depth == 0:
                    close_p = i
                    break
        if close_p is None:
            continue
        tail = code[close_p + 1: close_p + 240]
        if not re.match(
            r"\s*(?:(?:const|noexcept|override|final)\b(?:\s*\([^()]*\))?)*\s*"
            r"(?:->\s*[^;{]+)?\s*(?:\{|;)",
            tail,
        ):
            continue
        pre = code[:m.start()].rstrip()
        while pre.endswith("*") or pre.endswith("&"):
            pre = pre[:-1].rstrip()
        if not pre or not (pre[-1].isalnum() or pre[-1] in "_>"):
            continue
        last_word = re.findall(r"[A-Za-z_]\w*$", pre)[-1]
        if last_word in ("return", "if", "while", "for", "switch", "sizeof", "decltype", "co_return"):
            continue
        return True
    return False


class DirectConsumerScannerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.families = ["fam_a", "fam_b", "fam_c"]
        self._write("spec/ikc/roster_12_families_v0.json",
                    json.dumps({"families": [{"id": f} for f in self.families]}))

    def tearDown(self):
        self._tmp.cleanup()

    def _write(self, rel, text):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p

    def _header_row(self, doc, header_suffix):
        for row in doc["headers"]:
            if row["header"].endswith(header_suffix):
                self.assertNotIn("header_path_hex", row)
                self.assertNotIn("g0_manifest_path_hexes", row)
                return row
        self.fail(f"header {header_suffix} not found in scanner output")

    def test_exported_symbol_filtering(self):
        hdr = """
        #pragma once
        // compute_comment_fake() and struct FakeCommentStruct
        /* FakeBlockSymbol launch_block_fake */
        namespace detail { inline void helper_detail() {} }
        struct GenericOnly { int d; int q; int size; };
        inline float compute_alpha_product(float x) { const char* s = "launch_beta_kernel"; return x; }
        void launch_beta_kernel(float* out);
        """
        syms = scanner.extract_exported_symbols(hdr)
        self.assertIn("compute_alpha_product", syms)
        self.assertIn("launch_beta_kernel", syms)
        for bad in ("d", "q", "size", "detail", "compute_comment_fake", "FakeCommentStruct",
                    "launch_beta_kernel_fake", "launch_beta_kernel_in_str"):
            self.assertNotIn(bad, syms)
        self.assertFalse(any("FakeBlock" in s for s in syms))

    def test_lexer_digit_separators_and_raw_strings(self):
        text = """#include "first_real.hpp"
constexpr int kN = 10'000;
constexpr auto kH = 0x1'0000ULL;
const char* raw = R"tag(#include "fake_in_raw.hpp"
   launch_masked_inside_raw())tag";
constexpr int kM = 1'000'000;
#include "second_real.hpp"
inline float real_after_digit_sep(float x) { return x + kN + kM + kH; }
const char* q = "string with \\" escaped quote and #include \\"str_fake.hpp\\"";
"""
        self.assertEqual(scanner.parse_includes(text), ["first_real.hpp", "second_real.hpp"])
        stripped = scanner.strip_comments_and_strings(text)
        self.assertIn("real_after_digit_sep", stripped)
        self.assertNotIn("launch_masked_inside_raw", stripped)
        self.assertNotIn("fake_in_raw.hpp", stripped)

    def test_hex_digit_separators_never_open_char_literals(self):
        # P2-1: 0xAB'CD and chained hex separators contain hex letters around ' and
        # must never start a character literal that swallows following code/includes.
        text = """#include "pre_hex.hpp"
constexpr unsigned int kHexA = 0xAB'CD;
constexpr unsigned long long kHexB = 0x1A'B2'C3ULL;
constexpr unsigned int kBinA = 0b1010'0101;
struct AfterHexSepDecl { int field_one; };
#include "after_hex_sep.hpp"
const char kCharA = 'x';
const char* kU8 = u8'a';
wchar_t kWide = L'b';
inline float compute_after_hex_sep(float x) { return x + float(kHexA) + float(kHexB); }
"""
        self.assertEqual(scanner.parse_includes(text), ["pre_hex.hpp", "after_hex_sep.hpp"])
        stripped = scanner.strip_comments_and_strings(text)
        self.assertIn("AfterHexSepDecl", stripped)
        self.assertIn("compute_after_hex_sep", stripped)
        syms = scanner.extract_exported_symbols(text)
        self.assertIn("AfterHexSepDecl", syms)
        self.assertIn("compute_after_hex_sep", syms)
        self.assertNotIn("x", syms)
        # _is_digit_separator unit checks including non-hex apostrophe counterexamples.
        self.assertTrue(scanner._is_digit_separator("0xAB'CD", 4))
        self.assertTrue(scanner._is_digit_separator("0b10'01", 4))
        self.assertFalse(scanner._is_digit_separator("u8'a'", 2))
        self.assertFalse(scanner._is_digit_separator("L'b'", 1))

    def test_namespace_scope_only_excludes_function_locals(self):
        # R2-P1-A: local variables constructed with parens and local structs inside
        # function bodies are NOT namespace-scope declarations.
        hdr = """
        namespace ns_scope_test {
        inline int compute_ns_alpha(int a) {
            int global(0);
            float local(1.0f);
            int c_slm(16);
            int launch_m(8);
            struct LocalStructSpurious { int x; };
            auto lambda_local = [](int v) { return v; };
            return global + int(local) + c_slm + launch_m + lambda_local(a);
        }
        struct NamespaceStructGood { int v; };
        enum class NamespaceEnumGood { A };
        using NamespaceAliasGood = float;
        typedef int NamespaceTypedefGood;
        }
        """
        syms = scanner.extract_exported_symbols(hdr)
        self.assertIn("compute_ns_alpha", syms)
        self.assertIn("NamespaceStructGood", syms)
        self.assertIn("NamespaceEnumGood", syms)
        self.assertIn("NamespaceAliasGood", syms)
        self.assertIn("NamespaceTypedefGood", syms)
        for bad in ("local", "global", "c_slm", "launch_m", "LocalStructSpurious", "lambda_local"):
            self.assertNotIn(bad, syms, bad)

    def test_global_qualification_after_keywords_matches_short_symbols(self):
        # R2-P2-A: `return ::b70::ns_q::plan(...)` must resolve qualifier b70::ns_q,
        # not `return::b70::ns_q`. Short symbol `plan` (len 4 < 5) proves qualified match.
        self._write("arcane/include/kernels/attention/qual_short.hpp", """
            #pragma once
            namespace b70::ns_q {
            inline int plan(int n) { return n; }
            inline int plan_for(int n) { return n + 1; }
            }
        """)
        self._write("arcane/src/models/fam_a_graph.hpp", """
            #include "qual_short.hpp"
            int run_one(int n) {
                if (n > 0) return ::b70::ns_q::plan(n);
                return ::b70::ns_q::plan_for(n);
            }
        """)
        doc = scanner.scan_repository(self.root)
        row = self._header_row(doc, "qual_short.hpp")
        self.assertEqual(row["direct_symbol_families"], ["fam_a"])
        self.assertEqual(row["matched_symbol_count_by_family"]["fam_a"], 2)
        qrefs = scanner._file_qualified_refs("return ::b70::ns_q::plan_for(n);")
        self.assertTrue(any("b70::ns_q" in quals and sym == "plan_for" for quals, sym in qrefs))

    def test_transitive_include_does_not_inflate_direct_symbol_or_g3(self):
        self._write("arcane/include/kernels/attention/alpha_core.hpp", """
            #pragma once
            inline float compute_alpha_product(float x) { return x * 2.0f; }
            inline void launch_alpha_fused_matrix(float* dst) { dst[0] = 1.0f; }
        """)
        self._write("arcane/include/kernels/attention/mid_wrapper.hpp", """
            #pragma once
            #include "alpha_core.hpp"
            inline void call_wrapper_only(float* dst) { dst[0] = 3.0f; }
        """)
        self._write("arcane/src/models/fam_a_graph.hpp", """
            #include "alpha_core.hpp"
            inline void run_a(float* p) { p[0] = compute_alpha_product(1.0f); }
        """)
        self._write("arcane/src/models/fam_b_graph.hpp", """
            #include "mid_wrapper.hpp"
            inline void run_b(float* p) { call_wrapper_only(p); float q = 0; (void)q; }
        """)
        doc = scanner.scan_repository(self.root)
        row = self._header_row(doc, "alpha_core.hpp")
        self.assertEqual(row["direct_include_families"], ["fam_a"])
        self.assertEqual(row["transitive_include_families"], ["fam_a", "fam_b"])
        self.assertEqual(row["direct_symbol_families"], ["fam_a"])
        self.assertEqual(row["direct_include_count"], 1)
        self.assertEqual(row["transitive_count"], 2)
        self.assertFalse(row["g3_eligible"])

    def test_unreachable_family_with_matching_symbol_is_excluded(self):
        # P1-6: fam_c names exported symbols but never includes or reaches alpha_core.
        self._write("arcane/include/kernels/attention/alpha_core.hpp", """
            #pragma once
            inline float compute_alpha_product(float x) { return x * 2.0f; }
        """)
        self._write("arcane/src/models/fam_a_graph.hpp",
                    '#include "alpha_core.hpp"\nvoid fa(float* p) { p[0] = compute_alpha_product(1.0f); }\n')
        self._write("arcane/src/models/fam_b_graph.hpp",
                    'void fb(float* p) { p[0] = compute_alpha_product(2.0f); }\n')
        doc = scanner.scan_repository(self.root)
        row = self._header_row(doc, "alpha_core.hpp")
        self.assertEqual(row["direct_symbol_families"], ["fam_a"])
        self.assertTrue(set(row["direct_symbol_families"]).issubset(row["transitive_include_families"]))
        self.assertNotIn("fam_c", row["direct_symbol_families"])

    def test_qualified_namespace_alias_and_short_symbol_matching(self):
        self._write("arcane/include/kernels/attention/ns_alpha.hpp", """
            #pragma once
            namespace b70::ns_alpha {
            struct PlanCfg { int n; };
            inline void launch(float* p) { *p = 1.0f; }
            inline int plan_for(int n) { return n; }
            namespace inner { inline void launch_sub(float* p) { *p = 2.0f; } }
            namespace nested::deep { inline int compute_deep_alpha(int x) { return x; } }
            }
        """)
        self._write("arcane/src/models/fam_a_graph.hpp", """
            #include "ns_alpha.hpp"
            namespace da = ::b70::ns_alpha;
            namespace b70 { namespace caller_a {
            void call_a(float* p) { da::launch(p); auto x = ns_alpha::plan_for(3); (void)x; }
            } }
        """)
        self._write("arcane/src/models/fam_b_graph.hpp", """
            #include "ns_alpha.hpp"
            namespace b70::caller_b {
            namespace sub = ns_alpha::inner;
            void call_b(float* p) {
                sub::launch_sub(p);
                ::b70::ns_alpha::nested::deep::compute_deep_alpha(2);
            }
            }
        """)
        # Unqualified short symbol 'launch' in another namespace without qualification must NOT match.
        self._write("arcane/src/models/fam_c_graph.hpp", """
            #include "ns_alpha.hpp"
            namespace unrelated { inline void launch(float*) {} void go(float* p) { launch(p); } }
        """)
        doc = scanner.scan_repository(self.root)
        row = self._header_row(doc, "ns_alpha.hpp")
        self.assertEqual(set(row["direct_symbol_families"]), {"fam_a", "fam_b"})
        self.assertNotIn("fam_c", row["direct_symbol_families"])
        self.assertTrue(row["g3_eligible"])

    def test_direct_symbol_in_two_families_sets_g3_and_ignores_comments_strings_generic(self):
        self._write("arcane/include/kernels/attention/alpha_core.hpp", """
            #pragma once
            inline float compute_alpha_product(float x) { return x * 2.0f; }
            inline void launch_alpha_fused_matrix(float* dst) { dst[0] = 1.0f; }
            inline void detail() {}
        """)
        self._write("arcane/src/models/fam_a_graph.hpp",
                    '#include "alpha_core.hpp"\nvoid f(float* p) { launch_alpha_fused_matrix(p); }\n')
        self._write("arcane/src/models/fam_b_graph.hpp", """
            // launch_alpha_fused_matrix(p) — comment mention must not count
            #include "alpha_core.hpp"
            void f(float* p) {
                const char* msg = "compute_alpha_product and launch_alpha_fused_matrix";
                (void)msg; int d = 1, q = 2, size = 3; (void)d; (void)q; (void)size;
            }
        """)
        doc1 = scanner.scan_repository(self.root)
        row1 = self._header_row(doc1, "alpha_core.hpp")
        self.assertEqual(row1["direct_symbol_families"], ["fam_a"])
        self.assertFalse(row1["g3_eligible"])

        self._write("arcane/src/models/fam_b_graph.hpp", """
            #include "alpha_core.hpp"
            void g(float* p) { compute_alpha_product(4.0f); }
        """)
        doc2 = scanner.scan_repository(self.root)
        row2 = self._header_row(doc2, "alpha_core.hpp")
        self.assertEqual(row2["direct_symbol_families"], ["fam_a", "fam_b"])
        self.assertEqual(row2["direct_symbol_count"], 2)
        self.assertTrue(row2["g3_eligible"])

    def test_g0_manifest_matching_via_layout_and_headers(self):
        self._write("arcane/include/kernels/registry/planar_v0.hpp",
                    "#pragma once\ninline void pack_planar_bytes() {}\n")
        self._write("arcane/include/kernels/attention/plain_hdr.hpp",
                    "#pragma once\ninline void plain_op() {}\n")
        self._write("arcane/include/kernels/registry/layouts_v0.json", json.dumps({
            "layouts": [{"layout_id": "planar_lay_v0", "header": "arcane/include/kernels/registry/planar_v0.hpp"}]
        }))
        self._write("arcane/include/kernels/registry/planar_g0_manifest.json", json.dumps({
            "name": "planar_g0", "layout_id": "planar_lay_v0", "status": "experimental"
        }))
        self._write("arcane/include/kernels/attention/plain_g0_manifest.json", json.dumps({
            "name": "plain_g0", "status": "experimental",
            "headers": ["arcane/include/kernels/attention/plain_hdr.hpp"]
        }))
        doc = scanner.scan_repository(self.root)
        r_planar = self._header_row(doc, "planar_v0.hpp")
        r_plain = self._header_row(doc, "plain_hdr.hpp")
        self.assertTrue(r_planar["has_g0_manifest"])
        self.assertTrue(r_plain["has_g0_manifest"])
        self.assertEqual(r_planar["g0_manifests"],
                         ["arcane/include/kernels/registry/planar_g0_manifest.json"])
        self.assertEqual(r_plain["g0_manifests"],
                         ["arcane/include/kernels/attention/plain_g0_manifest.json"])


def _valid_matched_provenance(**overrides):
    prov = {
        "matched_comparison_status": "qualified_for_matched_comparison",
        "checkpoint_manifest_status": "pinned",
        "checkpoint_manifest": {"model.gguf": "a" * 64},
        "input_token_fingerprint_status": "pinned",
        "input_token_fingerprints": {"prompt_ids_sha256": "b" * 64},
        "runner_identity": {
            "recorded_path": "tools/bench.py",
            "tracked_in_repo": True,
            "sha256": "c" * 64,
            "git_commit": "0123456789abcdef",
            "version": "1.0.0",
            "status": "pinned",
        },
        "run_config": {
            "args": ["--mode", "lossless", "--kv", "f16"],
            "env": {"B70_PROF": "1"},
        },
    }
    prov.update(overrides)
    return prov


def _valid_strict_p_abba_receipt(extra=None, provenance=None):
    rec = {
        "g2": "pass",
        "preregistration": {"plan_id": "plan-746-v1", "plan_sha256": "1" * 64},
        "matched_comparison_provenance": provenance if provenance is not None else _valid_matched_provenance(),
        "timing_domain": "device_timestamp",
        "abba": {
            "n_blocks": 4,
            "blocks": [
                {"order": "ABBA", "a1_ms": 10.00, "b1_ms": 9.80, "b2_ms": 9.82, "a2_ms": 10.02},
                {"order": "BAAB", "a1_ms": 10.05, "b1_ms": 9.81, "b2_ms": 9.79, "a2_ms": 10.01},
                {"order": "ABBA", "a1_ms": 9.98, "b1_ms": 9.78, "b2_ms": 9.80, "a2_ms": 10.00},
                {"order": "BAAB", "a1_ms": 10.02, "b1_ms": 9.83, "b2_ms": 9.81, "a2_ms": 10.04},
            ],
            "aa_pairs": [
                {"a1_ms": 10.00, "a2_ms": 10.01},
                {"a1_ms": 10.02, "a2_ms": 10.00},
                {"a1_ms": 9.99, "a2_ms": 10.01},
            ],
            "threshold": 0.99,
        },
    }
    if extra:
        rec.update(extra)
    return rec


def _valid_strict_p_zd_receipt(extra=None, provenance=None):
    rec = {
        "g2": "pass",
        "preregistration": {"plan_id": "plan-746-zd-v1", "plan_sha256": "2" * 64},
        "matched_comparison_provenance": provenance if provenance is not None else _valid_matched_provenance(),
        "zero_diff_isa": {
            "baseline_isa_sha256": "e" * 64,
            "candidate_isa_sha256": "e" * 64,
            "baseline_launch_geometry": {"global_range": [4096], "local_range": [128], "sub_group_size": 16, "grf_mode": 128},
            "candidate_launch_geometry": {"global_range": [4096], "local_range": [128], "sub_group_size": 16, "grf_mode": 128},
            "baseline_launch_args_sha256": "f" * 64,
            "candidate_launch_args_sha256": "f" * 64,
            "baseline_resources": {"spill_bytes": 0, "private_bytes": 0, "thread_buffer_bytes": 0},
            "candidate_resources": {"spill_bytes": 0, "private_bytes": 0, "thread_buffer_bytes": 0},
            "baseline_events": [{"name": "kernel_a", "idx": 0}],
            "candidate_events": [{"name": "kernel_a", "idx": 0}],
            "aa_smoke_pairs": [
                {"a1_ms": 10.00, "a2_ms": 10.02},
                {"a1_ms": 10.01, "a2_ms": 9.99},
                {"a1_ms": 10.00, "a2_ms": 10.00},
            ],
        },
    }
    if extra:
        rec.update(extra)
    return rec


def _synthetic_baselines(fams):
    lossless = []
    optin = []
    for i, f in enumerate(fams):
        t = None if i in (2, 3, 10) else 100.0
        lossless.append({
            "family": f, "family_index": i + 1, "modality": "llm", "ledger": "lossless",
            "quality_class": "EXACT", "kv": "f16", "fp16_kv_verified": True,
            "t_total_dev_ms_step": t, "t_total_dev_status": "measured" if t is not None else "unavailable",
            "unattributed_gap_ms_step": 1.0 if t is not None else None,
            "collective_waits_ms_step": 0.0, "h2d_staging_ms_step": None,
            "native_fallback_ms_step": 0.0, "native_fallback_share": 0.0,
            "host": "synthetic-host", "driver_version": "1.0-test",
            "tokens_sha256": f"sha_{f}", "token_sha_match_across_fresh_runs": True,
            "gpu_busy_ms_step": (t - 2.0) if t is not None else None,
        })
        optin.append({
            "family": f, "family_index": i + 1, "modality": "llm", "ledger": "optin",
            "quality_class": "BOUNDED/LOSSY", "kv": "q8_0", "fp16_kv_verified": None,
            "t_total_dev_ms_step": t, "t_total_dev_status": "measured" if t is not None else "unavailable",
            "unattributed_gap_ms_step": 1.5 if t is not None else None,
            "collective_waits_ms_step": 0.0, "h2d_staging_ms_step": None,
            "native_fallback_ms_step": 0.0, "native_fallback_share": 0.0,
            "host": "synthetic-host", "driver_version": "1.0-test",
            "tokens_sha256": f"optin_sha_{f}", "token_sha_match_across_fresh_runs": True,
            "gpu_busy_ms_step": (t - 1.5) if t is not None else None,
        })
    return {
        "matched_comparison_provenance": _valid_matched_provenance(),
        "lossless_ledger": lossless,
        "optin_ledger": optin,
    }


class Phase2LedgerBuilderTests(unittest.TestCase):
    def setUp(self):
        self.fams = [f"fam{i:02d}" for i in range(12)]
        self.baselines = _synthetic_baselines(self.fams)
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.receipt = self.root / "receipts" / "r1.json"
        self.receipt.parent.mkdir(parents=True)
        self.receipt.write_text(json.dumps(_valid_strict_p_abba_receipt()), encoding="utf-8")
        self.receipt2 = self.root / "receipts" / "r2.json"
        self.receipt2.write_text(json.dumps(_valid_strict_p_zd_receipt({"g2": "pass2"})), encoding="utf-8")
        self.manifests = [
            {
                "name": "m_exp", "status": "experimental",
                "workload_buckets": ["b_a", "b_b"],
                "oracle_kind": "arithmetic", "numerics_mode": "EXACT", "mode": "EXACT",
                "oracle_id": "iqfast_exact_fp32",
                "reference_arithmetic_bound": True, "lossless": True, "called_lossless": True,
            },
            {
                "name": "m_stab", "status": "stable",
                "workload_buckets": ["b_a", "b_b"],
                "oracle_kind": "arithmetic", "numerics_mode": "EXACT", "mode": "EXACT",
                "oracle_id": "iqfast_exact_fp32",
                "reference_arithmetic_bound": True, "lossless": True, "called_lossless": True,
            },
        ]

    def tearDown(self):
        self._tmp.cleanup()

    def _bucket(self, ms, **kw):
        b = {
            "ms_step": ms,
            "measured": True,
            "lossless": True,
            "g2_passed": True,
            "contracted": True,
            "manifest_name": "m_stab",
            "workload_bucket": "b_a",
            "receipt": str(self.receipt),
            "numerics_mode": "EXACT",
        }
        b.update(kw)
        return b

    def test_24_rows_and_strict_ledger_separation(self):
        # 50 ms LOSSY (Opt-In only) + 20 ms EXACT: tests per-ledger numerics and G1 denominator.
        for side in ("lossless_ledger", "optin_ledger"):
            self.baselines[side][0]["g2_buckets"] = [
                self._bucket(50.0, lossless=False, numerics_mode="LOSSY", workload_bucket="b_a", receipt=str(self.receipt)),
                self._bucket(20.0, workload_bucket="b_b", receipt=str(self.receipt2)),
            ]
        doc = ledgers_mod.build_ledgers(self.baselines, {}, {}, self.manifests, roster_ids=self.fams, root=self.root)
        l_rows = doc["lossless_ledger"]
        o_rows = doc["optin_ledger"]
        self.assertEqual(len(l_rows), 12)
        self.assertEqual(len(o_rows), 12)
        self.assertEqual(doc["summary"]["total_rows"], 24)
        self.assertTrue(all(r["ledger"] == "lossless" and r["kv"] == "f16" for r in l_rows))
        self.assertTrue(all(r["ledger"] == "optin" and r["kv"] == "q8_0" for r in o_rows))
        # Lossless: G1 = 20 of T_total=100 -> S_contracted=0.2; all 20 passed G2 -> S_g2=20/20=1.0.
        self.assertAlmostEqual(l_rows[0]["S_contracted"], 0.2, places=6)
        self.assertAlmostEqual(l_rows[0]["S_g2_passed"], 1.0, places=6)
        # Opt-In: G1 = 50 + 20 = 70 of 100 -> S_contracted=0.7; G2 = 70/70 = 1.0.
        self.assertAlmostEqual(o_rows[0]["S_contracted"], 0.7, places=6)
        self.assertAlmostEqual(o_rows[0]["S_g2_passed"], 1.0, places=6)

    def test_exact_share_formulas_astra_counterexample(self):
        # total=100, fallback=20, contracted=60 (two 30 ms buckets, only one G2-passed = 30).
        self.baselines["lossless_ledger"][0]["native_fallback_ms_step"] = 20.0
        self.baselines["lossless_ledger"][0]["g2_buckets"] = [
            self._bucket(30.0, g2_passed=True, workload_bucket="b_a", receipt=str(self.receipt)),
            self._bucket(30.0, g2_passed=False, workload_bucket="b_b", receipt=str(self.receipt2)),
            # Native fallback bucket must never be counted in G1 or G2.
            self._bucket(20.0, native_fallback=True, workload_bucket="b_a"),
        ]
        doc = ledgers_mod.build_ledgers(self.baselines, {}, {}, self.manifests, roster_ids=self.fams, root=self.root)
        row = doc["lossless_ledger"][0]
        self.assertAlmostEqual(row["S_contracted"], 0.600, places=6)
        self.assertAlmostEqual(row["S_g2_passed"], 0.500, places=6)

    def test_s_g2_passed_null_never_zero_when_no_g2_evidence(self):
        self.baselines["lossless_ledger"][0]["g2_buckets"] = [
            self._bucket(60.0, g2_passed=False, workload_bucket="b_a"),
        ]
        s_c, s_g = ledgers_mod.compute_shares(
            self.baselines["lossless_ledger"][0], "lossless",
            {m["name"]: m for m in self.manifests}, root=self.root,
        )
        self.assertAlmostEqual(s_c, 0.6, places=6)
        self.assertIsNone(s_g)

    def test_experimental_manifests_and_bad_receipts_never_inflate_g2(self):
        self.baselines["lossless_ledger"][1]["g2_buckets"] = [
            self._bucket(50.0, manifest_name="m_exp", workload_bucket="b_a"),
            self._bucket(40.0, receipt="receipts/nonexistent_receipt_file.json"),
        ]
        doc = ledgers_mod.build_ledgers(self.baselines, {}, {}, self.manifests, roster_ids=self.fams, root=self.root)
        row = doc["lossless_ledger"][1]
        # Both buckets pass G1 contract fields (m_exp is experimental, not byte_bijection),
        # but G2 requires status=stable and an existing on-disk receipt file -> zero G2 evidence.
        self.assertAlmostEqual(row["S_contracted"], 0.9, places=6)
        self.assertIsNone(row["S_g2_passed"])

    def test_fail_closed_missing_measured_and_lossless_fields(self):
        for missing_key, drop in (("measured", True), ("lossless", True)):
            b = self._bucket(80.0)
            del b[missing_key]
            row = dict(self.baselines["lossless_ledger"][0], g2_buckets=[b])
            s_c, s_g = ledgers_mod.compute_shares(
                row, "lossless", {m["name"]: m for m in self.manifests}, root=self.root,
            )
            self.assertIn(s_c, (0.0, None), missing_key)
            self.assertIsNone(s_g, missing_key)

    def test_fail_closed_bucket_manifest_workload_and_lossy_counterexamples(self):
        manifest_map = {m["name"]: m for m in self.manifests}
        bad_cases = [
            # Astra's counterexample: nonexistent manifest, nonexistent receipt, called_lossless false.
            [self._bucket(90.0, manifest_name="nonexistent_manifest", receipt=str(self.root / "no.json"), called_lossless=False)],
            # Nonexistent manifest despite spoofed manifest_status.
            [self._bucket(90.0, manifest_name="nonexistent_manifest", manifest_status="stable")],
            # Bucket not listed in manifest workload_buckets.
            [self._bucket(90.0, workload_bucket="not_in_manifest")],
            # called_lossless False anywhere rejects Lossless.
            [self._bucket(90.0, called_lossless=False)],
            # Unmeasured=False explicit.
            [self._bucket(90.0, measured=False)],
            # Pack/unpack byte-bijection manifest never gives arithmetic credit.
            [self._bucket(90.0, manifest_name="m_bytes")],
        ]
        extra_manifest = {
            "name": "m_bytes", "status": "stable", "workload_buckets": ["b_a"],
            "oracle_kind": "byte_bijection", "numerics_mode": "EXACT",
            "oracle_id": "q8_0_planar_v0_gguf_bytes_identity",
            "reference_arithmetic_bound": False, "lossless": False,
        }
        m_all = dict(manifest_map, m_bytes=extra_manifest)
        for buckets in bad_cases:
            row = dict(self.baselines["lossless_ledger"][0], g2_buckets=buckets)
            s_c, s_g = ledgers_mod.compute_shares(row, "lossless", m_all, root=self.root)
            self.assertIn(s_c, (0.0, None), buckets)
            self.assertIsNone(s_g, buckets)

        # called_lossless=False on the manifest itself also fails Lossless.
        m_bad_label = dict(m_all)
        m_bad_label["m_stab"] = dict(m_all["m_stab"], called_lossless=False)
        row = dict(self.baselines["lossless_ledger"][0], g2_buckets=[self._bucket(90.0)])
        s_c, s_g = ledgers_mod.compute_shares(row, "lossless", m_bad_label, root=self.root)
        self.assertIn(s_c, (0.0, None))
        self.assertIsNone(s_g)

    def test_uncontracted_g2_buckets_never_counted(self):
        row = dict(self.baselines["lossless_ledger"][0], g2_buckets=[
            self._bucket(40.0, g2_passed=True, contracted=False, workload_bucket="b_a"),
            self._bucket(20.0, g2_passed=True, contracted=True, workload_bucket="b_b"),
        ])
        s_c, s_g = ledgers_mod.compute_shares(row, "lossless", {m["name"]: m for m in self.manifests}, root=self.root)
        self.assertAlmostEqual(s_c, 0.2, places=6)
        self.assertAlmostEqual(s_g, 1.0, places=6)  # 20/20, not 60/20 or 40/60

    def test_missing_t_total_yields_null_and_explicit_gap_reason(self):
        for r in self.baselines["lossless_ledger"] + self.baselines["optin_ledger"]:
            r["g2_buckets"] = [self._bucket(100.0)]
        doc = ledgers_mod.build_ledgers(self.baselines, {}, {}, self.manifests, roster_ids=self.fams, root=self.root)
        for row in doc["lossless_ledger"] + doc["optin_ledger"]:
            if row["t_total_dev_ms_step"] is None:
                self.assertIsNone(row["S_g2_passed"])
                self.assertIsNone(row["S_contracted"])
                self.assertIsInstance(row["phase2_gap_reason"], str)
                self.assertTrue(row["phase2_gap_reason"].strip())

    def _graphprof_fixture(self):
        return {
            "card4_gpu_verification": {
                "families": {
                    "dense": {
                        "expected_sha": "abc",
                        "baseline_prof0": {"rc": 0, "decode_line": "DECODE ... [kv=f16, mode=lossless]", "tokens_sha256": "abc"},
                        "cand_prof0": {"rc": 0, "decode_line": "DECODE ... [kv=f16, mode=lossless]", "tokens_sha256": "abc"},
                        "cand_prof1": {"rc": 0, "decode_line": "DECODE ... [kv=f16, mode=lossless]", "tokens_sha256": "abc"},
                        "cand_prof1_key_lines": [
                            "[B70_PROF:dense_decode] steps=63 wall=5.573 ms/step | gpu_span=5.347 ms/step | gpu_busy=5.270 ms/step (98.6% of span) | span-busy=0.077 ms/step (tp_sync=0.000 + idle_gaps=0.077)",
                        ],
                    }
                }
            }
        }

    def _dense_baselines(self):
        self.baselines["lossless_ledger"][0]["family"] = "dense"
        self.baselines["optin_ledger"][0]["family"] = "dense"
        self.baselines["lossless_ledger"][0]["tokens_sha256"] = "abc"
        self.baselines["lossless_ledger"][0]["gpu_busy_ms_step"] = 10.948
        self.baselines["lossless_ledger"][0]["t_total_dev_ms_step"] = None
        self.baselines["optin_ledger"][0]["t_total_dev_ms_step"] = None
        fams = list(self.fams)
        fams[0], fams[1] = "dense", self.fams[1]
        return fams

    def test_graphprof_positive_requires_cand_prof1_and_preserves_provenance(self):
        fams = self._dense_baselines()
        phase2a = self._graphprof_fixture()
        doc = ledgers_mod.build_ledgers(self.baselines, phase2a, {}, self.manifests, roster_ids=fams, root=self.root)
        l_dense = next(r for r in doc["lossless_ledger"] if r["family"] == "dense")
        o_dense = next(r for r in doc["optin_ledger"] if r["family"] == "dense")
        self.assertEqual(l_dense["t_total_dev_ms_step"], 5.347)
        self.assertIsNone(o_dense["t_total_dev_ms_step"])
        self.assertIsNone(l_dense["S_g2_passed"])
        self.assertTrue(l_dense["phase2_gap_reason"])
        # Provenance preserved from Phase 0c baseline row (not overwritten by GraphProf busy).
        self.assertEqual(l_dense["gpu_busy_ms_step"], 10.948)
        self.assertEqual(l_dense["host"], "synthetic-host")
        self.assertEqual(l_dense["driver_version"], "1.0-test")
        self.assertEqual(l_dense["tokens_sha256"], "abc")
        self.assertIs(l_dense["token_sha_match_across_fresh_runs"], True)

    def test_graphprof_negative_cand_prof1_mismatch_mode_rc_kv_and_baseline(self):
        fams = self._dense_baselines()
        mutations = [
            lambda e: e["cand_prof1"].update(tokens_sha256="wrong_sha"),
            lambda e: e["cand_prof1"].update(decode_line="DECODE 64 tok [kv=f16, mode=balanced]"),
            lambda e: e["cand_prof1"].update(decode_line="DECODE 64 tok [kv=q8_0, mode=lossless]"),
            lambda e: e["cand_prof1"].update(rc=1),
            lambda e: e.pop("cand_prof1"),
            lambda e: e["cand_prof0"].update(tokens_sha256="different_sha"),
        ]
        for mutate in mutations:
            phase2a = self._graphprof_fixture()
            mutate(phase2a["card4_gpu_verification"]["families"]["dense"])
            self.assertEqual(ledgers_mod.extract_graphprof_lossless(phase2a, "dense"), {})
            doc = ledgers_mod.build_ledgers(self.baselines, phase2a, {}, self.manifests, roster_ids=fams, root=self.root)
            l_dense = next(r for r in doc["lossless_ledger"] if r["family"] == "dense")
            self.assertIsNone(l_dense["t_total_dev_ms_step"])
            self.assertNotIn("graphprof_lossless", l_dense)

        # Phase 0c baseline token SHA mismatch must also reject GraphProf spans.
        bad_phase2a = self._graphprof_fixture()
        self.baselines["lossless_ledger"][0]["tokens_sha256"] = "phase0c_different_sha"
        self.assertEqual(
            ledgers_mod.extract_graphprof_lossless(bad_phase2a, "dense", expected_tokens_sha="phase0c_different_sha"),
            {},
        )
        # Positive explicit check with the matching Phase 0c baseline SHA.
        self.assertTrue(ledgers_mod.extract_graphprof_lossless(
            self._graphprof_fixture(), "dense", expected_tokens_sha="abc"
        ).get("lossless_verified"))

    def test_p1_9_astra_pilot2_readme_omitted_contracted_counterexample(self):
        pilot2_path = REG_DIR / "pilot2_g0_manifest.json"
        pilot2 = json.loads(pilot2_path.read_text(encoding="utf-8"))
        manifest_map = {pilot2["name"]: pilot2}
        bname = pilot2["workload_buckets"][0]
        # Exact Astra probe: real stable pilot2 manifest, README.md receipt, omitted
        # contracted, plus spoofed bucket reference_binding / reference_arithmetic_bound.
        probe = {
            "ms_step": 50.0,
            "measured": True,
            "g2_passed": True,
            "lossless": True,
            "numerics_mode": "EXACT",
            "manifest_name": pilot2["name"],
            "workload_bucket": bname,
            "receipt": "README.md",
            "reference_binding": "iqfast_exact_fp32",
            "reference_arithmetic_bound": True,
            "oracle_kind": "arithmetic",
        }
        for ledger_kind in ("lossless", "optin"):
            row = {"family": "qwen4", "t_total_dev_ms_step": 100.0, "g2_buckets": [probe]}
            s_c, s_g = ledgers_mod.compute_shares(row, ledger_kind, manifest_map, root=ROOT)
            self.assertEqual(s_c, 0, (ledger_kind, s_c, s_g))
            self.assertIsNone(s_g)

        # Even with contracted=True, README.md and non-evidence JSON files never pass G2.
        readme_ok = self.root / "receipts" / "not_evidence.json"
        readme_ok.write_text('{"unrelated": true}', encoding="utf-8")
        list_json = self.root / "receipts" / "list.json"
        list_json.write_text('[{"g2": "pass"}]', encoding="utf-8")
        for receipt in ("README.md", str(readme_ok), str(list_json)):
            b = dict(probe, contracted=True, lossless=False, numerics_mode="LOSSY", receipt=receipt)
            b.pop("oracle_kind")
            row = {"family": "qwen4", "t_total_dev_ms_step": 100.0, "g2_buckets": [b]}
            _s_c, s_g = ledgers_mod.compute_shares(row, "optin", manifest_map, root=ROOT)
            self.assertIsNone(s_g, receipt)

        # Bucket reference_binding and lossless overrides cannot turn a byte-bijection
        # manifest/oracle into Lossless arithmetic credit even with a valid JSON receipt.
        b2 = dict(probe, contracted=True, receipt=str(self.receipt))
        s_c, s_g = ledgers_mod.compute_shares(
            {"family": "qwen4", "t_total_dev_ms_step": 100.0, "g2_buckets": [b2]},
            "lossless", manifest_map, root=ROOT,
        )
        self.assertEqual(s_c, 0)
        self.assertIsNone(s_g)

    def test_p1_9_optin_missing_lossless_and_downstream_oracle_binding(self):
        # Opt-In bucket with missing lossless is rejected cleanly.
        b = self._bucket(50.0, numerics_mode="LOSSY", lossless=False)
        del b["lossless"]
        s_c, s_g = ledgers_mod.compute_shares(
            {"family": "qwen4", "t_total_dev_ms_step": 100.0, "g2_buckets": [b]},
            "optin", {m["name"]: m for m in self.manifests}, root=self.root,
        )
        self.assertEqual(s_c, 0)
        self.assertIsNone(s_g)

        # Opt-In BOUNDED bucket with lossless=True is also rejected.
        b_bad = self._bucket(50.0, numerics_mode="BOUNDED", lossless=True)
        s_c, _ = ledgers_mod.compute_shares(
            {"family": "qwen4", "t_total_dev_ms_step": 100.0, "g2_buckets": [b_bad]},
            "optin", {m["name"]: m for m in self.manifests}, root=self.root,
        )
        self.assertEqual(s_c, 0)

        # downstream_compute_oracle_bindings[bucket]["oracle_id"] governs over top-level oracle_id.
        m_down = dict(
            self.manifests[1],
            downstream_compute_oracle_bindings={
                "b_a": {"oracle_id": "q8_0_planar_v0_gguf_bytes_identity"},
            },
        )
        s_c, s_g = ledgers_mod.compute_shares(
            {"family": "qwen4", "t_total_dev_ms_step": 100.0, "g2_buckets": [self._bucket(50.0)]},
            "lossless", {"m_stab": m_down}, root=self.root,
        )
        self.assertEqual(s_c, 0)
        self.assertIsNone(s_g)

        # Registered non-lossless oracle rejects lossless credit despite bucket lossless=True.
        m_lossy = dict(self.manifests[1], oracle_id="xe2_iq3_moe_dpas_m8")
        s_c, s_g = ledgers_mod.compute_shares(
            {"family": "qwen4", "t_total_dev_ms_step": 100.0, "g2_buckets": [self._bucket(50.0, reference_binding="iqfast_exact_fp32")]},
            "lossless", {"m_stab": m_lossy}, root=self.root,
        )
        self.assertEqual(s_c, 0)
        self.assertIsNone(s_g)

    def test_p1_10_exact_boundary_tokens_reject_draft_mode_kv_probes(self):
        base_run = {"rc": 0, "decode_line": "DECODE 64 tok [kv=f16, tp=1, mode=lossless]", "tokens_sha256": "abc"}
        self.assertTrue(ledgers_mod._lossless_run_ok(base_run))
        bad_lines = [
            "DECODE 64 tok [mode=balanced, draft_mode=lossless, kv=f16]",
            "DECODE 64 tok [kv=q8_0, draft_kv=f16, mode=lossless]",
            "DECODE 64 tok [draft_kv=f16, draft_mode=lossless]",
        ]
        for line in bad_lines:
            self.assertFalse(ledgers_mod._lossless_run_ok(dict(base_run, decode_line=line)), line)
            phase2a = self._graphprof_fixture()
            for rk in ("baseline_prof0", "cand_prof0", "cand_prof1"):
                phase2a["card4_gpu_verification"]["families"]["dense"][rk]["decode_line"] = line
            self.assertEqual(
                ledgers_mod.extract_graphprof_lossless(phase2a, "dense", expected_tokens_sha="abc"), {}, line
            )
            fams = self._dense_baselines()
            doc = ledgers_mod.build_ledgers(self.baselines, phase2a, {}, self.manifests, roster_ids=fams, root=self.root)
            l_dense = next(r for r in doc["lossless_ledger"] if r["family"] == "dense")
            self.assertIsNone(l_dense["t_total_dev_ms_step"], line)
            self.baselines = _synthetic_baselines(self.fams)

        # Row flags / raw_decode_tail boundary-token checks in lossless ledger.
        for field, val in (
            ("flags", "mode=balanced, draft_mode=lossless --kv f16"),
            ("raw_decode_tail", "kv=q8_0, draft_kv=f16, mode=lossless"),
        ):
            self.baselines = _synthetic_baselines(self.fams)
            self.baselines["lossless_ledger"][0][field] = val
            with self.assertRaises(ValueError, msg=f"{field}={val}"):
                ledgers_mod.build_ledgers(self.baselines, {}, {}, self.manifests, roster_ids=self.fams, root=self.root)

    def test_issue762_nonfinite_duplicate_and_impossible_coverage_rejected(self):
        mmap = {m["name"]: m for m in self.manifests}

        # 1) Non-finite / invalid denominators and bucket ms_step fail closed (never NaN/Inf/0-on-Inf).
        for bad_denom in (float("nan"), float("inf"), float("-inf"), 0.0, -10.0, True):
            row = {"family": "qwen4", "t_total_dev_ms_step": bad_denom, "g2_buckets": [self._bucket(50.0)]}
            self.assertEqual(ledgers_mod.compute_shares(row, "lossless", mmap, root=self.root), (None, None), bad_denom)
        for bad_ms in (float("nan"), float("inf"), float("-inf"), -1.0, True):
            row = {
                "family": "qwen4",
                "t_total_dev_ms_step": 100.0,
                "g2_buckets": [self._bucket(30.0, workload_bucket="b_a"), self._bucket(bad_ms, workload_bucket="b_b")],
            }
            self.assertEqual(ledgers_mod.compute_shares(row, "lossless", mmap, root=self.root), (None, None), bad_ms)

        # 2) Build distinguishes invalid non-null denominator from deliberately unmeasured None.
        for bad_denom in (float("nan"), float("inf"), float("-inf"), 0.0, -5.0):
            bad_base = copy.deepcopy(self.baselines)
            bad_base["lossless_ledger"][0]["t_total_dev_ms_step"] = bad_denom
            with self.assertRaises(ValueError, msg=f"bad_denom={bad_denom}"):
                ledgers_mod.build_ledgers(bad_base, {}, {}, self.manifests, roster_ids=self.fams, root=self.root)

        # 3) Demonstrably repeated attribution identity (same manifest/bucket/stage/receipt) cannot double-count.
        dup_bucket = self._bucket(60.0, workload_bucket="b_a")
        dup_row = {"family": "qwen4", "t_total_dev_ms_step": 100.0, "g2_buckets": [dup_bucket, dict(dup_bucket)]}
        self.assertEqual(ledgers_mod.compute_shares(dup_row, "lossless", mmap, root=self.root), (None, None))
        # Even when 30 + 30 <= 100, literally repeating the same attribution identity is rejected.
        dup_small = self._bucket(30.0, workload_bucket="b_a")
        self.assertEqual(
            ledgers_mod.compute_shares(
                {"family": "qwen4", "t_total_dev_ms_step": 100.0, "g2_buckets": [dup_small, dict(dup_small)]},
                "lossless", mmap, root=self.root,
            ),
            (None, None),
        )

        # 4) Legitimate separate buckets sharing a manifest (distinct workload_bucket or stage/launch) count normally.
        sep_row = {
            "family": "qwen4",
            "t_total_dev_ms_step": 100.0,
            "g2_buckets": [
                self._bucket(30.0, workload_bucket="b_a", stage="decode", launch_id="l1"),
                self._bucket(30.0, workload_bucket="b_a", stage="decode", launch_id="l2"),
            ],
        }
        self.assertEqual(ledgers_mod.compute_shares(sep_row, "lossless", mmap, root=self.root), (0.6, 1.0))

        # 5) Impossible >100% coverage without interval union is NEVER clamped to 1.0 -> returns (None, None).
        over_row = {
            "family": "qwen4",
            "t_total_dev_ms_step": 100.0,
            "g2_buckets": [
                self._bucket(70.0, workload_bucket="b_a", receipt=str(self.receipt)),
                self._bucket(50.0, workload_bucket="b_b", receipt=str(self.receipt2)),
            ],
        }
        self.assertEqual(ledgers_mod.compute_shares(over_row, "lossless", mmap, root=self.root), (None, None))

        # 6) Explicit overlapping device intervals are unioned once (0..60 U 30..80 = 80 ms / 100 ms = 0.8).
        overlap_row = {
            "family": "qwen4",
            "t_total_dev_ms_step": 100.0,
            "g2_buckets": [
                self._bucket(60.0, workload_bucket="b_a", start_ms=0.0, end_ms=60.0, g2_passed=True),
                self._bucket(50.0, workload_bucket="b_b", start_ms=30.0, end_ms=80.0, g2_passed=False),
            ],
        }
        self.assertEqual(ledgers_mod.compute_shares(overlap_row, "lossless", mmap, root=self.root), (0.8, 0.75))

        # 7) Strict JSON serialization (allow_nan=False) always succeeds on build_ledgers output.
        bad_g2_base = copy.deepcopy(self.baselines)
        bad_g2_base["lossless_ledger"][0]["g2_buckets"] = [dup_bucket, dict(dup_bucket)]
        doc = ledgers_mod.build_ledgers(bad_g2_base, {}, {}, self.manifests, roster_ids=self.fams, root=self.root)
        self.assertIsNone(doc["lossless_ledger"][0]["S_contracted"])
        self.assertIsNone(doc["lossless_ledger"][0]["S_g2_passed"])
        self.assertIn("#762", doc["lossless_ledger"][0]["phase2_gap_reason"])
        json.dumps(doc, allow_nan=False)

        # 8) Mixed timed/untimed buckets whose sum <= 100% cannot prove disjointness -> unavailable (None, None).
        mixed_row = {
            "family": "qwen4",
            "t_total_dev_ms_step": 100.0,
            "g2_buckets": [
                self._bucket(40.0, workload_bucket="b_a", start_ms=0.0, end_ms=40.0, g2_passed=True),
                self._bucket(40.0, workload_bucket="b_b", g2_passed=True),
            ],
        }
        self.assertEqual(ledgers_mod.compute_shares(mixed_row, "lossless", mmap, root=self.root), (None, None))
        # Explicit disjoint intervals with the same 40ms + 40ms still qualify cleanly as 0.8.
        disjoint_row = {
            "family": "qwen4",
            "t_total_dev_ms_step": 100.0,
            "g2_buckets": [
                self._bucket(40.0, workload_bucket="b_a", start_ms=0.0, end_ms=40.0, g2_passed=True),
                self._bucket(40.0, workload_bucket="b_b", start_ms=40.0, end_ms=80.0, g2_passed=True),
            ],
        }
        self.assertEqual(ledgers_mod.compute_shares(disjoint_row, "lossless", mmap, root=self.root), (0.8, 1.0))

        # 9) Non-scalar / non-finite attribution identity fields return explicit validation rejection (no TypeError).
        for bad_ident in (
            {"run_id": []},
            {"receipt": {}, "g2_passed": False},
            {"stage": {"nested": "bad"}},
            {"layer": float("nan")},
            {"layer": float("inf")},
            {"launch_id": True},
        ):
            bad_id_row = {
                "family": "qwen4",
                "t_total_dev_ms_step": 100.0,
                "g2_buckets": [self._bucket(30.0, workload_bucket="b_a", **bad_ident)],
            }
            self.assertEqual(
                ledgers_mod.compute_shares(bad_id_row, "lossless", mmap, root=self.root),
                (None, None),
                bad_ident,
            )

        # 10) _receipt_exists_on_disk parses strictly and rejects non-standard / non-finite JSON constants.
        for fname, payload in (
            ("inf_lcb95.json", '{"lcb95": Infinity}'),
            ("neg_inf_lcb95.json", '{"lcb95": -Infinity}'),
            ("nan_lcb95.json", '{"lcb95": NaN}'),
            ("nested_inf.json", '{"verdict": "PASS", "results": {"lcb95": Infinity}}'),
            ("overflow_1e500.json", '{"lcb95": 1e500}'),
        ):
            bad_rcpt = self.root / "receipts" / fname
            bad_rcpt.write_text(payload, encoding="utf-8")
            self.assertFalse(ledgers_mod._receipt_exists_on_disk({"receipt": str(bad_rcpt)}, self.root), fname)
            rcpt_row = {
                "family": "qwen4",
                "t_total_dev_ms_step": 100.0,
                "g2_buckets": [self._bucket(50.0, workload_bucket="b_a", receipt=str(bad_rcpt), g2_passed=True)],
            }
            s_c, s_g = ledgers_mod.compute_shares(rcpt_row, "lossless", mmap, root=self.root)
            self.assertEqual((s_c, s_g), (0.5, None), fname)

        self.baselines = _synthetic_baselines(self.fams)

    def test_p1_10_missing_phase0c_baseline_sha_never_disables_matching(self):
        phase2a = self._graphprof_fixture()
        self.assertEqual(ledgers_mod.extract_graphprof_lossless(phase2a, "dense"), {})
        self.assertEqual(ledgers_mod.extract_graphprof_lossless(phase2a, "dense", expected_tokens_sha=""), {})
        self.assertEqual(ledgers_mod.extract_graphprof_lossless(phase2a, "dense", expected_tokens_sha=None), {})

        for bad_sha in (None, "", "   "):
            self.baselines = _synthetic_baselines(self.fams)
            fams = self._dense_baselines()
            self.baselines["lossless_ledger"][0]["tokens_sha256"] = bad_sha
            doc = ledgers_mod.build_ledgers(self.baselines, phase2a, {}, self.manifests, roster_ids=fams, root=self.root)
            l_dense = next(r for r in doc["lossless_ledger"] if r["family"] == "dense")
            self.assertIsNone(l_dense["t_total_dev_ms_step"], bad_sha)
            self.assertNotIn("graphprof_lossless", l_dense)

    def test_p1_10_missing_explicit_ledger_tag_rejected_for_ltx_optin_row(self):
        # LTX-style Opt-In row (quality_class EXACT in parens, video modality, --256grf flags)
        # missing its ledger tag must NOT enter lossless_ledger.
        ltx_optin_no_tag = {
            "family": "ltx25", "family_index": 10, "modality": "video",
            "quality_class": "EXACT (0-ULP verified in wave58c; opt-in 256-GRF path)",
            "kv": None, "flags": "--256grf", "t_total_dev_ms_step": 100.0,
        }
        with self.assertRaises(ValueError):
            ledgers_mod._validate_row_for_ledger(ltx_optin_no_tag, "lossless")

        fams = list(self.fams)
        fams[9] = "ltx25"
        b = _synthetic_baselines(fams)
        # Keep baseline quality consistent with synthetic EXACT so only ledger tag is the fault;
        # also test exact LTX Opt-In row directly inside build_ledgers.
        del b["lossless_ledger"][9]["ledger"]
        with self.assertRaises(ValueError):
            ledgers_mod.build_ledgers(b, {}, {}, self.manifests, roster_ids=fams, root=self.root)

        b2 = _synthetic_baselines(fams)
        b2["lossless_ledger"][9] = dict(ltx_optin_no_tag)
        with self.assertRaises(ValueError):
            ledgers_mod.build_ledgers(b2, {}, {}, self.manifests, roster_ids=fams, root=self.root)

        b3 = _synthetic_baselines(self.fams)
        del b3["optin_ledger"][0]["ledger"]
        with self.assertRaises(ValueError):
            ledgers_mod.build_ledgers(b3, {}, {}, self.manifests, roster_ids=self.fams, root=self.root)

    def test_misplaced_optin_row_rejected_from_lossless_ledger(self):
        # Opt-In mode row carrying FP16 KV cannot be laundered into lossless_ledger.
        self.baselines["lossless_ledger"][0] = dict(self.baselines["optin_ledger"][0], kv="f16")
        with self.assertRaises(ValueError):
            ledgers_mod.build_ledgers(self.baselines, {}, {}, self.manifests, roster_ids=self.fams, root=self.root)
        # Also reject balanced flags in lossless ledger even if ledger tag was overwritten.
        self.baselines = _synthetic_baselines(self.fams)
        self.baselines["lossless_ledger"][0]["flags"] = "--mode balanced --kv f16"
        with self.assertRaises(ValueError):
            ledgers_mod.build_ledgers(self.baselines, {}, {}, self.manifests, roster_ids=self.fams, root=self.root)


class RegistryOracleAndManifestTests(unittest.TestCase):
    def setUp(self):
        self.oracles_doc = json.loads((REG_DIR / "oracles_v0.json").read_text(encoding="utf-8"))
        self.oracles = {o["oracle_id"]: o for o in self.oracles_doc["oracles"]}
        self.layouts_doc = json.loads((REG_DIR / "layouts_v0.json").read_text(encoding="utf-8"))

    def test_all_15_arithmetic_oracles_marked_unmeasured_without_placeholder_bounds(self):
        self.assertEqual(len(ARITHMETIC_15_IDS), 15)
        self.assertEqual(len(NEW_16_ORACLE_IDS), 16)
        for oid in NEW_16_ORACLE_IDS:
            self.assertIn(oid, self.oracles)
        for oid in ARITHMETIC_15_IDS:
            o = self.oracles[oid]
            if oid == "q8_planar_gemm_fp16_dpas_v0":
                self.assertEqual(o.get("error_bound_status"), "measured_on_qwen35_9b_q8_0_blk3", oid)
            else:
                self.assertEqual(o.get("error_bound_status"), UNMEASURED, oid)
                for key in BOUNDS_KEYS:
                    self.assertNotIn(key, o, f"{oid} must omit {key} (no placeholder or null numeric bound)")
            self.assertNotEqual(o.get("bounds_status"), "declared_unverified_no_gpu_in_wave73d1", oid)
            self.assertIs(o["lossless"], False, oid)
            self.assertIs(o["called_lossless"], False, oid)
            self.assertEqual(o["status"], "experimental", oid)

    def test_shared_manifests_fail_conformance_and_pass_nonconformance(self):
        for name in ("shared_attn_ssm_g0_manifest.json", "shared_dpas_moe_g0_manifest.json"):
            p = REG_DIR / name
            text = p.read_text(encoding="utf-8")
            self.assertNotIn(UNMEASURED, text, f"{name} must not carry UNMEASURED literal")

            r_nonconf = contracts.validate(p, conformance=False)
            self.assertIs(r_nonconf["ok"], True, r_nonconf)
            r_conf = contracts.validate(p, conformance=True)
            self.assertIs(r_conf["ok"], False, r_conf)
            self.assertIn(CONFORMANCE_MSG, json.dumps(r_conf["errors"]))

            # check --static runs conformance=True and must fail closed with the exact message.
            proc = subprocess.run(
                [sys.executable, "-B", str(GATE), "check", "--static", str(p)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            self.assertIn(CONFORMANCE_MSG, proc.stdout)

        # q8 byte-bijection manifest has no unmeasured binding and passes conformance too.
        q8_path = REG_DIR / "q8_0_planar_g0_manifest.json"
        self.assertNotIn(UNMEASURED, q8_path.read_text(encoding="utf-8"))
        self.assertTrue(contracts.validate(q8_path, conformance=True)["ok"])
        q8_proc = subprocess.run(
            [sys.executable, "-B", str(GATE), "check", "--static", str(q8_path)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(q8_proc.returncode, 0, q8_proc.stdout + q8_proc.stderr)

        # Programmatic cmd_g0_validate(conformance=True) over --all fails ONLY on the 2 shared manifests.
        code, res = contracts.cmd_g0_validate(SimpleNamespace(
            manifest=None, all=True, default_root=ROOT, layouts=None, oracles=None, conformance=True,
        ))
        self.assertEqual(code, 1)
        self.assertIs(res["ok"], False)
        failed = {
            Path(m["manifest"]).name for m in res["manifests"] if not m["ok"]
        }
        self.assertEqual(failed, {"shared_attn_ssm_g0_manifest.json", "shared_dpas_moe_g0_manifest.json"})
        for m in res["manifests"]:
            if not m["ok"]:
                self.assertIn(CONFORMANCE_MSG, json.dumps(m["errors"]))

    def test_q8_gemm_oracle_unified_with_opus_spec(self):
        self.assertNotIn("q8_planar_gemm_dpas_bounded_v0", self.oracles)
        o = self.oracles["q8_planar_gemm_fp16_dpas_v0"]
        self.assertEqual(o["mode"], "BOUNDED")
        self.assertEqual(o["status"], "experimental")
        self.assertIs(o["lossless"], False)
        self.assertIs(o["called_lossless"], False)
        self.assertEqual(o["error_bound_status"], "measured_on_qwen35_9b_q8_0_blk3")
        self.assertEqual(o["rel_l2"], o["rel_l2_bound"])
        self.assertEqual(o["max_abs"], o["max_abs_bound"])
        self.assertEqual(o["task_gate_id"], "q8_planar_gemm_real_weight_tasks_v0")
        self.assertIn("Q", o["measured_max_over_domains"])
        self.assertIn("K", o["measured_max_over_domains"])
        self.assertIn("V", o["measured_max_over_domains"])
        self.assertIn("FP64", o["reference_spec"])
        self.assertIn("65504", o["reference_spec"])
        self.assertIn("FP16", o["reference_spec"])
        bindings = o["reference_impl_bindings"]
        self.assertTrue(any(
            b["file"] == "arcane/include/kernels/dpas/xe2_q8p_dpas_m8.hpp"
            and b["symbol"] == "launch_q8p_dpas_m8"
            for b in bindings
        ))
        fused = self.oracles["rms_norm_q8_planar_qkv_fp16_dpas_v0"]
        self.assertEqual(fused["mode"], "BOUNDED")
        self.assertEqual(fused["status"], "experimental")
        self.assertIs(fused["lossless"], False)
        self.assertIs(fused["called_lossless"], False)
        self.assertEqual(fused["error_bound_status"], "measured_on_qwen35_9b_q8_0_blk3")
        self.assertEqual(fused["rel_l2"], fused["rel_l2_bound"])
        self.assertEqual(fused["max_abs"], fused["max_abs_bound"])
        self.assertEqual(fused["task_gate_id"], "rms_norm_q8_planar_qkv_real_weight_tasks_v0")
        for proj in ("Q", "K", "V"):
            self.assertIn(proj, fused["measured_max_over_domains"])
        q8_manifest_text = (REG_DIR / "q8_0_planar_g0_manifest.json").read_text(encoding="utf-8")
        self.assertIn("q8_planar_gemm_fp16_dpas_v0", q8_manifest_text)
        self.assertNotIn("q8_planar_gemm_dpas_bounded_v0", q8_manifest_text)

    def test_literal_reference_symbols_for_all_16_new_oracles(self):
        for oid in NEW_16_ORACLE_IDS:
            bindings = self.oracles[oid].get("reference_impl_bindings") or []
            self.assertTrue(bindings, oid)
            for b in bindings:
                rel = b["file"]
                sym = b["symbol"]
                p = ROOT / rel
                self.assertTrue(p.is_file(), f"{oid}: missing binding file {rel}")
                self.assertTrue(
                    symbol_is_declared_in_header(sym, p.read_text(encoding="utf-8")),
                    f"{oid}: symbol {sym!r} is not a literal declared function/struct/class identifier in {rel}",
                )

    def test_moe_types_layouts_act_dtypes_and_lossless_eligibility_honesty(self):
        self.assertEqual(set(self.oracles["xe2_iq12_moe_dpas_m8"]["type_keys"]),
                         {"IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_M", "IQ1_S"})
        self.assertEqual(self.oracles["xe2_iq12_moe_dpas_m8"]["weight_layout"], "xetile16_v0")

        self.assertEqual(set(self.oracles["xe2_iq3_moe_dpas_m8"]["type_keys"]), {"IQ3_S", "IQ3_XXS"})
        self.assertEqual(self.oracles["xe2_iq3_moe_dpas_m8"]["weight_layout"], "xetile16_v0")

        self.assertEqual(set(self.oracles["xe2_kquant_moe_dpas_m8"]["type_keys"]),
                         {"Q4_K", "Q5_K", "Q6_K", "Q8_0"})
        self.assertNotIn("Q3_K", self.oracles["xe2_kquant_moe_dpas_m8"]["type_keys"])
        self.assertNotIn("Q2_K", self.oracles["xe2_kquant_moe_dpas_m8"]["type_keys"])

        self.assertIn("Q5_K", self.oracles["xe2_gguf_moe_fast"]["type_keys"])
        self.assertIn("Q6_K", self.oracles["xe2_gguf_moe_fast"]["type_keys"])
        self.assertNotIn("Q4_K", self.oracles["xe2_gguf_moe_fast"]["type_keys"])
        self.assertNotIn("BF16", self.oracles["xe2_gguf_moe_fast"]["type_keys"])
        self.assertEqual(self.oracles["xe2_gguf_moe_fast"]["act_dtype"], "fp32")
        self.assertEqual(self.oracles["xe2_gguf_moe_fast"]["weight_layout"], "gguf_block_row_major_v0")

        self.assertEqual(set(self.oracles["xe2_dense_kquant_iq4xs_dpas_m8"]["type_keys"]),
                         {"Q4_K", "Q5_K", "Q6_K", "IQ4_XS"})

        moe_manifest = json.loads((REG_DIR / "shared_dpas_moe_g0_manifest.json").read_text(encoding="utf-8"))
        self.assertNotEqual(moe_manifest.get("layout_id"), "gguf_block_row_major_v0")
        self.assertIn("15454", moe_manifest["header_contracts"]["arcane/include/kernels/moe/xe2_gguf_moe_fast.hpp"]["lossless_execution"])
        self.assertIn("kernel_plan_config.hpp", moe_manifest["header_contracts"]["arcane/include/kernels/moe/xe2_gguf_moe_fast.hpp"]["lossless_execution"])
        for h in moe_manifest["headers"][:-1]:
            self.assertIn("non-lossless", moe_manifest["header_contracts"][h]["lossless_execution"].lower())

    def test_attention_oracle_descriptions_and_gemv_not_softmax(self):
        df2 = self.oracles["xe2_df2_attn"]
        self.assertIn("FP16", df2["type_keys"])
        self.assertIn("F32", df2["type_keys"])
        self.assertNotIn("BF16", df2["type_keys"])
        self.assertIn("ring", df2["reference_spec"])

        score = self.oracles["xe2_qsa_score_fast"]
        self.assertIn("float", score["reference_spec"])
        self.assertIn("half", score["reference_spec"])
        self.assertIn("scores", score["reference_spec"])
        self.assertIn("NOT softmax", self.oracles["xe2_qsa_score_fast"]["status_note"])

        gemv = self.oracles["xe2_gemv_shared_proj_slice"]
        self.assertIn("GEMV", gemv["reference_spec"])
        self.assertNotIn("softmax/state-update reference", gemv["reference_spec"])
        self.assertNotIn("BF16", self.oracles["xe2_fa2_esimd"]["type_keys"])

        # No generic 'softmax/state-update reference' boilerplate left in any new oracle.
        for oid in NEW_16_ORACLE_IDS:
            self.assertNotIn("softmax/state-update reference", self.oracles[oid]["reference_spec"], oid)

    def test_fma_policy_enum_and_portable_reference_specs_and_domains(self):
        # R2-P1-B: EVERY oracle uses a declared fma_policy enum key.
        enum_block = self.oracles_doc["enums"]["fma_policy"]
        declared = set(enum_block.keys()) if isinstance(enum_block, dict) else set(enum_block)
        self.assertTrue(declared)
        for o in self.oracles_doc["oracles"]:
            self.assertIn(o.get("fma_policy"), declared, o["oracle_id"])
        for oid in ARITHMETIC_15_IDS:
            self.assertIn(self.oracles[oid]["fma_policy"], declared, oid)

        # Portable reference_spec: no env vars in any of the 16 new oracles.
        for oid in NEW_16_ORACLE_IDS:
            ref = self.oracles[oid]["reference_spec"]
            for banned in ("B70_", "ARCANE_", "getenv"):
                self.assertNotIn(banned, ref, (oid, banned))

        # Spot-check header-verified domain contracts fixed in R3.
        q8_dom = self.oracles["q8_planar_gemm_fp16_dpas_v0"]["input_domain"]
        q8_ref = self.oracles["q8_planar_gemm_fp16_dpas_v0"]["reference_spec"]
        for s in ("K % 256 == 0", "N <= weight_rows", "N % 4 == 0 when M > 1", "K % 64 == 0", "M=2, N=17, K=64", "add_to_y", "bias[N]"):
            self.assertIn(s, q8_dom, s)
        for s in ("bias[N]", "add_to_y"):
            self.assertIn(s, q8_ref, s)

        self.assertIn("FF_exp in {256, 512}", self.oracles["xe2_iq12_moe_dpas_m8"]["input_domain"])
        kq_dom = self.oracles["xe2_kquant_moe_dpas_m8"]["input_domain"]
        self.assertIn("FF_exp % 256 == 0", kq_dom)
        self.assertIn("FF_exp = 128", kq_dom)

        sparse_dom = self.oracles["xe2_qsa_sparse_fast"]["input_domain"]
        self.assertIn("int32_t", sparse_dom)
        self.assertIn("NOT FP32", sparse_dom)
        splitk_dom = self.oracles["xe2_gqa_splitk"]["input_domain"]
        self.assertIn("first >= 128", splitk_dom)
        self.assertIn("overlap", splitk_dom)
        self.assertIn("max_nv > 2048", self.oracles["xe2_qsa_score_fast"]["input_domain"])

    def test_r3_manifest_scratch_and_eligibility_contracts(self):
        lay = next(l for l in self.layouts_doc["layouts"] if l["layout_id"] == "q8_0_planar_v0")
        in_form = lay["temp_scratch"]["inplace_pack_unpack"]["formula"]
        self.assertIn("HOST-ACCESSIBLE", in_form)
        self.assertIn("DISALLOWED", in_form)
        self.assertNotIn("device USM or host pointer", in_form)

        mm = json.loads((REG_DIR / "shared_dpas_moe_g0_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(mm["temp_device_scratch_bytes"], 629252)
        self.assertEqual(mm["temp_scratch"]["moe_dpas_scratch_m8_total_at_K2048_E2048_FF512"]["device_bytes"], 629252)
        self.assertEqual(mm["temp_scratch"]["activation_pack_and_block_sums"]["device_bytes"], 34816)
        self.assertIn("K B (2,048 B at K=2048", mm["temp_scratch"]["activation_pack_and_block_sums"]["formula"])
        self.assertIn("nb * xmx_tile_bytes(type) B per WG", mm["slm_scratch"]["kquant_repack_sl"])
        iq12_exec = mm["header_contracts"]["arcane/include/kernels/moe/xe2_iq12_moe_dpas_m8.hpp"]["lossless_execution"]
        self.assertIn("B70_QWEN35_MOE_DPAS", iq12_exec)
        self.assertIn("NOT the K-quant opt-in", iq12_exec)

        am = json.loads((REG_DIR / "shared_attn_ssm_g0_manifest.json").read_text(encoding="utf-8"))
        pool_entry = am["temp_scratch"]["xe2_gemv_launch_qkv_xmx_shared_pool"]
        self.assertGreater(pool_entry["device_bytes_example_Q8_0_M1_K2048_Nkv512"], 0)
        self.assertIn("xmx_scratch_pool.hpp:70-85", pool_entry["allocation_and_ownership"])
        self.assertIn("5611-5626", pool_entry["formula"])

    def test_per_path_scratch_accounting(self):
        lay = next(l for l in self.layouts_doc["layouts"] if l["layout_id"] == "q8_0_planar_v0")
        self.assertIn("temp_scratch", lay)
        self.assertIn("out_of_place_pack_unpack", lay["temp_scratch"])
        inplace = lay["temp_scratch"]["inplace_pack_unpack"]
        self.assertIn("N * K / 16", inplace["formula"])

        q8m = json.loads((REG_DIR / "q8_0_planar_g0_manifest.json").read_text(encoding="utf-8"))
        self.assertIn("temp_scratch", q8m)
        in_keys = [k for k in q8m["temp_scratch"] if k.startswith("inplace")]
        self.assertTrue(in_keys)
        self.assertIn("N * K / 16", q8m["temp_scratch"][in_keys[0]]["formula"])

        am = json.loads((REG_DIR / "shared_attn_ssm_g0_manifest.json").read_text(encoding="utf-8"))
        self.assertGreater(am["temp_device_scratch_bytes"], 0)
        self.assertIn("xe2_gqa_splitk_workspace", am["temp_scratch"])
        self.assertIn("xe2_gdn_xmx_workspace", am["temp_scratch"])
        self.assertIn("2304", am["temp_scratch"]["xe2_gdn_xmx_workspace"]["formula"])

        mm = json.loads((REG_DIR / "shared_dpas_moe_g0_manifest.json").read_text(encoding="utf-8"))
        self.assertGreater(mm["temp_device_scratch_bytes"], 0)
        for k in ("routing", "activation_pack_and_block_sums", "reduction_and_down_slot_staging"):
            self.assertIn(k, mm["temp_scratch"])


class LiveRepoSmokeTests(unittest.TestCase):
    def test_generated_artifacts_consistent_and_drift_proof_and_lint_clean(self):
        consumers_path = ROOT / "results/ikc-direct-consumers-phase2-v0.json"
        ledgers_path = ROOT / "results/ikc-ledgers-phase2-v1.json"
        self.assertTrue(consumers_path.is_file(), "run scan_direct_consumers.py first")
        self.assertTrue(ledgers_path.is_file(), "run build_phase2_ledgers.py first")

        # Legacy spec/ikc paths must not be recreated.
        self.assertFalse((ROOT / "spec/ikc/direct_consumers_phase2_v0.json").exists())
        self.assertFalse((ROOT / "spec/ikc/ledgers_phase2_v1.json").exists())

        # P2-3: regenerate both in memory and require exact equality with disk.
        cons_mem = scanner.scan_repository(ROOT)
        cons = json.loads(consumers_path.read_text(encoding="utf-8"))
        self.assertEqual(cons, cons_mem, "results/ikc-direct-consumers-phase2-v0.json is stale; run scanner")

        baselines = json.loads((ROOT / ledgers_mod.DEFAULT_BASELINES).read_text(encoding="utf-8"))
        phase2a = json.loads((ROOT / ledgers_mod.DEFAULT_PHASE2A).read_text(encoding="utf-8"))
        roster = json.loads((ROOT / ledgers_mod.DEFAULT_ROSTER).read_text(encoding="utf-8"))
        roster_ids = [f["id"] for f in roster["families"]]
        manifests = ledgers_mod.discover_manifest_files(ROOT)
        led_mem = ledgers_mod.build_ledgers(
            baselines, phase2a, cons_mem, manifests, roster_ids=roster_ids, root=ROOT,
        )
        led = json.loads(ledgers_path.read_text(encoding="utf-8"))
        self.assertEqual(led, led_mem, "results/ikc-ledgers-phase2-v1.json is stale; run builder")

        self.assertEqual(cons["scope"]["family_count"], 12)
        fam_ids = set(cons["scope"]["families"])
        rows = cons["headers"]
        self.assertEqual(len(rows), cons["summary"]["total_headers"])
        by_suffix = {}
        for r in rows:
            self.assertNotIn("header_path_hex", r)
            self.assertNotIn("g0_manifest_path_hexes", r)
            self.assertIsInstance(r["header"], str)
            self.assertIsInstance(r["g0_manifests"], list)
            self.assertEqual(r["g3_eligible"], len(r["direct_symbol_families"]) >= 2)
            self.assertTrue(set(r["direct_symbol_families"]).issubset(set(r["transitive_include_families"])), r["header"])
            self.assertEqual(r["direct_include_count"], len(r["direct_include_families"]))
            self.assertEqual(r["transitive_count"], len(r["transitive_include_families"]))
            self.assertEqual(r["direct_symbol_count"], len(r["direct_symbol_families"]))
            self.assertTrue(set(r["direct_symbol_families"]).issubset(fam_ids))
            self.assertTrue((ROOT / r["header"]).is_file(), r["header"])
            for mp in r["g0_manifests"]:
                self.assertTrue((ROOT / mp).is_file(), mp)
            by_suffix[r["header"].split("/")[-1]] = r

        # Live reachability + namespace/alias correctness.
        df2 = by_suffix["xe2_df2_attn.hpp"]
        self.assertEqual(set(df2["direct_symbol_families"]), {"inkling2", "muse_glimmer", "qwen4"})
        self.assertTrue(df2["g3_eligible"])
        # R2-P2-A: Qwen4's two `return ::b70::df2_attn::plan_for(...)` calls add plan_for
        # (5 matched symbols: CombK, Geom, Plan, launch, plan_for; was 4).
        self.assertEqual(df2["matched_symbol_count_by_family"]["qwen4"], 5)

        # R2-P1-A: xe2_xebit4.hpp loses all 5 spurious block-scope families (keeps only qwen4).
        xebit4 = by_suffix["xe2_xebit4.hpp"]
        self.assertEqual(xebit4["direct_symbol_families"], ["qwen4"])
        for spurious in ("muse_glimmer", "deepseek41", "gemma4", "lfm3", "mla_moe"):
            self.assertNotIn(spurious, xebit4["direct_symbol_families"])
        self.assertFalse(xebit4["g3_eligible"])
        # R4 (R2-P1-A): 6 model-side out-of-scope false positives removed.
        self.assertNotIn("deepseek41", by_suffix["xe2_iq3_moe_dpas_m8.hpp"]["direct_symbol_families"])
        self.assertNotIn("gemma4", by_suffix["xe2_iquant_gguf.hpp"]["direct_symbol_families"])
        self.assertNotIn("dense", by_suffix["xe2_iquant_gguf.hpp"]["direct_symbol_families"])
        self.assertNotIn("qwen35", by_suffix["xetile16_v0.hpp"]["direct_symbol_families"])
        self.assertNotIn("muse_glimmer", by_suffix["json_schema_mask.hpp"]["direct_symbol_families"])
        self.assertNotIn("nemochonk", by_suffix["json_schema_mask.hpp"]["direct_symbol_families"])
        tier_b = by_suffix["tier_b_v0_kernels.hpp"]
        self.assertEqual(tier_b["direct_symbol_families"], [])
        self.assertFalse(tier_b["g3_eligible"])
        self.assertGreater(cons["summary"]["g3_eligible_headers"], 0)

        l_rows, o_rows = led["lossless_ledger"], led["optin_ledger"]
        self.assertEqual(len(l_rows), 12)
        self.assertEqual(len(o_rows), 12)
        self.assertEqual(len(l_rows) + len(o_rows), 24)
        self.assertEqual([r["family"] for r in l_rows], [r["family"] for r in o_rows])
        self.assertTrue(all(r["ledger"] == "lossless" for r in l_rows))
        self.assertTrue(all(r["ledger"] == "optin" for r in o_rows))

        base_l = {r["family"]: r for r in baselines["lossless_ledger"]}
        required = {
            "family", "ledger", "t_total_dev_ms_step", "t_total_dev_status",
            "source_receipt", "S_contracted", "S_g2_passed",
            "unattributed_gap_ms_step", "collective_waits_ms_step",
            "h2d_staging_ms_step", "native_fallback_share", "phase2_gap_reason",
            "gpu_busy_ms_step", "host", "driver_version", "tokens_sha256",
            "token_sha_match_across_fresh_runs",
        }
        for r in l_rows + o_rows:
            self.assertTrue(required.issubset(r.keys()), r["family"])
            if r["S_g2_passed"] is None:
                self.assertIsInstance(r["phase2_gap_reason"], str)
                self.assertTrue(r["phase2_gap_reason"])
            self.assertIsNone(r["S_g2_passed"])
            self.assertNotIsInstance(r["S_g2_passed"], float)
        for r in l_rows:
            b = base_l[r["family"]]
            for k in ("gpu_busy_ms_step", "host", "driver_version", "tokens_sha256", "token_sha_match_across_fresh_runs"):
                self.assertEqual(r[k], b.get(k), f"{r['family']} provenance {k}")

        l_dense = next(r for r in l_rows if r["family"] == "dense")
        l_mla = next(r for r in l_rows if r["family"] == "mla_moe")
        self.assertAlmostEqual(l_dense["t_total_dev_ms_step"], 5.347)
        self.assertAlmostEqual(l_mla["t_total_dev_ms_step"], 11.05)
        self.assertEqual(len(led["phase2_gaps"]), 5)

        # Core token lint and license lint across the whole repo must pass.
        self.assertEqual(lint_core.core_errors(ROOT), [])
        self.assertEqual(lint_core.license_errors(ROOT), [])

        # All 7 G0 manifests validate offline in non-conformance g0-validate.
        proc = subprocess.run(
            [sys.executable, "-B", str(GATE), "g0-validate", "--all"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        g0 = json.loads(proc.stdout)
        self.assertTrue(g0["ok"])
        self.assertEqual(len(g0["manifests"]), 7)
        self.assertTrue(all(m["ok"] for m in g0["manifests"]))


class R4RegressionTests(unittest.TestCase):
    def test_p1_9a_unmeasured_oracle_gets_zero_optin_credit(self):
        manifest = json.loads((REG_DIR / "shared_dpas_moe_g0_manifest.json").read_text(encoding="utf-8"))
        manifest_map = {manifest["name"]: manifest}
        for bname in manifest["workload_buckets"]:
            bucket = {
                "measured": True, "contracted": True, "ms_step": 50.0,
                "lossless": False, "numerics_mode": "LOSSY",
                "manifest_name": manifest["name"], "workload_bucket": bname,
            }
            s_c, s_g = ledgers_mod.compute_shares(
                {"t_total_dev_ms_step": 100.0, "g2_buckets": [bucket]},
                "optin", manifest_map, root=ROOT,
            )
            self.assertEqual((s_c, s_g), (0.0, None), bname)

    def test_p1_9b_manifest_json_rejected_as_g2_receipt(self):
        pilot2 = json.loads((REG_DIR / "pilot2_g0_manifest.json").read_text(encoding="utf-8"))
        bname = pilot2["workload_buckets"][0]
        bucket = {
            "measured": True, "contracted": True, "g2_passed": True, "ms_step": 50.0,
            "lossless": False, "numerics_mode": "BOUNDED",
            "manifest_name": pilot2["name"], "workload_bucket": bname,
            "receipt": "arcane/include/kernels/registry/shared_attn_ssm_g0_manifest.json",
        }
        s_c, s_g = ledgers_mod.compute_shares(
            {"t_total_dev_ms_step": 100.0, "g2_buckets": [bucket]},
            "optin", {pilot2["name"]: pilot2}, root=ROOT,
        )
        self.assertEqual((s_c, s_g), (0.5, None))
        # Failing verdict JSON must also be rejected.
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "fail_receipt.json"
            bad.write_text('{"verdict": "BLOCK", "g2": "fail"}', encoding="utf-8")
            self.assertFalse(ledgers_mod._receipt_exists_on_disk({"receipt": str(bad)}, Path(td)))

    def test_p1_10_adjacent_switch_flags_cannot_enter_lossless(self):
        fams = [f"fam_{i}" for i in range(1, 13)]
        for bad_flags in (
            "--think --mode balanced --kv f16",
            "--think --kv q8_0 --mode lossless",
            "mode=lossless kv=f16 --think --mode balanced",
        ):
            b = _synthetic_baselines(fams)
            b["lossless_ledger"][0]["flags"] = bad_flags
            with self.assertRaises(ValueError, msg=bad_flags):
                ledgers_mod.build_ledgers(b, {}, {}, [], roster_ids=fams, root=ROOT)
            run = {"rc": 0, "decode_line": f"ok {bad_flags} tokens_sha256=abc"}
            self.assertFalse(ledgers_mod._lossless_run_ok(run), bad_flags)

    def test_r3_p2_a_duplicate_family_with_invalid_first_row_rejected(self):
        fams = [f"fam_{i}" for i in range(1, 13)]
        b = _synthetic_baselines(fams)
        untagged = dict(b["lossless_ledger"][0])
        del untagged["ledger"]
        b["lossless_ledger"].insert(0, untagged)
        with self.assertRaises(ValueError):
            ledgers_mod.build_ledgers(b, {}, {}, [], roster_ids=fams, root=ROOT)
        b2 = _synthetic_baselines(fams)
        untagged_o = dict(b2["optin_ledger"][0])
        del untagged_o["ledger"]
        b2["optin_ledger"].insert(0, untagged_o)
        with self.assertRaises(ValueError):
            ledgers_mod.build_ledgers(b2, {}, {}, [], roster_ids=fams, root=ROOT)

    def test_p2_1_hex_float_digit_separators_keep_declarations(self):
        for lit in ("0xAB'CDp1'2", "0xAB'CDp+1'2", "0xAB'CDp-1'2", "1.5e+1'0", "0xAB'CD", "0b10'01"):
            src = f"constexpr double x = {lit};\ninline int survivor();\n"
            syms = scanner.extract_exported_symbols(src)
            self.assertIn("survivor", syms, lit)
        # Identifier-prefixed char literals stay char literals.
        self.assertFalse(scanner._is_digit_separator("auto c = p'a';", 11))

    def test_r2_p1_a_scope_aware_unqualified_matching(self):
        header = "namespace b70 { namespace sub_ns { void launch_down(); } }"
        by_ns = scanner._extract_declared_by_ns(header)
        code_outer = "namespace b70 { void f() { int launch_down = 0; (void)launch_down; } }"
        open_ns, using_syms = scanner._file_open_namespaces_and_usings(code_outer)
        tokens = set(scanner._IDENT_RE.findall(code_outer))
        qrefs = scanner._file_qualified_refs(code_outer)
        self.assertEqual(
            scanner._match_file_to_header(tokens, qrefs, by_ns, open_ns=open_ns, using_syms=using_syms),
            set(),
        )
        code_qual = "namespace b70 { void f() { sub_ns::launch_down(); } }"
        open_ns2, using_syms2 = scanner._file_open_namespaces_and_usings(code_qual)
        self.assertEqual(
            scanner._match_file_to_header(
                set(scanner._IDENT_RE.findall(code_qual)),
                scanner._file_qualified_refs(code_qual),
                by_ns, open_ns=open_ns2, using_syms=using_syms2,
            ),
            {"launch_down"},
        )
        code_using = "namespace b70 { using sub_ns::launch_down; void f() { launch_down(); } }"
        open_ns3, using_syms3 = scanner._file_open_namespaces_and_usings(code_using)
        self.assertEqual(
            scanner._match_file_to_header(
                set(scanner._IDENT_RE.findall(code_using)),
                scanner._file_qualified_refs(code_using),
                by_ns, open_ns=open_ns3, using_syms=using_syms3,
            ),
            {"launch_down"},
        )

    def test_r4_oracle_and_manifest_doc_fixes(self):
        oracles = {
            o["oracle_id"]: o
            for o in json.loads((REG_DIR / "oracles_v0.json").read_text(encoding="utf-8"))["oracles"]
        }
        q8_dom = oracles["q8_planar_gemm_fp16_dpas_v0"]["input_domain"]
        self.assertIn("16777216 (2^24)", q8_dom)
        self.assertIn("4194304 (2^22)", q8_dom)
        iq12_dom = oracles["xe2_iq12_moe_dpas_m8"]["input_domain"]
        self.assertIn("K<=2304", iq12_dom)
        self.assertNotIn("K<=2048", iq12_dom)
        qsa_dom = oracles["xe2_qsa_score_fast"]["input_domain"]
        self.assertIn("every pool index b in [0, nv)", qsa_dom)
        self.assertNotIn("with pool indices >= n_top_pool per kernel gather", qsa_dom)
        am = json.loads((REG_DIR / "shared_attn_ssm_g0_manifest.json").read_text(encoding="utf-8"))
        slm_line = am["slm_scratch_bytes_per_wg"]["xe2_gqa_fa_xmx_ext"]
        self.assertIn("25,984 B at HD256/H_WG2", slm_line)
        self.assertIn("41,792 B at HD512/H_WG1", slm_line)

    def test_r5_p1_9b_failing_receipt_values_rejected(self):
        pilot2 = json.loads((REG_DIR / "pilot2_g0_manifest.json").read_text(encoding="utf-8"))
        bname = pilot2["workload_buckets"][0]
        for payload in (
            '{"verdict": false}',
            '{"g2": "fail"}',
            '{"g2": false}',
            '{"g2": 0}',
            '{"g2": "pass=false"}',
            '{"g2": {"status": "rejected"}}',
            '{"g2": {"checks": ["rejected"]}}',
            '{"g2": "pass", "checks": ["rejected"]}',
            '{"g2": "pass", "checks": []}',
            '{"g2": "pass", "verification": "rejected"}',
            '{"g2": "pass", "checks": [null]}',
            '{"checks": [{"passed": false}]}',
            '{"checks": ["rejected"]}',
            '{"checks": [false]}',
            '{"ok": false, "evidence": {"x": 1}}',
            '{"passed": false, "checks": ["ok"]}',
            '{"g2_passed": false, "verification": "ok"}',
            '{"g2": {"status": "failed"}}',
        ):
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "bad.json"
                p.write_text(payload, encoding="utf-8")
                bucket = {
                    "measured": True, "contracted": True, "g2_passed": True, "ms_step": 50.0,
                    "lossless": False, "numerics_mode": "BOUNDED",
                    "manifest_name": pilot2["name"], "workload_bucket": bname,
                    "receipt": str(p),
                }
                s_c, s_g = ledgers_mod.compute_shares(
                    {"t_total_dev_ms_step": 100.0, "g2_buckets": [bucket]},
                    "optin", {pilot2["name"]: pilot2}, root=Path(td),
                )
                self.assertEqual((s_c, s_g), (0.5, None), payload)
        # Bare self-asserted receipts without #741/#746 provenance & raw pairs MUST be rejected!
        for bare_payload in (
            '{"g2": "pass"}',
            '{"g2": "pass2"}',
            '{"g2": "pass", "checks": [{"name": "a", "passed": true}]}',
        ):
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "bare.json"
                p.write_text(bare_payload, encoding="utf-8")
                bucket = {
                    "measured": True, "contracted": True, "g2_passed": True, "ms_step": 50.0,
                    "lossless": False, "numerics_mode": "BOUNDED",
                    "manifest_name": pilot2["name"], "workload_bucket": bname,
                    "receipt": str(p),
                }
                s_c, s_g = ledgers_mod.compute_shares(
                    {"t_total_dev_ms_step": 100.0, "g2_buckets": [bucket]},
                    "optin", {pilot2["name"]: pilot2}, root=Path(td),
                )
                self.assertEqual((s_c, s_g), (0.5, None), bare_payload)

        # Receipts carrying valid #741 provenance + #746 strict P evidence promote cleanly!
        for ok_obj in (
            _valid_strict_p_abba_receipt({"g2": "pass"}),
            _valid_strict_p_zd_receipt({"g2": "pass2"}),
            _valid_strict_p_abba_receipt({"g2": "pass", "checks": [{"name": "a", "passed": True}]}),
        ):
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "ok.json"
                p.write_text(json.dumps(ok_obj), encoding="utf-8")
                bucket = {
                    "measured": True, "contracted": True, "g2_passed": True, "ms_step": 50.0,
                    "lossless": False, "numerics_mode": "BOUNDED",
                    "manifest_name": pilot2["name"], "workload_bucket": bname,
                    "receipt": str(p),
                }
                s_c, s_g = ledgers_mod.compute_shares(
                    {"t_total_dev_ms_step": 100.0, "g2_buckets": [bucket]},
                    "optin", {pilot2["name"]: pilot2}, root=Path(td),
                )
                self.assertEqual((s_c, s_g), (0.5, 1.0))

    def test_r5_p2_1_identifier_operator_and_leading_dot_float(self):
        for lit in (
            "p+1'000", "p-0xAB'CD", "p+1.5e+1'0", ".5e+1'0", "size-1'000",
            "0xAB'CDp1'2", "0xAB'CDp+1'2", "0xAB'CDp-1'2", "0xAB'CD", "0b10'01",
        ):
            src = f"constexpr auto x = {lit};\ninline int survivor();\n"
            idx = src.index("'")
            self.assertTrue(scanner._is_digit_separator(src, idx), lit)
            syms = scanner.extract_exported_symbols(src)
            self.assertIn("survivor", syms, lit)
        for bad in ("auto c = u8'a';", "auto c = L'a';", "auto c = p'a';"):
            self.assertFalse(scanner._is_digit_separator(bad, bad.index("'")), bad)

    def test_r5_r2_p1_a_block_scoped_using_alias_and_chain_segments(self):
        # (a) Sibling function leakage blocked: using namespace inside f1() cannot credit local in f2().
        header = "namespace b70 { namespace sub { void inner_fn(); } }"
        by_ns = scanner._extract_declared_by_ns(header)
        code = (
            "namespace b70 {\n"
            "  void f1() { using namespace sub; }\n"
            "  void f2() { int inner_fn = 0; (void)inner_fn; }\n"
            "}\n"
        )
        pos_map = {}
        for m in scanner._IDENT_RE.finditer(code):
            pos_map.setdefault(m.group(0), []).append(m.start())
        ns_spans, usym_spans = scanner._file_scope_index(code)
        self.assertEqual(
            scanner._match_file_to_header(
                set(pos_map), scanner._file_qualified_refs(code), by_ns,
                ident_positions=pos_map, ns_spans=ns_spans, using_sym_spans=usym_spans,
            ),
            set(),
        )
        # (b) Alias-resolved using namespace inside f1() matches inner_fn used inside f1().
        code_alias = (
            "namespace b70::caller {\n"
            "  namespace at = ::b70::sub;\n"
            "  void f1() { using namespace at; inner_fn(); }\n"
            "}\n"
        )
        pos_map2 = {}
        for m in scanner._IDENT_RE.finditer(code_alias):
            pos_map2.setdefault(m.group(0), []).append(m.start())
        ns_spans2, usym_spans2 = scanner._file_scope_index(code_alias)
        self.assertEqual(
            scanner._match_file_to_header(
                set(pos_map2), scanner._file_qualified_refs(code_alias), by_ns,
                ident_positions=pos_map2, ns_spans=ns_spans2, using_sym_spans=usym_spans2,
            ),
            {"inner_fn"},
        )
        # (c) Intermediate qualified chain segment a::b::MyEnum::VAL matches MyEnum.
        qrefs = scanner._file_qualified_refs("auto x = a::b::MyEnum::VAL;")
        self.assertTrue(any("a::b" in quals and sym == "MyEnum" for quals, sym in qrefs), qrefs)
        # (d) Live repo: xe2_dsv41_mla_qtile.hpp restores deepseek41 count >= 4.
        cons = json.loads((ROOT / "results/ikc-direct-consumers-phase2-v0.json").read_text(encoding="utf-8"))
        qtile = next(r for r in cons["headers"] if r["header"].endswith("xe2_dsv41_mla_qtile.hpp"))
        self.assertGreaterEqual(qtile["matched_symbol_count_by_family"]["deepseek41"], 4)

    def test_r6_member_access_preserves_scope_offsets_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "spec/ikc").mkdir(parents=True)
            (root / "spec/ikc/roster_12_families_v0.json").write_text(
                json.dumps({"families": [{"id": "fam_a"}, {"id": "fam_b"}]}),
                encoding="utf-8",
            )
            (root / "arcane/include/kernels/attention").mkdir(parents=True)
            (root / "arcane/include/kernels/attention/sub_h.hpp").write_text(
                "namespace b70 { namespace sub { void inner_fn(); } }\n",
                encoding="utf-8",
            )
            (root / "arcane/src/models").mkdir(parents=True)
            (root / "arcane/src/models/fam_a_graph.hpp").write_text(
                '#include "sub_h.hpp"\nnamespace b70 { void call() { sub::inner_fn(); } }\n',
                encoding="utf-8",
            )
            (root / "arcane/src/models/fam_b_graph.hpp").write_text(
                '#include "sub_h.hpp"\n'
                "namespace b70 {\n"
                "    struct S { int some_long_member_name; };\n"
                "    void f1(S x) { using namespace sub; (void)x.some_long_member_name; }\n"
                "    void f2() { int inner_fn = 0; (void)inner_fn; }\n"
                "}\n",
                encoding="utf-8",
            )
            doc = scanner.scan_repository(root)
            row = next(r for r in doc["headers"] if r["header"].endswith("sub_h.hpp"))
            self.assertEqual(row["direct_symbol_families"], ["fam_a"])
            self.assertFalse(row["g3_eligible"])


class Phase2D2LedgerMergeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baselines = json.loads((ROOT / ledgers_mod.DEFAULT_BASELINES).read_text(encoding="utf-8"))
        cls.roster_ids = [f["id"] for f in json.loads((ROOT / ledgers_mod.DEFAULT_ROSTER).read_text(encoding="utf-8"))["families"]]
        cls.base_rows = {}
        for side, kind in (("lossless_ledger", "lossless"), ("optin_ledger", "optin")):
            for r in cls.baselines[side]:
                cls.base_rows[(r["family"], kind)] = r

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.manifests = []

    def tearDown(self):
        self._tmp.cleanup()

    def _entry(self, fam, kind="lossless", t_total=12.5):
        brow = self.base_rows[(fam, kind)]
        is_video = brow.get("modality") == "video"
        kv = brow.get("kv")
        if is_video:
            mode = "EXACT" if (fam == "ltx25" or kind == "lossless") else "LOSSY"
        elif kind == "lossless":
            mode = "lossless"
        else:
            mt = ledgers_mod._token_values(str(brow.get("flags") or ""), "mode")
            mode = sorted(mt)[0] if mt else ("LOSSY" if "vae-bf16" in str(brow.get("flags")) else "optin")
        sha = brow.get("tokens_sha256")
        prof0 = {
            "rc": 0, "mode": mode, "kv": kv, "prof_lines": 0,
            "new_gpu_faults": 0, "journal_new_faults": 0, "journal_new_errors": 0, "journal_available": True,
        }
        prof1 = {
            "rc": 0, "mode": mode, "kv": kv, "t_total_dev_ms_step": t_total,
            "new_gpu_faults": 0, "journal_new_faults": 0, "journal_new_errors": 0, "journal_available": True,
        }
        if kind == "lossless" and not is_video and isinstance(sha, str):
            prof0["tokens_sha256"] = sha
            prof1["tokens_sha256"] = sha
        breakdown = {"op_buckets_ms_step": {"attn": 4.0}, "collective_waits_ms_step": 0.5}
        entry = {
            "mode": mode,
            "kv": kv,
            "t_total_dev_ms_step": t_total,
            "t_total_dev_status": "measured_phase2d2_device_timestamps",
            "prof0": prof0,
            "prof1": prof1,
            "dev_prof_breakdown": breakdown,
        }
        if is_video:
            breakdown["video_vae_ms"] = 40.0
            breakdown["dit_dev_ms_step"] = float(t_total) if isinstance(t_total, (int, float)) and not isinstance(t_total, bool) and t_total > 0 else None
            oh = ({"rgb_frames": "a" * 64, "audio_48k": "b" * 64} if fam == "ltx25"
                  else {"rgb24": "c" * 64, "wav": "d" * 64})
            prof0["receipt_ok"] = True
            prof1["receipt_ok"] = True
            prof0["output_hashes"] = dict(oh)
            prof1["output_hashes"] = dict(oh)
            if fam == "ltx25":
                sw = kind == "optin"
                entry["use_l0_256grf_gemm"] = sw
                prof0["use_l0_256grf_gemm"] = sw
                prof1["use_l0_256grf_gemm"] = sw
            elif fam == "minimax_h3":
                sw = kind == "optin"
                entry["vae_bf16"] = sw
                prof0["vae_bf16"] = sw
                prof1["vae_bf16"] = sw
        if isinstance(sha, str):
            entry["tokens_sha256"] = sha
        return entry

    def _build(self, payload, with_campaign=True):
        p = copy.deepcopy(payload)
        if with_campaign and isinstance(p, dict):
            p.setdefault("aborted", False)
            p.setdefault("ok", True)
            p.setdefault("journal_available", True)
            p.setdefault("TOTAL_NEW_GPU_FAULTS", 0)
            p.setdefault("TOTAL_NEW_JOURNAL_ERRORS", 0)
        return ledgers_mod.build_ledgers(
            copy.deepcopy(self.baselines), {}, {}, self.manifests,
            roster_ids=self.roster_ids, root=self.root, phase2d2=p,
        )

    def _row(self, doc, fam, kind="lossless"):
        key = "lossless_ledger" if kind == "lossless" else "optin_ledger"
        return next(r for r in doc[key] if r["family"] == fam)

    def test_v2_positive_merge_share_recompute_and_dynamic_gaps(self):
        payload = {
            "families": {
                "deepseek41": {"lossless": self._entry("deepseek41", "lossless", t_total=100.0)},
                "ltx25": {"lossless": self._entry("ltx25", "lossless", t_total=1800.0)},
                "minimax_h3": {"optin": self._entry("minimax_h3", "optin", t_total=9000.0)},
            }
        }
        doc = self._build(payload)
        self.assertEqual(doc["schema"], "ikc-ledgers-phase2-v2")

        d_ll = self._row(doc, "deepseek41", "lossless")
        self.assertAlmostEqual(d_ll["t_total_dev_ms_step"], 100.0)
        self.assertEqual(d_ll["t_total_dev_status"], "measured_phase2d2_device_timestamps")
        self.assertEqual(d_ll["dev_prof_breakdown"]["collective_waits_ms_step"], 0.5)
        # P1-12: DeepSeek supplied collective-wait / H2D values NEVER populate the ledger columns.
        self.assertIsNone(d_ll["collective_waits_ms_step"])
        self.assertIsNone(d_ll["h2d_staging_ms_step"])
        self.assertTrue(d_ll["source_receipt"])
        self.assertIsNotNone(d_ll["S_contracted"])
        self.assertIsNone(d_ll["S_g2_passed"])
        self.assertIn("S_g2_passed is null", d_ll["phase2_gap_reason"])
        self.assertNotIn("deepseek41 RAM-safe device span missing", d_ll["phase2_gap_reason"])

        ltx = self._row(doc, "ltx25", "lossless")
        self.assertIsNone(ltx["kv"])
        self.assertAlmostEqual(ltx["t_total_dev_ms_step"], 1800.0)

        h3_opt = self._row(doc, "minimax_h3", "optin")
        self.assertAlmostEqual(h3_opt["t_total_dev_ms_step"], 9000.0)
        self.assertEqual(h3_opt["quality_class"], "LOSSY")

        # Contracted share uses the updated full-device denominator (recomputed, never cached from baseline).
        self.manifests = [{
            "name": "m_stab", "status": "experimental",
            "workload_buckets": ["b_a"],
            "oracle_kind": "arithmetic", "numerics_mode": "EXACT", "mode": "EXACT",
            "oracle_id": "iqfast_exact_fp32",
            "reference_arithmetic_bound": True, "lossless": True, "called_lossless": True,
        }]
        b = copy.deepcopy(self.baselines)
        b_row = next(r for r in b["lossless_ledger"] if r["family"] == "deepseek41")
        b_row["g2_buckets"] = [{
            "ms_step": 50.0, "measured": True, "lossless": True, "g2_passed": True,
            "contracted": True, "manifest_name": "m_stab", "workload_bucket": "b_a",
            "numerics_mode": "EXACT", "receipt": str(self.root / "nonexistent.json"),
        }]
        payload2 = {
            "aborted": False, "ok": True, "journal_available": True,
            "TOTAL_NEW_GPU_FAULTS": 0, "TOTAL_NEW_JOURNAL_ERRORS": 0,
            "deepseek41": {"lossless": self._entry("deepseek41", "lossless", t_total=200.0)},
        }
        # Also accept top-level family mapping without families wrapper.
        doc2 = ledgers_mod.build_ledgers(
            b, {}, {}, self.manifests, roster_ids=self.roster_ids, root=self.root, phase2d2=payload2,
        )
        r2 = self._row(doc2, "deepseek41", "lossless")
        self.assertAlmostEqual(r2["t_total_dev_ms_step"], 200.0)
        self.assertAlmostEqual(r2["S_contracted"], 0.25)
        self.assertIsNone(r2["S_g2_passed"])  # unverified G2 receipt never counts

        # deepseek41 optin not measured -> remaining gap item narrows ledgers to optin_ledger.
        gaps = {g["id"]: g for g in doc["phase2_gaps"]}
        self.assertEqual(gaps["deepseek41_ram_safe_device_span_and_optin"]["ledgers"], ["optin_ledger"])
        self.assertIn("nemochonk_host_ram_waiver", gaps)
        self.assertIn("s_g2_passed_verified_g2_receipts", gaps)

    def test_v2_negative_fail_closed_rejections(self):
        def bad_rc_prof1(e):
            e["prof1"]["rc"] = 1

        def bad_rc_prof0(e):
            e["prof0"]["rc"] = 124

        def bad_rc_bool(e):
            e["rc"] = False

        def bad_mode_entry(e):
            e["mode"] = "balanced"

        def bad_mode_run(e):
            e["prof1"]["mode"] = "LOSSY"

        def bad_kv_llm(e):
            e["kv"] = "q8_0"

        def bad_kv_run(e):
            e["prof0"]["kv"] = "fp8"

        def bad_sha_prof0(e):
            e["prof0"]["tokens_sha256"] = "0" * 64

        def bad_sha_prof1(e):
            e["prof1"]["tokens_sha256"] = "f" * 64

        def bad_sha_top(e):
            e["tokens_sha256"] = ""

        mutators = [
            ("rc_prof1", bad_rc_prof1), ("rc_prof0", bad_rc_prof0), ("rc_bool", bad_rc_bool),
            ("mode_entry", bad_mode_entry), ("mode_run", bad_mode_run),
            ("kv_llm", bad_kv_llm), ("kv_run", bad_kv_run),
            ("sha_prof0", bad_sha_prof0), ("sha_prof1", bad_sha_prof1), ("sha_top", bad_sha_top),
        ]
        for name, mut in mutators:
            with self.subTest(case=name):
                e = self._entry("deepseek41", "lossless", t_total=25.0)
                mut(e)
                doc = self._build({"families": {"deepseek41": {"lossless": e}}})
                row = self._row(doc, "deepseek41", "lossless")
                self.assertIsNone(row["t_total_dev_ms_step"])
                self.assertIsNone(row["S_contracted"])
                self.assertIsNone(row["S_g2_passed"])
                self.assertTrue(row.get("phase2d2_status", "").startswith("rejected:"))

        # Video kv=None on lossless cannot be laundered with a KV value.
        with self.subTest(case="video_kv_nonnull"):
            e = self._entry("ltx25", "lossless")
            e["kv"] = "f16"
            doc = self._build({"ltx25": {"lossless": e}})
            self.assertIsNone(self._row(doc, "ltx25", "lossless")["t_total_dev_ms_step"])

        # Opt-In flags (balanced) rejected on lossless ledger even with lossless-shaped KV.
        with self.subTest(case="optin_into_lossless"):
            e = self._entry("deepseek41", "optin")
            e["kv"] = "f16"
            doc = self._build({"deepseek41": {"lossless": e}})
            self.assertIsNone(self._row(doc, "deepseek41", "lossless")["t_total_dev_ms_step"])

        for bad_t in (float("nan"), float("inf"), float("-inf"), -1.0, 0.0, True, False, "12.5"):
            with self.subTest(case=f"t_total={bad_t!r}"):
                e = self._entry("deepseek41", "lossless", t_total=25.0)
                e["t_total_dev_ms_step"] = bad_t  # masks a valid prof1 value: must still fail closed
                doc = self._build({"families": {"deepseek41": {"lossless": e}}})
                row = self._row(doc, "deepseek41", "lossless")
                self.assertIsNone(row["t_total_dev_ms_step"])
                self.assertIsNone(row["S_g2_passed"])
                self.assertTrue(row.get("phase2d2_status", "").startswith("rejected:"))

        with self.subTest(case="t_total_fallback_nan"):
            e = self._entry("deepseek41", "lossless")
            del e["t_total_dev_ms_step"]
            e["prof1"]["t_total_dev_ms_step"] = float("nan")
            doc = self._build({"families": {"deepseek41": {"lossless": e}}})
            self.assertIsNone(self._row(doc, "deepseek41", "lossless")["t_total_dev_ms_step"])

    def test_v2_nemochonk_waiver_and_g2_never_laundered(self):
        fake_nc = {
            "rc": 0, "mode": "lossless", "kv": "f16", "t_total_dev_ms_step": 5.0,
            "tokens_sha256": self.base_rows[("nemochonk", "lossless")]["tokens_sha256"],
            "prof0": {"rc": 0, "mode": "lossless", "kv": "f16",
                      "tokens_sha256": self.base_rows[("nemochonk", "lossless")]["tokens_sha256"]},
            "prof1": {"rc": 0, "mode": "lossless", "kv": "f16",
                      "tokens_sha256": self.base_rows[("nemochonk", "lossless")]["tokens_sha256"]},
            "g2_buckets": [{"ms_step": 5.0, "g2_passed": True}],
        }
        doc = self._build({"families": {"nemochonk": {"lossless": fake_nc}}})
        for kind in ("lossless", "optin"):
            r = self._row(doc, "nemochonk", kind)
            self.assertEqual(r["status"], "host_ram_unavailable_on_6card_lab")
            self.assertEqual(r["waiver"], "host_ram_unavailable_on_6card_lab")
            self.assertEqual(r["pinned_receipt"], "results/nemochonk-1x-wave7.md")
            self.assertEqual(r["source_receipt"], "results/nemochonk-1x-wave7.md")
            self.assertIsNone(r["t_total_dev_ms_step"])
            self.assertIsNone(r["S_g2_passed"])
            self.assertNotIn("g2_buckets", r)
            self.assertIn("host_ram_unavailable_on_6card_lab", r["phase2_gap_reason"])
            self.assertIn("results/nemochonk-1x-wave7.md", r["phase2_gap_reason"])

    def test_cli_default_byte_identical_and_phase2d2_schema(self):
        v1_out = self.root / "v1.json"
        with contextlib.redirect_stdout(io.StringIO()):
            rc = ledgers_mod.main(["--root", str(ROOT), "--out", str(v1_out)])
        self.assertEqual(rc, 0)
        self.assertEqual(v1_out.read_bytes(), (ROOT / "results/ikc-ledgers-phase2-v1.json").read_bytes())

        p2d2 = {
            "aborted": False, "ok": True, "journal_available": True,
            "TOTAL_NEW_GPU_FAULTS": 0, "TOTAL_NEW_JOURNAL_ERRORS": 0,
            "families": {"deepseek41": {"lossless": self._entry("deepseek41", "lossless", t_total=77.0)}},
        }
        p2d2_path = self.root / "live.json"
        p2d2_path.write_text(json.dumps(p2d2), encoding="utf-8")
        v2_out = self.root / "v2.json"
        with contextlib.redirect_stdout(io.StringIO()):
            rc = ledgers_mod.main([
                "--root", str(ROOT), "--phase2d2", str(p2d2_path),
                "--schema", "ikc-ledgers-phase2-v2", "--out", str(v2_out),
            ])
        self.assertEqual(rc, 0)
        v2 = json.loads(v2_out.read_text(encoding="utf-8"))
        self.assertEqual(v2["schema"], "ikc-ledgers-phase2-v2")
        self.assertAlmostEqual(self._row(v2, "deepseek41", "lossless")["t_total_dev_ms_step"], 77.0)

    def test_p0_2_campaign_fault_abort_and_unknown_totals_reject_whole_merge(self):
        # Six otherwise-valid lossless arms so partial-campaign merging would be obvious.
        base = {
            "aborted": False, "ok": True, "journal_available": True,
            "TOTAL_NEW_GPU_FAULTS": 0, "TOTAL_NEW_JOURNAL_ERRORS": 0,
            "families": {
                fam: {"lossless": self._entry(fam, "lossless", t_total=25.0)}
                for fam in ("dense", "mla_moe", "inkling2", "deepseek41", "ltx25", "minimax_h3")
            },
        }
        muts = [
            # Campaign-level failures.
            lambda d: d.update(aborted=True),
            lambda d: d.update(aborted=None),
            lambda d: d.update(ok=False),
            lambda d: d.update(ok=None),
            lambda d: d.update(TOTAL_NEW_GPU_FAULTS=1),
            lambda d: d.update(TOTAL_NEW_GPU_FAULTS=-1),
            lambda d: d.update(TOTAL_NEW_GPU_FAULTS=None),
            lambda d: d.update(TOTAL_NEW_GPU_FAULTS=True),
            lambda d: d.pop("TOTAL_NEW_GPU_FAULTS"),
            lambda d: d.update(TOTAL_NEW_JOURNAL_ERRORS=2),
            lambda d: d.pop("TOTAL_NEW_JOURNAL_ERRORS"),
            lambda d: d.update(total_new_gpu_faults=3),
            lambda d: d.update(journal_available=False),
            # Six Astra R2 campaign-fault fixtures (+ variants): per-run fault -> whole campaign rejected.
            lambda d: d["families"]["ltx25"]["lossless"]["prof1"].update(new_gpu_faults=1),
            lambda d: d["families"]["ltx25"]["lossless"]["prof0"].update(journal_new_faults=None),
            lambda d: [r.pop(k, None) for r in (d["families"]["ltx25"]["lossless"]["prof1"],)
                       for k in ("new_gpu_faults", "journal_new_faults", "journal_new_errors")],
            lambda d: d["families"]["ltx25"]["lossless"]["prof1"].update(journal_new_errors=1),
            lambda d: d["families"]["ltx25"]["lossless"]["prof1"].update(journal_available=False),
            lambda d: d["families"]["ltx25"]["lossless"]["prof0"].update(journal_new_errors=None),
            lambda d: d["families"]["ltx25"]["lossless"]["prof0"].update(new_gpu_faults=True),
            lambda d: d["families"]["ltx25"]["lossless"]["prof1"].pop("journal_new_errors"),
            # Earlier arms otherwise clean: fault in one later run must still reject the ENTIRE campaign (0 merged).
            lambda d: d["families"]["minimax_h3"]["lossless"]["prof1"].update(journal_new_errors=1),
        ]
        for i, mut in enumerate(muts):
            with self.subTest(case=f"camp_{i}"):
                d = copy.deepcopy(base)
                mut(d)
                doc = self._build(d, with_campaign=False)
                self.assertTrue(doc["phase2d2_campaign_rejected"])
                self.assertEqual(doc["phase2d2_merged_records"], 0)
                for side in ("lossless_ledger", "optin_ledger"):
                    for r in doc[side]:
                        if r["family"] != "nemochonk":
                            self.assertTrue(r["phase2d2_status"].startswith("rejected:"))
                self.assertIsNone(self._row(doc, "deepseek41", "lossless")["t_total_dev_ms_step"])
                # CLI refuses to write any v2 file on campaign fault and exits non-zero.
                p = self.root / f"bad_{i}.json"
                p.write_text(json.dumps(d), encoding="utf-8")
                out = self.root / f"should_not_exist_{i}.json"
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = ledgers_mod.main(["--root", str(ROOT), "--phase2d2", str(p), "--out", str(out)])
                self.assertNotEqual(rc, 0)
                self.assertFalse(out.exists())

    def test_p1_6_both_runs_and_all_three_shas_required(self):
        cases = []
        e = self._entry("deepseek41", "lossless"); del e["prof0"]; cases.append(("no_prof0", e))
        e = self._entry("deepseek41", "lossless"); e["prof0"] = None; cases.append(("null_prof0", e))
        e = self._entry("deepseek41", "lossless"); del e["prof1"]; cases.append(("no_prof1", e))
        e = self._entry("deepseek41", "lossless"); e["prof1"] = [1]; cases.append(("list_prof1", e))
        e = self._entry("deepseek41", "lossless"); del e["tokens_sha256"]; cases.append(("no_top_sha", e))
        e = self._entry("deepseek41", "lossless"); del e["prof0"]["tokens_sha256"]; cases.append(("no_p0_sha", e))
        e = self._entry("deepseek41", "lossless"); del e["prof1"]["tokens_sha256"]; cases.append(("no_p1_sha", e))
        e = self._entry("deepseek41", "lossless"); e["prof0"]["rc"] = False; cases.append(("bool_p0_rc", e))
        for name, ent in cases:
            with self.subTest(case=name):
                doc = self._build({"families": {"deepseek41": {"lossless": ent}}})
                self.assertIsNone(self._row(doc, "deepseek41", "lossless")["t_total_dev_ms_step"])

    def test_p1_7_exact_mode_kv_ledger_and_duplicate_identity(self):
        # bf16 != f16 and explicit null run kv on LLM rejected.
        for mut in (
            lambda e: e.update(kv="bf16"),
            lambda e: e["prof1"].update(kv=None),
            lambda e: e["prof0"].update(kv="fp16"),
        ):
            e = self._entry("deepseek41", "lossless")
            mut(e)
            self.assertIsNone(self._row(self._build({"families": {"deepseek41": {"lossless": e}}}), "deepseek41", "lossless")["t_total_dev_ms_step"])

        # LOSSY against pinned balanced rejected on entry and runs.
        for where in ("entry", "prof1"):
            e = self._entry("deepseek41", "optin")
            e["mode"] = "balanced"
            if where == "entry":
                e["mode"] = "LOSSY"
            else:
                e["prof1"]["mode"] = "LOSSY"
            self.assertIsNone(self._row(self._build({"families": {"deepseek41": {"optin": e}}}), "deepseek41", "optin")["t_total_dev_ms_step"])

        # Unknown or contradictory ledger IDs never try both ledgers.
        for bad_lk in ("bogus", "optin"):
            e = self._entry("deepseek41", "lossless")
            e["ledger"] = bad_lk
            doc = self._build({"families": {"deepseek41": {"lossless": e}}})
            self.assertIsNone(self._row(doc, "deepseek41", "lossless")["t_total_dev_ms_step"])
            self.assertTrue(self._row(doc, "deepseek41", "lossless")["phase2d2_status"].startswith("rejected:"))
        e = self._entry("deepseek41", "lossless")  # no ledger field under a flat family key -> must not guess both
        doc = self._build({"measurements": [{**e, "family": "deepseek41"}]})
        self.assertIsNone(self._row(doc, "deepseek41", "lossless")["t_total_dev_ms_step"])

        # Duplicate (family, ledger) records: later invalid duplicate must also discard earlier valid record.
        good = self._entry("deepseek41", "lossless", t_total=11.0)
        bad = self._entry("deepseek41", "lossless", t_total=float("nan"))
        doc = self._build({
            "families": {"deepseek41": {"lossless": good}},
            "measurements": [{**bad, "family": "deepseek41", "ledger": "lossless"}],
        })
        r = self._row(doc, "deepseek41", "lossless")
        self.assertIsNone(r["t_total_dev_ms_step"])
        self.assertTrue(r["phase2d2_status"].startswith("rejected: duplicate"))
        doc2 = self._build({"measurements": [
            {**good, "family": "deepseek41", "ledger": "lossless"},
            {**good, "family": "deepseek41", "ledger": "lossless"},
        ]})
        self.assertIsNone(self._row(doc2, "deepseek41", "lossless")["t_total_dev_ms_step"])

        # Video switch mismatches rejected.
        e = self._entry("ltx25", "lossless"); e["use_l0_256grf_gemm"] = True
        self.assertIsNone(self._row(self._build({"families": {"ltx25": {"lossless": e}}}), "ltx25", "lossless")["t_total_dev_ms_step"])
        e = self._entry("minimax_h3", "optin"); e["vae_bf16"] = False
        self.assertIsNone(self._row(self._build({"families": {"minimax_h3": {"optin": e}}}), "minimax_h3", "optin")["t_total_dev_ms_step"])

    def test_p1_8_nested_timings_and_no_prof0_denominator(self):
        huge = 10 ** 4000
        for bad in (float("nan"), float("inf"), float("-inf"), 0.0, -3.0, True, "5", huge):
            e = self._entry("deepseek41", "lossless", t_total=25.0)
            e["prof1"]["t_total_dev_ms_step"] = bad
            doc = self._build({"families": {"deepseek41": {"lossless": e}}})
            self.assertIsNone(self._row(doc, "deepseek41", "lossless")["t_total_dev_ms_step"])
        # No top-level timing, prof1 missing timing, prof0 valid -> never fall back to prof0.
        e = self._entry("deepseek41", "lossless", t_total=25.0)
        del e["t_total_dev_ms_step"]
        del e["prof1"]["t_total_dev_ms_step"]
        e["prof0"]["t_total_dev_ms_step"] = 25.0
        self.assertIsNone(self._row(self._build({"families": {"deepseek41": {"lossless": e}}}), "deepseek41", "lossless")["t_total_dev_ms_step"])
        # prof1-only timing IS allowed when top-level omitted.
        e = self._entry("deepseek41", "lossless", t_total=31.0)
        del e["t_total_dev_ms_step"]
        self.assertAlmostEqual(
            self._row(self._build({"families": {"deepseek41": {"lossless": e}}}), "deepseek41", "lossless")["t_total_dev_ms_step"],
            31.0,
        )
        e = self._entry("deepseek41", "lossless", t_total=huge)
        self.assertIsNone(self._row(self._build({"families": {"deepseek41": {"lossless": e}}}), "deepseek41", "lossless")["t_total_dev_ms_step"])

    def test_p1_9_v2_default_out_and_schema_protection(self):
        for rel in (
            ledgers_mod.DEFAULT_BASELINES, ledgers_mod.DEFAULT_PHASE2A,
            ledgers_mod.DEFAULT_CONSUMERS, ledgers_mod.DEFAULT_ROSTER,
        ):
            dst = self.root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes((ROOT / rel).read_bytes())
        p2d2 = {
            "aborted": False, "ok": True, "journal_available": True,
            "TOTAL_NEW_GPU_FAULTS": 0, "TOTAL_NEW_JOURNAL_ERRORS": 0,
            "families": {"deepseek41": {"lossless": self._entry("deepseek41", "lossless", t_total=77.0)}},
        }
        src = self.root / "in.json"
        src.write_text(json.dumps(p2d2), encoding="utf-8")
        frozen_v1 = self.root / ledgers_mod.DEFAULT_OUTPUT
        frozen_v1.write_bytes(b"FROZEN_V1_SENTINEL\n")

        with contextlib.redirect_stdout(io.StringIO()):
            rc = ledgers_mod.main(["--root", str(self.root), "--phase2d2", str(src)])
        self.assertEqual(rc, 0)
        v2_default = self.root / ledgers_mod.DEFAULT_OUTPUT_V2
        self.assertTrue(v2_default.is_file())
        self.assertEqual(frozen_v1.read_bytes(), b"FROZEN_V1_SENTINEL\n")

        # Schema mismatch rejected (CLI and API), default path not touched.
        v2_default.unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            rc = ledgers_mod.main(["--root", str(self.root), "--phase2d2", str(src), "--schema", "ikc-ledgers-phase2-v1"])
        self.assertNotEqual(rc, 0)
        self.assertFalse(v2_default.exists())
        with self.assertRaises(ValueError):
            ledgers_mod.build_ledgers(self.baselines, {}, {}, [], roster_ids=self.roster_ids, phase2d2=p2d2, schema="ikc-ledgers-phase2-v1")

        # Explicit --out pointing at frozen v1 refused.
        with contextlib.redirect_stdout(io.StringIO()):
            rc = ledgers_mod.main(["--root", str(self.root), "--phase2d2", str(src), "--out", str(frozen_v1)])
        self.assertNotEqual(rc, 0)
        self.assertEqual(frozen_v1.read_bytes(), b"FROZEN_V1_SENTINEL\n")

        # P1-9 reverse mismatch: --schema ikc-ledgers-phase2-v2 (or any non-v1) WITHOUT --phase2d2 fails closed.
        for bad_schema in ("ikc-ledgers-phase2-v2", "custom-schema"):
            v1_default = self.root / ledgers_mod.DEFAULT_OUTPUT
            with contextlib.redirect_stdout(io.StringIO()):
                rc = ledgers_mod.main(["--root", str(self.root), "--schema", bad_schema])
            self.assertNotEqual(rc, 0)
            self.assertEqual(v1_default.read_bytes(), b"FROZEN_V1_SENTINEL\n")
            out_custom = self.root / f"mislabeled_{bad_schema}.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc2 = ledgers_mod.main(["--root", str(self.root), "--schema", bad_schema, "--out", str(out_custom)])
            self.assertNotEqual(rc2, 0)
            self.assertFalse(out_custom.exists())
            with self.assertRaises(ValueError):
                ledgers_mod.build_ledgers(
                    self.baselines, {}, {}, [], roster_ids=self.roster_ids, schema=bad_schema,
                )

    def test_p1_10_clears_stale_wave73a_accounting(self):
        phase2a = json.loads((ROOT / ledgers_mod.DEFAULT_PHASE2A).read_text(encoding="utf-8"))
        # Confirm baseline Wave-73A row had graphprof/gap fields before v2 merge.
        v1 = ledgers_mod.build_ledgers(
            copy.deepcopy(self.baselines), phase2a, {}, self.manifests,
            roster_ids=self.roster_ids, root=ROOT,
        )
        before = self._row(v1, "mla_moe", "lossless")
        self.assertIn("graphprof_lossless", before)
        self.assertIsNotNone(before["unattributed_gap_ms_step"])

        e = self._entry("mla_moe", "lossless", t_total=2.0)
        payload = {"families": {"mla_moe": {"lossless": e}}}
        payload.update(aborted=False, ok=True, journal_available=True, TOTAL_NEW_GPU_FAULTS=0, TOTAL_NEW_JOURNAL_ERRORS=0)
        doc = ledgers_mod.build_ledgers(
            copy.deepcopy(self.baselines), phase2a, {}, self.manifests,
            roster_ids=self.roster_ids, root=ROOT, phase2d2=payload,
        )
        r = self._row(doc, "mla_moe", "lossless")
        self.assertAlmostEqual(r["t_total_dev_ms_step"], 2.0)
        self.assertIsNone(r["unattributed_gap_ms_step"])
        self.assertIsNone(r["gpu_busy_ms_step"])
        self.assertNotIn("graphprof_lossless", r)

        e2 = self._entry("mla_moe", "lossless", t_total=3.0)
        e2["gpu_busy_ms_step"] = 2.25
        payload2 = {
            "families": {"mla_moe": {"lossless": e2}}, "aborted": False, "ok": True, "journal_available": True,
            "TOTAL_NEW_GPU_FAULTS": 0, "TOTAL_NEW_JOURNAL_ERRORS": 0,
        }
        doc2 = ledgers_mod.build_ledgers(
            copy.deepcopy(self.baselines), phase2a, {}, self.manifests,
            roster_ids=self.roster_ids, root=ROOT, phase2d2=payload2,
        )
        self.assertAlmostEqual(self._row(doc2, "mla_moe", "lossless")["gpu_busy_ms_step"], 2.25)

    def test_p1_11_p1_12_and_p2_3_video_both_spans_deepseek_waits_and_nonfinite(self):
        # Video requires BOTH DiT and VAE span; missing video_vae_ms fails closed and gap stays open.
        e = self._entry("ltx25", "lossless", t_total=100.0)
        del e["dev_prof_breakdown"]["video_vae_ms"]
        doc = self._build({"families": {"ltx25": {"lossless": e}}})
        r = self._row(doc, "ltx25", "lossless")
        self.assertIsNone(r["t_total_dev_ms_step"])
        self.assertTrue(r["phase2d2_status"].startswith("rejected:"))
        self.assertEqual(self._row(self._build({"families": {"ltx25": {"lossless": self._entry("ltx25", "lossless")}}}), "ltx25", "lossless")["t_total_dev_ms_step"], 12.5)

        # DeepSeek host waits stay in breakdown only, never in h2d_staging or collective_waits columns.
        ds = self._entry("deepseek41", "lossless", t_total=50.0)
        ds["dev_prof_breakdown"] = {
            "engram_ms_step": 1.25, "ep_collective_ms_step": 3.5,
            "h2d_staging_ms_step": None, "collective_waits_ms_step": None,
        }
        ds["incomplete_steps"] = 0
        doc = self._build({"families": {"deepseek41": {"lossless": ds}}})
        r = self._row(doc, "deepseek41", "lossless")
        self.assertEqual(r["phase2d2_status"], "merged")
        self.assertIsNone(r["h2d_staging_ms_step"])
        self.assertIsNone(r["collective_waits_ms_step"])
        self.assertAlmostEqual(r["dev_prof_breakdown"]["engram_ms_step"], 1.25)
        self.assertAlmostEqual(r["dev_prof_breakdown"]["ep_collective_ms_step"], 3.5)

        # P1-12: supplied non-null DeepSeek H2D / collective-wait values never populate ledger columns.
        ds2 = self._entry("deepseek41", "lossless", t_total=50.0)
        ds2["h2d_staging_ms_step"] = 12.0
        ds2["collective_waits_ms_step"] = 9.0
        ds2["dev_prof_breakdown"]["h2d_staging_ms_step"] = 7.5
        ds2["dev_prof_breakdown"]["collective_waits_ms_step"] = 4.25
        doc_ds2 = self._build({"families": {"deepseek41": {"lossless": ds2}}})
        r_ds2 = self._row(doc_ds2, "deepseek41", "lossless")
        self.assertEqual(r_ds2["phase2d2_status"], "merged")
        self.assertIsNone(r_ds2["h2d_staging_ms_step"])
        self.assertIsNone(r_ds2["collective_waits_ms_step"])
        self.assertAlmostEqual(r_ds2["dev_prof_breakdown"]["h2d_staging_ms_step"], 7.5)

        # P2-3: blank quality strings, huge ints, nested nonfinite, nested g2_buckets, incomplete_steps.
        def set_q_blank(e): e["quality_class"] = ""
        def set_q_ws(e): e["prof1"]["quality_class"] = "   "
        def set_bd_nan(e): e["dev_prof_breakdown"]["nested"] = [{"x": float("nan")}]
        def set_bd_huge(e): e["dev_prof_breakdown"]["nested"] = 10 ** 5000
        def set_bd_g2(e): e["dev_prof_breakdown"]["g2_buckets"] = [{"ms_step": 1.0}]
        def set_bd_g2_deep(e): e["dev_prof_breakdown"]["a"] = [{"b": {"g2_buckets": [{"ms_step": 1.0}]}}]
        def set_incomplete(e): e["incomplete_steps"] = 2
        def set_inc_bool(e): e["incomplete_steps"] = False
        def set_inc_none(e): e["incomplete_steps"] = None
        def set_inc_nested(e): e["prof1"]["dev_prof_json"] = {"dsv41_verify": {"steps": 17, "incomplete_steps": 17, "dev_ms_step": float("nan")}}
        def set_inc_bd(e): e["dev_prof_breakdown"]["dsv41_phases_ms_step"] = {"dsv41_verify": {"incomplete_steps": 17}}
        for i, mut in enumerate((set_q_blank, set_q_ws, set_bd_nan, set_bd_huge, set_bd_g2, set_bd_g2_deep,
                                 set_incomplete, set_inc_bool, set_inc_none, set_inc_nested, set_inc_bd)):
            e = self._entry("deepseek41", "lossless", t_total=50.0)
            mut(e)
            doc = self._build({"families": {"deepseek41": {"lossless": e}}})
            self.assertIsNone(self._row(doc, "deepseek41", "lossless")["t_total_dev_ms_step"], f"case {i}")

        # P2-3: blank baseline quality_class never raises IndexError; fails with clean ValueError or rejection.
        b_blank = copy.deepcopy(self.baselines)
        next(r for r in b_blank["lossless_ledger"] if r["family"] == "dense")["quality_class"] = "   "
        with self.assertRaises(ValueError):
            ledgers_mod.build_ledgers(b_blank, {}, {}, [], roster_ids=self.roster_ids)
        ok_blank, _ = ledgers_mod.validate_phase2d2_record(
            self._entry("ltx25", "lossless"), "lossless",
            dict(self.base_rows[("ltx25", "lossless")], quality_class=""),
        )
        self.assertFalse(ok_blank)

    def test_p1_7_and_p1_11_per_run_mode_switches_hashes_and_video_timings(self):
        # Missing per-run mode on either run must fail even when entry/top-level mode is present.
        for rk in ("prof0", "prof1"):
            e = self._entry("deepseek41", "lossless")
            del e[rk]["mode"]
            self.assertIsNone(self._row(self._build({"families": {"deepseek41": {"lossless": e}}}), "deepseek41", "lossless")["t_total_dev_ms_step"])
        # Video: receipt_ok missing/False, switch missing on run or only top-level, missing/mismatched hashes.
        vid_mutations = [
            lambda e: e["prof1"].update(receipt_ok=False),
            lambda e: e["prof0"].pop("receipt_ok"),
            lambda e: e["prof1"].pop("use_l0_256grf_gemm"),
            lambda e: (e["prof0"].pop("use_l0_256grf_gemm"), e["prof1"].pop("use_l0_256grf_gemm")),
            lambda e: e["prof1"].update(output_hashes={"rgb_frames": "z" * 64, "audio_48k": "b" * 64}),
            lambda e: e["prof0"].update(output_hashes={}),
            lambda e: e["prof0"].pop("output_hashes"),
            lambda e: e["dev_prof_breakdown"].update(video_vae_ms=float("nan")),
            lambda e: e["dev_prof_breakdown"].update(video_vae_ms=10 ** 4000),
            lambda e: e["dev_prof_breakdown"].update(video_vae_ms=True),
            lambda e: e["dev_prof_breakdown"].update(dit_dev_ms_step=0),
            lambda e: e["dev_prof_breakdown"].update(dit_dev_ms_step=-1.0),
            lambda e: e["dev_prof_breakdown"].update(video_vae_stages_ms={"upload_ms": float("inf")}),
            lambda e: e["dev_prof_breakdown"].update(audio_vae_ms=-4),
            lambda e: e["dev_prof_breakdown"].update(audio_vae_ms=False),
            lambda e: e["dev_prof_breakdown"].update(audio_vae_ms="bogus"),
        ]
        for i, mut in enumerate(vid_mutations):
            with self.subTest(video_case=i):
                e = self._entry("ltx25", "lossless")
                mut(e)
                self.assertIsNone(self._row(self._build({"families": {"ltx25": {"lossless": e}}}), "ltx25", "lossless")["t_total_dev_ms_step"])
            with self.subTest(minimax_video_case=i):
                if i >= 13:
                    em = self._entry("minimax_h3", "lossless")
                    mut(em)
                    self.assertIsNone(self._row(self._build({"families": {"minimax_h3": {"lossless": em}}}), "minimax_h3", "lossless")["t_total_dev_ms_step"])
        # P2-3: 600-deep nested g2_buckets never raises RecursionError; blank Opt-In baseline quality_class raises ValueError.
        deep = {"g2_buckets": {"x": 1}}
        for _ in range(600):
            deep = {"nested": deep}
        e_deep = self._entry("deepseek41", "lossless")
        e_deep["dev_prof_breakdown"]["deep_wrap"] = deep
        ok_deep, _ = ledgers_mod.validate_phase2d2_record(e_deep, "lossless", self.base_rows[("deepseek41", "lossless")])
        self.assertFalse(ok_deep)
        b_opt_blank = copy.deepcopy(self.baselines)
        next(r for r in b_opt_blank["optin_ledger"] if r["family"] == "dense")["quality_class"] = "   "
        with self.assertRaises(ValueError):
            ledgers_mod.build_ledgers(b_opt_blank, {}, {}, [], roster_ids=self.roster_ids)
        # P1-11 merger side: verify phase with incomplete_steps=17 & nan timing fails closed even with valid decode.
        e = self._entry("deepseek41", "lossless", t_total=1.1)
        e["dev_prof_breakdown"]["dsv41_phases_ms_step"] = {
            "dsv41_verify": {"steps": 17, "incomplete_steps": 17, "dev_ms_step": float("nan")},
            "dsv41_decode": {"steps": 1, "incomplete_steps": 0, "dev_ms_step": 1.1},
        }
        # JSON dump/load roundtrip is not needed: merger rejects nonfinite inside breakdown or incomplete_steps directly.
        self.assertIsNone(self._row(self._build({"families": {"deepseek41": {"lossless": e}}}), "deepseek41", "lossless")["t_total_dev_ms_step"])


class Issue741And746ProvenanceAndStrictPTests(unittest.TestCase):
    """Offline regression tests for #741 (Phase 0c provenance, strict schema & fallback wiring)
    and #746 (Wave-72 host-wall non-regression vs strict recomputed device-timestamp P/G2)."""

    def _qualified_prov(self, **overrides):
        return _valid_matched_provenance(**overrides)

    def test_741_w71_copies_agree_and_mark_unqualified_and_fallback_status(self):
        self.assertTrue(ledgers_mod.check_w71_copies_agree(ROOT))
        w71 = json.loads((ROOT / "spec/ikc/baselines_phase0c_v0.json").read_text(encoding="utf-8"))
        cmp_res = ledgers_mod.check_matched_comparison_manifest(w71, w71)
        self.assertFalse(cmp_res["qualified"])
        self.assertEqual(cmp_res["status"], "unqualified_for_matched_comparison")
        self.assertIn("checkpoint_manifest", cmp_res["baseline_missing"])
        self.assertIn("input_token_fingerprints", cmp_res["baseline_missing"])
        self.assertIn("runner_identity", cmp_res["baseline_missing"])
        self.assertIn("run_config", cmp_res["baseline_missing"])

        for lname in ("lossless_ledger", "optin_ledger"):
            for row in w71[lname]:
                stat = row.get("native_fallback_status")
                self.assertIn(stat, ledgers_mod.FALLBACK_STATUSES, (lname, row["family"]))
                if row.get("t_total_dev_ms_step") is None:
                    self.assertTrue(stat.startswith("unavailable_"), (lname, row["family"], stat))
                    self.assertIsNone(row.get("native_fallback_ms_step"), (lname, row["family"]))
                    self.assertIsNone(row.get("native_fallback_share"), (lname, row["family"]))
                else:
                    self.assertEqual(stat, "not_applicable_pre_migration")
                    self.assertEqual(row.get("native_fallback_ms_step"), 0.0)
                    self.assertEqual(row.get("native_fallback_share"), 0.0)

    def test_741_strict_manifest_schema_rejects_fabricated_null_and_config_mismatches(self):
        # 1. Valid matched provenance qualifies.
        base = {"matched_comparison_provenance": self._qualified_prov()}
        cand = {"matched_comparison_provenance": self._qualified_prov()}
        self.assertTrue(ledgers_mod.check_matched_comparison_manifest(base, cand)["qualified"])

        # 2. Fabricated/null maps & non-SHA256 runner strings MUST be rejected by _manifest_ready!
        bad_provs = [
            ("fabricated_ckpt", self._qualified_prov(checkpoint_manifest={"model": "x"})),
            ("null_ckpt", self._qualified_prov(checkpoint_manifest={"model.gguf": None})),
            ("short_hex_ckpt", self._qualified_prov(checkpoint_manifest={"model.gguf": "a" * 63})),
            ("non_hex_ckpt", self._qualified_prov(checkpoint_manifest={"model.gguf": "z" * 64})),
            ("null_tokens", self._qualified_prov(input_token_fingerprints={"tokens": None})),
            ("fabricated_tokens", self._qualified_prov(input_token_fingerprints={"tokens": "abc"})),
            ("non_sha_runner", self._qualified_prov(runner_identity={
                "recorded_path": "tools/bench.py", "tracked_in_repo": True, "sha256": "not-a-sha", "version": "1.0", "status": "pinned",
            })),
            ("no_version_or_commit_runner", self._qualified_prov(runner_identity={
                "recorded_path": "tools/bench.py", "tracked_in_repo": True, "sha256": "c" * 64, "status": "pinned",
            })),
            ("untracked_runner", self._qualified_prov(runner_identity={
                "recorded_path": "/tmp/bench.py", "tracked_in_repo": True, "sha256": "c" * 64, "version": "1.0", "status": "pinned",
            })),
            ("missing_run_config", {k: v for k, v in self._qualified_prov().items() if k != "run_config"}),
            ("null_env_val", self._qualified_prov(run_config={"args": ["--mode", "lossless"], "env": {"B70_PROF": None}})),
            ("null_arg", self._qualified_prov(run_config={"args": [None], "env": {}})),
        ]
        for label, bad_p in bad_provs:
            with self.subTest(bad_manifest=label):
                ok, missing = ledgers_mod._manifest_ready({"matched_comparison_provenance": bad_p})
                self.assertFalse(ok, f"expected rejection for {label}")
                self.assertTrue(len(missing) >= 1)

        # 3. Mismatches in checkpoint, input tokens, runner_identity, or run_config (args/env) MUST fail!
        mismatch_cases = [
            ("input_token_fingerprints", lambda p: p["input_token_fingerprints"].update(prompt_ids_sha256="d" * 64)),
            ("checkpoint_manifest", lambda p: p["checkpoint_manifest"].update({"model.gguf": "9" * 64})),
            ("runner_identity", lambda p: p["runner_identity"].update(sha256="8" * 64)),
            ("runner_identity", lambda p: p["runner_identity"].update(version="2.0.0")),
            ("run_config", lambda p: p["run_config"].update(args=["--mode", "balanced", "--kv", "q8_0"])),
            ("run_config", lambda p: p["run_config"]["env"].update(B70_PROF="0")),
        ]
        for expected_key, mutate in mismatch_cases:
            with self.subTest(mismatch=expected_key):
                cand_m = copy.deepcopy(cand)
                mutate(cand_m["matched_comparison_provenance"])
                res = ledgers_mod.check_matched_comparison_manifest(base, cand_m)
                self.assertFalse(res["qualified"])
                self.assertEqual(res["status"], "unqualified_for_matched_comparison")
                self.assertIn(expected_key, res["mismatches"])

        # 4. resolve_native_fallback direct + wired into _build_row!
        uninst = ledgers_mod.resolve_native_fallback(
            {"prof_instrumented": False, "native_fallback_ms_step": 0.0, "native_fallback_share": 0.0},
            t_total_dev_ms_step=None,
        )
        self.assertEqual(uninst["native_fallback_status"], "unavailable_uninstrumented")
        self.assertIsNone(uninst["native_fallback_share"])
        self.assertIsNone(uninst["native_fallback_ms_step"])

        # Wired in _build_row: measured fallback ms_step computes exact share when denom present, null when missing.
        built_pos = ledgers_mod._build_row(
            {"family": "dense", "t_total_dev_ms_step": 20.0, "native_fallback_status": "measured", "native_fallback_ms_step": 5.0},
            "lossless", {}, {}, root=ROOT,
        )
        self.assertEqual(built_pos["native_fallback_status"], "measured")
        self.assertAlmostEqual(built_pos["native_fallback_share"], 0.25)

        built_missing = ledgers_mod._build_row(
            {"family": "dense", "t_total_dev_ms_step": None, "native_fallback_ms_step": 5.0, "native_fallback_share": 0.25},
            "lossless", {}, {}, root=ROOT,
        )
        self.assertTrue(built_missing["native_fallback_status"].startswith("unavailable_"))
        self.assertIsNone(built_missing["native_fallback_ms_step"])
        self.assertIsNone(built_missing["native_fallback_share"])

    def test_746_strict_p_rejects_self_asserted_booleans_and_lcbs_and_wires_promotion_boundary(self):
        w72 = json.loads((ROOT / "results/ikc-phase1-wave72.json").read_text(encoding="utf-8"))
        fams = w72["direct_families_g0_g2"]
        for fam in ("qwen4", "muse_glimmer", "ltx25", "minimax_h3"):
            self.assertEqual(fams[fam]["e2e_non_regression_status"], "PASS")
            self.assertTrue(fams[fam]["strict_l_n_x_p"]["P"].startswith("unqualified_"), fam)
            self.assertTrue(fams[fam]["strict_l_n_x_p"]["G2"].startswith("unqualified_"), fam)
        self.assertEqual(fams["nemochonk"]["strict_l_n_x_p"]["G2"], "experimental")

        # 1. Self-asserted 5 zero-diff booleans WITHOUT verified hashes/geometry/resources/events/raw A/A MUST FAIL!
        self_asserted_zd = {
            "preregistration": {"plan_id": "plan-1", "plan_sha256": "1" * 64},
            "matched_comparison_provenance": self._qualified_prov(),
            "zero_diff_isa": {
                "isa_exact": True, "launch_geometry_exact": True, "resources_exact": True,
                "events_exact": True, "calibrated_aa_e2e_smoke": True,
            },
        }
        self.assertFalse(ledgers_mod.validate_strict_p_qualification(self_asserted_zd)["qualified"])

        # 2. Self-asserted n_blocks/aa_samples/LCBs WITHOUT raw paired blocks & aa_pairs MUST FAIL!
        self_asserted_abba = {
            "preregistration": {"plan_id": "plan-1", "plan_sha256": "1" * 64},
            "matched_comparison_provenance": self._qualified_prov(),
            "timing_domain": "device_timestamp",
            "abba": {"n_blocks": 4, "aa_samples": [0.999, 1.0, 1.001], "student_t_lcb": 0.998, "bootstrap_lcb": 0.999, "threshold": 0.99},
        }
        self.assertFalse(ledgers_mod.validate_strict_p_qualification(self_asserted_abba)["qualified"])

        # 3. Missing preregistration plan MUST FAIL even with valid raw ABBA blocks!
        no_prereg = _valid_strict_p_abba_receipt()
        del no_prereg["preregistration"]
        self.assertFalse(ledgers_mod.validate_strict_p_qualification(no_prereg)["qualified"])

        # 4. Host-wall timing_domain MUST FAIL even with raw pairs!
        host_wall = _valid_strict_p_abba_receipt({"timing_domain": "host_wall_decode_ms"})
        self.assertFalse(ledgers_mod.validate_strict_p_qualification(host_wall)["qualified"])

        # 5. Contradictory raw pairs (regressing candidate) or inflated claimed LCB MUST FAIL!
        regressing = _valid_strict_p_abba_receipt()
        regressing["abba"]["blocks"] = [
            {"order": "ABBA", "a1_ms": 10.0, "b1_ms": 10.8, "b2_ms": 10.9, "a2_ms": 10.0},
            {"order": "BAAB", "a1_ms": 10.0, "b1_ms": 10.7, "b2_ms": 10.8, "a2_ms": 10.0},
            {"order": "ABBA", "a1_ms": 10.0, "b1_ms": 10.9, "b2_ms": 10.7, "a2_ms": 10.0},
            {"order": "BAAB", "a1_ms": 10.0, "b1_ms": 10.8, "b2_ms": 10.8, "a2_ms": 10.0},
        ]
        res_reg = ledgers_mod.validate_strict_p_qualification(regressing)
        self.assertFalse(res_reg["qualified"])
        self.assertEqual(res_reg["strict_p_status"], "inconclusive")

        inflated = copy.deepcopy(regressing)
        inflated["abba"]["student_t_lcb"] = 1.05  # fabricated LCB contradicting raw pairs!
        res_inf = ledgers_mod.validate_strict_p_qualification(inflated)
        self.assertFalse(res_inf["qualified"])
        self.assertEqual(res_inf["reason"], "contradictory_claimed_student_t_lcb")

        # 6. Zero-diff ISA hash/arg/resource/event mismatch MUST FAIL!
        for mut_name, mut in (
            ("isa_mismatch", lambda r: r["zero_diff_isa"].update(candidate_isa_sha256="0" * 64)),
            ("args_mismatch", lambda r: r["zero_diff_isa"].update(candidate_launch_args_sha256="0" * 64)),
            ("geom_mismatch", lambda r: r["zero_diff_isa"]["candidate_launch_geometry"].update(grf_mode=256)),
            ("spill_nonzero", lambda r: r["zero_diff_isa"]["candidate_resources"].update(spill_bytes=32)),
            ("bad_aa_smoke", lambda r: r["zero_diff_isa"].update(aa_smoke_pairs=[{"a1_ms": 10.0, "a2_ms": 10.0}])),
        ):
            with self.subTest(zd_fail=mut_name):
                bad_zd = _valid_strict_p_zd_receipt()
                mut(bad_zd)
                self.assertFalse(ledgers_mod.validate_strict_p_qualification(bad_zd)["qualified"])

        # 7. Experimental and native_fallback remain separately labeled.
        self.assertEqual(ledgers_mod.validate_strict_p_qualification({"experimental": True})["strict_p_status"], "experimental")
        self.assertEqual(ledgers_mod.validate_strict_p_qualification({"native_fallback": True})["strict_p_status"], "native_fallback")

        # 8. Valid paired device-event ABBA and verified zero-diff receipts BOTH qualify with recomputed bounds!
        base_doc = {"matched_comparison_provenance": self._qualified_prov()}
        r_dev = ledgers_mod.validate_strict_p_qualification(_valid_strict_p_abba_receipt(), baseline_doc=base_doc)
        self.assertTrue(r_dev["qualified"])
        self.assertEqual((r_dev["strict_p_status"], r_dev["basis"]), ("pass", "device_timestamp_abba"))
        self.assertGreater(r_dev["recomputed_speedup"], 1.01)
        self.assertGreater(r_dev["recomputed_t_lcb"], 0.99)
        self.assertGreater(r_dev["recomputed_bootstrap_lcb"], 0.99)

        r_zd = ledgers_mod.validate_strict_p_qualification(_valid_strict_p_zd_receipt(), baseline_doc=base_doc)
        self.assertTrue(r_zd["qualified"])
        self.assertEqual((r_zd["strict_p_status"], r_zd["basis"]), ("pass", "bound_zero_diff_isa"))

        # 9. End-to-end _build_row coverage promotion boundary:
        #    mismatched baseline provenance or self-asserted receipt -> S_g2_passed=None;
        #    matched baseline provenance + valid raw ABBA receipt -> S_g2_passed=1.0!
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            manifest = {
                "name": "m_stab", "status": "stable", "workload_buckets": ["b_a"],
                "oracle_kind": "arithmetic", "numerics_mode": "EXACT", "mode": "EXACT",
                "oracle_id": "iqfast_exact_fp32", "reference_arithmetic_bound": True,
                "lossless": True, "called_lossless": True,
            }
            p_good = tdp / "good.json"
            p_good.write_text(json.dumps(_valid_strict_p_abba_receipt()), encoding="utf-8")
            p_fake = tdp / "fake.json"
            p_fake.write_text(json.dumps(self_asserted_zd), encoding="utf-8")

            def _row_for(rpath):
                return {
                    "family": "dense", "t_total_dev_ms_step": 100.0,
                    "g2_buckets": [{
                        "ms_step": 40.0, "measured": True, "lossless": True, "g2_passed": True,
                        "contracted": True, "manifest_name": "m_stab", "workload_bucket": "b_a",
                        "receipt": str(rpath), "numerics_mode": "EXACT",
                    }],
                }

            # Self-asserted receipt rejected at _build_row boundary.
            out_fake = ledgers_mod._build_row(_row_for(p_fake), "lossless", {}, {"m_stab": manifest}, root=tdp, baseline_doc=base_doc)
            self.assertAlmostEqual(out_fake["S_contracted"], 0.4)
            self.assertIsNone(out_fake["S_g2_passed"])

            # Valid receipt against mismatched baseline run_config rejected at _build_row boundary.
            bad_base = copy.deepcopy(base_doc)
            bad_base["matched_comparison_provenance"]["run_config"]["env"]["B70_PROF"] = "0"
            out_mm = ledgers_mod._build_row(_row_for(p_good), "lossless", {}, {"m_stab": manifest}, root=tdp, baseline_doc=bad_base)
            self.assertAlmostEqual(out_mm["S_contracted"], 0.4)
            self.assertIsNone(out_mm["S_g2_passed"])

            # Valid receipt against matched baseline promotes cleanly!
            out_ok = ledgers_mod._build_row(_row_for(p_good), "lossless", {}, {"m_stab": manifest}, root=tdp, baseline_doc=base_doc)
            self.assertAlmostEqual(out_ok["S_contracted"], 0.4)
            self.assertAlmostEqual(out_ok["S_g2_passed"], 1.0)

if __name__ == "__main__":
    unittest.main(verbosity=2)
