#!/usr/bin/env python3
"""CPU unit tests for prefill_quality_gate (#619). No GPU or network."""
import hashlib
import importlib.util
from pathlib import Path
import sys
import unittest

if __package__:
    from . import prefill_quality_gate as gate
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import prefill_quality_gate as gate

EXPECTED = {"record_id": 8821, "owner": "alex", "region": "us-west"}
VALID_RAW = '{"record_id": 8821, "owner": "alex", "region": "us-west"}'
NEEDLES = ("8821", "alex", "us-west")


class ExtractFinalContentTests(unittest.TestCase):
    def test_strips_single_and_multiple_think_blocks(self):
        self.assertEqual(
            gate.extract_final_content("  <think>draft</think>\n" + VALID_RAW),
            ("\n" + VALID_RAW, None))
        self.assertEqual(
            gate.extract_final_content("<think>a</think>\n<think>b</think>\n  " + VALID_RAW),
            ("\n  " + VALID_RAW, None))

    def test_unclosed_think(self):
        self.assertEqual(gate.extract_final_content("<think>never closed"),
                         ("", "unclosed_think"))
        self.assertEqual(gate.extract_final_content("  <think>ok</think><think>bad"),
                         ("", "unclosed_think"))
        self.assertEqual(gate.extract_final_content("<think>outer <think>inner</think> still"),
                         ("", "unclosed_think"))
        self.assertEqual(gate.extract_final_content("<think>outer <think>inner</think> done</think> " + VALID_RAW),
                         (" " + VALID_RAW, None))
        self.assertEqual(gate.extract_final_content("   hello  "), ("   hello  ", None))


class ValidateJsonAnswerTests(unittest.TestCase):
    def test_exact_wave26n_invalid_f16_prefix(self):
        text = '{"{"record_id": 8821, "owner": "alex", "region": "us-west"}'
        r = gate.validate_json_answer(text, EXPECTED, retrieval_needles=NEEDLES)
        self.assertFalse(r["strict_pass"])
        self.assertEqual(r["error_class"], "json_parse")
        self.assertTrue(r["retrieval_pass"])
        self.assertEqual(r["raw_sha256"], hashlib.sha256(text.encode("utf-8")).hexdigest())

    def test_exact_wave26n_q8_six_backtick_sample_from_receipt(self):
        # Exact stored sample_1 from results/code-swarm-wave26n.json (literal \n).
        text = ('``````json\\n{"record_id": 8821, "owner": "platform-team", '
                '"region": "us-east"}\\n```')
        expected = {"record_id": 8821, "owner": "platform-team", "region": "us-east"}
        for allow, cls in ((True, "fence_format"), (False, "json_parse")):
            r = gate.validate_json_answer(
                text, expected, allow_single_fence=allow,
                retrieval_needles=("8821", "platform-team", "us-east"))
            self.assertFalse(r["strict_pass"])
            self.assertEqual(r["error_class"], cls)
            self.assertTrue(r["retrieval_pass"])

    def test_malformed_six_backtick_and_half_fences(self):
        texts = [
            '``````json\n{"record_id": 8821, "owner": "alex", "region": "us-west"}\n``````',
            '``````json\n{"record_id": 8821, "owner": "alex", "region": "us-west"}\n```',
            '```json\n{"record_id": 8821, "owner": "alex", "region": "us-west"}\n``````',
            '```json\n{"record_id": 8821, "owner": "alex", "region": "us-west"}',
        ]
        for text in texts:
            with self.subTest(text=text):
                r = gate.validate_json_answer(
                    text, EXPECTED, allow_single_fence=True, retrieval_needles=NEEDLES)
                self.assertFalse(r["strict_pass"])
                self.assertEqual(r["error_class"], "fence_format")
                self.assertTrue(r["retrieval_pass"])
                r0 = gate.validate_json_answer(text, EXPECTED, allow_single_fence=False)
                self.assertEqual(r0["error_class"], "json_parse")

    def test_valid_raw_json(self):
        r = gate.validate_json_answer(VALID_RAW, EXPECTED, retrieval_needles=NEEDLES)
        self.assertTrue(r["strict_pass"])
        self.assertIsNone(r["error_class"])
        self.assertTrue(r["retrieval_pass"])
        self.assertEqual(r["final_content"], VALID_RAW)
        self.assertEqual(r["content_sha256"], hashlib.sha256(VALID_RAW.encode()).hexdigest())
        self.assertEqual(r["raw_sha256"], r["content_sha256"])
        self.assertFalse(r["allow_single_fence"])

    def test_valid_single_fence_allowed_and_disallowed(self):
        for fence in (f"```json\n{VALID_RAW}\n```", f"```\n{VALID_RAW}\n```",
                      f"  ```JSON\r\n{VALID_RAW}\r\n```  "):
            r = gate.validate_json_answer(fence, EXPECTED, allow_single_fence=True)
            self.assertTrue(r["strict_pass"], fence)
            self.assertIsNone(r["error_class"])
            self.assertTrue(r["allow_single_fence"])
            r0 = gate.validate_json_answer(fence, EXPECTED, allow_single_fence=False)
            self.assertFalse(r0["strict_pass"])
            self.assertEqual(r0["error_class"], "json_parse")

    def test_json_outer_whitespace_is_strict(self):
        # json.loads accepts only SP, TAB, CR and LF around a JSON value.
        for whitespace in ("\u00a0", "\u2003", "\u2028", "\x85", "\v", "\f", "\x1c"):
            for invalid in (whitespace + VALID_RAW, VALID_RAW + whitespace):
                with self.subTest(invalid=repr(invalid)):
                    for allow in (False, True):
                        r = gate.validate_json_answer(invalid, EXPECTED, allow_single_fence=allow)
                        self.assertFalse(r["strict_pass"])
                        self.assertEqual(r["error_class"], "json_parse")
        valid = " \t\r\n" + VALID_RAW + "\r\n\t "
        self.assertTrue(gate.validate_json_answer(valid, EXPECTED)["strict_pass"])
        fenced = f"\t\r\n```json\n{VALID_RAW}\n```\t "
        self.assertTrue(gate.validate_json_answer(fenced, EXPECTED, allow_single_fence=True)["strict_pass"])

    def test_exact_final_content_hash_includes_outer_whitespace(self):
        final = "\n " + VALID_RAW + "\r\n"
        r0 = gate.validate_json_answer(VALID_RAW, EXPECTED)
        r1 = gate.validate_json_answer("<think>draft</think>" + final, EXPECTED)
        self.assertTrue(r0["strict_pass"] and r1["strict_pass"])
        self.assertEqual(r1["final_content"], final)
        self.assertEqual(r1["content_sha256"], hashlib.sha256(final.encode()).hexdigest())
        self.assertNotEqual(r0["content_sha256"], r1["content_sha256"])
        summary = gate.summarize_paired_arms([{"name": "whitespace", "arm0": r0, "arm1": r1}])
        self.assertEqual(summary["both_pass"], 1)
        self.assertEqual(summary["exact_hash_matches"], 0)
        r2 = gate.validate_json_answer("<think>different draft</think>" + final, EXPECTED)
        self.assertNotEqual(r1["raw_sha256"], r2["raw_sha256"])
        self.assertEqual(r1["content_sha256"], r2["content_sha256"])

    def test_duplicate_keys(self):
        dup = '{"record_id": 8821, "record_id": 8821, "owner": "alex", "region": "us-west"}'
        r = gate.validate_json_answer(dup, EXPECTED)
        self.assertFalse(r["strict_pass"])
        self.assertEqual(r["error_class"], "duplicate_key")
        nested = '{"record_id": 8821, "owner": "alex", "region": "us-west", "m": {"a": 1, "a": 2}}'
        r2 = gate.validate_json_answer(nested, dict(EXPECTED, m={"a": 1}))
        self.assertEqual(r2["error_class"], "duplicate_key")

    def test_type_mismatches(self):
        for bad in ('{"record_id": "8821", "owner": "alex", "region": "us-west"}',
                    '{"record_id": true, "owner": "alex", "region": "us-west"}',
                    '{"record_id": 8821.0, "owner": "alex", "region": "us-west"}',
                    '{"record_id": 8821, "owner": "alex", "region": ["us-west"]}'):
            r = gate.validate_json_answer(bad, EXPECTED)
            self.assertFalse(r["strict_pass"])
            self.assertEqual(r["error_class"], "schema")
        # bool vs int in either direction, plus 0/1 for bool
        self.assertEqual(gate._check_schema_and_value({"urgent": 1}, {"urgent": True}), "schema")
        self.assertEqual(gate._check_schema_and_value({"urgent": True}, {"urgent": 1}), "schema")
        self.assertIsNone(gate._check_schema_and_value({"urgent": True}, {"urgent": True}))

    def test_truncation(self):
        r = gate.validate_json_answer('{"record_id": 8821, "owner": "al', EXPECTED,
                                      retrieval_needles=("8821", "alex"))
        self.assertFalse(r["strict_pass"])
        self.assertEqual(r["error_class"], "json_parse")
        self.assertFalse(r["retrieval_pass"])

    def test_extra_trailing_payload(self):
        for text in (VALID_RAW + " trailing", VALID_RAW + "\n" + VALID_RAW,
                     VALID_RAW + "null"):
            r = gate.validate_json_answer(text, EXPECTED)
            self.assertFalse(r["strict_pass"])
            self.assertEqual(r["error_class"], "json_parse")

    def test_nonfinite_constants(self):
        for tok in ("NaN", "Infinity", "-Infinity"):
            text = '{"record_id": ' + tok + ', "owner": "alex", "region": "us-west"}'
            r = gate.validate_json_answer(text, EXPECTED)
            self.assertFalse(r["strict_pass"])
            self.assertEqual(r["error_class"], "nonfinite_constant")
        # Overflow to inf during float parse is also rejected, not mis-scored.
        r_inf = gate.validate_json_answer('{"record_id": 1e999}', {"record_id": 1.0})
        self.assertFalse(r_inf["strict_pass"])
        self.assertEqual(r_inf["error_class"], "schema")

    def test_missing_and_extra_keys(self):
        missing = '{"record_id": 8821, "owner": "alex"}'
        extra = '{"record_id": 8821, "owner": "alex", "region": "us-west", "extra": 1}'
        for text in (missing, extra, "[]", "null", '"str"'):
            r = gate.validate_json_answer(text, EXPECTED)
            self.assertFalse(r["strict_pass"])
            self.assertEqual(r["error_class"], "schema")

    def test_wrong_value_and_schema_priority(self):
        wrong = '{"record_id": 8822, "owner": "alex", "region": "us-west"}'
        r = gate.validate_json_answer(wrong, EXPECTED)
        self.assertFalse(r["strict_pass"])
        self.assertEqual(r["error_class"], "wrong_value")
        # A value mismatch in one branch plus a schema error in another -> schema.
        mixed = {"a": 999, "b": "bad"}
        self.assertEqual(gate._check_schema_and_value(mixed, {"a": 1, "b": 2}), "schema")
        self.assertIsNone(gate._check_schema_and_value({"a": 1, "b": 2}, {"a": 1, "b": 2}))

    def test_think_block_integration_and_unclosed(self):
        ok = gate.validate_json_answer("  <think>draft</think>\n" + VALID_RAW, EXPECTED)
        self.assertTrue(ok["strict_pass"])
        fenced = f"<think>a</think>\n<think>b</think>\n```json\n{VALID_RAW}\n```"
        rf = gate.validate_json_answer(fenced, EXPECTED, allow_single_fence=True)
        self.assertTrue(rf["strict_pass"])
        self.assertEqual(rf["final_content"], f"\n```json\n{VALID_RAW}\n```")
        self.assertNotEqual(rf["raw_sha256"], rf["content_sha256"])

        bad = gate.validate_json_answer("<think>still thinking about 8821 alex us-west",
                                        EXPECTED, retrieval_needles=NEEDLES)
        self.assertFalse(bad["strict_pass"])
        self.assertEqual(bad["error_class"], "unclosed_think")
        self.assertFalse(bad["retrieval_pass"])
        self.assertEqual(bad["final_content"], "")
        self.assertEqual(bad["content_sha256"], hashlib.sha256(b"").hexdigest())

        nested_bad = gate.validate_json_answer(
            "<think>outer <think>inner</think> " + VALID_RAW, EXPECTED, retrieval_needles=NEEDLES)
        self.assertFalse(nested_bad["strict_pass"])
        self.assertEqual(nested_bad["error_class"], "unclosed_think")

        trailing_bad = gate.validate_json_answer(
            "prefix <think>oops", EXPECTED, retrieval_needles=NEEDLES)
        self.assertEqual(trailing_bad["error_class"], "unclosed_think")

        # Valid JSON string values containing literal "<think>" must pass (not unclosed_think).
        lit_exp = {"record_id": 8821, "owner": "<think>", "region": "us-west"}
        lit_raw = '{"record_id": 8821, "owner": "<think>", "region": "us-west"}'
        self.assertTrue(gate.validate_json_answer(lit_raw, lit_exp, retrieval_needles=("8821",))["strict_pass"])
        self.assertEqual(gate.validate_json_answer(lit_raw, EXPECTED)["error_class"], "wrong_value")

    def test_raw_json_with_backticks_and_invalid_inputs(self):
        bt_exp = {"record_id": 8821, "owner": "a```b", "region": "us-west"}
        bt_raw = '{"record_id": 8821, "owner": "a```b", "region": "us-west"}'
        self.assertTrue(gate.validate_json_answer(bt_raw, bt_exp, allow_single_fence=True)["strict_pass"])
        self.assertTrue(gate.validate_json_answer(bt_raw, bt_exp, allow_single_fence=False)["strict_pass"])
        with self.assertRaises(TypeError):
            gate.validate_json_answer(None, EXPECTED)
        with self.assertRaises(TypeError):
            gate.validate_json_answer(VALID_RAW, EXPECTED, retrieval_needles="8821")
        # Lone surrogate hashes cleanly without UnicodeEncodeError.
        r_sur = gate.validate_json_answer("\ud800", EXPECTED)
        self.assertFalse(r_sur["strict_pass"])
        self.assertEqual(r_sur["error_class"], "json_parse")

    def test_summarize_empty(self):
        s = gate.summarize_paired_arms([])
        self.assertEqual(s["total"], 0)
        self.assertEqual(s["per_case"], [])

    def test_nested_dicts_and_lists(self):
        expected = {"items": [{"id": 1, "tags": ["x", "y"]}, {"id": 2, "tags": []}],
                    "meta": {"urgent": True}}
        good = '{"items": [{"id": 1, "tags": ["x", "y"]}, {"id": 2, "tags": []}], "meta": {"urgent": true}}'
        self.assertTrue(gate.validate_json_answer(good, expected)["strict_pass"])
        len_bad = good.replace('"tags": ["x", "y"]', '"tags": ["x"]')
        self.assertEqual(gate.validate_json_answer(len_bad, expected)["error_class"], "schema")
        type_bad = good.replace('"urgent": true', '"urgent": 1')
        self.assertEqual(gate.validate_json_answer(type_bad, expected)["error_class"], "schema")

    def test_text_around_fence_and_nested_backticks_rejected(self):
        for text in (f"Here is the answer:\n```json\n{VALID_RAW}\n```",
                     f"```json\n{VALID_RAW}\n```\nDone.",
                     f"```json\n{VALID_RAW}\n```\n```json\n{VALID_RAW}\n```",
                     '```json\n{"record_id": "```8821", "owner": "alex", "region": "us-west"}\n```'):
            r = gate.validate_json_answer(text, EXPECTED, allow_single_fence=True,
                                          retrieval_needles=NEEDLES)
            self.assertFalse(r["strict_pass"])
            self.assertEqual(r["error_class"], "fence_format")
            self.assertTrue(r["retrieval_pass"])

    def test_retrieval_pass_default_when_no_needles(self):
        r = gate.validate_json_answer("bad json", EXPECTED)
        self.assertFalse(r["strict_pass"])
        self.assertTrue(r["retrieval_pass"])


class SummarizePairedArmsTests(unittest.TestCase):
    def test_accounting(self):
        p0 = gate.validate_json_answer(VALID_RAW, EXPECTED, retrieval_needles=NEEDLES)
        n1 = gate.validate_json_answer(
            '{"{"record_id": 8821, "owner": "alex", "region": "us-west"}', EXPECTED,
            retrieval_needles=NEEDLES)
        n2 = gate.validate_json_answer(VALID_RAW + " extra", EXPECTED)
        n3 = gate.validate_json_answer('{"record_id": 8821}', EXPECTED, retrieval_needles=NEEDLES)
        p4 = gate.validate_json_answer(VALID_RAW.replace("8821", "9999"), EXPECTED,
                                       retrieval_needles=NEEDLES)
        cases = [
            {"name": "both_pass", "arm0": p0, "arm1": gate.validate_json_answer(VALID_RAW, EXPECTED)},
            {"name": "new_only_fail", "arm0": p0, "arm1": n1},
            {"name": "legacy_only_fail", "arm0": n2, "arm1": p0},
            {"name": "both_fail", "arm0": n3, "arm1": p4},
        ]
        s = gate.summarize_paired_arms(cases)
        self.assertEqual(s["total"], 4)
        self.assertEqual(s["both_pass"], 1)
        self.assertEqual(s["new_only_fail"], 1)
        self.assertEqual(s["legacy_only_fail"], 1)
        self.assertEqual(s["both_fail"], 1)
        self.assertEqual(s["strict_pass_0"], 2)
        self.assertEqual(s["strict_pass_1"], 2)
        self.assertEqual(s["retrieval_pass_0"], 3)
        self.assertEqual(s["retrieval_pass_1"], 3)
        self.assertEqual(s["exact_hash_matches"], 1)
        self.assertEqual(len(s["per_case"]), 4)
        self.assertEqual(s["per_case"][1], {
            "name": "new_only_fail",
            "strict_pass_0": True,
            "strict_pass_1": False,
            "error_class_0": None,
            "error_class_1": "json_parse",
            "retrieval_pass_0": True,
            "retrieval_pass_1": True,
            "exact_hash_match": False,
        })


class ImportFormsTests(unittest.TestCase):
    def test_package_and_path_import_forms(self):
        self.assertTrue(hasattr(gate, "validate_json_answer"))
        # Load explicitly by file path with __package__ == "" to exercise fallback.
        spec = importlib.util.spec_from_file_location(
            "prefill_quality_gate_standalone", Path(__file__).with_name("prefill_quality_gate.py"))
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = ""
        spec.loader.exec_module(mod)
        self.assertTrue(mod.validate_json_answer(VALID_RAW, EXPECTED)["strict_pass"])
        self.assertEqual(mod.unique_object([("a", 1)]), gate.unique_object([("a", 1)]))
        # Also verify package import form (`arcane.benchmarks.prefill_quality_gate`) from repo root.
        repo_root = str(Path(__file__).resolve().parents[2])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        pkg_mod = importlib.import_module("arcane.benchmarks.prefill_quality_gate")
        self.assertTrue(pkg_mod.validate_json_answer(VALID_RAW, EXPECTED)["strict_pass"])


if __name__ == "__main__":
    unittest.main()
