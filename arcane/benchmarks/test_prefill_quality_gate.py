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

    def test_normal_json_whitespace_preserved_and_hashed_exactly(self):
        for text in (
            f" {VALID_RAW} ",
            f"\t{VALID_RAW}\r\n",
            f" \t\r\n{VALID_RAW}\n\t ",
        ):
            with self.subTest(text=text):
                r = gate.validate_json_answer(text, EXPECTED, retrieval_needles=NEEDLES)
                self.assertTrue(r["strict_pass"])
                self.assertIsNone(r["error_class"])
                self.assertTrue(r["retrieval_pass"])
                self.assertEqual(r["final_content"], text)
                expected_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
                self.assertEqual(r["content_sha256"], expected_hash)
                self.assertEqual(r["raw_sha256"], expected_hash)

    def test_allowed_fence_with_json_whitespace_and_exact_hash(self):
        inner = f"```json\n{VALID_RAW}\n```"
        text = f" \t<think>draft</think>\r\n  {inner}\n "
        r = gate.validate_json_answer(text, EXPECTED, allow_single_fence=True,
                                      retrieval_needles=NEEDLES)
        self.assertTrue(r["strict_pass"])
        self.assertIsNone(r["error_class"])
        self.assertEqual(r["final_content"], f"\r\n  {inner}\n ")
        self.assertEqual(
            r["content_sha256"],
            hashlib.sha256(r["final_content"].encode("utf-8")).hexdigest(),
        )
        self.assertNotEqual(r["raw_sha256"], r["content_sha256"])
        r0 = gate.validate_json_answer(text, EXPECTED, allow_single_fence=False)
        self.assertFalse(r0["strict_pass"])
        self.assertEqual(r0["error_class"], "json_parse")

    def test_invalid_unicode_and_control_whitespace_rejected(self):
        bad_ws = ("\u00a0", "\v", "\f", "\u2000", "\ufeff", "\u2028", "\u0085")
        for ch in bad_ws:
            for text in (ch + VALID_RAW, VALID_RAW + ch, ch + VALID_RAW + ch):
                with self.subTest(ch=repr(ch), pos="json"):
                    r = gate.validate_json_answer(text, EXPECTED, retrieval_needles=NEEDLES)
                    self.assertFalse(r["strict_pass"])
                    self.assertEqual(r["error_class"], "json_parse")
                    self.assertEqual(r["final_content"], text)
                    self.assertEqual(r["retrieval_pass"], True)
            # Also rejected around a sanctioned fence when fences are allowed.
            fence = f"```json\n{VALID_RAW}\n```"
            for text in (ch + fence, fence + ch):
                with self.subTest(ch=repr(ch), pos="fence"):
                    r = gate.validate_json_answer(text, EXPECTED, allow_single_fence=True,
                                                  retrieval_needles=NEEDLES)
                    self.assertFalse(r["strict_pass"])

    def test_exact_post_thought_suffix_and_whitespace_change_hash(self):
        raw_body = VALID_RAW
        t1 = "<think>draft one</think>" + raw_body
        t2 = "<think>draft one</think>\n" + raw_body
        t3 = "<think>draft one</think>\n" + raw_body + "\n"
        results = [gate.validate_json_answer(t, EXPECTED, retrieval_needles=NEEDLES)
                   for t in (t1, t2, t3)]
        for r in results:
            self.assertTrue(r["strict_pass"])
        self.assertEqual(results[0]["final_content"], raw_body)
        self.assertEqual(results[1]["final_content"], "\n" + raw_body)
        self.assertEqual(results[2]["final_content"], "\n" + raw_body + "\n")
        hashes = {r["content_sha256"] for r in results}
        self.assertEqual(len(hashes), 3)
        summary = gate.summarize_paired_arms([
            {"name": "ws0", "arm0": results[0], "arm1": results[1]},
            {"name": "ws1", "arm0": results[1], "arm1": results[2]},
        ])
        self.assertEqual(summary["both_pass"], 2)
        self.assertEqual(summary["exact_hash_matches"], 0)

    def test_same_payload_with_different_reasoning_same_content_hash(self):
        a = gate.validate_json_answer("<think>first chain of thought</think>\n" + VALID_RAW,
                                      EXPECTED, retrieval_needles=NEEDLES)
        b = gate.validate_json_answer("  <think>completely different reasoning</think>\n" + VALID_RAW,
                                      EXPECTED, retrieval_needles=NEEDLES)
        for r in (a, b):
            self.assertTrue(r["strict_pass"])
        self.assertEqual(a["final_content"], "\n" + VALID_RAW)
        self.assertEqual(a["final_content"], b["final_content"])
        self.assertEqual(a["content_sha256"], b["content_sha256"])
        self.assertNotEqual(a["raw_sha256"], b["raw_sha256"])
        s = gate.summarize_paired_arms([{"name": "reasoning", "arm0": a, "arm1": b}])
        self.assertEqual(s["exact_hash_matches"], 1)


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


class _ByteTokenCodec:
    """Reversible byte-chunk token codec so single tokens can split UTF-8."""

    def __init__(self, chunks):
        self.chunks = [c.encode("utf-8") if isinstance(c, str) else c for c in chunks]
        self.to_id = {}
        for i, ch in enumerate(self.chunks):
            self.to_id.setdefault(ch, i)
        self.eos_id = len(self.chunks) + 999

    def id_of(self, chunk):
        key = chunk.encode("utf-8") if isinstance(chunk, str) else chunk
        return self.to_id[key]

    def decode(self, ids):
        return b"".join(self.chunks[i] for i in ids).decode("utf-8")


class _MockServeEngine:
    """CPU stand-in mirroring b70_engine.cpp F / WC / G token semantics.

    `continuation` is the model's scripted next-token sequence. prefill()
    returns the first continuation token as pending_tok without consuming it
    into a separate feed reply list; G() then emits pending_tok itself first.
    """

    def __init__(self, codec, continuation, eos_id, max_ctx=32768):
        self.codec = codec
        self.continuation = list(continuation)
        self.eos_id = eos_id
        self.max_ctx = max_ctx
        self.pending_tok = -1
        self.cur_pos = 0

    def handle_f(self, prompt_ids):
        self.cur_pos += len(prompt_ids)
        self.pending_tok = self.continuation[0] if self.continuation else -1
        return f"@@FED {len(prompt_ids)} {self.pending_tok} 1.00 restored=0 eval={len(prompt_ids)} restore_ms=0.00"

    def handle_wc(self, slot, pos0, compute_logits, prompt_ids):
        n = len(prompt_ids)
        nxt = -1
        if compute_logits:
            nxt = self.continuation[0] if self.continuation else -1
        if slot == 0:
            self.cur_pos = pos0 + n
            self.pending_tok = nxt
        return f"@@WCOK {nxt} 0.50"

    def handle_g(self, max_gen, stops=()):
        stop_set = set(stops) | {self.eos_id}
        lines = []
        gen_n = 0
        cur = self.pending_tok
        self.pending_tok = -1
        script = list(self.continuation)
        idx = 0
        if max_gen >= 1 and cur >= 0:
            if cur in stop_set:
                lines.append(f"@@EOS {cur}")
                cur = -1
            else:
                lines.append(f"@@TOK {cur}")
                gen_n += 1
                idx = 1
        while gen_n < max_gen and cur >= 0 and self.cur_pos < self.max_ctx and idx < len(script):
            t = script[idx]
            idx += 1
            if t in stop_set:
                lines.append(f"@@EOS {t}")
                break
            lines.append(f"@@TOK {t}")
            gen_n += 1
            cur = t
        lines.append(f"@@DONE {gen_n} 1.25")
        return lines


def _drive_mock_generation(mode, continuation, max_gen=96, eos_id=151645):
    codec = _ByteTokenCodec(continuation)
    prompt_ids = [7001, 7002, 7003]
    continuation_ids = list(range(len(continuation)))
    eng = _MockServeEngine(codec, continuation_ids, eos_id)
    if mode == "flat":
        fed = eng.handle_f(prompt_ids)
        first_tok = int(fed.split()[2])  # @@FED <count> <next> <ms> ...
    elif mode == "wc":
        wcok = eng.handle_wc(0, 0, 1, prompt_ids)
        first_tok = int(wcok.split()[1])  # @@WCOK <next> <ms>
    else:
        raise ValueError(mode)
    g_lines = eng.handle_g(max_gen)
    native_tok_lines = [ln for ln in g_lines if ln.startswith("@@TOK ")]
    gen_ids = gate.parse_g_transcript(g_lines, mode=mode, first_tok=first_tok)
    assert gen_ids == [int(ln.split()[1]) for ln in native_tok_lines]
    return gen_ids, first_tok, codec


class TokenAssemblyContractTests(unittest.TestCase):
    def test_first_token_brace_quote_flat_and_wc_exact_once(self):
        # First token is literally '{"' (single token) or split '{' + '"'.
        for chunks in (
            ['{"', 'record_id": 8821, "owner": "alex", "region": "us-west"}'],
            ['{', '"', 'record_id": 8821, "owner": "alex", "region": "us-west"}'],
            ['{"', 'record_id": ', '8821, ', '"owner": ', '"alex", ', '"region": "us-west"}'],
        ):
            full = "".join(chunks)
            for mode in ("flat", "wc"):
                with self.subTest(mode=mode, chunks=chunks):
                    gen_ids, first_tok, codec = _drive_mock_generation(mode, chunks)
                    # Native G stream already starts with first_tok; no prepend/dedup.
                    self.assertEqual(first_tok, codec.id_of(chunks[0]))
                    self.assertEqual(gen_ids[0], first_tok)
                    self.assertEqual(gen_ids, list(range(len(chunks))))
                    text = codec.decode(gen_ids)
                    self.assertEqual(text, full)
                    self.assertFalse(text.startswith('{"{"'))
                    r = gate.validate_json_answer(text, EXPECTED, retrieval_needles=NEEDLES)
                    self.assertTrue(r["strict_pass"], r)
                    self.assertEqual(r["final_content"], full)

                    # Historical Wave-26U bug ([nt] + G 96) reproduces doubled first token and fails gate.
                    buggy_text = codec.decode([first_tok] + gen_ids)
                    self.assertTrue(buggy_text.startswith(chunks[0] + chunks[0]))
                    rb = gate.validate_json_answer(buggy_text, EXPECTED, retrieval_needles=NEEDLES)
                    self.assertFalse(rb["strict_pass"])
                    self.assertEqual(rb["error_class"], "json_parse")
                    self.assertTrue(rb["retrieval_pass"])

    def test_split_utf8_and_json_prefix_across_tokens(self):
        # Rocket emoji U+1F680 is 4 UTF-8 bytes split across 3 separate tokens.
        # Each partial token alone is invalid UTF-8, proving byte-level concat first.
        chunks = [
            b'{"', b'owner": "', b'\xf0\x9f', b'\x9a', b'\x80',
            b'", "record_id": 88', b'21, "region": "us-west"}',
        ]
        expected = {"record_id": 8821, "owner": "🚀", "region": "us-west"}
        cont_ids = list(range(len(chunks)))
        prompt_ids = [10, 20]
        for mode in ("flat", "wc"):
            with self.subTest(mode=mode):
                eng = _MockServeEngine(None, cont_ids, 151645)
                if mode == "flat":
                    first_tok = int(eng.handle_f(prompt_ids).split()[2])
                else:
                    first_tok = int(eng.handle_wc(0, 0, 1, prompt_ids).split()[1])
                g_lines = eng.handle_g(96)
                gen_ids = gate.parse_g_transcript(g_lines, mode=mode, first_tok=first_tok)
                self.assertEqual(gen_ids, cont_ids)
                self.assertEqual(gen_ids[0], 0)  # first token is b'{"'
                raw_bytes = b"".join(chunks[i] for i in gen_ids)
                text = raw_bytes.decode("utf-8")
                self.assertEqual(text, '{"owner": "🚀", "record_id": 8821, "region": "us-west"}')
                r = gate.validate_json_answer(text, expected, retrieval_needles=("8821", "🚀", "us-west"))
                self.assertTrue(r["strict_pass"], r)

    def test_general_non_json_text_and_genuine_repeats_not_deduped(self):
        chunks = ["The", " answer", " is", " 42", ".\n"]
        for mode in ("flat", "wc"):
            gen_ids, first_tok, codec = _drive_mock_generation(mode, chunks)
            self.assertEqual(gen_ids, [0, 1, 2, 3, 4])
            self.assertEqual(codec.decode(gen_ids), "The answer is 42.\n")

        # Model genuinely emits the opening token twice in its native G stream:
        # assembly (and parse_g_transcript) must NOT silently strip or deduplicate it,
        # and the strict JSON evaluator must NOT repair it either.
        dup_chunks = ['{"', '{"', 'record_id": 8821, "owner": "alex", "region": "us-west"}']
        for mode in ("flat", "wc"):
            gen_ids, first_tok, codec = _drive_mock_generation(mode, dup_chunks)
            self.assertEqual(gen_ids, [0, 1, 2])
            self.assertEqual(gate.assemble_generated_tokens([0, 0, 1, 2], mode=mode, first_tok=0), [0, 0, 1, 2])
            dup_text = codec.decode(gen_ids)
            r = gate.validate_json_answer(dup_text, EXPECTED, retrieval_needles=NEEDLES)
            self.assertFalse(r["strict_pass"])
            self.assertEqual(r["error_class"], "json_parse")

    def test_exact_final_suffix_hash_stays_unnormalized(self):
        # Trailing/leading whitespace and think prefix must not be normalized (#620).
        chunks = [gate._THINK_OPEN + "plan" + gate._THINK_CLOSE + "\n", '{"',
                  'record_id": 8821, "owner": "alex", "region": "us-west"}', "\n"]
        for mode in ("flat", "wc"):
            gen_ids, first_tok, codec = _drive_mock_generation(mode, chunks)
            text = codec.decode(gen_ids)
            r = gate.validate_json_answer(text, EXPECTED, retrieval_needles=NEEDLES)
            expected_final = "\n" + VALID_RAW + "\n"
            self.assertTrue(r["strict_pass"])
            self.assertEqual(r["final_content"], expected_final)
            expected_hash = hashlib.sha256(expected_final.encode("utf-8")).hexdigest()
            self.assertEqual(r["content_sha256"], expected_hash)
            self.assertEqual(r["raw_sha256"], hashlib.sha256(text.encode("utf-8")).hexdigest())

    def test_prepend_and_mismatch_protocol_violations_raise(self):
        for mode in ("flat", "wc"):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(ValueError, "prepending first_tok"):
                    gate.assemble_generated_tokens([5, 6], mode=mode, first_tok=5, prepend_first_tok=True)
                with self.assertRaisesRegex(ValueError, "does not match gen_ids\\[0\\]"):
                    gate.assemble_generated_tokens([6, 5], mode=mode, first_tok=5)
                with self.assertRaisesRegex(ValueError, "no pending prediction"):
                    gate.assemble_generated_tokens([5], mode=mode, first_tok=-1)
                self.assertEqual(gate.assemble_generated_tokens([], mode=mode, first_tok=-1), [])
                # Empty gen_ids with valid first_tok is immediate EOS / G 0 (no @@TOK).
                self.assertEqual(gate.assemble_generated_tokens([], mode=mode, first_tok=5), [])
                with self.assertRaises(ValueError):
                    gate.assemble_generated_tokens([-1], mode=mode, first_tok=-1)
                with self.assertRaises(ValueError):
                    gate.assemble_generated_tokens([True], mode=mode)
                with self.assertRaises(ValueError):
                    gate.assemble_generated_tokens([5], mode=mode, first_tok=True)
        with self.assertRaisesRegex(ValueError, "mode must be"):
            gate.assemble_generated_tokens([5], mode="chat", first_tok=5)

    def test_mocked_wcok_without_logits_and_immediate_eos(self):
        # WC with compute_logits=0 returns @@WCOK -1 and sets pending_tok=-1 on slot 0.
        eng = _MockServeEngine(None, [101, 102], eos_id=99)
        wcok = eng.handle_wc(0, 0, 0, [1, 2, 3])
        self.assertEqual(wcok, "@@WCOK -1 0.50")
        first_tok = int(wcok.split()[1])
        self.assertEqual(gate.parse_g_transcript(eng.handle_g(96), mode="wc", first_tok=first_tok), [])
        # Slot 1 WC must not pretend to populate slot-0 pending_tok.
        wcok_s1 = eng.handle_wc(1, 0, 1, [4, 5])
        self.assertEqual(wcok_s1, "@@WCOK 101 0.50")
        self.assertEqual(eng.pending_tok, -1)
        self.assertEqual(gate.parse_g_transcript(eng.handle_g(96), mode="wc", first_tok=-1), [])

        # G 0 via mock serve engine + parse_g_transcript emits zero @@TOK lines.
        eng_g0 = _MockServeEngine(None, [101, 102], eos_id=99)
        fed_g0 = eng_g0.handle_f([1, 2])
        self.assertEqual(
            gate.parse_g_transcript(eng_g0.handle_g(0), mode="flat", first_tok=int(fed_g0.split()[2])),
            [],
        )

        # Immediate EOS as pending_tok -> @@EOS line (not @@TOK), @@DONE 0.
        eng_eos = _MockServeEngine(None, [99, 102], eos_id=99)
        fed = eng_eos.handle_f([1, 2])
        first_tok = int(fed.split()[2])
        self.assertEqual(first_tok, 99)
        g_lines = eng_eos.handle_g(96)
        self.assertIn("@@EOS 99", g_lines)
        self.assertNotIn("@@TOK 99", g_lines)
        self.assertEqual(
            gate.parse_g_transcript(g_lines, mode="flat", first_tok=first_tok), [])
        # Mismatched immediate @@EOS vs first_tok (including first_tok=-1) must raise.
        for bad_first in (5, -1):
            with self.subTest(bad_first=bad_first):
                with self.assertRaisesRegex(ValueError, "immediate @@EOS id 99"):
                    gate.parse_g_transcript(
                        ["@@EOS 99\n", "@@DONE 0 1.00\n"], mode="flat", first_tok=bad_first
                    )

    def test_parse_g_transcript_rejects_malformed_streams(self):
        bad_transcripts = [
            (["@@TOK 5\n", "@@DONE 2 1.00\n"], "reports 2"),
            (["@@TOK 5\n"], "before @@DONE"),
            (["@@TOK 5\n", "@@ERR failed G: boom\n"], "engine error"),
            (["@@EOS 9\n", "@@TOK 5\n", "@@DONE 1 1.0\n"], "after @@EOS"),
            (["@@TOK -3\n", "@@DONE 1 1.0\n"], "negative @@TOK"),
            (["@@TOK +5\n", "@@DONE 1 1.0\n"], "non-integer @@TOK"),
            (["@@TOK 1_0\n", "@@DONE 1 1.0\n"], "non-integer @@TOK"),
            (["@@EOS -1\n", "@@DONE 0 1.0\n"], "non-integer or negative @@EOS"),
            (["@@TOK 5\n", "@@DONE 1 nan\n"], "elapsed_ms"),
            (["@@TOK 5\n", "@@DONE 1 -0.5\n"], "elapsed_ms"),
            (["@@TOK 5\n", "@@DONE 1 1.0\n", "@@TOK 6\n"], "after @@DONE"),
            (["@@FED 3 5 1.0\n", "@@TOK 5\n", "@@DONE 1 1.0\n"], "unexpected protocol"),
            (["@@TOK abc\n", "@@DONE 1 1.0\n"], "non-integer @@TOK"),
        ]
        for lines, msg in bad_transcripts:
            with self.subTest(lines=lines):
                with self.assertRaisesRegex(ValueError, msg):
                    gate.parse_g_transcript(lines, mode="flat", first_tok=5)
        # Valid CRLF / blank line handling with G2-style DONE suffix (flat-only) and EOS tail.
        ok = ["@@TOK 5\r\n", "@@TOK 6\r\n", "@@EOS 99\r\n", "\r\n",
              "@@DONE 2 1.00 json_complete=1\r\n"]
        self.assertEqual(gate.parse_g_transcript(ok, mode="flat", first_tok=5), [5, 6])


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
        self.assertTrue(hasattr(pkg_mod, "assemble_generated_tokens"))
        self.assertTrue(hasattr(pkg_mod, "parse_g_transcript"))


if __name__ == "__main__":
    unittest.main()
