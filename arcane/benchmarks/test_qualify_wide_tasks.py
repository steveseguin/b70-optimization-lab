#!/usr/bin/env python3
"""Offline tests. No engine binary, external network or GPU required."""
from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qualify_wide_tasks as q

sys.path.insert(0, str(q.ROOT / "serve"))
import universal_server as server


def fenced(code):
    return f"```python\ndef solve(xs):\n    {code}\n```"


class Validators(unittest.TestCase):
    def test_seed_load_and_needles(self):
        for length in (512, 2048, 4096, 8192):
            common = q.battery(2, length, "shared_prefix")
            self.assertEqual(len(common), 40)
            self.assertEqual(common, q.battery(2, length, "shared_prefix"))
            independent = q.battery(2, length, "independent")
            self.assertNotEqual(common, independent)
            self.assertNotEqual(independent, q.battery(1, length, "independent"))
            self.assertTrue(os.path.commonprefix([t.prompt for t in common]).endswith("Request "))
            self.assertLess(len(os.path.commonprefix([t.prompt for t in independent])), 12)
            for tasks in (independent, common):
                for t in tasks:
                    if t.family == "retrieval":
                        at = t.prompt.index(t.expected)/len(t.prompt.split("End of log")[0])
                        self.assertAlmostEqual(at, {"early": .06, "middle": .5, "late": .94}[t.position], delta=.15)
                    if t.family in ("retrieval", "exact"):
                        self.assertIsNone(q.validate(t, t.expected+"\n"))
                        self.assertTrue(q.validate(t, "Answer: "+t.expected))
        self.assertEqual([t.family for t in q.battery(0, 512, "independent", limit=4)], list(q.FAMILIES))

    def test_strict_json(self):
        task = q.battery(42, 512, "independent")[0]
        valid = json.dumps(task.expected)
        self.assertIsNone(q.validate(task, valid))
        for bad in ("null", "[]", valid+"!", valid.replace("{", '{"name":"reserve",', 1),
                    valid.replace("false", "0"), valid.replace("false", "NaN"),
                    valid.replace("reserve", "retry"), valid.replace('"id"', '"other"'),
                    valid.replace('"arguments"', '"extra":0,"arguments"')):
            self.assertTrue(q.validate(task, bad), bad)
        for count in (0, 10, True, float(task.expected["arguments"]["count"])):
            bad = dict(task.expected, arguments=dict(task.expected["arguments"], count=count))
            self.assertEqual(q.validate(task, json.dumps(bad)), "schema")

    def test_python(self):
        t = q.battery(566, 512, "independent")[1]
        self.assertIsNone(q.validate(t, fenced("return sum(x for x in xs if x > 7)")))
        self.assertEqual(q.validate(t, fenced("return 0")), "assertion")
        self.assertEqual(q.validate(t, "return 0"), "code_format")
        self.assertEqual(q.validate(t, fenced("return 1//0")), "runtime")
        self.assertEqual(q.check_code(fenced("while True: pass"), [([], 0)], .25), "timeout")

    def test_no_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"blocked"
            for code in (f"open({str(path)!r}, 'w')", "import os", "return xs.__class__",
                         "__import__('socket').socket()", "return globals()", "return eval('3')",
                         "return ().__class__.__bases__", "return [x for x in xs if x.real]"):
                self.assertEqual(q.check_code(fenced(code), [([], 0)]), "unsafe_or_syntax")
            self.assertFalse(path.exists())


class ExactEvidence(unittest.TestCase):
    def runs(self):
        row = dict(key="x", family="exact", request_sha256=q.digest("same"),
                   input_ids_sha256=q.digest([1, 2, 3]), text="7", error=None,
                   prompt_tokens=20, output_tokens=1, cached_tokens=0,
                   ttft_ms=5, itl_ms=None, output_ids=[7])
        return [dict(arm=arm, seed=2, seconds=1, rows=[dict(row)]) for arm in "AB"]

    def args(self, mock=False):
        return q.argparse.Namespace(slo_ms=200, itl_slo_ms=50,
                                    mock_url="http://offline" if mock else None)

    def test_exact_pass_uses_token_ids_not_text(self):
        runs = self.runs()
        score = q.compare(runs, self.args(), True)["all"]
        self.assertEqual(score["exact_token_id_check"], "native output IDs")
        self.assertEqual(score["exact_mismatches"], [])
        runs[1]["rows"][0]["output_ids"] = [8]
        self.assertEqual(q.compare(runs, self.args(), True)["all"]["exact_mismatches"], [(2, "x")])

    def test_missing_or_malformed_native_evidence_fails_closed(self):
        cases = [
            ("request_sha256", None, "request_sha256"),
            ("request_sha256", "not-a-digest", "request_sha256"),
            ("input_ids_sha256", None, "input_ids_sha256"),
            ("input_ids_sha256", "not-a-digest", "input_ids_sha256"),
            ("output_ids", None, "output IDs"),
            ("output_ids", "7", "output IDs"),
            ("output_ids", [True], "output IDs"),
            ("output_ids", [-1], "output IDs"),
            ("output_ids", [7.0], "output IDs"),
            ("output_ids", [], "output IDs"),
            ("output_ids", [7, 8], "output IDs"),
            ("output_tokens", 2, "output IDs"),
            ("output_tokens", True, "output IDs"),
        ]
        for field, value, message in cases:
            with self.subTest(field=field, value=value):
                runs = self.runs()
                for run in runs:
                    if value is None:
                        run["rows"][0].pop(field)
                    else:
                        run["rows"][0][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    q.compare(runs, self.args(), True)
        runs = self.runs()
        for run in runs:
            run["rows"][0].pop("input_ids_sha256")
        with self.assertRaisesRegex(ValueError, "input_ids_sha256"):
            q.compare(runs, self.args(), False)

    def test_mock_exact_never_claims_native_token_parity(self):
        runs = self.runs()
        for run in runs:
            run["rows"][0].pop("input_ids_sha256")
            run["rows"][0].pop("output_ids")
        score = q.compare(runs, self.args(mock=True), True)["all"]
        self.assertEqual(score["paired"]["both_pass"], 1)
        self.assertIn("SKIPPED mock", score["exact_token_id_check"])
        self.assertNotIn("exact_mismatches", score)
        self.assertEqual(score["mock_visible_mismatches"], [])
        runs[1]["rows"][0]["text"] = "8"
        score = q.compare(runs, self.args(mock=True), True)["all"]
        self.assertEqual(score["mock_visible_mismatches"], [(2, "x")])
        runs[0]["rows"][0]["input_ids_sha256"] = q.digest([1, 2, 3])
        with self.assertRaisesRegex(ValueError, "input_ids_sha256"):
            q.compare(runs, self.args(mock=True), True)


class NativeTraceEvidence(unittest.TestCase):
    def fixture(self):
        run = {"rows": [{"key": "x", "text": "answer"}, {"key": "y", "text": "other"}]}
        x = dict(key="x", input_ids_sha256=q.digest([1]), output_ids=[7], replica=0)
        y = dict(key="y", input_ids_sha256=q.digest([2]), output_ids=[8], replica=1)
        records = [{"pid": 5, "card": "2"}, {"pid": 6, "card": "4"}, y, x,
                   {"native": {"card": "2", "prefix": {}}},
                   {"native": {"card": "4", "prefix": {}}}]
        return run, records

    def test_complete_receipts_join_independent_of_http_completion_order(self):
        run, records = self.fixture()
        q.attach_native_evidence(records, run, ["2", "4"])
        self.assertEqual([row["output_ids"] for row in run["rows"]], [[7], [8]])
        self.assertEqual([row["text"] for row in run["rows"]], ["answer", "other"])
        self.assertEqual([p["card"] for p in run["native"]], ["2", "4"])

    def test_duplicate_request_receipt_cannot_overwrite_output(self):
        run, records = self.fixture()
        records.insert(4, dict(records[3], output_ids=[999]))
        with self.assertRaisesRegex(RuntimeError, "duplicate native request"):
            q.attach_native_evidence(records, run, ["2", "4"])
        self.assertNotIn("output_ids", run["rows"][0])

    def test_unexpected_or_missing_native_request_receipt(self):
        for mutation in ("extra", "missing"):
            with self.subTest(mutation=mutation):
                run, records = self.fixture()
                if mutation == "extra":
                    records.insert(4, dict(records[3], key="z"))
                else:
                    records.pop(3)
                with self.assertRaisesRegex(RuntimeError, "missing or unexpected"):
                    q.attach_native_evidence(records, run, ["2", "4"])

    def test_duplicate_native_card_does_not_mask_missing_replica(self):
        run, records = self.fixture()
        records[-1] = {"native": {"card": "2"}}
        with self.assertRaisesRegex(RuntimeError, "diagnostic topology"):
            q.attach_native_evidence(records, run, ["2", "4"])

    def test_native_record_cannot_overwrite_http_fields_or_invent_replica(self):
        for field, value in (("text", "forged"), ("replica", 2), ("replica", True)):
            with self.subTest(field=field, value=value):
                run, records = self.fixture()
                records[3][field] = value
                with self.assertRaisesRegex(RuntimeError, "invalid native request receipt"):
                    q.attach_native_evidence(records, run, ["2", "4"])


class Statistics(unittest.TestCase):
    def test_intervals_and_exact(self):
        self.assertEqual(q.mcnemar(0, 0), 1)
        self.assertEqual(q.mcnemar(6, 0), .03125)
        self.assertEqual(q.mcnemar(1, 9), 22/1024)
        self.assertEqual(q.mcnemar(9, 1), 22/1024)
        self.assertAlmostEqual(q.wilson(5, 10)[0], .23659309)
        self.assertAlmostEqual(q.wilson(0, 10)[1], .27753280)
        self.assertEqual(q.wilson(10, 10)[1], 1)
        self.assertIsNone(q.wilson(0, 0))
        self.assertEqual(q.percentiles([3, 2, 1]), {"p50": 2, "p95": 3})

    def test_pairs(self):
        pairs = q.paired(dict(a=True, b=False, c=False, d=True, e=True),
                         dict(a=True, b=True, c=False, d=False, e=False))
        self.assertEqual(pairs, dict(both_pass=1, a_only=2, b_only=1, both_fail=1, mcnemar_p=1))
        with self.assertRaises(ValueError):
            q.paired({"x": True}, {"y": False})

    def test_exact_token_guard(self):
        args = q.argparse.Namespace(slo_ms=200, itl_slo_ms=50)
        row = dict(key="x", family="exact", request_sha256=q.digest("same"), input_ids_sha256=q.digest([1]),
                   text="7", error=None, prompt_tokens=20, output_tokens=1, cached_tokens=0,
                   ttft_ms=5, itl_ms=None)
        runs = [dict(arm=arm, seed=2, seconds=1, rows=[dict(row, output_ids=[i])])
                for i, arm in enumerate("AB")]
        scores = q.compare(runs, args, True)["all"]
        self.assertEqual(scores["paired"]["both_pass"], 1)
        self.assertEqual(scores["exact_mismatches"], [(2, "x")])
        runs[1]["rows"][0]["input_ids_sha256"] = q.digest([2])
        with self.assertRaises(ValueError):
            q.compare(runs, args, False)

    def test_ring_pair_rejects_different_stop_ids(self):
        args = q.argparse.Namespace(slo_ms=200, itl_slo_ms=50)
        row = dict(error=None, input_ids_sha256=q.digest([1]), output_ids=[1, 2] + [0]*31,
                   stop_ids=[0, 909], position="early", boundary=2304, last_position=2335)
        runs = [dict(arm=arm, seed=2, seconds=1, rows=[],
                     native=[{"ring": {"retrieval-0": dict(row)}}]) for arm in "AB"]
        self.assertEqual(q.compare(runs, args, True)["ring_replay"]["paired"]["both_pass"], 1)
        runs[1]["native"][0]["ring"]["retrieval-0"]["position"] = "middle"
        with self.assertRaisesRegex(RuntimeError, "position mismatch"):
            q.compare(runs, args, False)
        runs[1]["native"][0]["ring"]["retrieval-0"]["position"] = "early"
        runs[1]["native"][0]["ring"]["retrieval-0"]["stop_ids"] = [0]
        with self.assertRaisesRegex(RuntimeError, "stop IDs mismatch"):
            q.compare(runs, args, False)
        runs[1]["native"][0]["ring"]["retrieval-0"]["stop_ids"] = [0, 909]
        runs[1]["native"][0]["ring"]["retrieval-0"]["input_ids_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "input_ids_sha256"):
            q.compare(runs, args, False)
        runs[1]["native"][0]["ring"]["retrieval-0"]["input_ids_sha256"] = q.digest([1])
        runs[1]["native"][0]["ring"]["retrieval-0"]["output_ids"] = []
        with self.assertRaisesRegex(ValueError, "output_ids"):
            q.compare(runs, args, True)

    def test_ring_pair_rejects_equal_truncated_traces(self):
        args = q.argparse.Namespace(slo_ms=200, itl_slo_ms=50)
        row = dict(error=None, input_ids_sha256=q.digest([1]), output_ids=[1]*32,
                   stop_ids=[0], position="early", boundary=2304, last_position=2335)
        runs = [dict(arm=arm, seed=2, seconds=1, rows=[],
                     native=[{"ring": {"retrieval-0": dict(row)}}]) for arm in "AB"]
        for exact in (False, True):
            with self.subTest(exact=exact), self.assertRaisesRegex(ValueError, "incomplete ring output_ids"):
                q.compare(runs, args, exact)

    def test_ring_pair_rejects_nonwrapping_receipt(self):
        args = q.argparse.Namespace(slo_ms=200, itl_slo_ms=50)
        row = dict(error=None, input_ids_sha256=q.digest([1]), output_ids=[1]*33,
                   stop_ids=[0], position="early", boundary=2303, last_position=2334)
        runs = [dict(arm=arm, seed=2, seconds=1, rows=[],
                     native=[{"ring": {"retrieval-0": dict(row)}}]) for arm in "AB"]
        with self.assertRaisesRegex(ValueError, "boundary/last_position"):
            q.compare(runs, args, True)

    def test_ring_pair_rejects_inconsistent_last_position(self):
        args = q.argparse.Namespace(slo_ms=200, itl_slo_ms=50)
        row = dict(error=None, input_ids_sha256=q.digest([1]), output_ids=[1]*33,
                   stop_ids=[0], position="early", boundary=2304, last_position=2334)
        runs = [dict(arm=arm, seed=2, seconds=1, rows=[],
                     native=[{"ring": {"retrieval-0": dict(row)}}]) for arm in "AB"]
        with self.assertRaisesRegex(ValueError, "boundary/last_position"):
            q.compare(runs, args, False)

    def test_schedule(self):
        self.assertEqual(q.schedule("abba", 0), "ABBA")
        self.assertEqual({q.schedule("auto", i) for i in range(32)}, {"ABBA", "BAAB"})
        for seed in range(20):
            order = q.schedule("random", seed)
            self.assertEqual(order, q.schedule("random", seed))
            self.assertEqual(set(order[:2]), set("AB"))
            self.assertEqual(set(order[2:]), set("AB"))

    def test_slo(self):
        row = dict(error=None, ttft_ms=9, itl_ms=1, prompt_tokens=100, cached_tokens=30, output_tokens=2)
        rows = [row, dict(row, error="schema"), dict(row, ttft_ms=11), dict(row, itl_ms=5)]
        s = q.summarize(rows, 2, q.argparse.Namespace(slo_ms=10, itl_slo_ms=3))
        self.assertEqual((s["correct"], s["correct_per_min"], s["output_tps"], s["prefill_tps"]),
                         (3, 30, 4, 140))


class Worker:
    corrupt = False

    def reset(self):
        self.state = {}

    def wide_step(self, entries):
        out = []
        for slot, pos, token in entries:
            history = self.state.setdefault(slot, [])
            if len(history) != pos:
                raise AssertionError("slot position drift")
            history.append(token)
            out.append(sum(history))
        if self.corrupt and len(entries) > 1:
            out[0] = out[1]
        return out


RING_MARKERS = {
    "<|content_thinking|>": 100,
    "<|end_message|>": 101,
    "<|message_model|>": 102,
    "<|content_text|>": 103,
    "<|content_model_end_sampling|>": 909,
}
RING_OUTPUT = [100, 200, 101, 102, 201, 103, 202, 203, 909, 204] + [0] * 23


class RingFixture(Worker):
    ctx, eos_id, eot_id = 4096, 0, 2

    def __init__(self, output):
        self.output = output

    def encode_text(self, *args):
        return [1]

    def encode(self, text, parse_special=True):
        return [RING_MARKERS[text]] if text in RING_MARKERS else []

    def wide_chunk_step(self, slot, pos, ids, need):
        super().wide_step([(slot, pos+j, t) for j, t in enumerate(ids)])
        if need:
            self.boundary = pos + len(ids)
            return self.output[0]
        return -1

    def wide_step(self, entries):
        super().wide_step(entries)
        return [self.output[pos-self.boundary+1] for _, pos, _ in entries]

    def piece_bytes(self, tid):
        # Native marker pieces may be empty. 909 is a request-specific stop
        # distinct from the engine's EOS/EOT, and 204 is after that stop.
        return {3: b"\n", 200: b"misleading reasoning", 201: b"Assistant",
                202: b"RX1234", 203: b"5678", 204: b"post-stop"}.get(tid, b"")


class Native(unittest.TestCase):
    def test_ragged(self):
        for n in (16, 32):
            w = Worker()
            result = q.ragged(w, n)
            self.assertEqual(result["widths"], [n-1, n, 1])
            self.assertFalse(result["mismatches"])
            w.corrupt = True
            self.assertEqual(q.ragged(w, n)["mismatches"], [[0, 0], [1, 0]])

    def test_ring_selection_covers_all_positions_with_two_digit_ids(self):
        inputs = {f"retrieval-{i}": None for i in reversed(range(16))}
        self.assertEqual(sorted(inputs)[:3], ["retrieval-0", "retrieval-1", "retrieval-10"])
        self.assertEqual(q.select_ring_inputs(inputs), [
            ("retrieval-0", "early"), ("retrieval-1", "middle"), ("retrieval-2", "late")])
        with self.assertRaisesRegex(ValueError, "missing retrieval positions: late"):
            q.select_ring_inputs({"retrieval-0": None, "retrieval-10": None})
        self.assertEqual(q.select_ring_inputs({"retrieval-0": None}, smoke=True),
                         [("retrieval-0", "early")])
        with self.assertRaisesRegex(ValueError, "missing retrieval positions"):
            q.select_ring_inputs({}, smoke=True)
        with self.assertRaisesRegex(ValueError, "invalid ring retrieval key"):
            q.select_ring_inputs({"retrieval-01": None}, smoke=True)

    def test_ring_qualification_requires_three_positions_not_partial_load(self):
        base = ["--profile", q.INK, "--mock-url", "http://offline",
                "--ring-check", "--out-json", "a.json", "--out-md", "a.md"]
        for args in (["--tasks-per-cat", "2"], ["--max-tasks", "10"]):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                q.parse(base + args)
        self.assertEqual(q.parse(base + ["--tasks-per-cat", "3", "--max-tasks", "11"]).max_tasks, 11)
        self.assertTrue(q.parse(base + ["--smoke"]).smoke)

    def test_ring_result_label_must_match_original_task(self):
        task = q.Task("retrieval-2", "retrieval", "", "RX12345678", "late")
        row = dict(position="middle", text=task.expected)
        run = {"native": [{"ring": {task.key: row}}]}
        args = q.argparse.Namespace(mock_url=None, ring_check=True, smoke=True)
        self.assertEqual(q.check_native(run, [task], args),
                         ["ring replay retrieval position mismatch: retrieval-2"])
        self.assertIsNone(row["error"])
        args.smoke = False
        self.assertIn("incomplete ring replay positions: ['middle']", q.check_native(run, [task], args))

    def test_ring(self):
        w = RingFixture([0] * 33)
        row = q.ring_probe(w, w, [3]*2048, [0, 2], server)
        self.assertEqual(row["boundary"], 2304)
        self.assertEqual(len(w.state[0]), 2304+32)
        self.assertEqual(row["text"], "")
        self.assertEqual(row["stop_token_id"], 0)

    def test_ring_scores_http_visible_content_not_raw_pieces(self):
        w = RingFixture(RING_OUTPUT)
        row = q.ring_probe(w, w, [3]*2048, [0, 909], server)
        self.assertEqual(row["boundary"], 2304)
        self.assertEqual(row["last_position"], 2335)
        self.assertEqual(len(w.state[0]), 2304+32)
        self.assertEqual(row["output_ids"], RING_OUTPUT)
        self.assertEqual(row["stop_ids"], [0, 909])
        self.assertEqual(row["stop_token_id"], 909)
        self.assertEqual(row["raw_piece_text"], "misleading reasoningAssistantRX12345678")
        self.assertEqual(row["reasoning_text"], "misleading reasoning")
        self.assertEqual(row["text"], "RX12345678")
        task = q.Task("retrieval-0", "retrieval", "", "RX12345678")
        self.assertIsNone(q.validate(task, row["text"]))
        self.assertEqual(q.validate(task, row["raw_piece_text"]), "wrong_answer")

    def test_ring_probe_rejects_missing_step_output(self):
        w = RingFixture(RING_OUTPUT)
        with patch.object(w, "wide_step", return_value=[]):
            with self.assertRaisesRegex(ValueError, "invalid ring output ID"):
                q.ring_probe(w, w, [3]*2048, [0, 909], server)

    def test_ring_empty_padding_cannot_fake_boundary(self):
        w = RingFixture(RING_OUTPUT)
        with patch.object(w, "encode_text", return_value=[]):
            with self.assertRaisesRegex(ValueError, "padding did not reach"):
                q.ring_probe(w, w, [3]*2048, [0, 909], server)

    def test_evidence(self):
        h = {"kv": "q8_0"}
        marker = "[Inkling wide] B70_INK_WIDE_KV_Q4=1 overrides q8_0 with asymmetric Q4 KV (lossy)"
        self.assertEqual(q.effective_kv("q8_0", h, "", False, 1), "q8_0")
        self.assertEqual(q.effective_kv("q8_0", h, marker, True, 1), "q4")
        self.assertEqual(q.effective_kv("f16", {"kv":"f16"}, "", False, 1), "f16")
        for count, log, expect in ((1, "", True), (4, marker, True), (1, marker, False)):
            with self.assertRaises(RuntimeError):
                q.effective_kv("q8_0", h, log, expect, count)

    def test_separate_snapshot_gate(self):
        self.assertIn("SKIPPED", q.snapshot_gate(None)["status"])
        with patch.object(q.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, "W25Z_INKLING_Q4_WR_OK", "")
            self.assertIn("CPU only", q.snapshot_gate(Path(__file__))["status"])
            run.return_value = subprocess.CompletedProcess([], 0, "unrecognized", "")
            with self.assertRaises(RuntimeError):
                q.snapshot_gate(Path(__file__))

    def test_prefix_mode_boundary(self):
        class Cache(Worker):
            capabilities = {"wide_cache": "1"}
            mode = "balanced"
            lock = threading.Lock()
            active = 1
            saved = False

            def wide_restore_prefix(self, slot, tokens, lcp_hint=0):
                return (64 if self.active == 1 and self.saved else 0, lcp_hint)

            def wide_chunk_step(self, slot, pos, ids, need):
                self.saved = True
                return 51 if need else -1

            def _write_all(self, line):
                self.active = int(line.split()[-1])

            def _readline_bytes(self):
                return b"@@OK"

        w = Cache()
        result = q.prefix_probe(w, False)
        self.assertTrue(result["continuation_ok"])
        self.assertTrue(result["round_trip_ok"])
        self.assertEqual(result["cross_mode_restored"], 0)
        self.assertEqual(w.active, 1)

    def test_no_orphan(self):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"], start_new_session=True)
        q.stop(p, 2)
        self.assertIsNotNone(p.poll())


@contextmanager
def stub():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            assert self.path == "/health"
            self.send_response(200)
            self.end_headers()
            kv = "q4" if self.headers["X-Wide-Arm"] == "B" else "q8_0"
            self.wfile.write(json.dumps({"kv": "q8_0", "effective_kv": kv}).encode())

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = req["messages"][0]["content"]
            arm = self.headers["X-Wide-Arm"]
            requests.append((arm, req))
            key = self.headers["X-Request-Id"]
            answer = "wrong"
            if key.startswith("retrieval"):
                answer = re.search(r"event_0000=(\w+)", text)[1]
            if key.startswith("code") and arm == "A":
                k = re.search(r"greater than (\d+)", text)[1]
                answer = fenced(f"return sum(x for x in xs if x > {k})")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for part in (answer[:1], answer[1:]):
                self.wfile.write(b"data: " + json.dumps({"choices":[{"delta":{"content":part}}]}).encode()+b"\n\n")
            self.wfile.write(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":2,"prompt_tokens":500,"total_tokens":502,"prompt_tokens_details":{"cached_tokens":0}}}\n\ndata: [DONE]\n\n')

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{httpd.server_port}", requests
        finally:
            httpd.shutdown()
            thread.join(2)


class DeliveryReceipt(unittest.TestCase):
    CONTENT = {"choices": [{"delta": {"content": "RX12345678"}}]}
    TERMINAL = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
    USAGE = {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102,
             "prompt_tokens_details": {"cached_tokens": 0}}

    def read(self, events, done=True):
        wire = b"".join(b"data: " + json.dumps(ev).encode() + b"\n\n" for ev in events)
        if done:
            wire += b"data: [DONE]\n\n"
        task = q.Task("retrieval-0", "retrieval", "", "RX12345678")
        with patch.object(q, "request", return_value=io.BytesIO(wire)):
            return q.complete("http://offline", "A", task, {}, 2, time.monotonic())

    def test_valid_terminal_and_usage(self):
        for cached in (0, 100):
            usage = dict(self.USAGE, prompt_tokens_details={"cached_tokens": cached})
            for events in ([self.CONTENT, dict(self.TERMINAL, usage=usage)],
                           [self.CONTENT, self.TERMINAL, {"choices": [], "usage": usage}]):
                with self.subTest(cached=cached, events=events):
                    row = self.read(events)
                    self.assertEqual(row["text"], "RX12345678")
                    self.assertEqual(row["finish"], "stop")
                    self.assertEqual(row["cached_tokens"], cached)
                    self.assertEqual(row["prompt_tokens"], 100)
                    self.assertEqual(row["output_tokens"], 2)

    def test_unknown_and_invalid_cache_counts_are_not_zero(self):
        missing = {k: v for k, v in self.USAGE.items() if k != "prompt_tokens_details"}
        for usage in [missing, *[dict(self.USAGE, prompt_tokens_details=details)
                                  for details in (None, {}, [], {"cached_tokens": None},
                                                  {"cached_tokens": False}, {"cached_tokens": "0"},
                                                  {"cached_tokens": -1}, {"cached_tokens": 101})]]:
            with self.subTest(usage=usage), self.assertRaisesRegex(ValueError, "cached tokens"):
                self.read([self.CONTENT, dict(self.TERMINAL, usage=usage)])

    def test_reported_counts_must_be_integers_and_consistent(self):
        missing_total = {k: v for k, v in self.USAGE.items() if k != "total_tokens"}
        for usage in [missing_total, *[dict(self.USAGE, **bad) for bad in
                                       ({"prompt_tokens": 0}, {"prompt_tokens": -1},
                                        {"prompt_tokens": True}, {"prompt_tokens": "100"},
                                        {"completion_tokens": 0}, {"completion_tokens": 2.0},
                                        {"completion_tokens": False}, {"total_tokens": 101})]]:
            with self.subTest(usage=usage), self.assertRaisesRegex(ValueError, "token totals"):
                self.read([self.CONTENT, dict(self.TERMINAL, usage=usage)])

    def test_missing_duplicate_or_bad_terminal_and_error_events_rejected(self):
        valid = dict(self.TERMINAL, usage=self.USAGE)
        cases = [
            ([self.CONTENT, {"usage": self.USAGE, "choices": []}], "terminal"),
            ([self.CONTENT, self.TERMINAL, self.TERMINAL, {"usage": self.USAGE}], "second finish"),
            ([self.CONTENT, {"choices": [{"delta": {}, "finish_reason": "error"}], "usage": self.USAGE}], "finish reason"),
            ([self.CONTENT, valid, self.CONTENT], "after terminal"),
            ([self.CONTENT, valid, {"error": {"message": "worker lost"}}], "SSE error"),
            ([self.CONTENT, valid, {"usage": self.USAGE}], "duplicate usage"),
            ([self.CONTENT, self.TERMINAL], "timing/usage"),
            ([self.CONTENT], "missing finish reason"),
        ]
        for events, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.read(events)
        with self.assertRaisesRegex(ValueError, "truncated SSE"):
            self.read([self.CONTENT, valid], done=False)


class Offline(unittest.TestCase):
    def test_abba(self):
        with tempfile.TemporaryDirectory() as tmp, stub() as (url, requests):
            out, md = Path(tmp)/"summary.json", Path(tmp)/"summary.md"
            result = subprocess.run([sys.executable, "-B", q.__file__, "--mock-url", url,
                                     "--profile", q.INK, "--slots", "16", "--lengths", "2048",
                                     "--workloads", "shared_prefix", "--tasks-per-cat", "1", "--order", "abba",
                                     "--out-json", out, "--out-md", md], capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(out.read_text())
            self.assertIsNone(data["TOTAL_NEW_GPU_FAULTS"])
            cell, = data["cells"]
            self.assertEqual(len(requests), 16)
            self.assertTrue(all(req["temperature"] == 0 and req["stream"] for _, req in requests))
            self.assertEqual(cell["kv_sequence"], ["q8_0", "q4", "q4", "q8_0"])
            self.assertTrue(all(r["requested_kv"] == "q8_0" for r in cell["runs"]))
            self.assertEqual(cell["scores"]["all"]["paired"], dict(
                both_pass=2, a_only=2, b_only=0, both_fail=4, mcnemar_p=.5))
            self.assertEqual(cell["scores"]["code"]["B"]["errors"], {"code_format": 2})
            self.assertIn("McNemar", md.read_text())
            self.assertIn("q8_0 → q4", md.read_text())


class InheritedEnvSecretFilter(unittest.TestCase):
    def test_secret_env_never_written_even_on_early_journal_failure(self):
        secrets = {
            "B70_API_KEY": "sk-live-608-secret",
            "B70_APIKEY": "sk-live-608-apikey",
            "B70_API-KEY": "sk-live-608-hyphen",
            "B70_AUTH_TOKEN": "bearer-tok-608-secret",
            "INK_SECRET_KEY": "ink-key-608-secret",
            "B70_DB_PASSWORD": "db-pass-608-secret",
            "B70_PASS": "pass-608-secret",
            "B70_PRIVATE_KEY": "priv-608-secret",
            "B70_COOKIE": "cookie-608-secret",
            "B70_AUTHORIZATION": "auth-608-secret",
            "B70_SECRETS": "secrets-608-secret",
            "B70_CREDENTIALS": "creds-608-secret",
            "B70_PROXY_URL": "http://user:pw608@proxy.local:8080",
        }
        tuning = {"B70_QWEN4_WIDE_QSA_ESIMD": "1", "INK_SPEC_COST": "0.75", "B70_MAX_TOKENS": "256"}
        for name in ("B70_MAX_TOKENS", "B70_QWEN4_WIDE_QSA_ESIMD", "B70_HOST_CACHE_MB",
                     "B70_WIDE_BURST_COALESCE_MS", "INK_SPEC_COST"):
            self.assertFalse(q._is_secret_env_name(name), name)
        for name in secrets:
            if name != "B70_PROXY_URL":
                self.assertTrue(q._is_secret_env_name(name), name)
        self.assertTrue(q._is_secret_env_value(secrets["B70_PROXY_URL"]))

        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "out.json"
            args = SimpleNamespace(
                mock_url=None, out_json=out_json, out_md=Path(tmp) / "out.md",
                profile=q.QWEN, mode="lossless", cards=["0"], replicas=1, ctx=8192,
                smoke=True, slo_ms=500.0, itl_slo_ms=0.05, ring_check=False,
                engine_bin=Path("engine"), model=Path("model"),
            )
            run = dict(arm="A", seed=1, slots=1, env={}, requested_kv="f16")
            cell = dict(axis="B70_X", slots=1, target=512, workload="independent", order="abba", runs=[run])
            report = dict(kind="smoke", profile=q.QWEN, mode="lossless", cells=[cell], failures=[])
            with patch.dict(os.environ, {**secrets, **tuning}), \
                    patch.object(q, "journal", side_effect=RuntimeError("journal unavailable")):
                with self.assertRaises(RuntimeError):
                    with q.endpoint(args, run):
                        pass
            q.save(args, report)

            saved = out_json.read_text()
            for value in secrets.values():
                self.assertNotIn(value, saved)
            saved_env = json.loads(saved)["cells"][0]["runs"][0]["inherited_engine_env"]
            for name in secrets:
                self.assertNotIn(name, saved_env)
            self.assertEqual({k: saved_env.get(k) for k in tuning}, tuning)


class DynamicPackTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("B70_PACK_DIR", None)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.engine = self.root / "b70_engine"
        self.model = self.root / "model.gguf"
        self.engine.write_bytes(b"host only")
        self.model.write_bytes(b"fixture")

    def args(self, *, smoke=False):
        args = q.parse(["--profile", q.QWEN, "--cards", "0", "--prefill-fast-ab",
                        "--engine-bin", str(self.engine), "--model", str(self.model),
                        "--out-json", str(self.root / "out.json"), "--out-md", str(self.root / "out.md")])
        args.slots = []
        args.smoke = smoke
        return args

    def test_prefill_fast_finds_flag_in_sibling_and_override_pack(self):
        lib = self.root / "packs" / q.QWEN_PACK_LIB
        lib.parent.mkdir()
        lib.write_bytes(q.PREFILL.encode())
        args = self.args()
        report = {"failures": [], "cells": []}
        q.campaign(args, report)
        self.assertEqual(report["failures"], [])

        # Control: marker absent from both host and pack still skips.
        lib.write_bytes(b"no prefill flag")
        skipped = {"failures": [], "cells": []}
        q.campaign(args, skipped)
        self.assertEqual(skipped["failures"], [f"SKIPPED {q.PREFILL} absent from binary"])

        # B70_PACK_DIR override pointing away from the host sibling is consulted too.
        override = self.root / "override-packs"
        override.mkdir()
        (override / q.QWEN_PACK_LIB).write_bytes(b"x" + q.PREFILL.encode() + b"y")
        with patch.dict(os.environ, {"B70_PACK_DIR": str(override)}):
            q.campaign(args, report)
        self.assertEqual(report["failures"], [])

    def test_pack_path_and_symlink_safety(self):
        pack_dir = self.root / "packs"
        pack_dir.mkdir()
        real_lib = self.root / "real_qwen4.so"
        real_lib.write_bytes(q.PREFILL.encode())
        lib = pack_dir / q.QWEN_PACK_LIB

        for bad in ("relative/packs", str(pack_dir / ".." / "packs"), ""):
            with self.subTest(B70_PACK_DIR=bad), patch.dict(os.environ, {"B70_PACK_DIR": bad}):
                with self.assertRaisesRegex(RuntimeError, "absolute directory without"):
                    q.provenance(self.args())

        with patch.dict(os.environ, {"B70_PACK_DIR": str(self.root / "missing-packs")}):
            with self.assertRaises(RuntimeError):
                q.provenance(self.args())

        # A directory or non-regular file named like the pack library is rejected.
        lib.mkdir()
        args = self.args()
        with self.assertRaisesRegex(RuntimeError, "regular file"):
            q.campaign(args, {"failures": [], "cells": []})
        lib.rmdir()

        # Direct symlinks inside the pack directory are rejected for both preflight and provenance.
        try:
            lib.symlink_to(real_lib)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"symlinks unavailable: {exc}")
        with self.assertRaisesRegex(RuntimeError, "symlinks are not allowed"):
            q.campaign(self.args(), {"failures": [], "cells": []})
        with self.assertRaisesRegex(RuntimeError, "symlinks are not allowed"):
            q.provenance(self.args())
        lib.unlink()

        manifest = pack_dir / "packs.manifest"
        manifest.symlink_to(real_lib)
        with self.assertRaisesRegex(RuntimeError, "symlinks are not allowed"):
            q.provenance(self.args())

    def test_provenance_records_and_distinguishes_dynamic_packs(self):
        packs = self.root / "packs"
        packs.mkdir()
        for name in "qwen4 qwen35 lfm3 muse other_models mla_moe inkling2 common".split():
            (packs / f"libarcane_{name}.so").write_bytes(name.encode())

        def publish(tag):
            (packs / "libarcane_qwen4.so").write_bytes(tag + q.PREFILL.encode())
            (packs / "packs.manifest").write_text(
                "abi_id=" + "0" * 64 + "\n" + "".join(
                    f"{p.name} {sha256(p.read_bytes()).hexdigest()}\n" for p in sorted(packs.glob("*.so"))))

        publish(b"first ")
        args = SimpleNamespace(engine_bin=self.engine, model=self.model, smoke=True)
        before = q.provenance(args)
        old_manifest = (packs / "packs.manifest").read_bytes()
        publish(b"second ")
        after = q.provenance(args)
        self.assertNotEqual(old_manifest, (packs / "packs.manifest").read_bytes())
        self.assertNotEqual(before, after)
        paths = [rec["path"] for rec in after["packs"]]
        self.assertEqual(paths[0], str(packs / "packs.manifest"))
        self.assertEqual(len(after["packs"]), 9)  # manifest + 8 family/common libraries
        self.assertTrue(all("sha256" in rec for rec in after["packs"]))  # hashed even in smoke
        self.assertNotIn("sha256", next(c for c in after["checkpoint"] if c["path"] == str(self.model)))

        # Empty sibling packs/ is not an active dynamic pack directory.
        for old in packs.iterdir():
            old.unlink()
        self.assertEqual(q.provenance(args)["packs"], [])

    def test_pack_mutation_between_arms_fails_input_drift_check(self):
        packs = self.root / "packs"
        packs.mkdir()
        lib = packs / "libarcane_qwen4.so"
        lib.write_bytes(b"first pack build " + q.PREFILL.encode())
        args = self.args(smoke=True)
        args.mode, args.lengths, args.workloads = "lossless", [512], ["independent"]
        args.slots = [16]
        seen = []

        @contextmanager
        def fake_endpoint(_args, run):
            seen.append(run["arm"])
            if run["arm"] == "A":
                lib.write_bytes(b"second pack build with different size " + q.PREFILL.encode())
            yield "http://127.0.0.1:9"

        with (patch.object(q, "endpoint", fake_endpoint),
              patch.object(q, "measure", return_value=([], 1.0)),
              patch.object(q, "summarize", return_value={}),
              patch.object(q, "health", return_value={}),
              patch.object(q, "check_native", return_value=[]),
              patch.object(q, "compare", return_value={})):
            report = {"failures": [], "cells": [], "sampler": {}}
            with self.assertRaisesRegex(RuntimeError, "input changed during campaign"):
                q.campaign(args, report)
        self.assertEqual(seen, ["A"])
        self.assertEqual([r["path"] for r in report["identity"]["packs"]], [str(lib.resolve())])

    def test_symlinked_engine_resolves_real_packs_and_catches_new_pack_file(self):
        real_dir = self.root / "real"
        real_packs = real_dir / "packs"
        real_packs.mkdir(parents=True)
        real_engine = real_dir / "arcane"
        real_engine.write_bytes(b"host only")
        lib = real_packs / q.QWEN_PACK_LIB
        lib.write_bytes(q.PREFILL.encode())
        link_engine = self.root / "linked_b70_engine"
        try:
            link_engine.symlink_to(real_engine)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"symlinks unavailable: {exc}")
        args = self.args(smoke=True)
        args.engine_bin = link_engine
        report = {"failures": [], "cells": []}
        q.campaign(args, report)
        self.assertEqual(report["failures"], [])
        prov = q.provenance(args)
        self.assertEqual([r["path"] for r in prov["packs"]], [str(lib.resolve())])

        # Unrelated non-Arcane .so files are ignored, while adding a real pack mid-campaign fails drift.
        (real_packs / "unrelated.so").write_bytes(b"ignore")
        self.assertEqual([r["path"] for r in q.provenance(args)["packs"]], [str(lib.resolve())])

        args.mode, args.lengths, args.workloads = "lossless", [512], ["independent"]
        args.slots = [16]
        seen = []

        @contextmanager
        def fake_endpoint(_args, run):
            seen.append(run["arm"])
            if run["arm"] == "A":
                (real_packs / "packs.manifest").write_text("abi_id=new\n")
            yield "http://127.0.0.1:9"

        with (patch.object(q, "endpoint", fake_endpoint),
              patch.object(q, "measure", return_value=([], 1.0)),
              patch.object(q, "summarize", return_value={}),
              patch.object(q, "health", return_value={}),
              patch.object(q, "check_native", return_value=[]),
              patch.object(q, "compare", return_value={})):
            report = {"failures": [], "cells": [], "sampler": {}}
            with self.assertRaisesRegex(RuntimeError, "input changed during campaign: packs"):
                q.campaign(args, report)
        self.assertEqual(seen, ["A"])


if __name__ == "__main__":
    unittest.main()
