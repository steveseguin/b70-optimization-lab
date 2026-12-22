#!/usr/bin/env python3
"""Offline tests. No engine binary, external network or GPU required."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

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
        row = dict(key="x", family="exact", request_sha256="same", input_ids_sha256="prompt",
                   text="7", error=None, prompt_tokens=20, output_tokens=1, cached_tokens=0,
                   ttft_ms=5, itl_ms=None)
        runs = [dict(arm=arm, seed=2, seconds=1, rows=[dict(row, output_ids=[i])])
                for i, arm in enumerate("AB")]
        scores = q.compare(runs, args, True)["all"]
        self.assertEqual(scores["paired"]["both_pass"], 1)
        self.assertEqual(scores["exact_mismatches"], [(2, "x")])
        runs[1]["rows"][0]["input_ids_sha256"] = "different"
        with self.assertRaises(ValueError):
            q.compare(runs, args, False)

    def test_ring_pair_rejects_different_stop_ids(self):
        args = q.argparse.Namespace(slo_ms=200, itl_slo_ms=50)
        row = dict(error=None, input_ids_sha256="prompt", output_ids=[1, 2], stop_ids=[0, 909], position="early")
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
        args = q.argparse.Namespace(mock_url=None, ring_check=True)
        self.assertEqual(q.check_native(run, [task], args),
                         ["ring replay retrieval position mismatch: retrieval-2"])
        self.assertIsNone(row["error"])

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
            self.wfile.write(b'data: {"choices":[],"usage":{"completion_tokens":2,"prompt_tokens":500}}\n\ndata: [DONE]\n\n')

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{httpd.server_port}", requests
        finally:
            httpd.shutdown()
            thread.join(2)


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


if __name__ == "__main__":
    unittest.main()
