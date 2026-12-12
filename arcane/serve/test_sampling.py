"""Exercise HTTP sampling through the real serve pipe codec and scheduler."""
from collections import deque
import io
import json
import threading
import unittest
from unittest.mock import Mock, patch

import universal_server as server


class SamplingPipe(server.EngineWorker):
    arch = "llama"
    eos_id = -1
    slots = 1
    ctx = 256
    card_spec = "0"

    def __init__(self, sampling=True):
        self.supports_sampling = sampling
        self.has_g2 = True
        self.lock = threading.Lock()
        self.commands = []
        self.replies = deque()
        self.reject_sampler = False

    def _write_all(self, data):
        for line in data.decode("ascii").splitlines():
            self.commands.append(line)
            cmd = line.split()[0]
            if cmd == "S" and line != "S reset" and self.reject_sampler:
                self.replies.append(b"@@ERR invalid_sampling\n")
            elif cmd in ("R", "S"):
                self.replies.append(b"@@OK\n")
            elif cmd == "F":
                self.replies.append(b"@@FED 1 3 1.00 restored=1 eval=0\n")
            elif cmd == "G2":
                self.replies.extend([b"@@TOK 1\n", b"@@DONE 1 0\n"])
            elif cmd == "W":
                self.replies.append(b"@@WTOK 1 0.1\n")
            else:
                raise AssertionError(line)

    def _readline_bytes(self):
        return self.replies.popleft()

    def _read_lines_batch(self):
        lines = list(self.replies)
        self.replies.clear()
        return lines


class SamplingTest(unittest.TestCase):
    def setUp(self):
        self.worker = SamplingPipe()

    def post(self, payload, *, strict=False, wide=False, status=200):
        tok = Mock(spec=["encode", "piece_bytes"])
        tok.encode.return_value = [7]
        tok.piece_bytes.return_value = b"A"
        sched = server.ContinuousBatchScheduler(self.worker) if wide else None
        if sched is not None:
            self.addCleanup(sched.close)
        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", self.worker, sched)])
        cls = server.make_http_handler(pool, tok, "mock", "model", ["0"], 0, strict_params=strict)
        request = cls.__new__(cls)
        body = json.dumps(dict(prompt="test", max_tokens=1, **payload)).encode()
        request.path = "/v1/completions"
        request.rfile, request.wfile = io.BytesIO(body), io.BytesIO()
        request.headers = {"Content-Length": str(len(body))}
        request.send_response, request.send_header, request.end_headers = Mock(), Mock(), Mock()
        request.do_POST()
        request.send_response.assert_called_once_with(status)
        headers = dict(call.args for call in request.send_header.call_args_list)
        return request.wfile.getvalue(), headers

    def test_seeded_forwarding_and_reset_before_next_greedy(self):
        params = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.2, repetition_penalty=1.1,
                      repetition_last_n=16, seed=0)
        for stream in (False, True):
            raw, headers = self.post(dict(params, stream=stream), strict=True)
            self.assertNotIn("X-Arcane-Warning", headers)
            self.assertIn(b"[DONE]" if stream else b'"text": "A"', raw)
        self.post({"temperature": 0, "top_k": 20})
        self.post({})
        sample = "S temp=0.7 top_p=0.8 top_k=20 min_p=0.2 rep=1.1 rep_n=16 seed=0"
        self.assertEqual(self.worker.commands, ["R", sample, "F 7", "G2 1"] * 2 +
                         ["R", "S reset", "F 7", "G2 1", "R", "F 7", "G2 1"])

    def test_auto_seed_is_drawn_once_per_sampled_request(self):
        with patch.object(server.secrets, "randbits", side_effect=[456, 789]) as draw:
            self.post({"top_p": 0.5})
            self.post({"top_p": 0.5})
            self.post({"seed": 42})
        self.assertEqual([c.args for c in draw.call_args_list], [(63,), (63,)])
        sampled = [c for c in self.worker.commands if c.startswith("S temp")]
        self.assertEqual(len(sampled), 2)
        self.assertTrue(sampled[0].startswith("S temp=1.0 "))
        self.assertTrue(sampled[0].endswith("seed=456"))
        self.assertTrue(sampled[1].endswith("seed=789"))

    def test_supported_and_unsupported_parameters_together(self):
        raw, headers = self.post({"temperature": 1, "presence_penalty": 0.25})
        self.assertIn("presence_penalty", headers["X-Arcane-Warning"])
        self.assertNotIn("temperature", headers["X-Arcane-Warning"])
        for invalid in ({"frequency_penalty": 1}, {"seed": -1}, {"seed": 2**64},
                        {"min_p": 1.5}, {"top_p": 0}, {"temperature": float("nan")},
                        {"top_k": 2.5}, {"repetition_last_n": -2}):
            with self.subTest(params=invalid):
                before = self.worker.commands.copy()
                raw, _ = self.post(dict(invalid, stream=True), status=400, strict=True)
                self.assertIn(next(iter(invalid)), json.loads(raw)["error"]["message"])
                self.assertEqual(self.worker.commands, before)

    def test_legacy_never_receives_s(self):
        self.worker = SamplingPipe(sampling=False)
        _, headers = self.post({"temperature": 0.7, "seed": 2})
        self.assertIn("sampling=0", headers["X-Arcane-Warning"])
        self.post({"temperature": 0.7}, strict=True, status=400)
        self.assertEqual(self.worker.commands, ["R", "F 7", "G2 1"])

    def test_rejected_sampler_prevents_prefill_and_resets_before_reuse(self):
        self.worker.reject_sampler = True
        self.post({"temperature": 1, "seed": 1}, status=502)
        self.assertEqual(self.worker.commands[2:], ["R", "S reset"])
        self.worker.reject_sampler = False
        self.post({})
        self.assertEqual(self.worker.commands[4:], ["R", "F 7", "G2 1"])

    def test_wide_scheduler_drains_greedy_slots_around_engine_global_sampler(self):
        self.worker.slots = 2
        sched = server.ContinuousBatchScheduler(self.worker)
        self.addCleanup(sched.close)
        sampled = server._sampling_command({"temperature": 1, "seed": 10})
        with sched._cond:
            before = sched.submit([2, 3], 2, [])
            request = sched.submit([4], 1, [], sampling=sampled)
            after = sched.submit([5], 1, [])
        for item in (before, request, after):
            while True:
                kind, value = item.out_queue.get(timeout=2)
                if kind == "err":
                    raise value
                if kind == "done":
                    break
        kinds = [c.split()[0] for c in self.worker.commands]
        self.assertEqual(kinds, ["W", "W", "W", "R", "S", "F", "G2", "R", "S", "W"])
        self.assertEqual(self.worker.commands[-2], "S reset")

    def test_sampled_f_prefill_receipt_on_wide_replica(self):
        self.worker.slots = 2
        raw, _ = self.post({"temperature": 1}, wide=True)
        self.assertEqual(json.loads(raw)["usage"]["prompt_tokens_details"]["cached_tokens"], 1)

    def test_wide_peer_recovers_from_exclusive_request_failure(self):
        self.worker.slots = 2
        self.worker.reject_sampler = True
        sched = server.ContinuousBatchScheduler(self.worker)
        self.addCleanup(sched.close)
        with sched._cond:
            failed = sched.submit([7], 1, [], sampling=server._sampling_command({"temperature": 1}))
            peer = sched.submit([8], 1, [])
        kind, exc = failed.out_queue.get(timeout=2)
        self.assertEqual(kind, "err")
        self.assertIn("sampling configuration failed", str(exc))
        self.assertEqual(peer.out_queue.get(timeout=2), ("tok", 1))
        self.assertEqual(peer.out_queue.get(timeout=2), ("done", ("length", 1)))
        self.assertEqual([c.split()[0] for c in self.worker.commands], ["R", "S", "R", "S", "W"])
        self.assertEqual(self.worker.commands[-2], "S reset")

    def test_greedy_picture_tokens_use_f_on_wide_replica(self):
        self.worker.slots = 2
        sched = server.ContinuousBatchScheduler(self.worker)
        self.addCleanup(sched.close)
        replica = server.ReplicaWorker(0, "0", self.worker, sched)
        tokens = []
        count, reason = replica.generate_with_reason([7, 1 << 30], 1, [], tokens.append, requires_f=True)
        self.assertEqual((count, reason, tokens), (1, "length", [1]))
        self.assertEqual(self.worker.commands, ["R", f"F 7 {1 << 30}", "G2 1"])
