"""Wave-15L Track B: #130 prompt preparation off the decode lock, and sampling-parameter hygiene on every endpoint."""
from collections import deque
import concurrent.futures
import io
import json
import threading
import unittest
from unittest.mock import Mock, patch

import universal_server as server


class CountingLock:
    """threading.Lock that records which thread acquired it, so a test can count pipe transactions per request."""

    def __init__(self):
        self._lock = threading.Lock()
        self.owners = []

    def acquire(self, *args, **kwargs):
        got = self._lock.acquire(*args, **kwargs)
        if got:
            self.owners.append(threading.get_ident())
        return got

    def release(self):
        self._lock.release()

    def locked(self):
        return self._lock.locked()

    __enter__ = acquire

    def __exit__(self, *_exc):
        self.release()


class NativePipe(server.EngineWorker):
    """The b70_engine --serve line protocol: native E/E0 tokenizer (one ID per UTF-8 byte), R/S/F/G generation."""

    eos_id = -1
    slots = 1
    ctx = 1 << 16
    card_spec = "0"
    has_native_ctx = False
    native_text_chat = ""

    def __init__(self, arch="qwen3", sampling=False, gate=None):
        self.arch = arch
        self.supports_sampling = sampling
        self.capabilities = {"sampling": "1" if sampling else "0"}
        self.lock = CountingLock()
        self.commands = []
        self.replies = deque()
        self.gate = gate  # blocks the decode loop (with self.lock held), like a long in-flight generation
        self.in_decode = threading.Event()

    def _write_all(self, data):
        for line in data.decode("ascii").splitlines():
            cmd, _, rest = line.partition(" ")
            self.commands.append(line)
            if cmd in ("E", "E0"):
                ids = " ".join(str(b) for b in bytes.fromhex(rest))
                self.replies.append(f"@@IDS {ids}\n".encode())
            elif cmd in ("R", "S"):
                self.replies.append(b"@@OK\n")
            elif cmd == "F":
                self.replies.append(b"@@FED 1 3 1.00 restored=0 eval=1\n")
            elif cmd == "G":
                self.replies.extend([b"@@TOK 65\n", b"@@DONE 1 0\n"])
            else:
                raise AssertionError(line)

    def _readline_bytes(self):
        return self.replies.popleft()

    def _read_lines_batch(self):
        self.in_decode.set()
        if self.gate is not None:
            self.gate.wait(5)
        lines = list(self.replies)
        self.replies.clear()
        return lines


def native_tokenizer(worker):
    tok = server.NativeEngineTokenizer.__new__(server.NativeEngineTokenizer)
    tok.worker = worker
    tok.pieces = [bytes([i]) for i in range(256)]
    tok._short_cache = {}
    tok._short_cache_lock = threading.Lock()
    return tok


def make_request(handler, path, payload):
    request = handler.__new__(handler)
    raw = json.dumps(payload).encode()
    request.path, request.rfile, request.wfile = path, io.BytesIO(raw), io.BytesIO()
    request.headers = {"Content-Length": str(len(raw))}
    request.send_response, request.send_header, request.end_headers = Mock(), Mock(), Mock()
    return request


def run(request):
    request.do_POST()
    status = request.send_response.call_args.args[0]
    headers = dict(call.args for call in request.send_header.call_args_list)
    return status, headers, request.wfile.getvalue()


def chat(*texts):
    """One text is a user turn; more are system, user, assistant, user, ..."""
    if len(texts) == 1:
        return [{"role": "user", "content": texts[0]}]
    roles = ["system"] + ["user" if i % 2 else "assistant" for i in range(1, len(texts))]
    return [{"role": role, "content": text} for role, text in zip(roles, texts)]


class NativeBatchedEncodeTest(unittest.TestCase):
    def test_whole_prompt_is_one_pipe_transaction_in_segment_order(self):
        worker = NativePipe()
        tok = native_tokenizer(worker)
        messages = chat("You are terse. " * 6, "Explain the plan in detail. " * 5, "OK. " * 20, "Go on " * 12)
        segs, _, _ = server.format_chat_segments("qwen3", messages, "m", enable_thinking=False)
        expected = [b for text, _ in segs for b in text.encode()]
        lock_before = len(worker.lock.owners)
        self.assertEqual(server.encode_chat_segments(tok, segs, worker=worker), expected)
        self.assertEqual(len(worker.lock.owners) - lock_before, 1, "a chat prompt must take the engine pipe once")
        first = list(worker.commands)
        self.assertEqual(len(first), sum(1 for text, _ in segs if text))
        self.assertEqual([c.split()[0] for c in first], ["E" if special else "E0" for text, special in segs if text])

        # Short pieces are cached now: a repeat sends only the long (> 64 character) pieces, still in one hold.
        worker.commands.clear()
        self.assertEqual(server.encode_chat_segments(tok, segs, worker=worker), expected)
        self.assertEqual(len(worker.lock.owners) - lock_before, 2)
        self.assertEqual(len(worker.commands), sum(1 for text, _ in segs if len(text) > 64))

        # Fully cached: no pipe access at all.
        short = [("<|im_start|>", True), ("user\n", False)]
        server.encode_chat_segments(tok, short, worker=worker)
        held = len(worker.lock.owners)
        self.assertEqual(server.encode_chat_segments(tok, short, worker=worker), list(b"<|im_start|>user\n"))
        self.assertEqual(len(worker.lock.owners), held)

    def test_rejected_piece_still_consumes_every_reply(self):
        worker = NativePipe()
        replies = deque([b"@@IDS 1\n", b"@@ERR bad_utf8\n", b"@@IDS 3\n"])
        worker._write_all = Mock()
        worker._readline_bytes = replies.popleft
        with self.assertRaisesRegex(RuntimeError, "native encode failed"):
            worker.encode_texts([("a", True), ("b", False), ("c", True)])
        self.assertEqual(len(replies), 0, "the next request would read this request's replies")
        self.assertFalse(worker.lock.locked())
        self.assertEqual(worker._write_all.call_count, 3)

    def test_non_native_tokenizers_keep_per_segment_encoding(self):
        tok = Mock(spec=["encode", "piece_bytes"])
        tok.encode.side_effect = lambda text, parse_special=True: [len(text)]
        self.assertEqual(server.encode_chat_segments(tok, [("ab", True), ("", False), ("cde", False)],
                                                     worker=NativePipe()), [2, 3])


class OffLockPromptPreparationTest(unittest.TestCase):
    """#130: a request prepares its prompt while another request's decode holds the GPU worker lock."""

    def start_decode(self, handler, worker, executor):
        future = executor.submit(run, make_request(handler, "/v1/chat/completions", {
            "messages": chat("first request"), "max_tokens": 1}))
        self.assertTrue(worker.in_decode.wait(2), "first request never reached its decode loop")
        self.assertTrue(worker.lock.locked())
        return future

    def test_native_prompt_tokenizes_on_its_replica_while_another_replica_decodes(self):
        gate = threading.Event()
        busy, idle = NativePipe(gate=gate), NativePipe()
        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", busy, None), server.ReplicaWorker(1, "1", idle, None)])
        handler = server.make_http_handler(pool, native_tokenizer(busy), "native", "m", ["0", "1"], 0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            first = self.start_decode(handler, busy, executor)
            busy_commands = list(busy.commands)
            second = executor.submit(run, make_request(handler, "/v1/chat/completions", {
                "messages": chat("x" * 200, "second request " * 9), "max_tokens": 1}))
            status, _, body = second.result(timeout=2)  # completes while replica 0 is still decoding
            self.assertFalse(gate.is_set())
            self.assertTrue(busy.lock.locked())
            self.assertEqual(status, 200)
            self.assertEqual(busy.commands, busy_commands, "the second prompt must not touch the busy pipe")
            self.assertTrue(any(c.startswith("E0 ") for c in idle.commands))
            self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "A")
            gate.set()
            self.assertEqual(first.result(timeout=2)[0], 200)

    def test_single_replica_renders_off_lock_and_tokenizes_in_one_pipe_hold(self):
        gate = threading.Event()
        worker = NativePipe(gate=gate)
        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", worker, None)])
        handler = server.make_http_handler(pool, native_tokenizer(worker), "native", "m", ["0"], 0)
        rendered = threading.Event()
        real_format = server.format_chat_segments

        def format_spy(*args, **kwargs):
            out = real_format(*args, **kwargs)
            if "second" in json.dumps(args[1]):
                rendered.set()
            return out

        with patch.object(server, "format_chat_segments", side_effect=format_spy), \
                concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            first = self.start_decode(handler, worker, executor)
            messages = chat("system " * 20, "second " * 20, "answer " * 20, "follow-up " * 20)
            second = executor.submit(run, make_request(handler, "/v1/chat/completions",
                                                       {"messages": messages, "max_tokens": 1}))
            # Validation, routing and the chat template all ran during the first request's decode.
            self.assertTrue(rendered.wait(2), "chat template rendering waited for the decode lock")
            self.assertFalse(second.done())  # the native tokenizer shares the engine pipe, so it waits here
            gate.set()
            self.assertEqual(first.result(timeout=2)[0], 200)
            self.assertEqual(second.result(timeout=2)[0], 200)
        second_owner = [o for o in worker.lock.owners if o != worker.lock.owners[0]]
        # The second request's thread took the pipe twice: one batched E/E0 transaction, then R/F/G.
        # (Stop strings were cached by the first request; per-segment encoding would take it once per long turn.)
        self.assertEqual(len(second_owner), 2)

    def test_tokhelper_prompt_completes_while_in_flight_decode_holds_worker_lock(self):
        gate = threading.Event()
        worker = NativePipe(gate=gate)
        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", worker, None)])
        helper = server.TokHelper.__new__(server.TokHelper)
        helper.lock = threading.Lock()  # the tokenizer's own lock, never the decode worker's
        helper.pieces = [bytes([i]) for i in range(256)]
        helper.p = Mock()
        helper.p.stdout.readline.return_value = b"I 104 105\n"
        handler = server.make_http_handler(pool, helper, "tokhelper", "m", ["0"], 0)
        reached_generate = threading.Event()
        real_generate = worker.generate_with_reason

        def generate(prompt_ids, *args, **kwargs):
            if threading.get_ident() != first_thread[0]:
                self.assertTrue(prompt_ids)
                reached_generate.set()  # fully tokenized; now it may wait for the engine
            return real_generate(prompt_ids, *args, **kwargs)

        first_thread = []
        worker.generate_with_reason = generate
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(lambda: (first_thread.append(threading.get_ident()), run(make_request(
                handler, "/v1/completions", {"prompt": "first", "max_tokens": 1})))[1])
            self.assertTrue(worker.in_decode.wait(2))
            second = executor.submit(run, make_request(handler, "/v1/chat/completions", {
                "messages": chat("second"), "max_tokens": 1}))
            self.assertTrue(reached_generate.wait(2), "TokHelper tokenization waited for the decode lock")
            self.assertTrue(worker.lock.locked())
            self.assertFalse(helper.lock.locked())
            gate.set()
            self.assertEqual(first.result(timeout=2)[0], 200)
            self.assertEqual(second.result(timeout=2)[0], 200)

    def test_tokhelper_serializes_concurrent_callers_on_its_own_lock(self):
        helper = server.TokHelper.__new__(server.TokHelper)
        helper.lock = threading.Lock()
        helper.pieces = [b"A", b"B"]
        helper.p = Mock()
        inside = threading.Lock()
        overlaps = []

        def write(command):
            if not inside.acquire(blocking=False):
                overlaps.append(command)
                return
            threading.Event().wait(0.002)

        def readline():
            inside.release()
            return b"I 1\n"

        helper.p.stdin.write.side_effect = write
        helper.p.stdout.readline.side_effect = readline
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(lambda i: helper.encode(f"text {i}"), range(64)))
        self.assertEqual(results, [[1]] * 64)
        self.assertEqual(overlaps, [])


class OllamaSamplingHygieneTest(unittest.TestCase):
    def post(self, options, *, sampling=False, strict=False):
        worker = NativePipe(sampling=sampling)
        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", worker, None)])
        handler = server.make_http_handler(pool, native_tokenizer(worker), "native", "m", ["0"], 0,
                                           strict_params=strict)
        status, headers, body = run(make_request(handler, "/api/chat", {
            "model": "m", "messages": chat("hi"), "stream": False, "options": options}))
        return status, headers, json.loads(body), worker

    def test_ignored_ollama_options_warn_by_default(self):
        status, headers, body, worker = self.post({"temperature": 0.8, "repeat_penalty": 1.1, "seed": 3})
        self.assertEqual(status, 200)
        self.assertEqual(headers["X-Arcane-Warning"], "non-greedy sampling parameters ignored (engine sampling=0): "
                                                      "temperature, repetition_penalty, seed")
        self.assertEqual(body["message"]["content"], "A")
        self.assertFalse(any(c.startswith("S ") for c in worker.commands))

    def test_strict_params_rejects_before_tokenizing(self):
        status, headers, body, worker = self.post({"top_k": 40}, strict=True)
        self.assertEqual(status, 400)
        self.assertIn("top_k", body["error"])
        self.assertEqual(worker.commands, [])

    def test_greedy_or_sampling_capable_requests_get_no_warning(self):
        for sampling, options in ((False, {"temperature": 0, "seed": 9}), (True, {"temperature": 0.8, "seed": 9})):
            with self.subTest(sampling=sampling):
                status, headers, _, worker = self.post(options, sampling=sampling, strict=True)
                self.assertEqual(status, 200)
                self.assertNotIn("X-Arcane-Warning", headers)
                self.assertEqual(any(c.startswith("S temp=0.8 ") for c in worker.commands), sampling)


if __name__ == "__main__":
    unittest.main()
