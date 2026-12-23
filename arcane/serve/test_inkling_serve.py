"""CPU-only tests for native Inkling-2-Mini serving through universal_server.py (Wave-8Z Track B, post-M9)."""
import contextlib
import http.client
import io
import json
import os
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import universal_server as server

# The GGUF's tokenizer.chat_template is byte-identical to this file on the lab host (not tracked in Git).
INKLING_TEMPLATE = Path(os.environ.get("INKLING_CHAT_TEMPLATE", "/home/steve/inkling-serve/chat_template.jinja"))


def worker_cmd(**kw):
    """Build an EngineWorker without a process; return the b70_engine command it would launch."""
    args: dict[str, Any] = dict(engine_bin="b70_engine", on_card=None, card=0, cards="", gguf="ink.gguf", ctx=65536, kv="f16")
    args.update(kw)
    with patch.object(server.subprocess, "Popen", return_value=MagicMock()), \
            patch.object(server.EngineWorker, "_wait_until_ready", return_value=None):
        w = server.EngineWorker(**args)
    return w


class InklingArgValidationTest(unittest.TestCase):
    def test_validate_inkling_args(self):
        ok = server.validate_inkling_args
        ok("d.gguf", "", "", 7, -1, 1)
        ok("", "mm.gguf", "", 7, -1, 1)
        ok("d.gguf", "mm.gguf", "", 3, 0, 1)
        ok("", "", "", 7, -1, 16)
        for args, msg in (
            (("d.gguf", "", "qwen-dflash", 7, -1, 1), "mutually exclusive"),
            (("d.gguf", "", "", 7, -1, 2), "--slots 1"),
            (("d.gguf", "", "", 7, 3, 1), "--mtp"),
            (("d.gguf", "", "", 0, -1, 1), "1..7"),
            (("d.gguf", "", "", 8, -1, 1), "1..7"),
            (("", "mm.gguf", "", 7, -1, 4), "--slots 1"),
        ):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, msg):
                ok(*args)

    def test_cli_parses_spec_alias_draft_vision(self):
        ap = server.build_arg_parser()
        a = ap.parse_args(["--engine-bin", "b", "--model", "m", "--draft", "d.gguf", "--spec", "5", "--vision", "v.gguf"])
        self.assertEqual((a.draft, a.dflash_spec, a.vision), ("d.gguf", 5, "v.gguf"))
        a = ap.parse_args(["--engine-bin", "b", "--model", "m", "--dflash", "dir", "--spec", "3"])
        self.assertEqual((a.dflash, a.dflash_spec), ("dir", 3))
        a = ap.parse_args(["--engine-bin", "b", "--model", "m", "--dflash", "dir", "--dflash-spec", "4"])
        self.assertEqual(a.dflash_spec, 4)

    def test_main_rejects_bad_combinations_before_any_launch(self):
        base = ["--engine-bin", "b", "--model", "m"]
        for extra in (["--draft", "d", "--slots", "4"], ["--vision", "v", "--slots", "2"],
                      ["--draft", "d", "--dflash", "q"], ["--draft", "d", "--spec", "9"]):
            with self.subTest(extra=extra), \
                    patch.object(server, "_spawn_replicas", side_effect=AssertionError("launched")), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                server.main(base + extra)
            self.assertEqual(cm.exception.code, 2)


class InklingWorkerCommandTest(unittest.TestCase):
    def test_single_card_draft_and_vision(self):
        w = worker_cmd(card=2, cards="", draft="/m/dflash2.gguf", dflash_spec=6, vision="/m/mmproj.gguf")
        cmd = w.cmd
        self.assertEqual(cmd[:6], ["b70_engine", "--model", "ink.gguf", "--card", "2", "--ctx"])
        i = cmd.index("--draft")
        self.assertEqual(cmd[i:i + 4], ["--draft", "/m/dflash2.gguf", "--spec", "6"])
        self.assertEqual(cmd[cmd.index("--vision") + 1], "/m/mmproj.gguf")
        self.assertNotIn("--dflash", cmd)
        self.assertNotIn("--slots", cmd)
        self.assertEqual(cmd[-1], "--serve")
        # Requested spec until @@READY reports what the engine really runs.
        self.assertEqual((w.spec_kind, w.dflash_spec), ("dflash2", 6))
        self.assertIsNone(w.observed_spec_kind)

    def test_tp4_plain_and_wide_slots(self):
        w = worker_cmd(cards="0,1,2,3")
        self.assertEqual(w.cmd[3:5], ["--cards", "0,1,2,3"])
        for flag in ("--draft", "--vision", "--spec", "--dflash"):
            self.assertNotIn(flag, w.cmd)
        self.assertEqual((w.spec_kind, w.dflash_spec), ("none", 0))
        w = worker_cmd(card=1, slots=16)
        self.assertEqual(w.cmd[w.cmd.index("--slots") + 1], "16")

    def test_qwen4_dflash_unchanged(self):
        w = worker_cmd(dflash="/m/qwen4-dflash", dflash_spec=5)
        i = w.cmd.index("--dflash")
        self.assertEqual(w.cmd[i:i + 4], ["--dflash", "/m/qwen4-dflash", "--spec", "5"])
        self.assertNotIn("--draft", w.cmd)

    def test_ready_line_sets_observed_spec(self):
        w = worker_cmd(draft="/m/dflash2.gguf", dflash_spec=7)
        lines = [b"[b70_engine] loading\n",
                 b"@@READY arch=inkling2 ctx=65536 kv=f16 vocab=200064 eos=200006 tp=1 slots=1 mtp=7 "
                 b"mtp_adaptive=0 tok=1 spec=dflash2 mode=lossless\n"]
        with patch.object(w, "_readline_bytes", side_effect=lines):
            w._wait_until_ready()
        self.assertEqual((w.arch, w.eos_id, w.observed_spec_kind, w.observed_spec_depth), ("inkling2", 200006, "dflash2", 7))

    def test_effective_kv_health_matches_wide_ready(self):
        """Issue #612: /health kv and effective_kv reflect @@READY q4 / q8_0 / f16 and satisfy qualify_wide_tasks."""
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "qualify_wide_tasks", Path(__file__).resolve().parents[1] / "benchmarks/qualify_wide_tasks.py")
        qw = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(qw)

        marker = "[Inkling wide] B70_INK_WIDE_KV_Q4=1 overrides q8_0 with asymmetric Q4 KV (lossy)\n"
        cases = [
            # (env flag, requested --kv, mode, @@READY kv=, expected effective kv, Q4 active)
            ("0", "q8_0", "balanced", "q8_0", "q8_0", False),
            ("1", "q8_0", "balanced", "q4", "q4", True),
            ("1", "f16", "lossless", "f16", "f16", False),
            ("1", "f16", "balanced", "f16", "f16", False),
        ]
        for flag, req_kv, mode, ready_kv, expected, q4_on in cases:
            with self.subTest(flag=flag, req_kv=req_kv, mode=mode):
                args: dict[str, Any] = dict(engine_bin="b70_engine", on_card=None, card=0, cards="",
                                           gguf="ink.gguf", ctx=65536, kv=req_kv, mode=mode, slots=4)
                ready = (f"@@READY arch=inkling2 ctx=65536 kv={ready_kv} vocab=200064 eos=200006 tp=1 slots=4 "
                         f"mtp=0 mtp_adaptive=0 tok=1 spec=none wide_mtp=0 mode={mode}\n").encode()
                lines = ([marker.encode()] if q4_on else []) + [ready]
                with patch.object(server.subprocess, "Popen", return_value=MagicMock()), \
                        patch.object(server.EngineWorker, "_readline_bytes", side_effect=lines):
                    w = server.EngineWorker(**args)
                w.proc.poll.return_value = None
                self.assertEqual(w.kv, ready_kv)
                pool = server.ReplicaPool([server.ReplicaWorker(0, "0", w, None)])
                handler = server.make_http_handler(pool, None, "native", "inkling-test", ["0"], 0)
                req = handler.__new__(handler)
                req.path = "/health"
                req._json = MagicMock()
                req.do_GET()
                code, health = req._json.call_args.args
                self.assertEqual(code, 200)
                self.assertEqual((health["kv"], health["effective_kv"]), (expected, expected))
                log = marker if q4_on else ""
                observed = qw.effective_kv(req_kv, health, log, q4_on, 1)
                self.assertEqual(observed, expected)


class InklingChatFormatTest(unittest.TestCase):
    def render(self, messages, effort):
        segs, stops, in_think = server._format_inkling2_segments(messages, effort)
        self.assertEqual(stops, ["<|content_model_end_sampling|>"])
        self.assertFalse(in_think)
        # Structural markers may parse specials; message bodies never do (no control-token injection).
        for text, special in segs:
            if special:
                self.assertTrue(text.startswith("<|") and text.endswith("|>"), text)
        return "".join(t for t, _ in segs), segs

    def test_text_turns_match_template(self):
        text, segs = self.render([
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "reasoning_content": "greet"},
            {"role": "user", "content": [{"type": "text", "text": "2+2?"}]},
        ], 0.9)
        self.assertEqual(text, (
            "<|message_system|><|content_text|>Be brief.<|end_message|>"
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
            "<|message_user|><|content_text|>Hi<|end_message|>"
            "<|message_model|><|content_thinking|>greet<|end_message|>"
            "<|message_model|><|content_text|>Hello!<|end_message|><|content_model_end_sampling|>"
            "<|message_user|><|content_text|>2+2?<|end_message|>"))
        self.assertIn(("Hi", False), segs)

    def test_effort_resolution_matches_legacy_server(self):
        r = server._resolve_inkling_effort
        self.assertEqual(r({}), 0.9)
        self.assertEqual(r({"reasoning_effort": "medium"}), 0.7)
        self.assertEqual(r({"chat_template_kwargs": {"reasoning_effort": "max"}}), 0.99)
        self.assertEqual(r({"reasoning": {"effort": "low"}}), 0.2)
        self.assertEqual(r({"reasoning_effort": 0.5}), 0.5)
        self.assertEqual(r({"model": "inkling-2-mini-chat", "reasoning_effort": "high"}), 0.0)
        self.assertEqual(r({"enable_thinking": False, "reasoning_effort": "high"}), 0.0)
        self.assertEqual(r({"thinking": {"type": "disabled"}}), 0.0)
        self.assertEqual(r({"reasoning_effort": "off"}), 0.0)
        for bad in ({"reasoning_effort": "turbo"}, {"reasoning_effort": 1.5}, {"reasoning_effort": True}):
            with self.subTest(bad=bad), self.assertRaises(server.ChatRequestError):
                r(bad)
        text, _ = self.render([{"role": "user", "content": "x"}], 0.0)
        self.assertIn("Thinking effort level: 0<", text)

    def test_unsupported_inputs_are_refused_not_approximated(self):
        for msgs, tools in (
            ([{"role": "developer", "content": "x"}], None),
            ([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:"}}]}], None),
            ([{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f"}}]}], None),
            ([{"role": "user", "content": "x"}], [{"type": "function", "function": {"name": "f"}}]),
        ):
            with self.subTest(msgs=msgs), self.assertRaises(server.ChatRequestError):
                server._format_inkling2_segments(msgs, 0.9, tools=tools)

    def test_format_chat_segments_routes_inkling_arches(self):
        for arch in ("inkling2", "inkling2_loop"):
            segs, stops, _ = server.format_chat_segments(arch, [{"role": "user", "content": "q"}], "ink")
            self.assertEqual(stops, ["<|content_model_end_sampling|>"])
            self.assertTrue("".join(t for t, _ in segs).startswith("<|message_system|>"))

    @unittest.skipUnless(INKLING_TEMPLATE.is_file(), f"SKIPPED: {INKLING_TEMPLATE} not present on this host")
    def test_matches_official_jinja_template(self):
        try:
            import jinja2
        except ImportError:
            self.skipTest("SKIPPED: jinja2 not installed")
        src = INKLING_TEMPLATE.read_text(encoding="utf-8")
        src = src.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")

        def raise_exception(msg):
            raise ValueError(msg)

        env = jinja2.Environment()
        env.globals["raise_exception"] = raise_exception
        tmpl = env.from_string(src)
        cases = [
            ([{"role": "user", "content": "Hello there"}], None),
            ([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}], "low"),
            ([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b", "reasoning_content": "r"},
              {"role": "user", "content": ["c", {"type": "text", "text": "d"}]}], "none"),
            ([{"role": "user", "content": "a"}, {"role": "assistant", "content": "", "reasoning_content": "only"},
              {"role": "tool", "name": "calc", "content": "4"}], 0.5),
            ([{"role": "system", "content": "only system"}], "xhigh"),
        ]
        for msgs, effort in cases:
            with self.subTest(msgs=msgs, effort=effort):
                kw = {} if effort is None else {"reasoning_effort": effort}
                want = tmpl.render(messages=msgs, **kw)
                num = server._resolve_inkling_effort(kw)
                got, _ = self.render(msgs, num)
                self.assertEqual(got, want)


class InklingAuditFixesTest(unittest.TestCase):
    """Wave-8Z Track B audit fixes: reasoning/content split, --vision fail-closed, --draft arch check, effort 0."""

    MARKERS = {mk: 900 + i for i, mk in enumerate(server.INKLING_MARKERS)}

    class Engine:
        arch = "inkling2"
        eos_id = -1
        tokens: list[int] = []

        def generate_with_reason(self, prompt_ids, max_tokens, stop_ids, on_token,
                                 cancel_event=None, on_flush=None, on_prefill=None):
            for tid in self.tokens:
                on_token(tid)
                if on_flush is not None:
                    on_flush()
            return len(self.tokens), "stop"

    class Tok:
        def __init__(self, pieces, markers, marker_text):
            self.pieces, self.markers, self.marker_text = pieces, markers, marker_text

        def encode(self, text, parse_special=True, worker=None):
            if parse_special and text in self.markers:
                return [self.markers[text]]
            return [1] * max(1, len(text) // 4)

        def piece_bytes(self, tid):
            for mk, mid in self.markers.items():
                if tid == mid:
                    # Native vocab may dump control tokens as empty bytes or as their text: both must work.
                    return mk.encode() if self.marker_text else b""
            return self.pieces[tid]

    def serve(self, text_pieces, marker_text):
        pieces, tokens = [], []
        for p in text_pieces:
            if p in self.MARKERS:
                tokens.append(self.MARKERS[p])
            else:
                tokens.append(len(pieces))
                pieces.append(p.encode() if isinstance(p, str) else p)
        eng = self.Engine()
        eng.tokens = tokens
        pool = server.ReplicaPool([server.ReplicaWorker(index=0, engine=eng, scheduler=None, card_spec="0")])
        handler = server.make_http_handler(pool, self.Tok(pieces, self.MARKERS, marker_text), "mock", "ink", ["0"], 0)
        out = []
        with server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as httpd:
            th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01})
            th.start()
            try:
                for stream in (False, True):
                    conn = http.client.HTTPConnection(*httpd.server_address, timeout=5)
                    try:
                        conn.request("POST", "/v1/chat/completions", json.dumps(
                            {"messages": [{"role": "user", "content": "q"}], "stream": stream}),
                            {"Content-Type": "application/json"})
                        resp = conn.getresponse()
                        raw = resp.read().decode()
                        self.assertEqual(resp.status, 200, raw)
                        out.append(raw)
                    finally:
                        conn.close()
            finally:
                httpd.shutdown()
                th.join()
        msg = json.loads(out[0])["choices"][0]["message"]
        frames = [json.loads(line[6:]) for line in out[1].splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
        deltas = [f["choices"][0]["delta"] for f in frames]
        stream_rc = "".join(d.get("reasoning_content", "") for d in deltas)
        stream_txt = "".join(d.get("content", "") for d in deltas)
        return msg, stream_rc, stream_txt

    def test_reasoning_and_content_split_streaming_and_non_streaming(self):
        cases = (
            (["<|message_model|>", "<|content_thinking|>", "Let me ", "think.", "<|end_message|>",
              "<|message_model|>", "<|content_text|>", "The answer", " is 4.", "<|end_message|>",
              "<|content_model_end_sampling|>"], "Let me think.", "The answer is 4."),
            (["<|message_model|>", "<|content_text|>", "Hi ", b"\xf0\x9f", b"\x98\x80", "<|end_message|>"], "", "Hi \U0001F600"),
            (["<|message_model|>", "<|content_thinking|>", "only thinking"], "only thinking", ""),
            (["<|message_model|>", "<|content_text|>", "a <b> c", "<|end_message|>"], "", "a <b> c"),
            (["plain lead"], "", "plain lead"),
        )
        for marker_text in (False, True):
            for toks, want_rc, want_txt in cases:
                with self.subTest(marker_text=marker_text, toks=toks):
                    msg, s_rc, s_txt = self.serve(toks, marker_text)
                    self.assertEqual(msg["content"], want_txt)
                    self.assertEqual(msg.get("reasoning_content", ""), want_rc)
                    self.assertEqual((s_rc, s_txt), (want_rc, want_txt))
                    for field in (msg["content"], msg.get("reasoning_content", ""), s_rc, s_txt):
                        self.assertNotIn("<|", field)

    def test_markers_split_across_text_pieces(self):
        sp = server.InklingStreamSplitter()
        got = [sp.push(c) for c in ("<|message_", "model|><|content_th", "inking|>pl", "an<|end_",
                                    "message|><|message_model|><|content_text|>A<", "|end_message|>")]
        got.append(sp.flush())
        self.assertEqual(("".join(r for r, _ in got), "".join(t for _, t in got)), ("plan", "A"))
        self.assertEqual(server.split_inkling_output("<|message_model|>calc<|content_text|>x<|end_message|>"), ("", "x"))

    def test_vision_is_forwarded_to_engine_for_capability_negotiation(self):
        with patch.object(server, "_spawn_replicas", side_effect=RuntimeError("mock launch")) as spawn, \
                self.assertRaisesRegex(RuntimeError, "mock launch"):
            server.main(["--engine-bin", "b", "--model", "m", "--vision", "mm.gguf"])
        self.assertEqual(spawn.call_args.kwargs["vision"], "mm.gguf")

    def test_draft_rejected_for_unsupported_arch(self):
        server.validate_draft_arch("d.gguf", "inkling2")
        server.validate_draft_arch("d.gguf", "inkling2_loop")
        server.validate_draft_arch("", "qwen4exp")
        with self.assertRaisesRegex(ValueError, "qwen4exp"):
            server.validate_draft_arch("d.gguf", "qwen4exp")
        pool = MagicMock()
        pool.primary.engine.arch = "qwen4exp"
        with patch.object(server, "_spawn_replicas", return_value=pool), \
                patch.object(server, "ThreadingHTTPServer", side_effect=AssertionError("served")), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            rc = server.main(["--engine-bin", "b", "--model", "m", "--draft", "d.gguf"])
        self.assertEqual(rc, 2)
        self.assertIn("--draft", err.getvalue())
        self.assertIn("arch='qwen4exp'", err.getvalue())
        self.assertIn("use --dflash for Qwen4", err.getvalue())
        pool.close.assert_called_once()

    def test_numeric_zero_effort_stays_zero(self):
        r = server._resolve_inkling_effort
        self.assertEqual(r({"reasoning": {"effort": 0}}), 0.0)
        self.assertEqual(r({"reasoning": {"effort": 0.0}}), 0.0)
        self.assertEqual(r({"reasoning_effort": "high", "reasoning": {"effort": 0}}), 0.0)
        self.assertEqual(r({"reasoning": {"effort": None}}), 0.9)



if __name__ == "__main__":
    unittest.main()
