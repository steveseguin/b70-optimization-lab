# SPDX-License-Identifier: MIT-0
"""Unit tests verifying preserve_thinking defaults True and honors explicit overrides everywhere."""
from __future__ import annotations

import http.client
import json
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

SERVE_DIR = Path(__file__).resolve().parents[1] / "serve"
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

import universal_server as srv  # noqa: E402


class _SimpleTokenizer:
    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        return [ord(ch) % 250 + 1 for ch in text] or [1]

    def piece_bytes(self, tid: int) -> bytes:
        return b"x"

    def close(self) -> None:
        pass


class _SimpleEngine:
    def __init__(self, arch: str = "qwen4exp") -> None:
        self.arch = arch
        self.slots = 1
        self.ctx = 4096
        self.kv = "f16"
        self.mode = "lossless"
        self.wire = "f32"
        self.tp = 1
        self.mtp = 0
        self.wide_mtp = False
        self.mtp_adaptive = False
        self.mtp_tau = None
        self.mtp_tau_cum = None
        self.spec_kind = "none"
        self.dflash_spec = 0
        self.observed_spec_kind = None
        self.observed_spec_depth = None
        self.draft = ""
        self.vision = ""
        self.lora = []
        self.ready = True
        self.broken = False
        self.supports_sampling = True
        self.supports_wide_sampling = False
        self.supports_json_schema = False
        self.supports_prefix_ckpt = False
        self.supports_cancel = False
        self.supports_fork_kv = False
        self.supports_kv_layout = False
        self.supports_shm_ring = False
        self.supports_logprobs = False
        self.capabilities = {}
        self.lock = threading.Lock()
        self.eos_id = 0
        self.eot_id = 0

    def generate_with_reason(self, prompt_ids, max_tokens, stop_ids, on_token, **kwargs):
        on_token(1)
        return 1, "stop"


class _SimplePool:
    def __init__(self, engine: _SimpleEngine) -> None:
        self.engine = engine
        self.lock = threading.Lock()
        self.primary = srv.ReplicaWorker(index=0, card_spec="0", engine=engine, scheduler=None)
        self.replicas = [self.primary]

    def acquire(self, *args, **kwargs):
        self.primary.in_flight += 1
        return self.primary

    def release(self, replica, gen_tokens=0):
        replica.in_flight = max(0, replica.in_flight - 1)
        replica.tokens_generated += gen_tokens

    def remember_prompt(self, *args, **kwargs):
        pass

    def health_summary(self):
        return srv.ReplicaPool.health_summary(self)

    def _usable(self, replica):
        return True

    def slots_snapshot(self, model_name: str = ""):
        return srv.ReplicaPool.slots_snapshot(self, model_name=model_name)


HISTORY = [
    {"role": "user", "content": "First question"},
    {
        "role": "assistant",
        "reasoning_content": "PRIOR_SECRET_THOUGHT",
        "content": "First answer",
    },
    {"role": "user", "content": "Follow-up question"},
]


class TestPreserveThinkingResolverAndAdapters(unittest.TestCase):
    def test_resolver_defaults_true_and_precedence(self) -> None:
        self.assertTrue(srv._resolve_preserve_thinking({}))
        self.assertTrue(srv._resolve_preserve_thinking({"chat_template_kwargs": {}}))
        self.assertTrue(srv._resolve_preserve_thinking({"chat_template_kwargs": {"preserve_thinking": None}}))
        self.assertTrue(srv._resolve_preserve_thinking({"preserve_thinking": None}))

        self.assertFalse(srv._resolve_preserve_thinking({"chat_template_kwargs": {"preserve_thinking": False}}))
        self.assertFalse(srv._resolve_preserve_thinking({"preserve_thinking": False}))
        self.assertFalse(srv._resolve_preserve_thinking({"preserve_thinking": "false"}))
        self.assertTrue(srv._resolve_preserve_thinking({"preserve_thinking": True}))

        # chat_template_kwargs overrides top-level field
        self.assertTrue(
            srv._resolve_preserve_thinking(
                {"preserve_thinking": False, "chat_template_kwargs": {"preserve_thinking": True}}
            )
        )
        self.assertFalse(
            srv._resolve_preserve_thinking(
                {"preserve_thinking": True, "chat_template_kwargs": {"preserve_thinking": False}}
            )
        )

        with self.assertRaises(srv.ChatRequestError):
            srv._resolve_preserve_thinking({"preserve_thinking": "maybe"})
        with self.assertRaises(srv.ChatRequestError):
            srv._resolve_preserve_thinking({"chat_template_kwargs": {"preserve_thinking": 2}})

    def test_format_chat_segments_and_prompt_default_true(self) -> None:
        segs_default, _, _ = srv.format_chat_segments("qwen4exp", HISTORY, "qwen4", enable_thinking=True)
        text_default = "".join(t for t, _ in segs_default)
        self.assertIn("PRIOR_SECRET_THOUGHT", text_default)

        prompt_default, _ = srv.format_chat_prompt("qwen4exp", HISTORY, "qwen4", enable_thinking=True)
        self.assertIn("PRIOR_SECRET_THOUGHT", prompt_default)

        segs_false, _, _ = srv.format_chat_segments(
            "qwen4exp", HISTORY, "qwen4", enable_thinking=True, preserve_thinking=False
        )
        text_false = "".join(t for t, _ in segs_false)
        self.assertNotIn("PRIOR_SECRET_THOUGHT", text_false)

        # Templates/archs that do not reference preserve_thinking remain unaffected and never crash.
        for arch in ("qwen35", "qwen35moe", "gemma4", "llama"):
            with self.subTest(arch=arch):
                for pt in (True, False):
                    segs, stops, _ = srv.format_chat_segments(
                        arch, HISTORY, arch, enable_thinking=False, preserve_thinking=pt
                    )
                    self.assertTrue(segs)
                    self.assertTrue(stops)

    def test_responses_and_ollama_adapters_forward_preserve_thinking(self) -> None:
        resp_req, _ = srv._responses_chat_request({
            "input": "Hello",
            "preserve_thinking": False,
        })
        self.assertIs(resp_req["preserve_thinking"], False)
        self.assertFalse(srv._resolve_preserve_thinking(resp_req))

        resp_default, _ = srv._responses_chat_request({"input": "Hello"})
        self.assertTrue(srv._resolve_preserve_thinking(resp_default))

        ollama_req = srv._ollama_chat_request({
            "messages": [{"role": "user", "content": "Hello"}],
            "preserve_thinking": False,
        })
        self.assertIs(ollama_req["preserve_thinking"], False)
        self.assertFalse(srv._resolve_preserve_thinking(ollama_req))

        ollama_ctk = srv._ollama_chat_request({
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_kwargs": {"preserve_thinking": False},
        })
        self.assertFalse(srv._resolve_preserve_thinking(ollama_ctk))

        ollama_default = srv._ollama_chat_request({
            "messages": [{"role": "user", "content": "Hello"}],
        })
        self.assertTrue(srv._resolve_preserve_thinking(ollama_default))

    def test_builtin_jinja_templates_default_true_and_handle_unused_kwarg(self) -> None:
        try:
            import jinja2
        except ImportError:
            self.skipTest("jinja2 not installed")
        env = jinja2.Environment()
        qwen4 = env.from_string(srv.BUILTIN_QWEN4_CHAT_TEMPLATE)
        rendered_default = qwen4.render(messages=HISTORY, add_generation_prompt=True, enable_thinking=True)
        self.assertIn("PRIOR_SECRET_THOUGHT", rendered_default)

        rendered_true = qwen4.render(
            messages=HISTORY, add_generation_prompt=True, enable_thinking=True, preserve_thinking=True
        )
        self.assertEqual(rendered_true, rendered_default)

        rendered_false = qwen4.render(
            messages=HISTORY, add_generation_prompt=True, enable_thinking=True, preserve_thinking=False
        )
        self.assertNotIn("PRIOR_SECRET_THOUGHT", rendered_false)

        qwen35 = env.from_string(srv.BUILTIN_QWEN35_CHAT_TEMPLATE)
        rendered_35 = qwen35.render(messages=HISTORY, add_generation_prompt=True, preserve_thinking=True)
        self.assertIn("First answer", rendered_35)


class TestPreserveThinkingHttpEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = _SimpleEngine(arch="qwen4exp")
        self.tok = _SimpleTokenizer()
        self.pool = _SimplePool(self.engine)
        handler_cls = srv.make_http_handler(
            pool=self.pool,
            tok=self.tok,
            tok_mode="mock",
            model_name="qwen4-test",
            card_groups=["0"],
            default_card=0,
            chat_template=srv.BUILTIN_QWEN4_CHAT_TEMPLATE,
            tool_dialect="off",
        )
        self.httpd = srv.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)

    def _post(self, path: str, body: dict) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request(
                "POST",
                path,
                body=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw)
        finally:
            conn.close()

    def test_apply_template_and_count_tokens_honor_default_and_override(self) -> None:
        st, default_tpl = self._post("/apply-template", {"messages": HISTORY})
        self.assertEqual(st, 200)
        self.assertIn("PRIOR_SECRET_THOUGHT", default_tpl["prompt"])

        st, ctk_false_tpl = self._post(
            "/apply-template",
            {"messages": HISTORY, "chat_template_kwargs": {"preserve_thinking": False}},
        )
        self.assertEqual(st, 200)
        self.assertNotIn("PRIOR_SECRET_THOUGHT", ctk_false_tpl["prompt"])

        st, top_false_tpl = self._post(
            "/apply-template",
            {"messages": HISTORY, "preserve_thinking": False},
        )
        self.assertEqual(st, 200)
        self.assertNotIn("PRIOR_SECRET_THOUGHT", top_false_tpl["prompt"])

        anthropic_history = [
            {"role": "user", "content": "First question"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "PRIOR_SECRET_THOUGHT"},
                    {"type": "text", "text": "First answer"},
                ],
            },
            {"role": "user", "content": "Follow-up question"},
        ]
        st, cnt_default = self._post("/v1/messages/count_tokens", {"messages": anthropic_history})
        self.assertEqual(st, 200)
        st, cnt_dropped = self._post(
            "/v1/messages/count_tokens",
            {"messages": anthropic_history, "chat_template_kwargs": {"preserve_thinking": False}},
        )
        self.assertEqual(st, 200)
        st, cnt_top_dropped = self._post(
            "/v1/messages/count_tokens",
            {"messages": anthropic_history, "preserve_thinking": False},
        )
        self.assertEqual(st, 200)
        self.assertGreater(cnt_default["input_tokens"], cnt_dropped["input_tokens"])
        self.assertEqual(cnt_dropped["input_tokens"], cnt_top_dropped["input_tokens"])

    def test_chat_completions_forwards_preserve_thinking_default_and_false(self) -> None:
        seen: list[bool] = []
        orig = srv.format_chat_segments

        def spy(*args, **kwargs):
            seen.append(kwargs.get("preserve_thinking", True))
            return orig(*args, **kwargs)

        with mock.patch.object(srv, "format_chat_segments", side_effect=spy):
            st, _ = self._post("/v1/chat/completions", {"messages": HISTORY, "max_tokens": 1})
            self.assertEqual(st, 200)
            st, _ = self._post(
                "/v1/chat/completions",
                {"messages": HISTORY, "max_tokens": 1, "preserve_thinking": False},
            )
            self.assertEqual(st, 200)
            st, _ = self._post(
                "/v1/chat/completions",
                {"messages": HISTORY, "max_tokens": 1, "chat_template_kwargs": {"preserve_thinking": False}},
            )
            self.assertEqual(st, 200)
        self.assertEqual(seen, [True, False, False])


if __name__ == "__main__":
    unittest.main()
