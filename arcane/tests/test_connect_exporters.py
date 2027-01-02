#!/usr/bin/env python3
"""Unit tests for arcane/serve/connect_exporters.py (Track I3)."""
from __future__ import annotations

import ast
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SERVE_DIR = Path(__file__).resolve().parents[1] / "serve"
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

import connect_exporters as ce  # noqa: E402


class TestConnectExportersStaticAndSecurity(unittest.TestCase):
    def test_pure_stdlib_imports_only(self) -> None:
        src = (SERVE_DIR / "connect_exporters.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        stdlib = set(getattr(sys, "stdlib_module_names", ()))
        if not stdlib:
            self.skipTest("sys.stdlib_module_names unavailable")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertIn(top, stdlib, f"Non-stdlib import: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                self.assertIn(top, stdlib, f"Non-stdlib import: {node.module}")

    def test_server_flags_and_no_stale_cli_aliases(self) -> None:
        flags = ce.UNIVERSAL_SERVER_CLI_FLAGS
        self.assertEqual(flags["vision"], "--vision")
        self.assertEqual(flags["lora"], "--lora")
        self.assertEqual(flags["auth_token_file"], "--auth-token-file")
        self.assertEqual(flags["model_name"], "--model-name")
        self.assertIn("--mmproj", flags["unsupported_aliases"])
        self.assertIn("--api-key", flags["unsupported_aliases"])

        src = (SERVE_DIR / "connect_exporters.py").read_text(encoding="utf-8")
        # Ensure module itself passes its own security audit (no hardcoded secrets or 0.0.0.0 binds in output)
        bundle = ce.export_all(ce.ArcaneTarget())
        self.assertTrue(ce.audit_security(bundle)["ok"])
        self.assertNotIn("roo_code", bundle["supported_apps"])
        self.assertNotIn("continue", bundle["supported_apps"])
        self.assertEqual(bundle["dropped_dead_apps"], ["continue", "roo_code"])
        # Ensure no stale CLI flag invocations appear anywhere in emitted bundle text
        blob = json.dumps(bundle)
        self.assertNotIn("--mmproj", blob)
        self.assertNotIn("--api-key", blob)
        self.assertIn("ARCANE_API_KEY", blob)
        self.assertNotIn("sk-ant-real", src)

    def test_track_k5_dell_t2_r9b_regressions(self) -> None:
        # Exact Dell T2 R9B edge case: ctx=8192, max_output_tokens=8192, port=18005, unauthenticated defaults.
        target = ce.ArcaneTarget(
            host="127.0.0.1",
            port=18005,
            model_id="ajax-9b",
            context_length=8192,
            max_output_tokens=8192,
        )
        bundle = ce.export_all(target)
        self.assertTrue(ce.audit_security(bundle)["ok"])

        # 1. No unconditional vdoninja_core / npx MCP in Codex or OpenCode by default.
        codex_toml = bundle["codex"]["toml"]
        self.assertNotIn("vdoninja_core", codex_toml)
        self.assertNotIn("npx", codex_toml)
        if bundle["codex"]["parsed"] is not None:
            self.assertNotIn("mcp_servers", bundle["codex"]["parsed"])
        opencode_jsonc = bundle["opencode"]["jsonc"]
        self.assertNotIn("vdoninja_core", opencode_jsonc)
        self.assertNotIn("npx", opencode_jsonc)
        self.assertNotIn("mcp", bundle["opencode"]["parsed"])

        # Explicit opt-in re-enables vdoninja_core in Codex & OpenCode (via kwargs and ArcaneTarget).
        codex_opt = ce.export_codex_config(target, include_vdoninja_mcp=True)
        self.assertIn("[mcp_servers.vdoninja_core]", codex_opt["toml"])
        self.assertIn('command = "npx"', codex_opt["toml"])
        opencode_opt = ce.export_opencode_jsonc(target, include_vdoninja_mcp=True)
        self.assertIn("vdoninja_core", opencode_opt["parsed"]["mcp"])
        self.assertEqual(opencode_opt["parsed"]["mcp"]["vdoninja_core"]["command"][0], "npx")
        bundle_opt = ce.export_all(ce.ArcaneTarget(port=18005, include_vdoninja_mcp=True))
        self.assertIn("vdoninja_core", bundle_opt["codex"]["toml"])
        self.assertIn("vdoninja_core", bundle_opt["opencode"]["parsed"]["mcp"])

        # 2. Never emit literal/unexpanded "ARCANE_API_KEY" as a client auth token when unauthenticated.
        self.assertEqual(bundle["codex"]["auth_mode"], "none")
        self.assertEqual(bundle["codex"]["api_key_env"], "ARCANE_API_KEY")
        if bundle["codex"]["parsed"] is not None:
            self.assertNotIn("env_key", bundle["codex"]["parsed"]["model_providers"]["arcane"])
        self.assertIn('# env_key = "ARCANE_API_KEY"', codex_toml)

        cc_env = bundle["claude_code"]["settings"]["env"]
        self.assertEqual(bundle["claude_code"]["auth_mode"], "local_placeholder")
        self.assertEqual(cc_env["ANTHROPIC_AUTH_TOKEN"], "arcane-local")
        self.assertNotIn("ARCANE_API_KEY", cc_env["ANTHROPIC_AUTH_TOKEN"])

        oc_opts = bundle["opencode"]["parsed"]["provider"]["arcane"]["options"]
        self.assertEqual(bundle["opencode"]["auth_mode"], "local_placeholder")
        self.assertEqual(oc_opts["apiKey"], "arcane-local")
        self.assertNotIn("ARCANE_API_KEY", oc_opts["apiKey"])

        cline_cfg = bundle["cline"]["settings"]
        self.assertEqual(bundle["cline"]["auth_mode"], "local_placeholder")
        self.assertEqual(cline_cfg["cline.openAiApiKey"], "arcane-local")
        self.assertNotIn("ARCANE_API_KEY", cline_cfg["cline.openAiApiKey"])

        self.assertEqual(bundle["odysseus"]["auth_mode"], "none")
        self.assertNotIn("ARCANE_API_KEY", bundle["odysseus"]["docker_compose_override_yaml"])
        self.assertEqual(bundle["ssn"]["auth_mode"], "none")

        # When auth_required=True, emit env-var names/references (never a real secret).
        auth_bundle = ce.export_all(ce.ArcaneTarget(port=18005, auth_required=True, api_key_env="MY_TOKEN"))
        if auth_bundle["codex"]["parsed"] is not None:
            self.assertEqual(auth_bundle["codex"]["parsed"]["model_providers"]["arcane"]["env_key"], "MY_TOKEN")
        self.assertEqual(auth_bundle["claude_code"]["settings"]["env"]["ANTHROPIC_AUTH_TOKEN"], "${MY_TOKEN}")
        self.assertEqual(
            auth_bundle["opencode"]["parsed"]["provider"]["arcane"]["options"]["apiKey"],
            "{env:MY_TOKEN}",
        )
        self.assertEqual(auth_bundle["cline"]["settings"]["cline.openAiApiKey"], "${MY_TOKEN}")
        self.assertIn('MY_TOKEN: "${MY_TOKEN}"', auth_bundle["odysseus"]["docker_compose_override_yaml"])
        self.assertEqual(auth_bundle["ssn"]["auth_mode"], "env_var")

        # 3. Claude Code CLAUDE_CODE_AUTO_COMPACT_WINDOW scales dynamically from context_length.
        self.assertEqual(cc_env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"], "6144")
        self.assertLess(int(cc_env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"]), 8192)
        for ctx, expected in ((2048, 1536), (8192, 6144), (32768, 24576), (65536, 49152), (200000, 100000)):
            with self.subTest(ctx=ctx):
                w = int(ce.export_claude_code_settings(ce.ArcaneTarget(context_length=ctx))["settings"]["env"]["CLAUDE_CODE_AUTO_COMPACT_WINDOW"])
                self.assertEqual(w, expected)
                self.assertLess(w, ctx)

        # 4. OpenCode uses dynamic port in comments (no stale 8001) and clamps limit.output < context.
        self.assertIn("port 18005", opencode_jsonc)
        self.assertNotIn("8001", opencode_jsonc)
        oc_limit = bundle["opencode"]["parsed"]["provider"]["arcane"]["models"]["ajax-9b"]["limit"]
        self.assertEqual(oc_limit["context"], 8192)
        self.assertEqual(oc_limit["output"], 4096)
        self.assertLess(oc_limit["output"], oc_limit["context"])
        oc_small = ce.export_opencode_jsonc(
            ce.ArcaneTarget(port=18005, context_length=512, max_output_tokens=512)
        )["parsed"]["provider"]["arcane"]["models"]["qwen3-coder-30b-a3b"]["limit"]
        self.assertLess(oc_small["output"], oc_small["context"])

        # 5. Odysseus accurately preserves Arcane default (preserve_thinking=True) and gates honor_think_false.
        ody_primary = bundle["odysseus"]["endpoints"]["primary_agent"]
        self.assertTrue(ody_primary["preserve_thinking"])
        self.assertFalse(ody_primary["honor_think_false_and_reasoning_effort_none"])
        self.assertIn("preserve_thinking=True", ody_primary["thinking_behavior_note"])
        ody_opt = ce.export_odysseus_docker_override(target, honor_think_false=True)["endpoints"]["primary_agent"]
        self.assertTrue(ody_opt["honor_think_false_and_reasoning_effort_none"])
        self.assertTrue(
            ce.export_all(ce.ArcaneTarget(port=18005, honor_think_false=True))["odysseus"]["endpoints"]["primary_agent"]["honor_think_false_and_reasoning_effort_none"]
        )

    def test_rejects_unsafe_hosts_and_secrets(self) -> None:
        for bad_host in ("0.0.0.0", "::", "[::]", "*", ""):
            with self.subTest(host=bad_host):
                with self.assertRaises((ce.SecurityAuditError, ValueError)):
                    ce.ArcaneTarget(host=bad_host)

        with self.assertRaises(ValueError):
            ce.ArcaneTarget(port=0)
        with self.assertRaises(ValueError):
            ce.ArcaneTarget(scheme="ftp")
        with self.assertRaises(ValueError):
            ce.ArcaneTarget(api_key_env="lowercase_key")

        fake_secret = "sk-" + "A" * 28
        with self.assertRaises(ce.SecurityAuditError):
            ce.audit_security({"token": fake_secret})
        with self.assertRaises(ce.SecurityAuditError):
            ce.audit_security({"bind": "http://0.0.0.0:8001/v1"})


class TestConnectExportersBehavior(unittest.TestCase):
    def test_endpoints_with_and_without_v1(self) -> None:
        target = ce.ArcaneTarget(host="127.0.0.1", port=8123, model_id="ajax-9b", context_length=65536)
        bundle = ce.export_all(target)

        # Claude Code MUST NOT end in /v1
        cc_env = bundle["claude_code"]["settings"]["env"]
        self.assertEqual(cc_env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8123")
        self.assertFalse(cc_env["ANTHROPIC_BASE_URL"].endswith("/v1"))
        self.assertEqual(cc_env["ANTHROPIC_MODEL"], "ajax-9b")

        # Codex CLI v0.118+ MUST include /v1 and wire_api="responses"
        codex_parsed = bundle["codex"]["parsed"]
        if codex_parsed is not None:
            prov = codex_parsed["model_providers"]["arcane"]
            self.assertEqual(prov["base_url"], "http://127.0.0.1:8123/v1")
            self.assertEqual(prov["wire_api"], "responses")
        self.assertIn('base_url = "http://127.0.0.1:8123/v1"', bundle["codex"]["toml"])
        self.assertIn('wire_api = "responses"', bundle["codex"]["toml"])

        # OpenCode MUST include /v1 and tools=True
        oc_prov = bundle["opencode"]["parsed"]["provider"]["arcane"]
        self.assertEqual(oc_prov["options"]["baseURL"], "http://127.0.0.1:8123/v1")
        self.assertTrue(oc_prov["models"]["ajax-9b"]["tools"])

        # Cline MUST include /v1 and useCompactPrompt=True
        cline = bundle["cline"]["settings"]
        self.assertEqual(cline["cline.openAiBaseUrl"], "http://127.0.0.1:8123/v1")
        self.assertTrue(cline["cline.useCompactPrompt"])

        # Odysseus Docker override MUST use host.docker.internal with /v1
        ody = bundle["odysseus"]
        self.assertIn("http://host.docker.internal:8123/v1", ody["docker_compose_override_yaml"])
        self.assertEqual(ody["endpoints"]["primary_agent"]["base_url"], "http://host.docker.internal:8123/v1")

        # SSN preset uses /v1/chat/completions and /v1/audio/speech (and obs_lan_host when provided)
        ssn = bundle["ssn"]
        self.assertEqual(ssn["llm_chat_endpoint"], "http://127.0.0.1:8123/v1/chat/completions")
        self.assertEqual(ssn["tts_endpoint"], "http://127.0.0.1:8123/v1/audio/speech")
        self.assertEqual(ssn["mcp_preset"]["untrusted_chat_guard"]["expected_tool_count"], 9)

        lan_ssn = ce.export_ssn_and_mcp_preset(ce.ArcaneTarget(port=8123, obs_lan_host="192.168.1.50"))
        self.assertEqual(lan_ssn["tts_endpoint"], "http://192.168.1.50:8123/v1/audio/speech")

    def test_verifiers_router_jsonc_and_bundle_writer(self) -> None:
        # strip_jsonc_comments preserves URLs inside strings
        stripped = ce.strip_jsonc_comments('// comment\n{"u": "http://127.0.0.1:8001/*keep*/" /* drop */}')
        self.assertEqual(json.loads(stripped), {"u": "http://127.0.0.1:8001/*keep*/"})

        # Codex SSE keepalive verifier rejects comment-only pings and accepts JSON lifecycle
        bad_sse = ": ping\n\n: ping\n\n"
        self.assertFalse(ce.verify_codex_sse_keepalives(bad_sse)["ok"])
        good_sse = "\n".join([
            'data: {"type":"response.created"}',
            'data: {"type":"response.output_text.delta","delta":"OK"}',
            'data: {"type":"response.completed"}',
            "data: [DONE]",
        ])
        self.assertTrue(ce.verify_codex_sse_keepalives(good_sse)["ok"])

        # Claude request-class router routes subagents to idle trusted non-wildcard peer
        peers = [
            {"peer_id": "bad", "status": "idle", "trusted": True, "url": "http://0.0.0.0:8001", "queue_depth": 0, "rtt_ms": 1.0},
            {"peer_id": "fast", "status": "idle", "trusted": True, "url": "http://192.168.1.20:8001", "queue_depth": 0, "rtt_ms": 2.0},
        ]
        r_main = ce.route_claude_request_class({"X-Claude-Code-Request-Class": "main"}, peers)
        self.assertEqual(r_main["target"], "local")
        r_sub = ce.route_claude_request_class({"X-Claude-Code-Request-Class": "subagent"}, peers)
        self.assertEqual(r_sub["target"], "p2p_peer")
        self.assertEqual(r_sub["peer_id"], "fast")

        # CORS + PNA verifier
        self.assertTrue(ce.verify_ssn_cors_pna_headers({
            "Access-Control-Allow-Origin": "https://socialstream.ninja",
            "Access-Control-Allow-Methods": "POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, Authorization",
            "Access-Control-Allow-Private-Network": "true",
        })["ok"])
        self.assertFalse(ce.verify_ssn_cors_pna_headers({
            "Access-Control-Allow-Origin": "https://socialstream.ninja",
        })["ok"])

        # write_exported_bundle + CLI main()
        with tempfile.TemporaryDirectory(prefix="arcane-connect-exp-") as td:
            out_dir = Path(td) / "out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = ce.main(["--port", "8011", "--model", "m1", "--out", str(out_dir)])
            self.assertEqual(rc, 0)
            rep = json.loads(buf.getvalue())
            self.assertEqual(rep["security_audit"], "passed")
            self.assertEqual(len(rep["written"]), 9)
            for p in rep["written"]:
                self.assertTrue(Path(p).is_file())

    def test_cline_clamps_max_tokens_to_context_window(self) -> None:
        # Default max_output_tokens=16384 with ctx=8192 must clamp maxTokens <= contextWindow.
        small = ce.export_cline_settings(ce.ArcaneTarget(port=18005, context_length=8192))
        info = small["settings"]["cline.openAiModelInfo"]
        self.assertEqual(info["contextWindow"], 8192)
        self.assertLessEqual(info["maxTokens"], info["contextWindow"])
        self.assertEqual(info["maxTokens"], 8192)

        # Larger context keeps default 16384 intact.
        large = ce.export_cline_settings(ce.ArcaneTarget(port=18005, context_length=65536))
        self.assertEqual(large["settings"]["cline.openAiModelInfo"]["maxTokens"], 16384)


if __name__ == "__main__":
    unittest.main()
