"""Tests for the `b70 connect` CLI subcommand powered by arcane/serve/connect_exporters.py."""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from b70_cli import main


ALL_APPS = ("codex", "claude_code", "opencode", "cline", "odysseus", "ssn")
EXPECTED_BUNDLE_FILES = {
    "codex.config.toml",
    "claude_code.settings.json",
    "claude_code.peer_routing.json",
    "opencode.jsonc",
    "cline.settings.json",
    "odysseus.docker-compose.override.yml",
    "odysseus.endpoints.json",
    "ssn.preset.json",
    "vdoninja_mcp.core_guarded.json",
}


class TestB70Connect(unittest.TestCase):
    def _run(self, *argv: str, env: dict[str, str] | None = None) -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        patch_env = mock.patch.dict(os.environ, env, clear=False) if env is not None else contextlib.nullcontext()
        with patch_env, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = main.main(["connect", *argv])
        return rc, out.getvalue(), err.getvalue()

    def test_parser_defaults_and_choices(self):
        parser = main.build_parser()
        args = parser.parse_args(["connect"])
        self.assertIsNone(args.app)
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 8001)
        self.assertEqual(args.scheme, "http")
        self.assertEqual(args.model, "ajax-9b")
        self.assertEqual(args.ctx, "8192")
        self.assertIsNone(args.max_output_tokens)
        self.assertEqual(args.api_key_env, "ARCANE_API_KEY")
        self.assertFalse(args.auth_required)
        self.assertFalse(args.include_vdoninja_mcp)
        self.assertFalse(args.honor_think_false)
        self.assertEqual(args.docker_host_alias, "host.docker.internal")
        self.assertIsNone(args.obs_lan_host)
        self.assertFalse(args.json)
        self.assertIsNone(args.write_dir)

        for app in ALL_APPS:
            self.assertEqual(parser.parse_args(["connect", app]).app, app)

        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            parser.parse_args(["connect", "continue"])
        self.assertEqual(ctx.exception.code, 2)

    def test_all_six_apps_plain_and_json_bundle(self):
        rc, out, err = self._run("--json")
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertEqual(data["object"], "connect_exporters_bundle")
        self.assertEqual(tuple(data["supported_apps"]), ALL_APPS)
        self.assertEqual(set(data["dropped_dead_apps"]), {"continue", "roo_code"})
        for app in ALL_APPS:
            self.assertIn(app, data)

        rc_txt, txt, err_txt = self._run()
        self.assertEqual(rc_txt, 0, err_txt)
        self.assertIn("http://127.0.0.1:8001/v1", txt)
        self.assertIn("NO /v1", txt)
        self.assertIn("Claude Code", txt)
        self.assertIn("Ollama", txt)
        for app in ALL_APPS:
            self.assertIn(f"[{app}]", txt)

    def test_single_app_filter_for_every_app(self):
        for app in ALL_APPS:
            with self.subTest(app=app):
                rc, out, err = self._run(app, "--json")
                self.assertEqual(rc, 0, err)
                data = json.loads(out)
                self.assertEqual(data["app"], app)
                self.assertNotIn("object", data)

                rc_t, txt, err_t = self._run(app)
                self.assertEqual(rc_t, 0, err_t)
                self.assertIn(f"[{app}]", txt)
                for other in ALL_APPS:
                    if other != app:
                        self.assertNotIn(f"[{other}]", txt)

    def test_ctx_8192_dynamic_claude_and_opencode_and_flags(self):
        rc, out, err = self._run("claude_code", "--port", "18005", "--ctx", "8192", "--json")
        self.assertEqual(rc, 0, err)
        claude = json.loads(out)
        env = claude["settings"]["env"]
        self.assertEqual(env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:18005")
        self.assertFalse(env["ANTHROPIC_BASE_URL"].endswith("/v1"))
        self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "arcane-local")
        self.assertEqual(env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"], "6144")
        self.assertEqual(env["ANTHROPIC_MODEL"], "ajax-9b")

        rc_oc, out_oc, err_oc = self._run(
            "opencode",
            "--port", "18005",
            "--ctx", "8k",
            "--include-vdoninja-mcp",
            "--auth-required",
            "--api-key-env", "MY_ARCANE_KEY",
            "--scheme", "https",
            "--json",
        )
        self.assertEqual(rc_oc, 0, err_oc)
        oc = json.loads(out_oc)
        parsed = oc["parsed"]
        provider = parsed["provider"]["arcane"]
        self.assertEqual(provider["options"]["baseURL"], "https://127.0.0.1:18005/v1")
        self.assertEqual(provider["options"]["apiKey"], "{env:MY_ARCANE_KEY}")
        self.assertEqual(provider["models"]["ajax-9b"]["limit"], {"context": 8192, "output": 4096})
        self.assertIn("vdoninja_core", parsed["mcp"])

        rc_od, out_od, err_od = self._run(
            "odysseus",
            "--honor-think-false",
            "--docker-host-alias", "arcade.host.local",
            "--max-output-tokens", "2048",
            "--json",
        )
        self.assertEqual(rc_od, 0, err_od)
        od = json.loads(out_od)
        self.assertTrue(od["endpoints"]["primary_agent"]["honor_think_false_and_reasoning_effort_none"])
        self.assertIn("http://arcade.host.local:8001/v1", od["docker_compose_override_yaml"])

        rc_ssn, out_ssn, err_ssn = self._run("ssn", "--obs-lan-host", "192.168.1.50", "--json")
        self.assertEqual(rc_ssn, 0, err_ssn)
        ssn = json.loads(out_ssn)
        self.assertEqual(ssn["tts_endpoint"], "http://192.168.1.50:8001/v1/audio/speech")

    def test_write_dir_writes_full_audited_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "exported"
            rc, out, err = self._run("--port", "18005", "--ctx", "8192", "--write-dir", str(out_dir), "--json")
            self.assertEqual(rc, 0, err)
            data = json.loads(out)
            self.assertEqual(len(data["written"]), len(EXPECTED_BUNDLE_FILES))
            written_names = {p.name for p in out_dir.iterdir() if p.is_file()}
            self.assertEqual(written_names, EXPECTED_BUNDLE_FILES)
            claude_file = json.loads((out_dir / "claude_code.settings.json").read_text(encoding="utf-8"))
            self.assertEqual(claude_file["env"]["CLAUDE_CODE_AUTO_COMPACT_WINDOW"], "6144")
            self.assertEqual(claude_file["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:18005")

    def test_wildcard_hosts_fail_closed(self):
        for bad_host in ("0.0.0.0", "::", "*"):
            with self.subTest(host=bad_host):
                rc, _out, err = self._run("--host", bad_host)
                self.assertEqual(rc, 1)
                self.assertIn("wildcard", err.lower())

        rc_alias, _out, err_alias = self._run("--docker-host-alias", "0.0.0.0")
        self.assertEqual(rc_alias, 1)
        self.assertIn("wildcard", err_alias.lower())

        rc_obs, _out, err_obs = self._run("--obs-lan-host", "0.0.0.0")
        self.assertEqual(rc_obs, 1)
        self.assertIn("wildcard", err_obs.lower())

    def test_invalid_numeric_and_write_dir_args_fail_closed(self):
        for argv in (
            ("--ctx", "0"),
            ("--ctx", "-100"),
            ("--ctx", "not-a-size"),
            ("--max-output-tokens", "0"),
            ("--write-dir", "   "),
        ):
            with self.subTest(argv=argv):
                rc, _out, err = self._run(*argv)
                self.assertEqual(rc, 1)
                self.assertIn("b70 error:", err)

    def test_cli_cmd_name_compatibility(self):
        rc, out, err = self._run("claude_code", env={"B70_CLI_NAME": "b70-cli.cmd"})
        self.assertEqual(rc, 0, err)
        self.assertIn("b70-cli.cmd connect", out)
        self.assertIn("b70-cli.cmd connect <app> --json", out)

    def test_portable_zip_serve_resolution_and_missing_error(self):
        repo_exporter = Path(__file__).resolve().parents[1] / "arcane" / "serve" / "connect_exporters.py"
        with tempfile.TemporaryDirectory() as tmp:
            fake_pkg = Path(tmp) / "cli" / "b70_cli"
            fake_pkg.mkdir(parents=True)
            fake_main = fake_pkg / "main.py"
            fake_main.write_text("# stub\n", encoding="utf-8")

            # Missing connect_exporters.py gives clear actionable error
            with (
                mock.patch.object(main, "__file__", str(fake_main)),
                mock.patch.object(main, "find_installed_universal_engine", return_value=None),
            ):
                rc, _out, err = self._run("claude_code")
            self.assertEqual(rc, 1)
            self.assertIn("connect_exporters.py was not found", err)
            self.assertIn("B70_ENGINE_DIR", err)

            # Portable ZIP layout: <root>/serve/connect_exporters.py beside <root>/cli/b70_cli/main.py
            serve_dir = Path(tmp) / "serve"
            serve_dir.mkdir()
            (serve_dir / "connect_exporters.py").write_bytes(repo_exporter.read_bytes())
            with (
                mock.patch.object(main, "__file__", str(fake_main)),
                mock.patch.object(main, "find_installed_universal_engine", return_value=None),
            ):
                rc2, out2, err2 = self._run("claude_code", "--port", "18005", "--ctx", "8192", "--json")
            self.assertEqual(rc2, 0, err2)
            self.assertEqual(json.loads(out2)["settings"]["env"]["CLAUDE_CODE_AUTO_COMPACT_WINDOW"], "6144")


if __name__ == "__main__":
    unittest.main()
