#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""Fast pure-CPU regression tests for Dell T2 R8A field contracts (<2s, zero GPU/disk-model deps).

Covers all 5 R8A contracts:
  1. universal_server.py GET /v1/fit returns HTTP 200, validates against schemas/fit-v1.schema.json,
     and works via standalone fallback when b70_cli.doctor is unavailable.
  2. tools/gguf_security_preflight.py passes (ok=True, error_count=0) on synthetic GGUF fixtures
     reproducing all 5 real HF families (Gemma-4 12B/26B/E4B ../ ../ BPE merges + RTL vocab +
     prop['type'] + guarded format_parameters/format_argument, Qwen2.5/Qwen3/Ajax-9B BPE merges)
     AND still blocks malicious SSTI, unguarded recursive macros, bidi-in-chat-template, and
     spoofed token 248068.
  3. b70 doctor --json v2 compacts ze_loader exports by default (exports absent, export_count +
     missing_required_exports present), restores exports with verbose=True, and validates against
     schemas/doctor-v2.schema.json.
  4. doctor._read_whea_17_events parses wevtutil /f:text output both with Event[0] (no colon) and
     Event[0]: (with colon), and queries Microsoft-Windows-WHEA-Logger.
  5. hardware.resolve_selected_universal_engine_root discovers portable bundle root parents[2]
     (with bin/arcane.exe + bin/sycl8.dll + serve/universal_server.py) and
     universal_server.resolve_helper_spec checks overlay parents[1]/cli.
"""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import re
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVE_DIR = REPO_ROOT / "arcane" / "serve"
CLI_DIR = REPO_ROOT / "cli"
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (SERVE_DIR, CLI_DIR, TOOLS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import gguf_security_preflight as preflight  # noqa: E402
import universal_server as srv  # noqa: E402
import validate_schemas as vs  # noqa: E402
from b70_cli import doctor, hardware, main  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal HTTP test doubles for universal_server.make_http_handler
# ---------------------------------------------------------------------------

class _MockTokenizer:
    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        return [1]

    def piece_bytes(self, tid: int) -> bytes:
        return b"ok"

    def close(self) -> None:
        pass


class _MockEngine:
    def __init__(self) -> None:
        self.arch = "gemma4"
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
        self.lora: list[dict] = []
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
        self.capabilities: dict[str, str] = {}
        self.lock = threading.Lock()
        self.eos_id = 0
        self.eot_id = 0


class _MockPool:
    def __init__(self) -> None:
        self.engine = _MockEngine()
        self.lock = threading.Lock()
        self.primary = srv.ReplicaWorker(index=0, card_spec="0", engine=self.engine, scheduler=None)
        self.replicas = [self.primary]

    def health_summary(self):
        return srv.ReplicaPool.health_summary(self)

    def _usable(self, replica):
        return True

    def slots_snapshot(self, model_name: str = ""):
        return srv.ReplicaPool.slots_snapshot(self, model_name=model_name)


# ---------------------------------------------------------------------------
# Minimal in-memory GGUF builder
# ---------------------------------------------------------------------------

def _pack_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_kv(key: str, vtype: int, value: object) -> bytes:
    out = _pack_str(key) + struct.pack("<I", vtype)
    if vtype == 8:
        return out + _pack_str(str(value))
    if vtype == 4:
        return out + struct.pack("<I", int(value))
    if vtype == 5:
        return out + struct.pack("<i", int(value))
    if vtype == 9:
        atype, items = value  # type: ignore[misc]
        out += struct.pack("<IQ", atype, len(items))
        if atype == 8:
            out += b"".join(_pack_str(str(item)) for item in items)
        elif atype == 5:
            out += struct.pack(f"<{len(items)}i", *items)
        elif atype == 4:
            out += struct.pack(f"<{len(items)}I", *items)
        else:
            raise ValueError(f"Unsupported synthetic array type {atype}")
        return out
    raise ValueError(f"Unsupported synthetic kv type {vtype}")


def _build_gguf(kvs: list[tuple[str, int, object]]) -> bytes:
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 0, len(kvs))
    for k, vt, val in kvs:
        buf += _pack_kv(k, vt, val)
    return bytes(buf)


def _gemma4_chat_template() -> str:
    return (
        "{%- macro format_parameters(properties, required, filter_keys=false) -%}"
        "{%- for key, value in properties | dictsort -%}"
        "{%- if value['type'] | upper == 'ARRAY' -%}"
        "{%- if value['items'] is mapping -%}"
        "{%- for item_key, item_value in value['items'] | dictsort -%}"
        "{%- if item_key == 'properties' -%}"
        "{{- format_parameters(item_value, value['items']['required'] | default([])) -}}"
        "{%- endif -%}"
        "{%- endfor -%}"
        "{%- endif -%}"
        "{%- elif value['type'] | upper == 'OBJECT' -%}"
        "{%- if value['properties'] is mapping -%}"
        "{{- format_parameters(value['properties'], value['required'] | default([])) -}}"
        "{%- else -%}"
        "{{- format_parameters(value, value['required'] | default([]), filter_keys=true) -}}"
        "{%- endif -%}"
        "{%- endif -%}"
        "{%- endfor -%}"
        "{%- endmacro -%}"
        "{%- macro format_argument(argument, escape_keys=True) -%}"
        "{%- if argument is mapping -%}"
        "{%- for key, value in argument | dictsort -%}"
        "{{- format_argument(value, escape_keys=escape_keys) -}}"
        "{%- endfor -%}"
        "{%- elif argument is sequence -%}"
        "{%- for item in argument -%}"
        "{{- format_argument(item, escape_keys=escape_keys) -}}"
        "{%- endfor -%}"
        "{%- else -%}"
        "{{- argument -}}"
        "{%- endif -%}"
        "{%- endmacro -%}"
        "{%- for prop in tools | default([]) -%}"
        "{{- prop['type'] -}}"
        "{%- endfor -%}"
        "{%- for msg in messages -%}"
        "<start_of_turn>{{ msg['role'] }}\n{{ msg['content'] }}<end_of_turn>\n"
        "{%- endfor -%}"
    )


def _qwen_chat_template() -> str:
    return (
        "{%- for msg in messages -%}"
        "<|im_start|>{{ msg.role }}\n{{ msg.content }}<|im_end|>\n"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}"
    )


class TestR8ARegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schemas = vs.load_schemas()

    def _start_universal_server(self):
        pool = _MockPool()
        handler_cls = srv.make_http_handler(
            pool=pool,
            tok=_MockTokenizer(),
            tok_mode="mock",
            model_name="r8a-fit-model",
            card_groups=["0"],
            default_card=0,
        )
        server = srv.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(server.shutdown)
        return server.server_port

    def _http_get_json(self, port: int, path: str) -> tuple[int, dict]:
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as conn:
            conn.request("GET", path)
            with conn.getresponse() as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

    # 1. GET /v1/fit in universal_server.py + schemas/fit-v1.schema.json + standalone fallback
    def test_01_universal_server_fit_endpoint_and_standalone_fallback(self) -> None:
        port = self._start_universal_server()
        fake_commit = {"commit_limit_mb": 65536, "commit_avail_mb": 48000, "phys_total_mb": 32768}
        fake_gpu = hardware.GpuInfo(
            index=0, pci_slot="0000:03:00.0", vendor="0x8086", device="0xe223",
            name="Intel Arc Pro B70", is_b70=True, vram_gib=32.0,
        )
        with (
            mock.patch.object(hardware, "detect_intel_gpus", return_value=[fake_gpu]),
            mock.patch.object(doctor, "read_commit_status_mb", return_value=fake_commit),
        ):
            st, body = self._http_get_json(
                port, "/v1/fit?model_gb=16&slots=4&ctx=32768&kv=f16&mode=lossless"
            )
            self.assertEqual(st, 200)
            self.assertEqual(body["object"], "hardware_fit")
            self.assertEqual(
                vs.validate_instance(body, self.schemas["fit-v1.schema.json"], self.schemas["fit-v1.schema.json"]),
                [],
            )

            st_bad, _ = self._http_get_json(port, "/v1/fit?kv=invalid_kv")
            self.assertEqual(st_bad, 400)

        # Standalone fallback when b70_cli.doctor is unavailable
        with (
            mock.patch.object(srv, "_import_b70_doctor_module", return_value=None),
            mock.patch.object(srv, "_fit_read_commit_status_fallback", return_value=fake_commit),
        ):
            st_fb, body_fb = self._http_get_json(
                port,
                "/v1/fit?model=gemma-4-E4B-it&model_gb=6&slots=1&ctx=4096&kv=f16&mode=lossless",
            )
            self.assertEqual(st_fb, 200)
            self.assertEqual(body_fb["object"], "hardware_fit")
            self.assertEqual(body_fb["fit"], "ok")
            self.assertTrue(any("standalone fit-v1 fallback" in w for w in body_fb["warnings"]))
            self.assertEqual(
                vs.validate_instance(body_fb, self.schemas["fit-v1.schema.json"], self.schemas["fit-v1.schema.json"]),
                [],
            )

    # 2. gguf_security_preflight.py passes 5 real HF families and blocks known attacks
    def test_02_gguf_security_preflight_5_hf_families_and_blocks(self) -> None:
        gemma4_merges = ["../ ../", '="../../ ../', "\x1b [", "\u202a \u202c", "\u2581a \u2581b"]
        gemma4_tokens = ["<pad>", "<bos>", "<eos>", "\u2581\u202b", "\u202c", "\u2067", "hello"]
        qwen_merges = ["../ ../", '="../../ ../', "\x1b [", "a b"]

        family_fixtures = {
            "gemma-4-12B-it": [
                ("general.architecture", 8, "gemma4"),
                ("general.name", 8, "gemma-4-12B-it"),
                ("tokenizer.ggml.tokens", 9, (8, gemma4_tokens)),
                ("tokenizer.ggml.merges", 9, (8, gemma4_merges)),
                ("tokenizer.chat_template", 8, _gemma4_chat_template()),
            ],
            "gemma-4-26B-A4B-it": [
                ("general.architecture", 8, "gemma4"),
                ("general.name", 8, "gemma-4-26B-A4B-it"),
                ("tokenizer.ggml.tokens", 9, (8, gemma4_tokens)),
                ("tokenizer.ggml.merges", 9, (8, gemma4_merges)),
                ("tokenizer.chat_template", 8, _gemma4_chat_template()),
            ],
            "gemma-4-E4B-it": [
                ("general.architecture", 8, "gemma4"),
                ("general.name", 8, "gemma-4-E4B-it"),
                ("tokenizer.ggml.tokens", 9, (8, gemma4_tokens)),
                ("tokenizer.ggml.merges", 9, (8, gemma4_merges)),
                ("tokenizer.chat_template", 8, _gemma4_chat_template()),
            ],
            "Qwen2.5-Qwen3": [
                ("general.architecture", 8, "qwen3"),
                ("general.name", 8, "Qwen3-8B-Q4_K_M"),
                ("tokenizer.ggml.tokens", 9, (8, ["<|endoftext|>", "<|im_start|>", "\u202b", "world"])),
                ("tokenizer.ggml.merges", 9, (8, qwen_merges)),
                ("tokenizer.chat_template", 8, _qwen_chat_template()),
            ],
            "Ajax-9B": [
                ("general.architecture", 8, "qwen35"),
                ("general.name", 8, "pewdsiepie/Ajax-9B-GGUF"),
                ("tokenizer.ggml.tokens", 9, (8, ["x"] * 248068 + ["<think>", "</think>"])),
                ("tokenizer.ggml.token_type", 9, (5, [1] * 248068 + [3, 3])),
                ("tokenizer.ggml.merges", 9, (8, qwen_merges)),
                ("tokenizer.chat_template", 8, _qwen_chat_template()),
            ],
        }
        for family, kvs in family_fixtures.items():
            with self.subTest(family=family):
                rep = preflight.scan_gguf_bytes(_build_gguf(kvs), name=f"{family}.gguf", strict=True)
                self.assertTrue(rep.ok, f"{family} failed: {rep.findings}")
                self.assertEqual(rep.error_count, 0)

        # Must still block SSTI, unguarded recursive macro, bidi in chat_template, and spoofed token 248068
        bad_templates = [
            ("ssti_class_mro", "{{ ''.__class__.__mro__[1].__subclasses__() }}", {"JINJA_DUNDER_ACCESS"}),
            ("ssti_cycler", "{{ cycler.__init__.__globals__['os'] }}", {"JINJA_FORBIDDEN_GLOBAL", "JINJA_DUNDER_ACCESS"}),
            ("unguarded_macro", "{% macro format_argument() %}{{ format_argument() }}{% endmacro %}{{ format_argument() }}", {"JINJA_MACRO_RECURSION"}),
            ("unguarded_custom_macro", "{% macro evil(x) %}{% for i in x %}{{ evil(i) }}{% endfor %}{% endmacro %}", {"JINJA_MACRO_RECURSION"}),
            ("bidi_in_template", "{{ msg.content }}\u202e", {"UNICODE_BIDI_OVERRIDE"}),
        ]
        for label, tpl, expected_codes in bad_templates:
            with self.subTest(attack=label):
                rep = preflight.scan_gguf_bytes(_build_gguf([("tokenizer.chat_template", 8, tpl)]))
                self.assertFalse(rep.ok)
                self.assertGreater(rep.error_count, 0)
                self.assertTrue({f.code for f in rep.findings} & expected_codes, rep.findings)

        spoof_248068 = ["tok"] * 248068 + ["<|im_start|>"]
        rep_tok = preflight.scan_gguf_bytes(_build_gguf([("tokenizer.ggml.tokens", 9, (8, spoof_248068))]))
        self.assertFalse(rep_tok.ok)
        self.assertIn("TOKEN_248068_COLLISION", {f.code for f in rep_tok.findings})

    # 3. b70 doctor --json v2 compacts ze_loader exports by default and restores with verbose=True
    def test_03_doctor_json_v2_compacts_ze_loader_and_validates_schema(self) -> None:
        full_exports = list(doctor.REQUIRED_L0_EXPORTS) + [f"zeExtraFn{i}" for i in range(40)]
        fake_gpu = hardware.GpuInfo(
            index=0, pci_slot="0000:03:00.0", vendor="0x8086", device="0xe223",
            name="Intel Arc Pro B70", is_b70=True, vram_gib=32.0,
        )
        rep = hardware.DoctorReport(
            os_name="Windows 11",
            glibc_version="n/a",
            glibc_ok=False,
            gpus=[fake_gpu],
            b70_count=1,
            free_b70_cards=[0],
            sycl_lib_path=r"C:\bundle\bin\sycl8.dll",
            sycl_ok=True,
            ze_loader=r"C:\Windows\System32\ze_loader.dll",
            ze_intel_gpu=r"C:\Windows\System32\ze_intel_gpu64.dll",
            ram_total_gib=64.0,
            ram_avail_gib=48.0,
            disk_free_gib=100.0,
            server_python=None,
            llama_server=None,
            ctxkeeper_path=None,
        )

        # Verify default (compact) vs verbose=True via evaluate_doctor_v2_checks and report_to_dict + cmd_doctor
        probe = lambda: {
            "system32": {"version": "1.18.0.0", "exports": list(full_exports)},
            "bundled": {"version": "1.18.0.0", "exports": ["zeInit"]},
        }
        compact_checks = {
            c["id"]: c
            for c in doctor.evaluate_doctor_v2_checks(rep, environ={}, is_windows=True, ze_loader_probe=probe)
        }
        ze_compact = compact_checks["ze_loader_conflict"]["details"]
        self.assertNotIn("exports", ze_compact["system32"])
        self.assertNotIn("exports", ze_compact["bundled"])
        self.assertEqual(ze_compact["system32"]["export_count"], len(full_exports))
        self.assertEqual(ze_compact["system32"]["missing_required_exports"], [])
        self.assertEqual(ze_compact["bundled"]["export_count"], 1)
        self.assertIn("zeMemAllocDevice", ze_compact["bundled"]["missing_required_exports"])

        verbose_checks = {
            c["id"]: c
            for c in doctor.evaluate_doctor_v2_checks(
                rep, environ={}, is_windows=True, ze_loader_probe=probe, verbose=True
            )
        }
        ze_verbose = verbose_checks["ze_loader_conflict"]["details"]
        self.assertEqual(ze_verbose["system32"]["exports"], full_exports)
        self.assertEqual(ze_verbose["bundled"]["exports"], ["zeInit"])

        # End-to-end b70 doctor --json validation against schemas/doctor-v2.schema.json
        with (
            mock.patch.object(main, "find_installed_inkling2_engine", return_value=None),
            mock.patch.object(main, "find_installed_universal_engine", return_value=None),
            mock.patch.object(main, "run_doctor", return_value=rep),
            mock.patch.object(main, "check_asr_helper", return_value={"ok": False, "detail": "none"}),
            mock.patch.object(main, "check_tts_helper", return_value={"ok": False, "detail": "none"}),
            mock.patch.object(doctor, "_read_whea_17_events", return_value={"skipped": False, "count": 0}),
        ):
            for verbose_flag in (False, True):
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    rc = main.cmd_doctor(SimpleNamespace(json=True, fix=False, verbose=verbose_flag))
                self.assertEqual(rc, 0)
                doc = json.loads(stdout.getvalue())
                self.assertEqual(
                    vs.validate_instance(doc, self.schemas["doctor-v2.schema.json"], self.schemas["doctor-v2.schema.json"]),
                    [],
                )

    # 4. doctor._read_whea_17_events parses Event[0] (no colon) and Event[0]: and queries Microsoft-Windows-WHEA-Logger
    def test_04_whea_17_event_parsing_and_provider_query(self) -> None:
        cases = (
            ("no_colon", "Event[0]\n  Log Name: System\nEvent[1]\n  Log Name: System\n", 2),
            ("with_colon", "Event[0]:\n  Log Name: System\nEvent[1]:\n  Log Name: System\nEvent[2]:\n  Log Name: System\n", 3),
        )
        for label, sample_stdout, expected_count in cases:
            with self.subTest(format=label):
                seen_cmds: list[list[str]] = []

                def _fake_run(cmd, **_kwargs):
                    seen_cmds.append(list(cmd))
                    return SimpleNamespace(returncode=0, stdout=sample_stdout, stderr="")

                with (
                    mock.patch.object(doctor.sys, "platform", "win32"),
                    mock.patch.object(doctor.subprocess, "run", side_effect=_fake_run),
                ):
                    res = doctor._read_whea_17_events(force_refresh=True)
                self.assertFalse(res["skipped"])
                self.assertEqual(res["count"], expected_count)
                self.assertTrue(seen_cmds)
                self.assertTrue(
                    any("Microsoft-Windows-WHEA-Logger" in arg for arg in seen_cmds[0]),
                    f"Missing Microsoft-Windows-WHEA-Logger in {seen_cmds[0]}",
                )

    # 5. Portable bundle discovery (parents[2]) and overlay helper spec (parents[1]/cli)
    def test_05_portable_bundle_root_and_overlay_helper_spec(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / "portable_bundle"
            (bundle / "bin").mkdir(parents=True)
            (bundle / "serve").mkdir(parents=True)
            (bundle / "cli" / "b70_cli").mkdir(parents=True)
            (bundle / "bin" / "arcane.exe").write_bytes(b"MZ")
            (bundle / "bin" / "sycl8.dll").write_bytes(b"MZ")
            (bundle / "serve" / "universal_server.py").write_text("# stub\n", encoding="utf-8")
            fake_hw_file = bundle / "cli" / "b70_cli" / "hardware.py"
            fake_hw_file.write_text("# stub\n", encoding="utf-8")

            env_clear = {
                "B70_UNIVERSAL_ENGINE_BIN": "",
                "B70_UNIVERSAL_ENGINE_DIR": "",
                "B70_ENGINE_DIR": "",
                "B70_HOME": str(Path(td) / "empty_b70_home"),
            }
            with (
                mock.patch.dict("os.environ", env_clear, clear=False),
                mock.patch.object(hardware, "WINDOWS", True),
                mock.patch.object(hardware, "__file__", str(fake_hw_file)),
                mock.patch.object(hardware.shutil, "which", return_value=None),
            ):
                root, err = hardware.resolve_selected_universal_engine_root()
                self.assertIsNone(err)
                self.assertEqual(root, bundle.resolve())
                sycl_path = hardware.find_bundle_sycl_runtime(root)
                self.assertEqual(Path(sycl_path).resolve(), (bundle / "bin" / "sycl8.dll").resolve())

            # Test universal_server.resolve_helper_spec finding overlay parents[1]/cli
            overlay = Path(td) / "overlay_bundle"
            (overlay / "serve").mkdir(parents=True)
            (overlay / "cli" / "b70_cli").mkdir(parents=True)
            fake_srv_file = overlay / "serve" / "universal_server.py"
            fake_srv_file.write_text("# stub\n", encoding="utf-8")
            model_file = overlay / "dummy-model.gguf"
            mmproj_file = overlay / "dummy-mmproj.gguf"
            model_file.write_bytes(b"GGUF")
            mmproj_file.write_bytes(b"GGUF")

            (overlay / "cli" / "b70_cli" / "__init__.py").write_text("", encoding="utf-8")
            (overlay / "cli" / "b70_cli" / "catalog.py").write_text(
                "from types import SimpleNamespace\n"
                "def discover_models():\n"
                f"    return [SimpleNamespace(id='r8a-overlay-helper', aliases=[], local_path={str(model_file)!r}, vision_path={str(mmproj_file)!r})]\n",
                encoding="utf-8",
            )

            saved_path = list(sys.path)
            saved_mods = {k: v for k, v in sys.modules.items() if k == "b70_cli" or k.startswith("b70_cli.")}
            try:
                sys.path = [p for p in sys.path if Path(p or ".").resolve() != CLI_DIR.resolve()]
                for k in list(saved_mods):
                    sys.modules.pop(k, None)
                with mock.patch.object(srv, "__file__", str(fake_srv_file)):
                    resolved_model, resolved_mmproj = srv.resolve_helper_spec("r8a-overlay-helper")
                self.assertEqual(Path(resolved_model), model_file.resolve())
                self.assertEqual(Path(resolved_mmproj), mmproj_file.resolve())
                self.assertIn(str((overlay / "cli").resolve()), [str(Path(p).resolve()) for p in sys.path if p])
            finally:
                sys.path[:] = saved_path
                for k in list(sys.modules):
                    if k == "b70_cli" or k.startswith("b70_cli."):
                        sys.modules.pop(k, None)
                sys.modules.update(saved_mods)


if __name__ == "__main__":
    unittest.main()
