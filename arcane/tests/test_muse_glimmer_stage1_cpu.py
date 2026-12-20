#!/usr/bin/env python3
"""Stage 1 native Muse text gate. Host binaries plus one optional syntax-only BMG check."""
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import ARCANE, include_flags

MODELS = ARCANE / "src/models"
DEFAULT_GGUF = Path("/mnt/fast-ai/llm-models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
GGUF = Path(os.environ.get("B70_MUSE_GGUF", DEFAULT_GGUF))
SETVARS = Path("/opt/intel/oneapi/setvars.sh")
CASES = [
    ("", [("user", "Hello!")]),
    ("low", [("system", "Be concise."), ("user", "  café <|eot|> <image> <video>\n")]),
    ("medium", [("developer", "Answer in French."), ("user", "Bonjour"), ("assistant", "Salut"),
                ("user", "Montréal 🍁")]),
    ("high", [("user", "世界"), ("assistant", ""), ("user", "Again?")]),
    ("xhigh", [("system", "Reasoning effort: 987."), ("user", "test")]),
    ("medium", [("system", ""), ("developer", "Do not change <|start|>."), ("user", "")]),
    ("high", [("developer", "REASONING EFFORT: 32."), ("user", "Hi"), ("system", "Another turn.")]),
]


def fixture(path):
    """Small metadata-only GGUF for CI, with the GPT-2 byte alphabet and ATEM controls."""
    def string(s):
        raw = s.encode()
        return struct.pack("<Q", len(raw)) + raw

    def seq(kind, items):
        return struct.pack("<IIQ", 9, kind, len(items)) + b"".join(items)

    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = iter(range(256, 512))
    tokens = [chr(b if b in direct else next(extra)) for b in range(256)]
    tokens += ["ab", "<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]
    meta = {
        "general.architecture": struct.pack("<I", 8) + string("muse-glimmer"),
        "tokenizer.ggml.pre": struct.pack("<I", 8) + string("inkling2"),
        "tokenizer.ggml.model": struct.pack("<I", 8) + string("gpt2"),
        "tokenizer.ggml.tokens": seq(8, [string(t) for t in tokens]),
        "tokenizer.ggml.token_type": seq(5, [struct.pack("<i", n) for n in [1] * 257 + [3] * 6]),
        "tokenizer.ggml.merges": seq(8, [string("a b")]),
        "tokenizer.ggml.bos_token_id": struct.pack("<II", 4, 257),
        "tokenizer.ggml.eos_token_id": struct.pack("<II", 4, 258),
        "tokenizer.ggml.add_bos_token": struct.pack("<IB", 7, 1),
        "muse-glimmer.attention.sliding_window_pattern": seq(7, ([b"\x01"] * 3 + [b"\x00"]) * 13),
    }
    for key, value in {
        "block_count": 52, "embedding_length": 6656, "feed_forward_length": 19968,
        "attention.head_count": 32, "attention.head_count_kv": 2, "attention.key_length": 128,
        "attention.value_length": 128, "attention.sliding_window": 2048, "rope.dimension_count": 128,
        "vocab_size": 202048, "context_length": 1048576,
    }.items():
        meta["muse-glimmer." + key] = struct.pack("<II", 4, value)
    # Omit the optional frequency override to exercise the SWA fallback to the training base.
    for key, value in {"attention.layer_norm_rms_epsilon": 1e-5, "rope.freq_base": 500000,
                       "final_logit_softcapping": 20, "logit_scale": 0.1961161345243454}.items():
        meta["muse-glimmer." + key] = struct.pack("<If", 6, value)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(meta)) +
                     b"".join(string(k) + v for k, v in meta.items()))


class MuseStage1(unittest.TestCase):
    def test_tp_probe_coverage(self):
        from verify_muse_glimmer_tp_probe import BOUNDARIES, CONFIGS, inspect

        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "tp.log"
            for tp, peer, uniform in CONFIGS:
                prefill = "uniform (verified)" if uniform else "generic"
                log = f"[Muse] Q4_K decode: uniform (verified)\n[Muse] Q4_K prefill: {prefill}\n"
                if tp > 1:
                    log += f"COLUMN_GATHER_PASS shapes=3 widths=7 phases=2 ranks={tp} p2p={peer}\n" * 2
                    log += f"REUSE_PASS packets=320 ranks={tp}\n"
                log += "".join(f"CHECK position={pos}\n" for pos in BOUNDARIES)
                log += f"MUSE_TP_PASS ranks={tp} passes=22 residuals=312552448 logits=18386368 "
                split = 83 if tp > 1 else 0
                header = f"picks=91 split_rows={split} fused={peer} "
                log += f"{header}reference={int(not uniform)}\n"
                log += "MUSE_GPU_OK faults=0\n"
                path.write_text(log)
                self.assertEqual(inspect(path, tp, peer, uniform, 188)["picks"], 91)
                for bad in (header.replace("picks=91", "picks=90"), header.replace(f"split_rows={split}", "split_rows=1"),
                            header.replace(f"fused={peer}", f"fused={1-peer}"), ""):
                    path.write_text(log.replace(header, bad))
                    with self.assertRaises(ValueError):
                        inspect(path, tp, peer, uniform, 188)
                # Pre-split logs remain valid only for checking archived evidence.
                self.assertNotIn("picks", inspect(path, tp, peer, uniform, 188, legacy=True))

    def test_http_chat(self):
        with mock.patch.object(sys, "path", [str(ARCANE / "serve"), *sys.path]):
            import universal_server as server
            from test_wave15l_serving import NativePipe, chat, make_request, native_tokenizer, run

        class MusePipe(NativePipe):
            def close(self):
                pass

            native_text_chat = "muse-glimmer"

            def _write_all(self, data):
                for line in data.splitlines(keepends=True):
                    self._command(line)

            def _command(self, data):
                if data.startswith(b"TC "):
                    self.commands.append(data.decode().strip())
                    self.replies.append(b"@@CHAT 200001,200008 200000 7 8\n")
                elif data.startswith(b"G "):
                    self.commands.append(data.decode().strip())
                    response = b" to=self<|message|>draft<|eom|><|start|>assistant to=user<|message|>42"
                    self.replies.extend(f"@@TOK {tid}\n".encode() for tid in response)
                    self.replies.append(f"@@DONE {len(response)} 1\n".encode())
                else:
                    super()._write_all(data)

        worker = MusePipe("muse-glimmer")
        pool = server.ReplicaPool([server.ReplicaWorker(0, "mock", worker, None)])
        self.addCleanup(pool.close)
        handler = server.make_http_handler(pool, native_tokenizer(worker), "mock", "muse", ["mock"], 0)
        for stream in (False, True):
            worker.commands.clear()
            status, _, raw = run(make_request(handler, "/v1/chat/completions", {
                "messages": chat("Hi"), "stream": stream, "reasoning_effort": "medium", "max_tokens": 128}))
            self.assertEqual(status, 200, raw)
            self.assertIn("TC medium user:4869", worker.commands)
            stops = next(cmd.split()[2:] for cmd in worker.commands if cmd.startswith("G "))
            self.assertEqual(set(stops), {"200001", "200008"})
            if stream:
                parts = [json.loads(line[6:])["choices"][0]["delta"] for line in raw.splitlines()
                         if line.startswith(b"data: {")]
            else:
                parts = [json.loads(raw)["choices"][0]["message"]]
            self.assertEqual("".join(p.get("content", "") for p in parts), "42", (stream, raw, worker.commands))
            self.assertEqual("".join(p.get("reasoning_content", "") for p in parts), "draft")

    def test_atem_recipients(self):
        with mock.patch.object(sys, "path", [str(ARCANE / "serve"), *sys.path]):
            from universal_server import MuseStreamSplitter
        for response, expected in [
            (" to=self<|message|>draft<|eom|><|start|>assistant to=commentary<|message|>Here "
             "<|eom|><|start|>assistant to=user<|message|>it is!<|eot|>", ("draft", "Here it is!")),
            ("<|message|>yes", ("", "yes")),
            (" to=self<|message|>partial", ("partial", "")),
            (" to=user<|message|>x < 3", ("", "x < 3")),
        ]:
            for width in (1, 3, 17, len(response)):
                splitter = MuseStreamSplitter()
                pieces = [splitter.push(response[i:i+width]) for i in range(0, len(response), width)]
                pieces.append(splitter.flush())
                self.assertEqual(tuple(map("".join, zip(*pieces))), expected)

    def test_text_routing(self):
        # Exercise the release check and launch plan using a non-executable worker fixture.
        with mock.patch.object(sys, "path", [str(ARCANE.parent / "cli"), str(ARCANE / "serve"), *sys.path]):
            from b70_cli import catalog, downloader, planner
            import universal_server as server
        arch = "muse-glimmer"
        entry = next(e for e in catalog.built_in_catalog() if e.architecture == arch)
        self.assertIn(arch, catalog.ARCANE_GATED_ARCHS)
        self.assertIn(arch, catalog.B70_UNIVERSAL_ARCHS)
        self.assertIn(arch, catalog.B70_UNIVERSAL_TP_ARCHS)
        self.assertEqual([f.role for f in entry.files if not f.supported], ["vision"])
        self.assertEqual(list(downloader.selected_model_files(entry, include_vision=True)), entry.files[:2])
        self.assertEqual(list(downloader.selected_model_files(entry, include_drafter=False)), entry.files[:1])
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, B70_HOME=tmp):
            os.environ.pop("B70_UNIVERSAL_ENGINE_BIN", None)
            root = Path(tmp)
            (root / "bin").mkdir()
            engine = downloader.universal_engine_binary(root)
            engine.write_bytes(b"\x7fELF Architectures: muse-glimmer\nUsage: --lookup")
            (root / "serve").mkdir()
            (root / "serve/universal_server.py").write_text(
                'ARCH = "muse-glimmer"\nap.add_argument("--mode")\nap.add_argument("--lookup")\n')
            path = root / entry.files[0].filename
            fixture(path)
            entry.local_path = str(path)
            with mock.patch.object(planner, "find_installed_universal_engine", return_value=root):
                opts = planner.LaunchOptions(quality="balanced", lookup=4)
                plan = planner.B70UniversalAdapter().plan(entry, opts, [3, 5])
            self.assertEqual(plan.cards, [3])
            self.assertEqual(plan.concurrency, 1)
            for arg, val in [("--kv", "f16"), ("--lookup", "4"), ("--tokhelper", "native")]:
                self.assertEqual(plan.command[plan.command.index(arg) + 1], val)
            self.assertTrue({"--draft", "--vision", "--dflash"}.isdisjoint(plan.command))
            with self.assertRaisesRegex(ValueError, "requires --slots 1"):
                planner.B70UniversalAdapter().plan(entry, planner.LaunchOptions(slots=2), [3, 5])
            # Neither an older server nor a near-match architecture can run this graph.
            (root / "serve/universal_server.py").write_text('ARCH = "llama"\n')
            with self.assertRaisesRegex(ValueError, "server .* lacks muse-glimmer"):
                downloader.require_runtime(entry, root)
            engine.write_bytes(b"\x7fELF Architectures: muse-glimmer-old\n")
            with self.assertRaisesRegex(ValueError, "does not advertise muse-glimmer"):
                downloader.require_runtime(entry, root)
        self.assertIn(arch, server.NATIVE_TEXT_CHAT_FAMILIES)
        self.assertEqual(server.resolve_mode_kv("balanced", None, arch), ("balanced", "f16"))
        self.assertEqual(server.resolve_mode_kv("balanced", "q8", arch), ("balanced", "q8"))
        with self.assertRaises(ValueError):
            server.resolve_mode_kv("lossless", "q8", arch)
        worker = mock.Mock(native_text_chat=arch)
        helper = mock.Mock()
        helper.encode_chat_wire.return_value = ([200000], [200001, 200008])
        for name in (None, "low", "medium", "high", "xhigh"):
            effort = server._resolve_reasoning_effort({"reasoning_effort": name}, muse=True)
            server.EngineWorker.encode_native_text_chat(
                worker, [{"role": "developer", "content": "Hi"}], False, helper=helper, effort=effort)
            helper.encode_chat_wire.assert_called_with(f"TC {name or 'xhigh'} developer:4869\n".encode())

    def parity(self, lines):
        try:
            from jinja2.sandbox import ImmutableSandboxedEnvironment
        except ImportError:
            print("SKIPPED Muse Jinja parity: jinja2 is unavailable", flush=True)
            return
        # generation/endgeneration annotate training spans and emit no text.
        source = bytes.fromhex(lines[0]).decode().replace("{%- generation %}", "").replace("{%- endgeneration %}", "")
        template = ImmutableSandboxedEnvironment().from_string(source)
        self.assertEqual(len(lines), len(CASES) + 1)
        for (effort, turns), actual in zip(CASES, lines[1:]):
            kwargs = {"reasoning_effort": effort} if effort else {}
            messages = [dict(role=role, content=body) for role, body in turns]
            expected = template.render(messages=messages, bos_token="<|begin_of_text|>",
                                       add_generation_prompt=True, current_date=None, **kwargs)
            self.assertEqual(bytes.fromhex(actual).decode(), expected, turns)
        print(f"MUSE_JINJA_OK {len(CASES)} cases", flush=True)

    def host(self, *flags):
        with tempfile.TemporaryDirectory(prefix="arcane-muse-") as work:
            exe, tiny = Path(work) / "gate", Path(work) / "fixture.gguf"
            fixture(tiny)
            env = dict(os.environ, TMPDIR=work, UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1")
            # LeakSanitizer needs ptrace, unavailable under sandbox tracing. ASan and UBSan stay on.
            env.setdefault("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1")
            subprocess.run(["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
                            "-DB70_SHARED_HOST_ONLY", *flags, *include_flags(), f"-I{MODELS}", f"-I{ARCANE / 'tools'}",
                            Path(__file__).with_suffix(".cpp").resolve(), "-o", exe], check=True, env=env, timeout=420)
            models = [(tiny, "fixture")]
            if GGUF.is_file() or "B70_MUSE_GGUF" in os.environ:
                models.append((GGUF, "real"))
            else:
                print(f"SKIPPED Muse real GGUF and Jinja parity: {GGUF} absent", flush=True)
            cases = "".join((effort or "-") + "".join(" " + r + ":" + t.encode().hex() for r, t in turns) + "\n"
                            for effort, turns in CASES)
            for model, kind in models:
                result = subprocess.run([exe, model, kind], env=env, timeout=120, check=True,
                                        input=cases, text=True, stdout=subprocess.PIPE)
                lines = result.stdout.splitlines()
                self.assertEqual(lines[0], "MUSE_CPU_OK " + kind)
                print(lines[0], flags[0], flush=True)
                if kind == "real":
                    self.parity(lines[1:])

    def test_optimized(self):
        self.host("-O2")

    def test_sanitized(self):
        self.host("-O1", "-fno-omit-frame-pointer", "-no-pie", "-fsanitize=address,undefined",
                  "-fno-sanitize-recover=all")

    def test_syntax_bmg(self):
        if not SETVARS.is_file() and not shutil.which("icpx"):
            self.skipTest("SKIPPED Muse BMG syntax: oneAPI not installed")
        setup = 'source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1 && ' if SETVARS.is_file() else ""
        subprocess.run(["bash", "-c", setup + 'exec icpx "$@"', "syntax",
                        "-fsycl", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-fsycl-targets=intel_gpu_bmg_g31", "-DB70_HAS_FP8_E5M2=1", *include_flags(),
                        f"-I{ARCANE / 'src'}", "-fsyntax-only", MODELS / "muse_tu.cpp"], timeout=420, check=True)
        print("MUSE_BMG_SYNTAX_OK", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
