#!/usr/bin/env python3
"""Wave CK (W75M5G-A) Track 1: MiniCPM-o 5.5 HTTP framing, Balanced FP16 KV default, and max_slice_nums tests.

Pure stdlib unittest, strictly offline (zero GPU, zero model files, zero journalctl).
"""
from __future__ import annotations

import base64
from collections import deque
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

_SERVE_DIR = str(Path(__file__).resolve().parents[1] / "serve")
if _SERVE_DIR not in sys.path:
    sys.path.insert(0, _SERVE_DIR)

import universal_server as server


# Exact MiniCPM-o 5.5 special token IDs (qwen35_graph.hpp:225 & Stage 4A oracle).
ID_IM_START = 248045
ID_IM_END = 248046
ID_VISION_START = 248053
ID_VISION_END = 248054
ID_THINK_START = 248068
ID_THINK_END = 248069
ID_IMAGE = 248078
ID_IMAGE_END = 248079
ID_SLICE = 248088
ID_SLICE_END = 248089

# Exact Stage 4A first_id values emitted by Qwen35Graph::add_picture.
VIS_448_FIRST_ID = 1073741824
VIS_448_ROWS = 64
VIS_896_FIRST_ID = 1073741888
VIS_896_CHUNKS = (63, 63, 63, 63, 63)
VIS_896_ROWS = sum(VIS_896_CHUNKS)

_PIXELS = bytes((255, 0, 0, 0, 128, 255))
_PPM = b"P6\n2 1\n255\n" + _PIXELS
_PPM_DATA_URL = "data:image/x-portable-pixmap;base64," + base64.b64encode(_PPM).decode("ascii")


def _write_synthetic_gguf(path: Path, kvs: dict[str, str]) -> Path:
    """Write a minimal valid GGUF v3 header containing only string metadata pairs."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, len(kvs))
    for key, val in kvs.items():
        kb = key.encode("utf-8")
        vb = val.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        buf += struct.pack("<I", 8)  # GGUF_TYPE_STRING
        buf += struct.pack("<Q", len(vb)) + vb
    path.write_bytes(bytes(buf))
    return path


class _Stage4ATokenizer:
    """Deterministic tokenizer mirroring MiniCPM-o 5.5 special tokens and exact 25-token Stage 4A chat wrapper."""

    SPECIALS = {
        "<|im_start|>": ID_IM_START,
        "<|im_end|>": ID_IM_END,
        "<|vision_start|>": ID_VISION_START,
        "<|vision_end|>": ID_VISION_END,
        "<think>": ID_THINK_START,
        "</think>": ID_THINK_END,
        "<image>": ID_IMAGE,
        "</image>": ID_IMAGE_END,
        "<slice>": ID_SLICE,
        "</slice>": ID_SLICE_END,
    }

    # Pre-mapped literal segments so the Stage 4A user/assistant wrapper has exactly 25 tokens:
    #   <|im_start|>(1) + "user\n"(2) + [VISION] + "Describe this image in detail."(11)
    #   + <|im_end|>(1) + "\n"(1) + <|im_start|>(1) + "assistant\n"(2)
    #   + <think>(1) + "\n\n"(2) + </think>(1) + "\n\n"(2) = 25 wrapper tokens!
    TEXT_TOKENS = {
        "user\n": [872, 198],
        "assistant\n": [77091, 198],
        "\n": [198],
        "\n\n": [198, 198],
        "Describe this image in detail.": [74785, 419, 2168, 304, 7716, 13, 1001, 1002, 1003, 1004, 1005],
    }

    def __init__(self, *, omit_specials: tuple[str, ...] = ()) -> None:
        self._omit = set(omit_specials)

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        if parse_special and text in self.SPECIALS and text not in self._omit:
            return [self.SPECIALS[text]]
        if text in self.TEXT_TOKENS:
            return list(self.TEXT_TOKENS[text])
        return list(text.encode("utf-8"))

    def piece_bytes(self, tid: int) -> bytes:
        return bytes([tid]) if 0 <= tid < 256 else b""


class _MockVisionWorker(server.EngineWorker):
    """In-memory EngineWorker exercising real @@CAP/@@READY parsing and capturing I/F wire commands."""

    def __init__(
        self,
        *,
        arch: str = "qwen35moe",
        ctx: int = 8192,
        slots: int = 1,
        model_path: str = "MiniCPM-o-5_5-Q4_K_M.gguf",
        vision: str = "MiniCPM-o-5_5-vision-F16.gguf",
        caps: dict[str, str] | None = None,
        img_chunks: tuple[int, ...] = (VIS_448_ROWS,),
        img_first_id: int = VIS_448_FIRST_ID,
        img_cached: bool = False,
        emit_chunks_field: bool = True,
        native_text_chat: str = "",
    ) -> None:
        cap_map = dict(
            {
                "g2": "1",
                "sampling": "1",
                "wide_sampling": "0",
                "json_schema": "1",
                "vision": "1",
            }
            if caps is None
            else caps
        )
        cap_line = "@@CAP " + " ".join(f"{k}={v}" for k, v in cap_map.items()) + "\n"
        ready_parts = [
            f"arch={arch}",
            f"ctx={ctx}",
            f"eos={ID_IM_END}",
            "tp=1",
            f"slots={slots}",
            "mtp=0",
            "spec=none",
            "kv=f16",
        ]
        if native_text_chat:
            ready_parts.append(f"native_text_chat={native_text_chat}")
        ready_line = "@@READY " + " ".join(ready_parts) + "\n"

        self._startup_lines: deque[bytes] = deque([cap_line.encode("ascii"), ready_line.encode("ascii")])
        self._reply_queue: deque[bytes] = deque()
        self._tok_queue: list[bytes] = []
        self.img_chunks = img_chunks
        self.img_first_id = img_first_id
        self.img_cached = img_cached
        self.emit_chunks_field = emit_chunks_field
        self.img_commands: list[list[str]] = []
        self.img_staged_paths: list[Path] = []
        self.fed_prompts: list[list[int]] = []
        self.all_commands: list[str] = []

        with patch.object(server.subprocess, "Popen"):
            super().__init__(
                "fake-engine",
                None,
                0,
                "0",
                model_path,
                ctx,
                "f16",
                slots=slots,
                vision=vision,
            )

    def _readline_bytes(self) -> bytes:
        if self._startup_lines:
            return self._startup_lines.popleft()
        if self._reply_queue:
            return self._reply_queue.popleft()
        return b""

    def _read_lines_batch(self) -> list[bytes]:
        if self._tok_queue:
            batch, self._tok_queue = self._tok_queue, []
            return batch
        return [b"@@TOK 760", b"@@DONE 1 10.0"]

    def _write_all(self, data: bytes) -> None:
        for line in data.decode("ascii").splitlines():
            if not line.strip():
                continue
            self.all_commands.append(line)
            fields = line.split()
            cmd = fields[0]
            if cmd == "I":
                self.img_commands.append(fields)
                staged = Path(fields[4])
                assert staged.is_file(), f"Staged RGB file missing during I command: {staged}"
                self.img_staged_paths.append(staged)
                key = fields[1]
                rows = sum(self.img_chunks) if self.img_chunks else VIS_448_ROWS
                parts = [f"@@IMG {key} {rows} {self.img_first_id} 0.095"]
                if self.img_cached:
                    parts.append("cached")
                if self.emit_chunks_field and self.img_chunks:
                    parts.append("chunks=" + ",".join(str(c) for c in self.img_chunks))
                self._reply_queue.append((" ".join(parts) + "\n").encode("ascii"))
            elif cmd == "R":
                self._reply_queue.append(b"@@OK\n")
            elif cmd == "F":
                self.fed_prompts.append([int(x) for x in fields[1:]])
                self._reply_queue.append(f"@@FED {len(fields) - 1} 760 12.34\n".encode("ascii"))
            elif cmd in ("G", "G2"):
                self._tok_queue = [b"@@TOK 760", b"@@DONE 1 5.0"]
            elif cmd in ("S", "J", "O"):
                self._reply_queue.append(b"@@OK\n")
            else:
                raise AssertionError(f"Unexpected command: {line!r}")


def _invoke_http(
    handler_cls,
    path: str,
    body: dict | None = None,
) -> tuple[int, dict[str, str], bytes]:
    h = handler_cls.__new__(handler_cls)
    h.path = path
    h.wfile = io.BytesIO()
    statuses: list[int] = []
    hdrs: dict[str, str] = {}
    h.send_response = lambda code, message=None: statuses.append(code)
    h.send_header = lambda k, v: hdrs.__setitem__(k, v)
    h.end_headers = lambda: None
    if body is None:
        h.headers = {}
        h.do_GET()
    else:
        raw = json.dumps(body).encode("utf-8")
        h.rfile = io.BytesIO(raw)
        h.headers = {"Content-Length": str(len(raw))}
        h.do_POST()
    assert len(statuses) == 1, f"Expected single HTTP status, got {statuses}"
    return statuses[0], hdrs, h.wfile.getvalue()


def _make_handler(
    worker: server.EngineWorker,
    *,
    tokenizer=None,
    model_name: str = "MiniCPM-o-5_5",
    max_slice_nums: int = server.MINICPMO_DEFAULT_MAX_SLICE_NUMS,
):
    sched = server.ContinuousBatchScheduler(worker) if worker.slots > 1 else None
    replica = server.ReplicaWorker(0, "0", worker, sched)
    pool = server.ReplicaPool([replica])
    tok = tokenizer if tokenizer is not None else _Stage4ATokenizer()
    handler = server.make_http_handler(
        pool,
        tok,
        "mock",
        model_name,
        ["0"],
        0,
        max_slice_nums=max_slice_nums,
    )
    return handler, pool, sched


class TestPictureIdsChunkParsing(unittest.TestCase):
    """Requirement 1: _RegisteredPicture and strict _picture_ids() chunks= parsing."""

    def test_parses_vis448_single_chunk_and_list_compat(self):
        engine = SimpleNamespace(ctx=8192)
        reply = b"@@IMG 0 64 1073741824 0.095 chunks=64".split()
        pic = server._picture_ids(engine, reply, 0, "picture")
        self.assertIsInstance(pic, list)
        self.assertIsInstance(pic, server._RegisteredPicture)
        self.assertEqual(pic, list(range(1073741824, 1073741824 + 64)))
        self.assertEqual(pic.chunks, (64,))
        self.assertFalse(pic.cached)
        self.assertAlmostEqual(pic.encode_seconds, 0.095)
        self.assertEqual(pic.key, 0)
        self.assertEqual(pic.max_slice_nums, 9)
        self.assertEqual(engine.last_picture_chunks, (64,))

    def test_parses_vis896_multi_chunk_and_cached_flag(self):
        engine = SimpleNamespace(ctx=8192)
        reply = b"@@IMG 1 315 1073741888 0.128 chunks=63,63,63,63,63".split()
        pic = server._picture_ids(engine, reply, 1, "picture")
        self.assertEqual(pic, list(range(1073741888, 1073741888 + 315)))
        self.assertEqual(pic.chunks, (63, 63, 63, 63, 63))
        self.assertFalse(pic.cached)
        self.assertAlmostEqual(pic.encode_seconds, 0.128)
        self.assertEqual(engine.last_picture_chunks, (63, 63, 63, 63, 63))

        cached_reply = b"@@IMG 1 315 1073741888 0.000 cached chunks=63,63,63,63,63".split()
        pic_cached = server._picture_ids(engine, cached_reply, 1, "picture", max_slice_nums=4)
        self.assertTrue(pic_cached.cached)
        self.assertAlmostEqual(pic_cached.encode_seconds, 0.0)
        self.assertEqual(pic_cached.chunks, (63, 63, 63, 63, 63))
        self.assertEqual(pic_cached.max_slice_nums, 4)

    def test_legacy_reply_without_chunks_remains_backward_compatible(self):
        engine = SimpleNamespace(ctx=8192)
        reply = b"@@IMG 7 4 9000 0.012".split()
        pic = server._picture_ids(engine, reply, 7, "picture")
        self.assertIsInstance(pic, list)
        self.assertEqual(pic, [9000, 9001, 9002, 9003])
        self.assertEqual(pic.chunks, ())
        self.assertFalse(pic.cached)
        self.assertAlmostEqual(pic.encode_seconds, 0.012)
        self.assertEqual(engine.last_picture_chunks, ())

    def test_malformed_chunks_rejected_fail_closed(self):
        engine = SimpleNamespace(ctx=8192)
        bad_replies = [
            b"@@IMG 0 64 1073741824 0.095 chunks=",
            b"@@IMG 0 64 1073741824 0.095 chunks=63",
            b"@@IMG 0 64 1073741824 0.095 chunks=32,33",
            b"@@IMG 0 64 1073741824 0.095 chunks=0,64",
            b"@@IMG 0 64 1073741824 0.095 chunks=-64",
            b"@@IMG 0 64 1073741824 0.095 chunks=64,abc",
            b"@@IMG 0 64 1073741824 0.095 chunks=64,",
            b"@@IMG 0 64 1073741824 0.095 chunks=32,32 chunks=64",
        ]
        for raw in bad_replies:
            with self.subTest(raw=raw), self.assertRaises(RuntimeError):
                server._picture_ids(engine, raw.split(), 0, "picture")

    def test_rows_exceeding_context_raises_context_length_exceeded(self):
        engine = SimpleNamespace(ctx=32)
        reply = b"@@IMG 0 64 1073741824 0.095 chunks=64".split()
        with self.assertRaises(server.ContextLengthExceeded):
            server._picture_ids(engine, reply, 0, "picture")


class TestMiniCpmOVisionHttpFramingParity(unittest.TestCase):
    """Requirement 2: Bit-exact Stage 4A <image>/<slice> framing parity vs direct fixture + Qwen3.5 control."""

    @staticmethod
    def _stage4a_expected_prompt(framed_vision: list[int]) -> list[int]:
        tok = _Stage4ATokenizer()
        return [
            ID_IM_START,
            *tok.TEXT_TOKENS["user\n"],
            *framed_vision,
            *tok.TEXT_TOKENS["Describe this image in detail."],
            ID_IM_END,
            *tok.TEXT_TOKENS["\n"],
            ID_IM_START,
            *tok.TEXT_TOKENS["assistant\n"],
            ID_THINK_START,
            *tok.TEXT_TOKENS["\n\n"],
            ID_THINK_END,
            *tok.TEXT_TOKENS["\n\n"],
        ]

    def test_vis448_http_chat_completions_bit_exact_stage4a_parity(self):
        worker = _MockVisionWorker(
            arch="qwen35moe",
            model_path="MiniCPM-o-5_5-Q4_K_M.gguf",
            vision="MiniCPM-o-5_5-vision-F16.gguf",
            caps={"g2": "1", "sampling": "1", "vision": "1", "vision_chunks": "1"},
            img_chunks=(VIS_448_ROWS,),
            img_first_id=VIS_448_FIRST_ID,
        )
        handler, _, _ = _make_handler(worker)
        status, _, raw = _invoke_http(
            handler,
            "/v1/chat/completions",
            {
                "model": "MiniCPM-o-5_5",
                "max_tokens": 1,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": _PPM_DATA_URL}},
                            {"type": "text", "text": "Describe this image in detail."},
                        ],
                    }
                ],
            },
        )
        self.assertEqual(status, 200, raw.decode("utf-8", errors="replace"))
        expected_vision = [ID_IMAGE, *range(VIS_448_FIRST_ID, VIS_448_FIRST_ID + VIS_448_ROWS), ID_IMAGE_END]
        self.assertEqual(len(expected_vision), 66)
        expected_prompt = self._stage4a_expected_prompt(expected_vision)
        self.assertEqual(len(expected_prompt), 91)
        self.assertEqual(len(worker.fed_prompts), 1)
        self.assertEqual(worker.fed_prompts[0], expected_prompt)
        self.assertNotIn(ID_VISION_START, worker.fed_prompts[0])
        self.assertNotIn(ID_VISION_END, worker.fed_prompts[0])
        self.assertNotIn(ID_SLICE, worker.fed_prompts[0])
        self.assertNotIn(ID_SLICE_END, worker.fed_prompts[0])
        self.assertEqual(worker.last_picture_chunks, (64,))
        self.assertTrue(all(not p.exists() for p in worker.img_staged_paths))

    def test_vis896_http_chat_completions_bit_exact_stage4a_parity(self):
        worker = _MockVisionWorker(
            arch="qwen35moe",
            model_path="MiniCPM-o-5_5-Q4_K_M.gguf",
            vision="MiniCPM-o-5_5-vision-F16.gguf",
            caps={"g2": "1", "sampling": "1", "vision": "1", "vision_chunks": "1"},
            img_chunks=VIS_896_CHUNKS,
            img_first_id=VIS_896_FIRST_ID,
        )
        handler, _, _ = _make_handler(worker)
        status, _, raw = _invoke_http(
            handler,
            "/v1/chat/completions",
            {
                "model": "MiniCPM-o-5_5",
                "max_tokens": 1,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": _PPM_DATA_URL}},
                            {"type": "text", "text": "Describe this image in detail."},
                        ],
                    }
                ],
            },
        )
        self.assertEqual(status, 200, raw.decode("utf-8", errors="replace"))

        expected_vision: list[int] = []
        off = VIS_896_FIRST_ID
        for idx, count in enumerate(VIS_896_CHUNKS):
            if idx == 0:
                expected_vision.extend([ID_IMAGE, *range(off, off + count), ID_IMAGE_END])
            else:
                expected_vision.extend([ID_SLICE, *range(off, off + count), ID_SLICE_END])
            off += count
        self.assertEqual(len(expected_vision), 325)
        self.assertEqual(expected_vision.count(ID_IMAGE), 1)
        self.assertEqual(expected_vision.count(ID_IMAGE_END), 1)
        self.assertEqual(expected_vision.count(ID_SLICE), 4)
        self.assertEqual(expected_vision.count(ID_SLICE_END), 4)
        # Simplex framing has no newline token (198) inserted between slice blocks.
        self.assertNotIn(198, expected_vision)

        expected_prompt = self._stage4a_expected_prompt(expected_vision)
        self.assertEqual(len(expected_prompt), 350)
        self.assertEqual(worker.fed_prompts[0], expected_prompt)
        self.assertNotIn(ID_VISION_START, worker.fed_prompts[0])
        self.assertNotIn(ID_VISION_END, worker.fed_prompts[0])
        self.assertEqual(worker.last_picture_chunks, VIS_896_CHUNKS)

    def test_minicpmo_worker_without_chunks_field_wraps_single_image_block(self):
        worker = _MockVisionWorker(
            arch="qwen35moe",
            model_path="MiniCPM-o-5_5-Q4_K_M.gguf",
            vision="MiniCPM-o-5_5-vision-F16.gguf",
            emit_chunks_field=False,
            img_chunks=(VIS_448_ROWS,),
            img_first_id=VIS_448_FIRST_ID,
        )
        tok = _Stage4ATokenizer()
        bare_ids = list(range(VIS_448_FIRST_ID, VIS_448_FIRST_ID + VIS_448_ROWS))
        wrapped = server._wrap_vision_ids(tok, worker, bare_ids)
        self.assertEqual(wrapped, [ID_IMAGE, *bare_ids, ID_IMAGE_END])

    def test_minicpmo_missing_markers_and_context_overflow_fail_closed(self):
        worker = _MockVisionWorker(arch="qwen35moe", ctx=70)
        pic1 = server._RegisteredPicture(range(1000, 1064), chunks=(64,))
        pic5 = server._RegisteredPicture(range(1000, 1020), chunks=(4, 4, 4, 4, 4))

        # Missing <image> -> multi-token ASCII encoding -> ChatRequestError.
        with self.assertRaisesRegex(server.ChatRequestError, "<image>"):
            server._wrap_vision_ids(_Stage4ATokenizer(omit_specials=("<image>",)), worker, pic1)
        # Missing <slice> on multi-chunk image -> ChatRequestError.
        with self.assertRaisesRegex(server.ChatRequestError, "<slice>"):
            server._wrap_vision_ids(_Stage4ATokenizer(omit_specials=("<slice>",)), worker, pic5)
        # Exceeds worker ctx (64 + 2 = 66 <= 70 fits; 69 + 2 = 71 > 70 overflows).
        pic_big = server._RegisteredPicture(range(1000, 1069), chunks=(69,))
        with self.assertRaises(server.ContextLengthExceeded):
            server._wrap_vision_ids(_Stage4ATokenizer(), worker, pic_big)

    def test_native_chat_splice_path_also_uses_minicpmo_framing(self):
        worker = _MockVisionWorker(
            arch="qwen35moe",
            model_path="MiniCPM-o-5_5-Q4_K_M.gguf",
            vision="MiniCPM-o-5_5-vision-F16.gguf",
            caps={"g2": "1", "sampling": "1", "vision": "1", "vision_chunks": "1", "max_slice_nums": "1"},
            img_chunks=(4, 4),
            img_first_id=5000,
        )
        native_calls: list[bool] = []
        worker.native_text_chat = "qwen35moe"

        def fake_native_encode(messages, thinking):
            native_calls.append(thinking)
            return list(messages[0]["content"][0]["text"].encode("utf-8")), []

        worker.encode_native_text_chat = fake_native_encode
        handler, _, _ = _make_handler(worker)
        status, _, raw = _invoke_http(
            handler,
            "/v1/chat/completions",
            {
                "model": "MiniCPM-o-5_5",
                "max_tokens": 1,
                "max_slice_nums": 3,
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _PPM_DATA_URL}}]}],
            },
        )
        self.assertEqual(status, 200, raw.decode("utf-8", errors="replace"))
        self.assertEqual(len(native_calls), 1)
        self.assertEqual(worker.img_commands[0][5], "max_slices=3")
        self.assertEqual(
            worker.fed_prompts[0],
            [ID_IMAGE, 5000, 5001, 5002, 5003, ID_IMAGE_END, ID_SLICE, 5004, 5005, 5006, 5007, ID_SLICE_END],
        )

    def test_control_standard_qwen35moe_keeps_vision_start_end_unchanged(self):
        for arch in ("qwen35", "qwen35moe", "qwen4exp"):
            with self.subTest(arch=arch):
                worker = _MockVisionWorker(
                    arch=arch,
                    model_path=f"{arch}-35B-Q4_K_M.gguf",
                    vision=f"{arch}-mmproj-F16.gguf",
                    caps={"g2": "1", "sampling": "1", "vision": "1"},
                    img_chunks=(8,),
                    img_first_id=300000,
                    emit_chunks_field=False,
                )
                handler, _, _ = _make_handler(worker, model_name=arch)
                status, _, raw = _invoke_http(
                    handler,
                    "/v1/chat/completions",
                    {
                        "model": arch,
                        "max_tokens": 1,
                        "messages": [
                            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": _PPM_DATA_URL}}]}
                        ],
                    },
                )
                self.assertEqual(status, 200, raw.decode("utf-8", errors="replace"))
                expected_span = [ID_VISION_START, *range(300000, 300008), ID_VISION_END]
                prompt = worker.fed_prompts[0]
                idx = prompt.index(ID_VISION_START)
                self.assertEqual(prompt[idx : idx + len(expected_span)], expected_span)
                self.assertNotIn(ID_IMAGE, prompt)
                self.assertNotIn(ID_IMAGE_END, prompt)
                self.assertNotIn(ID_SLICE, prompt)
                self.assertNotIn(ID_SLICE_END, prompt)


class TestBalancedFp16KvDefault(unittest.TestCase):
    """Requirement 3: MiniCPM-o 5.5 Balanced FP16 KV default + GGUF metadata detection."""

    def test_resolve_mode_kv_minicpmo55_defaults_to_f16_in_balanced_and_speed(self):
        self.assertEqual(server.resolve_mode_kv("balanced", None, "qwen35moe", minicpmo55=True), ("balanced", "f16"))
        self.assertEqual(server.resolve_mode_kv("speed", None, "qwen35moe", minicpmo55=True), ("speed", "f16"))
        self.assertEqual(server.resolve_mode_kv("lossless", None, "qwen35moe", minicpmo55=True), ("lossless", "f16"))
        self.assertEqual(server.resolve_mode_kv(None, None, "qwen35moe", minicpmo55=True), ("lossless", "f16"))
        self.assertEqual(server.resolve_mode_kv("balanced", "f16", "qwen35moe", minicpmo55=True), ("balanced", "f16"))
        self.assertEqual(server.resolve_mode_kv("balanced", None, "minicpmo55"), ("balanced", "f16"))
        # Explicit Q8 opt-in allowed in balanced/speed, refused in lossless.
        self.assertEqual(server.resolve_mode_kv("balanced", "q8", "qwen35moe", minicpmo55=True), ("balanced", "q8"))
        self.assertEqual(server.resolve_mode_kv("balanced", "q8_0", "qwen35moe", minicpmo55=True), ("balanced", "q8"))
        self.assertEqual(server.resolve_mode_kv("speed", "q8_0", "qwen35moe", minicpmo55=True), ("speed", "q8"))
        for bad_kv in ("q8", "q8_0"):
            with self.assertRaises(ValueError):
                server.resolve_mode_kv("lossless", bad_kv, "qwen35moe", minicpmo55=True)
        # Non-MiniCPM-o qwen35moe remains 100% unchanged!
        self.assertEqual(server.resolve_mode_kv("balanced", None, "qwen35moe", minicpmo55=False), ("balanced", "q8"))
        self.assertEqual(server.resolve_mode_kv("balanced", None, "qwen35moe"), ("balanced", "q8"))

    def test_is_minicpmo55_model_detects_synthetic_gguf_headers_and_studio_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Thinker GGUF with unrelated filename but MiniCPM-o 5.5 general.name.
            thinker = _write_synthetic_gguf(
                root / "opaque_thinker.gguf",
                {"general.architecture": "qwen35moe", "general.name": "MiniCPM-o-5_5-Q4_K_M"},
            )
            # 2) Vision GGUF with unrelated filename but clip.projector_type=minicpmo5.
            vision = _write_synthetic_gguf(
                root / "opaque_mmproj.gguf",
                {"general.architecture": "clip", "clip.projector_type": "minicpmo5"},
            )
            # 3) Control generic Qwen3.5 GGUF.
            generic = _write_synthetic_gguf(
                root / "generic_qwen35.gguf",
                {"general.architecture": "qwen35moe", "general.name": "Qwen3.5-35B-A3B-Q4_K_M"},
            )

            self.assertEqual(server.gguf_architecture(thinker), "qwen35moe")
            self.assertTrue(server.is_minicpmo55_model(model_path=thinker))
            self.assertTrue(server.is_minicpmo55_model(vision_path=vision))
            self.assertTrue(server.is_minicpmo55_model(model_name="MiniCPM-o-5_5"))
            self.assertTrue(server.is_minicpmo55_model(model_name="minicpmo55-balanced"))
            self.assertFalse(server.is_minicpmo55_model(model_path=generic, model_name="qwen35-35b"))

            # Studio config option resolution keeps FP16 KV in balanced mode for MiniCPM-o 5.5.
            mco_spec = SimpleNamespace(
                id="opaque-model",
                model_path=str(thinker),
                vision_path=str(vision),
                mode="balanced",
                kv=None,
                slots=1,
                card="0",
            )
            self.assertEqual(server._studio_engine_options(mco_spec), ("qwen35moe", "balanced", "f16"))

            qwen_spec = SimpleNamespace(
                id="qwen35",
                model_path=str(generic),
                vision_path="",
                mode="balanced",
                kv=None,
                slots=1,
                card="0",
            )
            self.assertEqual(server._studio_engine_options(qwen_spec), ("qwen35moe", "balanced", "q8"))


class TestMaxSliceNumsPlumbing(unittest.TestCase):
    """Requirement 4: Explicit opt-in max_slice_nums (1..9, strict default 9, fail-closed capability gate)."""

    def test_constants_validator_and_cli_flag(self):
        self.assertEqual(server.MINICPMO_DEFAULT_MAX_SLICE_NUMS, 9)
        self.assertEqual(server.MINICPMO_MIN_SLICE_NUMS, 1)
        self.assertEqual(server.MINICPMO_MAX_SLICE_NUMS, 9)
        self.assertEqual(server.parse_max_slice_nums(None), 9)
        for v in range(1, 10):
            self.assertEqual(server.parse_max_slice_nums(v), v)
        for bad in (0, -1, 10, True, False, 3.5, "4", [], {}):
            with self.subTest(bad=bad), self.assertRaises(server.ChatRequestError):
                server.parse_max_slice_nums(bad)

        ap = server.build_arg_parser()
        default_args = ap.parse_args(["--engine-bin", "b70_engine", "--model", "m.gguf"])
        self.assertEqual(default_args.max_slice_nums, 9)
        custom_args = ap.parse_args(["--engine-bin", "b70_engine", "--model", "m.gguf", "--max-slice-nums", "4"])
        self.assertEqual(custom_args.max_slice_nums, 4)
        for bad_cli in ("0", "10", "-2", "abc"):
            with self.subTest(bad_cli=bad_cli), self.assertRaises(SystemExit):
                with patch("sys.stderr", io.StringIO()):
                    ap.parse_args(["--engine-bin", "b70_engine", "--model", "m.gguf", "--max-slice-nums", bad_cli])

    def test_default_emits_legacy_5_field_I_command(self):
        worker = _MockVisionWorker(
            caps={"g2": "1", "sampling": "1", "vision": "1", "vision_chunks": "1"},
        )
        handler, _, _ = _make_handler(worker)
        status, _, raw = _invoke_http(
            handler,
            "/v1/chat/completions",
            {
                "model": "MiniCPM-o-5_5",
                "max_tokens": 1,
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _PPM_DATA_URL}}]}],
            },
        )
        self.assertEqual(status, 200, raw.decode("utf-8", errors="replace"))
        self.assertEqual(len(worker.img_commands), 1)
        fields = worker.img_commands[0]
        self.assertEqual(len(fields), 5)
        self.assertEqual(fields[0], "I")
        self.assertEqual(fields[2:4], ["2", "1"])
        self.assertFalse(any(f.startswith("max_slices=") for f in fields))

    def test_invalid_http_max_slice_nums_rejected_with_400_and_zero_worker_io(self):
        worker = _MockVisionWorker(
            caps={"g2": "1", "sampling": "1", "vision": "1", "vision_chunks": "1", "max_slice_nums": "1"},
        )
        handler, _, _ = _make_handler(worker)
        for bad in (0, -1, 10, True, False, 3.5, "4"):
            for payload_kind, payload in (
                (
                    "top_level",
                    {
                        "model": "MiniCPM-o-5_5",
                        "max_tokens": 1,
                        "max_slice_nums": bad,
                        "messages": [
                            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": _PPM_DATA_URL}}]}
                        ],
                    },
                ),
                (
                    "extra_body",
                    {
                        "model": "MiniCPM-o-5_5",
                        "max_tokens": 1,
                        "extra_body": {"max_slice_nums": bad},
                        "messages": [
                            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": _PPM_DATA_URL}}]}
                        ],
                    },
                ),
                (
                    "image_url",
                    {
                        "model": "MiniCPM-o-5_5",
                        "max_tokens": 1,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": _PPM_DATA_URL, "max_slice_nums": bad},
                                    }
                                ],
                            }
                        ],
                    },
                ),
            ):
                with self.subTest(bad=bad, payload_kind=payload_kind):
                    status, _, raw = _invoke_http(handler, "/v1/chat/completions", payload)
                    self.assertEqual(status, 400, raw.decode("utf-8", errors="replace"))
                    self.assertIn("max_slice_nums", json.loads(raw)["error"]["message"])
                    self.assertEqual(worker.all_commands, [])

    def test_capable_worker_receives_max_slices_wire_and_distinct_cache_key(self):
        worker = _MockVisionWorker(
            caps={"g2": "1", "sampling": "1", "vision": "1", "vision_chunks": "1", "max_slice_nums": "1"},
        )
        handler, _, _ = _make_handler(worker)

        # 1) Default full-detail (9) -> legacy 5-field I command.
        st9, _, raw9 = _invoke_http(
            handler,
            "/v1/chat/completions",
            {
                "model": "MiniCPM-o-5_5",
                "max_tokens": 1,
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _PPM_DATA_URL}}]}],
            },
        )
        self.assertEqual(st9, 200, raw9)

        # 2) Same pixels with top-level max_slice_nums=4 -> 6-field I command with DIFFERENT cache key!
        st4, _, raw4 = _invoke_http(
            handler,
            "/v1/chat/completions",
            {
                "model": "MiniCPM-o-5_5",
                "max_tokens": 1,
                "max_slice_nums": 4,
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _PPM_DATA_URL}}]}],
            },
        )
        self.assertEqual(st4, 200, raw4)
        cmd9, cmd4 = worker.img_commands[0], worker.img_commands[1]
        self.assertEqual(len(cmd9), 5)
        self.assertEqual(len(cmd4), 6)
        self.assertEqual(cmd4[5], "max_slices=4")
        self.assertNotEqual(cmd9[1], cmd4[1], "Reduced-slice image must never alias max_slice_nums=9 cache key")

        # 3) Precedence: per-image (2) overrides request (6) overrides session default (8).
        worker.img_commands.clear()
        handler8, _, _ = _make_handler(worker, max_slice_nums=8)
        st_prec, _, raw_prec = _invoke_http(
            handler8,
            "/v1/chat/completions",
            {
                "model": "MiniCPM-o-5_5",
                "max_tokens": 1,
                "max_slice_nums": 6,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": _PPM_DATA_URL}},
                            {"type": "image_url", "image_url": {"url": _PPM_DATA_URL, "max_slice_nums": 2}},
                        ],
                    }
                ],
            },
        )
        self.assertEqual(st_prec, 200, raw_prec)
        self.assertEqual(worker.img_commands[0][5], "max_slices=6")
        self.assertEqual(worker.img_commands[1][5], "max_slices=2")
        self.assertNotEqual(worker.img_commands[0][1], worker.img_commands[1][1])

        # 4) Session default (8) applies when neither request nor image specifies max_slice_nums.
        worker.img_commands.clear()
        st_sess, _, raw_sess = _invoke_http(
            handler8,
            "/v1/chat/completions",
            {
                "model": "MiniCPM-o-5_5",
                "max_tokens": 1,
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _PPM_DATA_URL}}]}],
            },
        )
        self.assertEqual(st_sess, 200, raw_sess)
        self.assertEqual(worker.img_commands[0][5], "max_slices=8")

    def test_incapable_worker_rejects_max_slice_nums_lt_9_fail_closed(self):
        worker = _MockVisionWorker(
            caps={"g2": "1", "sampling": "1", "vision": "1", "vision_chunks": "1"},
        )
        handler, _, _ = _make_handler(worker)

        for payload in (
            {
                "model": "MiniCPM-o-5_5",
                "max_tokens": 1,
                "max_slice_nums": 4,
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _PPM_DATA_URL}}]}],
            },
            {
                "model": "MiniCPM-o-5_5",
                "max_tokens": 1,
                "extra_body": {"max_slice_nums": 3},
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _PPM_DATA_URL}}]}],
            },
            {
                "model": "MiniCPM-o-5_5",
                "max_tokens": 1,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": _PPM_DATA_URL}},
                            {"type": "image_url", "image_url": {"url": _PPM_DATA_URL, "max_slice_nums": 4}},
                        ],
                    }
                ],
            },
        ):
            status, hdrs, raw = _invoke_http(handler, "/v1/chat/completions", payload)
            self.assertEqual(status, 400, raw.decode("utf-8", errors="replace"))
            self.assertEqual(hdrs.get("Content-Type"), "application/json")
            err = json.loads(raw)["error"]
            self.assertEqual(err["code"], "unsupported_input")
            self.assertIn("max_slice_nums=1", err["message"])
            self.assertEqual(worker.all_commands, [])

        # Direct _register_image fail-closed check too.
        with self.assertRaises(server.UnsupportedInput):
            server._register_image(worker, (2, 1, _PIXELS), max_slice_nums=4)
        self.assertEqual(worker.all_commands, [])


class TestHealthAnd793NonRegression(unittest.TestCase):
    """Health capability metadata + #793 client_capabilities contract preservation."""

    _EXPECTED_793_CLIENT_CAP_KEYS = {
        "chat",
        "text_parts",
        "sampling",
        "thinking_control",
        "vision",
        "audio_input",
        "json_schema",
        "tts",
        "audio_transcriptions",
        "audio_live_input",
    }

    def test_minicpmo_health_exposes_vision_framing_and_preserves_client_capabilities(self):
        worker = _MockVisionWorker(
            arch="qwen35moe",
            model_path="MiniCPM-o-5_5-Q4_K_M.gguf",
            vision="MiniCPM-o-5_5-vision-F16.gguf",
            caps={
                "g2": "1",
                "sampling": "1",
                "json_schema": "1",
                "vision": "1",
                "vision_chunks": "1",
                "max_slice_nums": "1",
            },
        )
        handler, _, _ = _make_handler(worker)
        status, _, raw = _invoke_http(handler, "/health")
        self.assertEqual(status, 200)
        health = json.loads(raw)
        self.assertEqual(health["vision_framing"], "minicpmo5")
        self.assertEqual(health["vision_max_slice_nums_default"], 9)
        self.assertIs(health["capabilities"]["vision_chunks"], True)
        self.assertIs(health["capabilities"]["max_slice_nums"], True)
        self.assertTrue(self._EXPECTED_793_CLIENT_CAP_KEYS.issubset(health["client_capabilities"].keys()))
        self.assertIs(health["client_capabilities"]["vision"], True)
        self.assertIs(health["client_capabilities"]["sampling"], True)

    def test_multislot_deepseek41_793_health_contract_preserved(self):
        worker = _MockVisionWorker(
            arch="deepseek41",
            slots=8,
            model_path="DeepSeek-V4.1-Flash.gguf",
            vision="",
            caps={
                "g2": "1",
                "sampling": "1",
                "wide_sampling": "0",
                "json_schema": "1",
                "vision": "0",
                "wide_mask": "1",
                "slot_chunk": "1",
            },
        )
        handler, _, sched = _make_handler(worker, model_name="DeepSeek-V4.1-Flash")
        try:
            status, _, raw = _invoke_http(handler, "/health")
            self.assertEqual(status, 200)
            health = json.loads(raw)
            self.assertIsNone(health["vision_framing"])
            self.assertEqual(health["vision_max_slice_nums_default"], 9)
            caps = health["client_capabilities"]
            self.assertTrue(self._EXPECTED_793_CLIENT_CAP_KEYS.issubset(caps.keys()))
            self.assertIs(caps["sampling"], False)
            self.assertIs(caps["json_schema"], False)
        finally:
            if sched is not None:
                sched.close()


def _load_bench_vision():
    mod_name = "bench_vision_795_test"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    bench_path = Path(__file__).resolve().parents[1] / "benchmarks" / "bench_vision.py"
    spec = importlib.util.spec_from_file_location(mod_name, bench_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestBenchVisionIssue795(unittest.TestCase):
    """Issue #795: max_slice_nums pipe/HTTP wiring, tri-state cached, 4-way FPS & output tok/s separation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.bench = _load_bench_vision()

    def test_pipe_max_slice_nums_1_4_9_cold_warm_burst_adaptive_and_distinct_keys(self):
        bench = self.bench
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cases = bench.generate_test_suite(workdir=tmp_dir, cases=("vis_896",))
            keys_by_ms: dict[int, int] = {}

            for ms_val, is_adapt, expected_scope in (
                (1, False, "reduced_slice"),
                (4, False, "reduced_slice"),
                (9, False, "fresh_full_detail"),
                (4, True, "adaptive"),
            ):
                transports: list[Any] = []

                def _factory(cmd, *, env=None, timeout_s=180.0, vision_framing=""):
                    tr = bench._InMemoryMiniCpmOPipeTransport(
                        max_slice_nums=9, advertise_max_slice_nums=True, emit_chunks=True
                    )
                    transports.append(tr)
                    return bench.EnginePipeClient(
                        cmd, env=env, timeout_s=timeout_s, vision_framing="minicpmo5", transport=tr
                    )

                res = bench.run_pipe_suite(
                    ["in-memory-pipe"], f"MiniCPM-o ms={ms_val}", cases,
                    workdir=tmp_dir, seq_burst=2, vision_framing="minicpmo5",
                    max_slice_nums=ms_val, adaptive=is_adapt, client_factory=_factory,
                )
                tr = transports[0]
                # 1 cold + 1 warm + 2 seq_burst = 4 I commands
                self.assertEqual(len(tr.img_commands), 4)
                if ms_val == 9:
                    for cmd_parts in tr.img_commands:
                        self.assertEqual(len(cmd_parts), 5)
                        self.assertEqual(cmd_parts[0], "I")
                else:
                    for cmd_parts in tr.img_commands:
                        self.assertEqual(len(cmd_parts), 6)
                        self.assertEqual(cmd_parts[0], "I")
                        self.assertEqual(cmd_parts[5], f"max_slices={ms_val}")
                # Warm probe reuses exact cold key & max_slice_nums
                self.assertEqual(tr.img_commands[0][1], tr.img_commands[1][1])
                r0 = res["runs"][0]
                expected_eff_slices = 0 if ms_val == 1 else min(4, ms_val)
                self.assertEqual(r0["requested_max_slice_nums"], ms_val)
                self.assertEqual(r0["effective_chunks"], [63] * (1 + expected_eff_slices))
                self.assertEqual(r0["effective_slice_count"], expected_eff_slices)
                self.assertEqual(r0["burst_effective_slice_counts"], [expected_eff_slices, expected_eff_slices])
                self.assertEqual(r0["frame_scope"], expected_scope)
                self.assertIs(r0["cached"], False)
                self.assertIsNotNone(r0["stage_timers"]["ipc_tempfile_ms"])
                self.assertGreaterEqual(r0["stage_timers"]["ipc_tempfile_ms"], 0.0)
                self.assertIsNone(r0["stage_timers"]["shm_publish_ms"])
                if not is_adapt:
                    keys_by_ms[ms_val] = int(tr.img_commands[0][1])

            self.assertEqual(len(set(keys_by_ms.values())), 3, f"Distinct cache keys required: {keys_by_ms}")

            # Verify ordinary pipe NEVER emits fake file-path IS (register_image rejects bogus command="IS"),
            # and real SHM IS requires SR -> @@SHM_OK attach and emits 7/8-field integer slot grammar (never a file path).
            tr_shm = bench._InMemoryMiniCpmOPipeTransport(
                advertise_max_slice_nums=True, advertise_shm_ring=True, emit_chunks=True
            )
            cli_shm = bench.EnginePipeClient(["in-memory-shm"], vision_framing="minicpmo5", transport=tr_shm)
            try:
                with self.assertRaises(TypeError):
                    cli_shm.register_image(12345, cases[0].width, cases[0].height, cases[0].rgb_path,
                                           max_slice_nums=2, command="IS")  # type: ignore[call-arg]
                # IS before SR attach fails closed with 0 commands written
                with self.assertRaisesRegex(RuntimeError, "SR"):
                    cli_shm.register_shm_image(12345, 0, 1, cases[0].width, cases[0].height,
                                               cases[0].width * cases[0].height * 3, max_slice_nums=2)
                self.assertEqual(tr_shm.img_commands, [])
                # Real SR -> @@SHM_OK then IS <key> <slot_idx> <seq> <w> <h> <byte_len> max_slices=2
                byte_len = cases[0].width * cases[0].height * 3
                cli_shm.attach_shm_ring("arcane-ring-test", 4, byte_len)
                reg = cli_shm.register_shm_image(12345, 0, 1, cases[0].width, cases[0].height, byte_len,
                                                 max_slice_nums=2)
                self.assertEqual(
                    tr_shm.img_commands[0],
                    ["IS", "12345", "0", "1", str(cases[0].width), str(cases[0].height), str(byte_len), "max_slices=2"],
                )
                self.assertEqual(reg["requested_max_slice_nums"], 2)
                self.assertEqual(reg["effective_chunks"], [63, 63, 63])
                self.assertEqual(reg["effective_slice_count"], 2)
            finally:
                cli_shm.close()

    def test_pipe_incapable_worker_fails_closed_with_zero_I_or_IS_commands(self):
        bench = self.bench
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cases = bench.generate_test_suite(workdir=tmp_dir, cases=("vis_896",))

            # 1) Direct register_image(I) fail-closed with 0 commands sent
            tr = bench._InMemoryMiniCpmOPipeTransport(advertise_max_slice_nums=False)
            cli = bench.EnginePipeClient(["in-memory-incap"], vision_framing="minicpmo5", transport=tr)
            with self.assertRaisesRegex(RuntimeError, "max_slice_nums=1"):
                cli.register_image(99, cases[0].width, cases[0].height, cases[0].rgb_path, max_slice_nums=4)
            self.assertEqual(tr.img_commands, [])
            self.assertEqual(tr.all_commands, [])
            cli.close()

            # 1b) Direct register_shm_image(IS) after SR attach also fails closed with 0 IS commands sent
            byte_len = cases[0].width * cases[0].height * 3
            tr_shm = bench._InMemoryMiniCpmOPipeTransport(advertise_max_slice_nums=False, advertise_shm_ring=True)
            cli_shm = bench.EnginePipeClient(["in-memory-incap-shm"], vision_framing="minicpmo5", transport=tr_shm)
            cli_shm.attach_shm_ring("arcane-ring-incap", 2, byte_len)
            with self.assertRaisesRegex(RuntimeError, "max_slice_nums=1"):
                cli_shm.register_shm_image(99, 0, 1, cases[0].width, cases[0].height, byte_len, max_slice_nums=4)
            self.assertEqual(tr_shm.img_commands, [])
            cli_shm.close()

            # 2) run_pipe_suite fail-closed BEFORE staging or sending any I/IS commands
            seen_tr: list[Any] = []

            def _incap_factory(cmd, *, env=None, timeout_s=180.0, vision_framing=""):
                tr_i = bench._InMemoryMiniCpmOPipeTransport(advertise_max_slice_nums=False)
                seen_tr.append(tr_i)
                return bench.EnginePipeClient(cmd, env=env, timeout_s=timeout_s, vision_framing="minicpmo5", transport=tr_i)

            with self.assertRaisesRegex(RuntimeError, "max_slice_nums=1"):
                bench.run_pipe_suite(
                    ["in-memory-incap"], "Incapable", cases,
                    workdir=tmp_dir, seq_burst=2, vision_framing="minicpmo5",
                    max_slice_nums=4, client_factory=_incap_factory,
                )
            self.assertEqual(seen_tr[0].img_commands, [])
            self.assertEqual([c for c in seen_tr[0].all_commands if c != "Q"], [])

    def test_contradictory_and_missing_effective_slices_when_cap_lt_9_fail_or_unqualify(self):
        bench = self.bench
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cases = bench.generate_test_suite(workdir=tmp_dir, cases=("vis_896",))

            # 1) Wire-level contradictory replies: cap=1 returning 5 chunks OR 2 chunks ([63, 63]) MUST fail closed
            # across BOTH legacy I pipe AND SHM IS pipe (cap=1 is strictly overview-only: 1 chunk / 0 refined slices)!
            for override_chunks, ignore_wire in ((None, True), ([63, 63], False)):
                tr_contra = bench._InMemoryMiniCpmOPipeTransport(
                    max_slice_nums=9, advertise_max_slice_nums=True, emit_chunks=True,
                    ignore_wire_max_slices=ignore_wire, override_chunks_for_test=override_chunks,
                )
                cli_contra = bench.EnginePipeClient(["in-memory-contra"], vision_framing="minicpmo5", transport=tr_contra)
                try:
                    with self.assertRaisesRegex(RuntimeError, "Contradictory @@IMG reply"):
                        cli_contra.register_image(55, cases[0].width, cases[0].height, cases[0].rgb_path, max_slice_nums=1)
                finally:
                    cli_contra.close()

                # SHM IS pipe (both register_shm_image and register_shm_rgb) MUST also fail closed on 2-chunk / 5-chunk cap=1!
                byte_len = cases[0].width * cases[0].height * 3
                tr_shm_c = bench._InMemoryMiniCpmOPipeTransport(
                    max_slice_nums=9, advertise_max_slice_nums=True, advertise_shm_ring=True, emit_chunks=True,
                    ignore_wire_max_slices=ignore_wire, override_chunks_for_test=override_chunks,
                )
                cli_shm_c = bench.EnginePipeClient(["in-memory-shm-contra"], vision_framing="minicpmo5", transport=tr_shm_c)
                try:
                    cli_shm_c.attach_shm_ring("arcane-ring-cap1-contra", 2, byte_len)
                    with self.assertRaisesRegex(RuntimeError, "Contradictory @@IMG reply"):
                        cli_shm_c.register_shm_image(56, 0, 1, cases[0].width, cases[0].height, byte_len, max_slice_nums=1)
                finally:
                    cli_shm_c.close()

                tr_shm_rgb_c = bench._InMemoryMiniCpmOPipeTransport(
                    max_slice_nums=9, advertise_max_slice_nums=True, advertise_shm_ring=True, emit_chunks=True,
                    ignore_wire_max_slices=ignore_wire, override_chunks_for_test=override_chunks,
                )
                cli_shm_rgb_c = bench.EnginePipeClient(["in-memory-shm-rgb-contra"], vision_framing="minicpmo5", transport=tr_shm_rgb_c)
                rings_c: list[Any] = []
                try:
                    def _mk_ring(**kw):
                        r = bench._InMemoryShmRing(**kw)
                        rings_c.append(r)
                        return r
                    cli_shm_rgb_c.open_shm_ring(slot_payload_bytes=byte_len, slot_count=2, ring_factory=_mk_ring)
                    with self.assertRaisesRegex(RuntimeError, "Contradictory @@IMG reply"):
                        cli_shm_rgb_c.register_shm_rgb(
                            57, cases[0].width, cases[0].height, cases[0].rgb_path.read_bytes(), max_slice_nums=1
                        )
                    self.assertEqual(rings_c[0].aborted_seqs, [1])
                finally:
                    cli_shm_rgb_c.close()

            # 2) Scope classifier: cap=1 with 1 chunk -> reduced_slice; cap=1 with 2 chunks ([64, 64]) or 5 chunks -> 'unqualified'
            self.assertEqual(
                bench.classify_frame_scope(
                    cached=False, max_slice_nums=1, adaptive=False,
                    effective_chunks=[64], effective_slice_count=0,
                ),
                "reduced_slice",
            )
            self.assertEqual(
                bench.classify_frame_scope(
                    cached=False, max_slice_nums=1, adaptive=False,
                    effective_chunks=[64, 64], effective_slice_count=1,
                ),
                "unqualified",
            )
            self.assertEqual(
                bench.classify_frame_scope(
                    cached=False, max_slice_nums=1, adaptive=False,
                    effective_chunks=[63, 63, 63, 63, 63], effective_slice_count=4,
                ),
                "unqualified",
            )
            self.assertIn(
                "contradictory_effective_slices",
                bench._scope_qualification_reason(
                    cached=False, max_slice_nums=1, adaptive=False,
                    effective_chunks=[64, 64], effective_slice_count=1,
                ),
            )
            self.assertIn(
                "contradictory_effective_slices",
                bench._scope_qualification_reason(
                    cached=False, max_slice_nums=1, adaptive=False,
                    effective_chunks=[63, 63, 63, 63, 63], effective_slice_count=4,
                ),
            )

            # 2b) HTTP path: cap=1 returning 2 chunks [64, 64] -> unqualified (NEVER reduced_slice or fresh_full_detail)
            http_cap1_2chunks = bench.run_http_suite(
                "http://in-memory.invalid:8000", "HTTP-Cap1-2Chunks", cases,
                concurrency=1, helper_probe=False, workdir=tmp_dir, max_slice_nums=1,
                http_post_fn=bench._make_in_memory_http_post(
                    expose_cache_and_slices=True, override_effective_chunks=[64, 64]
                ),
            )
            r_http_bad = http_cap1_2chunks["runs"][0]
            self.assertEqual(r_http_bad["effective_chunks"], [64, 64])
            self.assertEqual(r_http_bad["effective_slice_count"], 1)
            self.assertEqual(r_http_bad["frame_scope"], "unqualified")

            # 3) Missing/unknown effective chunks/slices when cap < 9 -> 'unqualified' (NEVER 'reduced_slice' or 'fresh_full_detail')
            self.assertEqual(
                bench.classify_frame_scope(
                    cached=False, max_slice_nums=4, adaptive=False,
                    effective_chunks=None, effective_slice_count=None,
                ),
                "unqualified",
            )
            # Pipe worker emitting @@IMG without chunks= under cap=4 -> effective_chunks=None -> frame_scope='unqualified'
            def _no_chunks_factory(cmd, *, env=None, timeout_s=180.0, vision_framing=""):
                tr_nc = bench._InMemoryMiniCpmOPipeTransport(
                    max_slice_nums=9, advertise_max_slice_nums=True, emit_chunks=False
                )
                return bench.EnginePipeClient(cmd, env=env, timeout_s=timeout_s, vision_framing="minicpmo5", transport=tr_nc)

            res_nc = bench.run_pipe_suite(
                ["in-memory-nochunks"], "NoChunks-Cap4", cases,
                workdir=tmp_dir, seq_burst=1, vision_framing="minicpmo5",
                max_slice_nums=4, client_factory=_no_chunks_factory,
            )
            r_nc = res_nc["runs"][0]
            self.assertIsNone(r_nc["effective_chunks"])
            self.assertIsNone(r_nc["effective_slice_count"])
            self.assertEqual(r_nc["frame_scope"], "unqualified")

            # 4) validate_no_scope_mixing rejects contradictory (incl. cap=1 2-chunk [64,64]) and missing-evidence cap<9 records
            for bad_rec in (
                {
                    "resolution_id": "vis_896", "cached": False, "requested_max_slice_nums": 1, "max_slice_nums": 1,
                    "adaptive": False, "effective_chunks": [64, 64], "effective_slice_count": 1,
                    "frame_scope": "reduced_slice",
                },
                {
                    "resolution_id": "vis_896", "cached": False, "requested_max_slice_nums": 1, "max_slice_nums": 1,
                    "adaptive": False, "effective_chunks": [64, 64], "effective_slice_count": 1,
                    "frame_scope": "unqualified",
                },
                r_http_bad,
                {
                    "resolution_id": "vis_896", "cached": False, "requested_max_slice_nums": 1, "max_slice_nums": 1,
                    "adaptive": False, "effective_chunks": [63, 63, 63, 63, 63], "effective_slice_count": 4,
                    "frame_scope": "reduced_slice",
                },
                {
                    "resolution_id": "vis_896", "cached": False, "requested_max_slice_nums": 1, "max_slice_nums": 1,
                    "adaptive": False, "effective_chunks": [63, 63, 63, 63, 63], "effective_slice_count": 4,
                    "frame_scope": "unqualified",
                },
                {
                    "resolution_id": "vis_896", "cached": False, "requested_max_slice_nums": 4, "max_slice_nums": 4,
                    "adaptive": False, "effective_chunks": None, "effective_slice_count": None,
                    "frame_scope": "reduced_slice",
                },
                r_nc,
            ):
                for target_scope in ("reduced_slice", "fresh_full_detail"):
                    with self.subTest(bad_rec=bad_rec, target_scope=target_scope), self.assertRaises(ValueError):
                        bench.validate_no_scope_mixing([bad_rec], required_scope=target_scope)

    def test_http_max_slice_nums_payload_capture_and_400_fail_closed(self):
        bench = self.bench
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cases = bench.generate_test_suite(workdir=tmp_dir, cases=("minicpmo_448x448",))

            for ms_val, explicit, is_adapt in ((1, False, False), (4, False, False), (9, True, False), (4, False, True)):
                captured: list[dict] = []
                res = bench.run_http_suite(
                    "http://in-memory.invalid:8000", f"HTTP-ms{ms_val}", cases,
                    concurrency=2, helper_probe=True, workdir=tmp_dir,
                    max_slice_nums=ms_val, adaptive=is_adapt, explicit_max_slice_nums=explicit,
                    http_post_fn=bench._make_in_memory_http_post(captured_payloads=captured),
                )
                # 1 cold + 4 concurrent burst + 2 helper cold/warm = 7 payloads
                self.assertEqual(len(captured), 7)
                for p in captured:
                    self.assertEqual(p.get("max_slice_nums"), ms_val)
                r0 = res["runs"][0]
                self.assertEqual(r0["requested_max_slice_nums"], ms_val)
                self.assertIsNone(r0["effective_chunks"])
                self.assertIsNone(r0["effective_slice_count"])
                # Unexposed cache state -> tri-state cached=None -> unqualified (NOT fresh_full_detail!)
                self.assertIsNone(r0["cached"])
                self.assertEqual(r0["frame_scope"], "unqualified")

            # Default max_slice_nums=9 without explicit flag omits max_slice_nums cleanly
            captured_def: list[dict] = []
            bench.run_http_suite(
                "http://in-memory.invalid:8000", "HTTP-default9", cases,
                concurrency=1, helper_probe=False, workdir=tmp_dir,
                max_slice_nums=9, explicit_max_slice_nums=False,
                http_post_fn=bench._make_in_memory_http_post(captured_payloads=captured_def),
            )
            self.assertEqual(len(captured_def), 1)
            self.assertNotIn("max_slice_nums", captured_def[0])

            # HTTP 400 fails closed cleanly (never retries or falls back to 9!)
            attempted: list[dict] = []
            with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                bench.run_http_suite(
                    "http://in-memory.invalid:8000", "HTTP-400", cases,
                    workdir=tmp_dir, max_slice_nums=4,
                    http_post_fn=bench._make_in_memory_http_post(
                        captured_payloads=attempted, reject_http_400_on_lt_9=True
                    ),
                )
            self.assertEqual(len(attempted), 1)
            self.assertEqual(attempted[0].get("max_slice_nums"), 4)

    def test_four_way_fps_separation_and_null_timers(self):
        bench = self.bench
        # Deliberate 200 ms TTFT vs 1000 ms committed turn
        fps = bench.compute_scope_fps(
            {
                "vit_gpu_ms": 20.0,
                "arrival_to_fed_ms": 100.0,
                "arrival_to_first_token_ms": 200.0,
                "arrival_to_done_ms": 1000.0,
            },
            encode_cold_ms=25.0,
        )
        self.assertEqual(fps["vit_gpu_fps"], 50.0)
        self.assertEqual(fps["vit_gpu_fps_denom"], "vit_gpu_ms")
        self.assertEqual(fps["image_encode_fps"], 40.0)
        self.assertEqual(fps["image_encode_fps_denom"], "encode_cold_ms")
        self.assertEqual(fps["raw_frame_e2e_fps"], 10.0)
        self.assertEqual(fps["ttft_fps"], 5.0)
        self.assertEqual(fps["committed_turn_fps"], 1.0)
        self.assertEqual(fps["committed_turn_fps_denom"], "arrival_to_done_ms")

        # When ONLY TTFT is provided (no arrival_to_done_ms / turn_wall_ms), committed_turn_fps MUST be None!
        ttft_only = bench.compute_scope_fps({"arrival_to_first_token_ms": 200.0}, encode_cold_ms=25.0)
        self.assertEqual(ttft_only["ttft_fps"], 5.0)
        self.assertIsNone(ttft_only["committed_turn_fps"])
        self.assertIsNone(ttft_only["committed_turn_fps_denom"])
        # And vit_gpu_fps MUST remain None when vit_gpu_ms is absent (never relabel image_encode_fps!)
        self.assertIsNone(ttft_only["vit_gpu_fps"])
        self.assertEqual(ttft_only["image_encode_fps"], 40.0)

        # Null timers -> None across ALL 5 FPS fields (zero fabrication!)
        all_null = bench.compute_scope_fps({})
        for k in ("vit_gpu_fps", "image_encode_fps", "raw_frame_e2e_fps", "ttft_fps", "committed_turn_fps"):
            self.assertIsNone(all_null[k], f"{k} must be None when timers are null")

    def test_tristate_cached_and_missing_slice_evidence_fail_closed(self):
        bench = self.bench
        fresh_run = {
            "resolution_id": "vis_896",
            "cached": False,
            "requested_max_slice_nums": 9,
            "max_slice_nums": 9,
            "adaptive": False,
            "effective_chunks": [63, 63, 63, 63, 63],
            "effective_slice_count": 4,
            "frame_scope": "fresh_full_detail",
        }
        # Valid fresh_full_detail passes
        bench.validate_no_scope_mixing([fresh_run], required_scope="fresh_full_detail")

        # Tri-state cached=None -> classified unqualified, NEVER fresh_full_detail
        self.assertEqual(
            bench.classify_frame_scope(
                cached=None, max_slice_nums=9, adaptive=False,
                effective_chunks=[63, 63, 63, 63, 63], effective_slice_count=4,
            ),
            "unqualified",
        )
        # Missing effective_chunks/effective_slice_count -> classified unqualified, NEVER fresh_full_detail
        self.assertEqual(
            bench.classify_frame_scope(
                cached=False, max_slice_nums=9, adaptive=False,
                effective_chunks=None, effective_slice_count=None,
            ),
            "unqualified",
        )

        # Every contaminated or unqualified record MUST fail closed in validate_no_scope_mixing
        bad_variants = [
            {**fresh_run, "cached": None, "frame_scope": "unqualified"},
            {**fresh_run, "cached": None, "frame_scope": "fresh_full_detail"},
            {k: v for k, v in fresh_run.items() if k != "cached"},
            {**fresh_run, "cached": True, "frame_scope": "cached"},
            {**fresh_run, "effective_chunks": None, "effective_slice_count": None, "frame_scope": "unqualified"},
            {**fresh_run, "effective_chunks": None, "effective_slice_count": None, "frame_scope": "fresh_full_detail"},
            {**fresh_run, "requested_max_slice_nums": 4, "max_slice_nums": 4, "frame_scope": "reduced_slice"},
            {**fresh_run, "adaptive": True, "frame_scope": "adaptive"},
        ]
        for bad in bad_variants:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.validate_no_scope_mixing([fresh_run, bad], required_scope="fresh_full_detail")
            with self.subTest(strict_summary=bad), self.assertRaises(ValueError):
                bench.summarize_scope_metrics([fresh_run, bad], require_fresh_full_detail=True)

        # Non-strict summarize_scope_metrics partitions unqualified separately from fresh_full_detail
        unqual = {**fresh_run, "cached": None, "frame_scope": "unqualified"}
        summary = bench.summarize_scope_metrics([fresh_run, unqual], require_fresh_full_detail=False)
        self.assertTrue(summary["contaminated"])
        self.assertEqual(summary["fresh_full_detail_count"], 1)
        self.assertEqual(summary["unqualified_count"], 1)
        self.assertEqual(summary["buckets"]["fresh_full_detail"]["run_count"], 1)
        self.assertEqual(summary["buckets"]["unqualified"]["run_count"], 1)

    def test_pure_decode_vs_e2e_wall_output_tok_s_separation(self):
        bench = self.bench
        # Pipe prefill_and_generate with deliberate 200 ms TTFT and 1000 ms committed turn (4 tokens, 40 ms decode)
        client = object.__new__(bench.EnginePipeClient)
        client.has_g2 = True
        replies = ["@@OK", "@@FED 64 100 180.0", "@@TOK 100", "@@TOK 101", "@@TOK 102", "@@TOK 103", "@@DONE 4 40.0"]
        # image_start = 1.000; fed_at = 1.180; t_gen0 = 1.185; first_tok_at = 1.200 (200 ms); done_at = 2.000 (1000 ms)
        clock = [1.050, 1.180, 1.185, 1.200, 2.000]
        with patch.object(client, "_write_all"), patch.object(
            client, "_readline_str", side_effect=replies
        ), patch.object(bench.time, "perf_counter", side_effect=clock):
            turn = client.prefill_and_generate([1, 2, 3], image_start=1.000)

        self.assertEqual(turn["arrival_to_first_token_ms"], 200.0)
        self.assertEqual(turn["arrival_to_done_ms"], 1000.0)
        self.assertEqual(turn["turn_wall_ms"], 1000.0)
        self.assertEqual(turn["pure_decode_tok_s"], 100.0)       # 4 tokens / 0.040 s
        self.assertEqual(turn["e2e_wall_output_tok_s"], 4.0)     # 4 tokens / 1.000 s
        fps = bench.compute_scope_fps(
            {
                "arrival_to_fed_ms": turn["arrival_to_fed_ms"],
                "arrival_to_first_token_ms": turn["arrival_to_first_token_ms"],
                "arrival_to_done_ms": turn["arrival_to_done_ms"],
            }
        )
        self.assertEqual(fps["ttft_fps"], 5.0)
        self.assertEqual(fps["committed_turn_fps"], 1.0)

        # HTTP mode: without server decode_ms -> pure_decode_tok_s is None while e2e_wall_output_tok_s is exact;
        # with server decode_ms=4.0 ms (24 tokens, 18.5 ms wall) -> pure=6000.0 vs e2e=1297.3!
        with tempfile.TemporaryDirectory() as tmp:
            cases = bench.generate_test_suite(workdir=Path(tmp), cases=("minicpmo_448x448",))
            res_no_dec = bench.run_http_suite(
                "http://in-memory.invalid:8000", "HTTP-NoDec", cases,
                workdir=Path(tmp), http_post_fn=bench._make_in_memory_http_post(),
            )
            r_no = res_no_dec["runs"][0]
            self.assertIsNone(r_no["pure_decode_tok_s"])
            self.assertAlmostEqual(r_no["e2e_wall_output_tok_s"], round(24 / 0.0185, 2))

            res_with_dec = bench.run_http_suite(
                "http://in-memory.invalid:8000", "HTTP-WithDec", cases,
                workdir=Path(tmp), http_post_fn=bench._make_in_memory_http_post(expose_decode_ms=4.0),
            )
            r_yes = res_with_dec["runs"][0]
            self.assertEqual(r_yes["pure_decode_tok_s"], 6000.0)
            self.assertAlmostEqual(r_yes["e2e_wall_output_tok_s"], round(24 / 0.0185, 2))
            self.assertGreater(r_yes["pure_decode_tok_s"], r_yes["e2e_wall_output_tok_s"])


if __name__ == "__main__":
    unittest.main()
