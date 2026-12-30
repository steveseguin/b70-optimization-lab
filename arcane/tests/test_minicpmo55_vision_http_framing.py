#!/usr/bin/env python3
"""Wave CK (W75M5G-A) Track 1: MiniCPM-o 5.5 HTTP framing, Balanced FP16 KV default, and max_slice_nums tests.

Pure stdlib unittest, strictly offline (zero GPU, zero model files, zero journalctl).
"""
from __future__ import annotations

import base64
from collections import deque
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


if __name__ == "__main__":
    unittest.main()
