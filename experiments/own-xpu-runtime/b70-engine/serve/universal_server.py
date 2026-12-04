#!/usr/bin/env python3
"""universal_server.py — Zero-dependency (Python 3 stdlib only!) OpenAI-compatible HTTP server
wrapping b70_engine --serve (with native built-in GGUF BPE tokenizer — zero llama.cpp/tokhelper required!)
for qwen4exp / qwen35 / qwen35moe / gemma4 / llama / qwen2 / qwen3 / phi3 GGUF models on Intel Arc Pro B70."""
from __future__ import annotations

import argparse
import codecs
import json
import signal
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


class Utf8StreamDecoder:
    """Incremental UTF-8 byte-stream decoder (cleanly buffers split multi-byte chars across tokens)."""

    def __init__(self) -> None:
        self._dec = codecs.getincrementaldecoder("utf-8")("replace")

    def push(self, raw: bytes) -> str:
        if not raw:
            return ""
        return self._dec.decode(raw, final=False)

    def flush(self) -> str:
        return self._dec.decode(b"", final=True)


class ThinkStreamSplitter:
    """Splits streaming assistant output around </think> into (reasoning_content, content) deltas."""

    def __init__(self, in_think: bool) -> None:
        self.in_think = in_think
        self._buf = ""
        self._end_tag = "</think>"

    def push(self, chunk: str) -> tuple[str, str]:
        if not chunk:
            return "", ""
        if not self.in_think:
            return "", chunk
        self._buf += chunk
        idx = self._buf.find(self._end_tag)
        if idx != -1:
            rc = self._buf[:idx]
            rest = self._buf[idx + len(self._end_tag):].lstrip("\n")
            self._buf = ""
            self.in_think = False
            return rc, rest
        # Keep up to len("</think>") - 1 trailing chars in case the tag spans two tokens
        keep = len(self._end_tag) - 1
        if len(self._buf) > keep:
            emit = self._buf[:-keep]
            self._buf = self._buf[-keep:]
            return emit, ""
        return "", ""

    def flush(self) -> tuple[str, str]:
        if not self._buf:
            return "", ""
        rem = self._buf
        self._buf = ""
        return (rem, "") if self.in_think else ("", rem)


class TokHelper:
    """Optional legacy tokenizer subprocess wrapper (only used when explicitly requested)."""

    def __init__(self, tok_bin: str, gguf_path: str):
        self.p = subprocess.Popen(
            [tok_bin, gguf_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self.lock = threading.Lock()
        assert self.p.stdin and self.p.stdout
        self.p.stdin.write(b"V\n")
        self.p.stdin.flush()
        hdr = self.p.stdout.readline().split()
        if not hdr or hdr[0] not in (b"N", b"V"):
            raise RuntimeError(f"tokhelper failed to initialize vocabulary (got {hdr!r})")
        n = int(hdr[1])
        self.pieces = [bytes.fromhex(self.p.stdout.readline().strip().decode()) for _ in range(n)]

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        del parse_special
        raw = text.encode("utf-8")
        with self.lock:
            assert self.p.stdin and self.p.stdout
            self.p.stdin.write(b"T " + raw.hex().encode() + b"\n")
            self.p.stdin.flush()
            r = self.p.stdout.readline().split()
        if not r or r[0] != b"I":
            raise RuntimeError("tokhelper encode failed")
        return [int(x) for x in r[1:]]

    def piece_bytes(self, tid: int) -> bytes:
        return self.pieces[tid] if 0 <= tid < len(self.pieces) else b""

    def close(self) -> None:
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(timeout=3)
            except Exception:
                self.p.kill()


class NativeEngineTokenizer:
    """Zero-dependency tokenizer backed directly by b70_engine --serve (V / E / E0 commands)."""

    def __init__(self, worker: "EngineWorker"):
        self.worker = worker
        self.pieces: list[bytes] = worker.load_vocab_pieces()

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        if not text:
            return []
        return self.worker.encode_text(text, parse_special=parse_special)

    def piece_bytes(self, tid: int) -> bytes:
        return self.pieces[tid] if 0 <= tid < len(self.pieces) else b""

    def close(self) -> None:
        pass


def _resolve_thinking(arch: str, req: dict[str, Any], model_name: str) -> bool:
    """Determine whether Qwen4/Qwen3.5 thinking mode should be active for this request."""
    if arch not in ("qwen4exp", "qwen35", "qwen35moe"):
        return False
    ctk = req.get("chat_template_kwargs")
    if isinstance(ctk, dict) and "enable_thinking" in ctk:
        return bool(ctk["enable_thinking"])
    if "enable_thinking" in req:
        return bool(req["enable_thinking"])
    effort = str(req.get("reasoning_effort") or "").strip().lower()
    if effort in ("none", "off", "disabled", "false", "0"):
        return False
    if effort in ("low", "medium", "high", "on", "true", "1"):
        return True
    req_model = str(req.get("model") or model_name).lower()
    if req_model.endswith("-chat"):
        return False
    return False


def format_chat_segments(
    arch: str,
    messages: list[dict[str, Any]],
    model_name: str = "",
    enable_thinking: bool = False,
) -> tuple[list[tuple[str, bool]], list[str], bool]:
    """Build architecture-accurate (segment_text, allow_special) pairs + stop strings + started_in_think.

    Keeping structural markers (allow_special=True) separate from message bodies (allow_special=False)
    prevents prompt injection via control tokens inside user content.
    """
    low = f"{arch} {model_name}".lower()
    segs: list[tuple[str, bool]] = []

    def _msg_text(m: dict[str, Any]) -> str:
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for item in c:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
            return "".join(parts)
        return str(c or "")

    if arch == "phi3":
        for m in messages:
            role = str(m.get("role") or "user")
            segs.append((f"<|{role}|>", True))
            segs.append((_msg_text(m), False))
            segs.append(("<|end|>", True))
        segs.append(("<|assistant|>", True))
        return segs, ["<|end|>", "<|endoftext|>"], False

    if arch == "gemma4":
        segs.append(("<bos>", True))
        sys_txt = ""
        for m in messages:
            role = str(m.get("role") or "user")
            content = _msg_text(m)
            if role in ("system", "developer"):
                sys_txt += content + "\n\n"
            elif role == "user":
                segs.append(("<|turn>", True))
                segs.append((f"user\n{sys_txt}{content}", False))
                segs.append(("<turn|>", True))
                segs.append(("\n", False))
                sys_txt = ""
            elif role == "assistant":
                segs.append(("<|turn>", True))
                segs.append((f"model\n{content}", False))
                segs.append(("<turn|>", True))
                segs.append(("\n", False))
        segs.append(("<|turn>", True))
        segs.append(("model\n", False))
        return segs, ["<turn|>", "<eos>"], False

    if arch in ("qwen2", "qwen3", "qwen3moe", "qwen35", "qwen35moe", "qwen4exp") and "deepseek" not in low:
        for m in messages:
            role = str(m.get("role") or "user")
            if role == "developer":
                role = "system"
            content = _msg_text(m)
            segs.append(("<|im_start|>", True))
            segs.append((f"{role}\n", False))
            segs.append((content, False))
            segs.append(("<|im_end|>", True))
            segs.append(("\n", False))
        segs.append(("<|im_start|>", True))
        segs.append(("assistant\n", False))
        started_in_think = False
        if arch in ("qwen4exp", "qwen35", "qwen35moe"):
            if enable_thinking:
                segs.append(("<think>", True))
                segs.append(("\n", False))
                started_in_think = True
            else:
                segs.append(("<think>", True))
                segs.append(("\n\n", False))
                segs.append(("</think>", True))
                segs.append(("\n\n", False))
        return segs, ["<|im_end|>", "<|endoftext|>"], started_in_think

    if "deepseek" in low:
        for m in messages:
            role = str(m.get("role") or "user")
            content = _msg_text(m)
            if role in ("system", "developer"):
                segs.append((content + "\n", False))
            elif role == "user":
                segs.append(("<｜User｜>", True))
                segs.append((content, False))
            elif role == "assistant":
                segs.append(("<｜Assistant｜>", True))
                segs.append((content, False))
                segs.append(("<｜end▁of▁sentence｜>", True))
        segs.append(("<｜Assistant｜>", True))
        return segs, ["<｜end▁of▁sentence｜>"], False

    if "mistral" in low:
        sys_txt = ""
        for m in messages:
            role = str(m.get("role") or "user")
            content = _msg_text(m)
            if role in ("system", "developer"):
                sys_txt = f"[SYSTEM_PROMPT]{content}[/SYSTEM_PROMPT]"
            elif role == "user":
                if sys_txt:
                    segs.append((sys_txt, True))
                    sys_txt = ""
                segs.append(("[INST]", True))
                segs.append((content, False))
                segs.append(("[/INST]", True))
            elif role == "assistant":
                segs.append((content, False))
                segs.append(("</s>", True))
        return segs, ["</s>"], False

    # Default Llama-3 style
    segs.append(("<|begin_of_text|>", True))
    for m in messages:
        role = str(m.get("role") or "user")
        content = _msg_text(m)
        segs.append(("<|start_header_id|>", True))
        segs.append((role, False))
        segs.append(("<|end_header_id|>", True))
        segs.append((f"\n\n{content}", False))
        segs.append(("<|eot_id|>", True))
    segs.append(("<|start_header_id|>", True))
    segs.append(("assistant", False))
    segs.append(("<|end_header_id|>", True))
    segs.append(("\n\n", False))
    return segs, ["<|eot_id|>", "<|end_of_text|>"], False


def format_chat_prompt(
    arch: str,
    messages: list[dict[str, Any]],
    model_name: str = "",
    enable_thinking: bool = False,
) -> tuple[str, list[str]]:
    """Clean, architecture-accurate flat chat prompt formatter (zero jinja2 dependency)."""
    segs, stops, _ = format_chat_segments(arch, messages, model_name, enable_thinking=enable_thinking)
    return "".join(t for t, _ in segs), stops


def encode_chat_segments(tok: Any, segs: list[tuple[str, bool]]) -> list[int]:
    ids: list[int] = []
    for text, allow_special in segs:
        if text:
            ids.extend(tok.encode(text, parse_special=allow_special))
    return ids


class EngineWorker:
    def __init__(
        self,
        engine_bin: str,
        on_card: str | None,
        card: int,
        cards: str,
        gguf: str,
        ctx: int,
        kv: str,
        mtp: int = -1,
        slots: int = 1,
        ple: str = "",
    ):
        card_spec = cards.strip() if cards.strip() else str(card)
        card_list = [c.strip() for c in card_spec.split(",") if c.strip()]
        is_multi = len(card_list) > 1
        extra: list[str] = []
        if ple:
            extra.extend(["--ple", ple])
        if mtp >= 0:
            extra.extend(["--mtp", str(mtp)])
        if slots > 1:
            extra.extend(["--slots", str(slots)])

        if on_card and Path(on_card).is_file():
            if is_multi:
                # on-card.sh sets ONEAPI_DEVICE_SELECTOR="level_zero:c0;level_zero:c1;...", exposing 0..k-1 inside
                local_cards = ",".join(str(i) for i in range(len(card_list)))
                cmd = [on_card, card_spec, engine_bin, "--model", gguf, "--cards", local_cards, "--ctx", str(ctx), "--kv", kv, *extra, "--serve"]
            else:
                # on-card.sh isolates ONEAPI_DEVICE_SELECTOR=level_zero:<card>, so device index inside is 0
                cmd = [on_card, card_spec, engine_bin, "--model", gguf, "--card", "0", "--ctx", str(ctx), "--kv", kv, *extra, "--serve"]
        else:
            if is_multi:
                cmd = [engine_bin, "--model", gguf, "--cards", card_spec, "--ctx", str(ctx), "--kv", kv, *extra, "--serve"]
            else:
                cmd = [engine_bin, "--model", gguf, "--card", card_spec, "--ctx", str(ctx), "--kv", kv, *extra, "--serve"]

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        self.lock = threading.Lock()
        self.arch = "llama"
        self.ctx = ctx
        self.kv = kv
        self.eos_id = -1
        self.mtp = max(0, mtp)
        self.slots = max(1, slots)
        self.has_native_tok = False
        self.ready = False
        assert self.proc.stdout
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"b70_engine exited before @@READY (rc={self.proc.poll()})")
            line = line.strip()
            if line.startswith("@@READY"):
                for tok in line.split()[1:]:
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        if k == "arch":
                            self.arch = v
                        elif k == "ctx":
                            self.ctx = int(v)
                        elif k == "kv":
                            self.kv = v
                        elif k == "eos":
                            self.eos_id = int(v)
                        elif k == "mtp":
                            self.mtp = int(v)
                        elif k == "slots":
                            self.slots = int(v)
                        elif k == "tok":
                            self.has_native_tok = (v == "1")
                self.ready = True
                break

    def load_vocab_pieces(self) -> list[bytes]:
        assert self.proc.stdin and self.proc.stdout
        with self.lock:
            self.proc.stdin.write("V\n")
            self.proc.stdin.flush()
            hdr = self.proc.stdout.readline().strip().split()
            if not hdr or hdr[0] != "@@VOCAB":
                raise RuntimeError(f"b70_engine native vocab dump failed: {hdr!r}")
            n = int(hdr[1])
            return [bytes.fromhex(self.proc.stdout.readline().strip()) for _ in range(n)]

    def encode_text(self, text: str, parse_special: bool = True) -> list[int]:
        assert self.proc.stdin and self.proc.stdout
        hx = text.encode("utf-8").hex()
        cmd = "E" if parse_special else "E0"
        with self.lock:
            self.proc.stdin.write(f"{cmd} {hx}\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline().strip()
            if not line.startswith("@@IDS"):
                raise RuntimeError(f"b70_engine native encode failed: {line!r}")
            parts = line.split()[1:]
            return [int(x) for x in parts]

    def wide_step(self, slot_pos_toks: list[tuple[int, int, int]]) -> list[int]:
        assert self.proc.stdin and self.proc.stdout
        if not slot_pos_toks:
            return []
        tup_s = " ".join(f"{s}:{p}:{t}" for s, p, t in slot_pos_toks)
        with self.lock:
            self.proc.stdin.write(f"W {len(slot_pos_toks)} {tup_s}\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline().strip()
            if not line.startswith("@@WTOK"):
                raise RuntimeError(f"Unexpected wide-batch reply: {line!r}")
            parts = line.split()[1:]
            # Last field is elapsed ms
            return [int(x) for x in parts[: len(slot_pos_toks)]]

    def generate(self, prompt_ids: list[int], max_tokens: int, stop_ids: list[int], on_token):
        assert self.proc.stdin and self.proc.stdout
        with self.lock:
            self.proc.stdin.write("R\n")
            self.proc.stdin.flush()
            self.proc.stdout.readline()  # @@OK

            self.proc.stdin.write("F " + " ".join(str(t) for t in prompt_ids) + "\n")
            self.proc.stdin.flush()
            fed = self.proc.stdout.readline().strip()
            if not fed.startswith("@@FED"):
                raise RuntimeError(f"Unexpected prefill reply: {fed}")

            stop_s = " ".join(str(s) for s in stop_ids)
            self.proc.stdin.write(f"G {max_tokens}" + (f" {stop_s}" if stop_s else "") + "\n")
            self.proc.stdin.flush()
            gen_n = 0
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("Engine terminated during generation")
                line = line.strip()
                if line.startswith("@@TOK "):
                    tid = int(line.split()[1])
                    gen_n += 1
                    on_token(tid)
                elif line.startswith("@@EOS"):
                    continue
                elif line.startswith("@@DONE"):
                    break
                elif line.startswith("@@ERR"):
                    raise RuntimeError(line)
            return gen_n

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin
                self.proc.stdin.write("Q\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3)
                except Exception:
                    self.proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser(description="Pure-stdlib OpenAI server for b70_engine (native GGUF tokenizer)")
    ap.add_argument("--engine-bin", required=True)
    ap.add_argument("--tokhelper", default="", help="Optional legacy tokhelper path; omit or pass 'native' for built-in GGUF tokenizer")
    ap.add_argument("--on-card", default="")
    ap.add_argument("--model", required=True, help="Path to GGUF file")
    ap.add_argument("--ple", default="", help="Optional secondary shard / PLE GGUF path")
    ap.add_argument("--model-name", default="b70-model")
    ap.add_argument("--card", type=int, default=0)
    ap.add_argument("--cards", default="", help="Comma-separated card indices for Tensor Parallelism (e.g. 4,5)")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--kv", choices=("f16", "q8"), default="f16")
    ap.add_argument("--mtp", type=int, default=-1, help="MTP speculative draft depth 0..3 (-1 = auto)")
    ap.add_argument("--slots", type=int, default=1, help="Wide-batch slot count 1..32")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    args = ap.parse_args()

    eng = EngineWorker(
        args.engine_bin,
        args.on_card or None,
        args.card,
        args.cards,
        args.model,
        args.ctx,
        args.kv,
        mtp=args.mtp,
        slots=args.slots,
        ple=args.ple,
    )

    tok_mode = "native"
    tok: Any = None
    want_legacy = bool(args.tokhelper and args.tokhelper.lower() != "native" and Path(args.tokhelper).is_file())
    if eng.has_native_tok and (not want_legacy or eng.arch == "qwen4exp"):
        tok = NativeEngineTokenizer(eng)
    elif want_legacy:
        try:
            tok = TokHelper(args.tokhelper, args.model)
            tok_mode = "tokhelper"
        except Exception as exc:
            if eng.has_native_tok:
                print(f"[universal_server] tokhelper failed ({exc}); using native b70_engine GGUF tokenizer", file=sys.stderr, flush=True)
                tok = NativeEngineTokenizer(eng)
            else:
                eng.close()
                raise
    elif eng.has_native_tok:
        tok = NativeEngineTokenizer(eng)
    else:
        eng.close()
        raise RuntimeError("Neither native b70_engine tokenizer nor --tokhelper is available")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, code: int, obj: Any) -> None:
            raw = (json.dumps(obj) + "\n").encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._json(200, {
                    "status": "ready" if eng.ready else "loading",
                    "model": args.model_name,
                    "arch": eng.arch,
                    "kv": eng.kv,
                    "max_context": eng.ctx,
                    "card": args.card,
                    "cards": args.cards or str(args.card),
                    "mtp": eng.mtp,
                    "slots": eng.slots,
                    "tokenizer": tok_mode,
                })
                return
            if self.path == "/v1/models":
                self._json(200, {
                    "object": "list",
                    "data": [{
                        "id": args.model_name,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": f"b70_engine:{eng.arch}",
                    }],
                })
                return
            self._json(404, {"error": {"message": "Not found"}})

        def do_POST(self) -> None:
            if self.path not in ("/v1/chat/completions", "/v1/completions"):
                self._json(404, {"error": {"message": "Unsupported endpoint"}})
                return
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            max_tokens = int(req.get("max_tokens") or 512)
            stream = bool(req.get("stream", False))

            is_chat = (self.path == "/v1/chat/completions")
            started_in_think = False
            if is_chat:
                messages = req.get("messages") or []
                enable_thinking = _resolve_thinking(eng.arch, req, args.model_name)
                segs, stop_strs, started_in_think = format_chat_segments(
                    eng.arch, messages, args.model_name, enable_thinking=enable_thinking
                )
                prompt_ids = encode_chat_segments(tok, segs)
            else:
                prompt_str = str(req.get("prompt") or "")
                prompt_ids = tok.encode(prompt_str, parse_special=True)
                stop_strs = ["<|im_end|>", "<|endoftext|>"] if eng.arch.startswith("qwen") else []

            stop_ids = [eng.eos_id] if eng.eos_id >= 0 else []
            for ss in stop_strs:
                enc = tok.encode(ss, parse_special=True)
                if len(enc) == 1 and enc[0] not in stop_ids:
                    stop_ids.append(enc[0])

            cid = f"{'chatcmpl' if is_chat else 'cmpl'}-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                utf8_dec = Utf8StreamDecoder()
                think_split = ThinkStreamSplitter(started_in_think)

                def _emit(rc: str, txt: str) -> None:
                    delta: dict[str, Any] = {}
                    if rc:
                        delta["reasoning_content"] = rc
                    if txt:
                        delta["content"] = txt
                    if not delta:
                        return
                    if is_chat:
                        ev = {
                            "id": cid, "object": "chat.completion.chunk", "created": created,
                            "model": args.model_name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                    else:
                        ev = {
                            "id": cid, "object": "text_completion", "created": created,
                            "model": args.model_name,
                            "choices": [{"index": 0, "text": txt or rc, "finish_reason": None}],
                        }
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                def on_tok(tid: int) -> None:
                    piece = utf8_dec.push(tok.piece_bytes(tid))
                    if not piece:
                        return
                    rc, txt = think_split.push(piece)
                    _emit(rc, txt)

                eng.generate(prompt_ids, max_tokens, stop_ids, on_tok)
                tail = utf8_dec.flush()
                if tail:
                    rc, txt = think_split.push(tail)
                    _emit(rc, txt)
                rc, txt = think_split.flush()
                _emit(rc, txt)
                if is_chat:
                    end_ev = {
                        "id": cid, "object": "chat.completion.chunk", "created": created,
                        "model": args.model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                else:
                    end_ev = {
                        "id": cid, "object": "text_completion", "created": created,
                        "model": args.model_name,
                        "choices": [{"index": 0, "text": "", "finish_reason": "stop"}],
                    }
                self.wfile.write(f"data: {json.dumps(end_ev)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
            else:
                out_bytes = bytearray()
                gen_n = eng.generate(prompt_ids, max_tokens, stop_ids, lambda tid: out_bytes.extend(tok.piece_bytes(tid)))
                full_text = out_bytes.decode("utf-8", errors="replace")
                if is_chat:
                    msg: dict[str, Any] = {"role": "assistant", "content": full_text}
                    if started_in_think:
                        idx = full_text.find("</think>")
                        if idx != -1:
                            msg["reasoning_content"] = full_text[:idx]
                            msg["content"] = full_text[idx + len("</think>"):].lstrip("\n")
                        else:
                            msg["reasoning_content"] = full_text
                            msg["content"] = ""
                    self._json(200, {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": args.model_name,
                        "choices": [{
                            "index": 0,
                            "message": msg,
                            "finish_reason": "stop",
                        }],
                        "usage": {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": gen_n,
                            "total_tokens": len(prompt_ids) + gen_n,
                        },
                    })
                else:
                    self._json(200, {
                        "id": cid,
                        "object": "text_completion",
                        "created": created,
                        "model": args.model_name,
                        "choices": [{
                            "index": 0,
                            "text": full_text,
                            "finish_reason": "stop",
                        }],
                        "usage": {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": gen_n,
                            "total_tokens": len(prompt_ids) + gen_n,
                        },
                    })

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True

    def _sig(*_a):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    print(
        f"[universal_server] Ready: {args.model_name} "
        f"({eng.arch}, kv={eng.kv}, mtp={eng.mtp}, slots={eng.slots}, tok={tok_mode}) "
        f"on http://{args.host}:{args.port}",
        file=sys.stderr,
        flush=True,
    )
    try:
        srv.serve_forever(poll_interval=0.5)
    finally:
        srv.server_close()
        eng.close()
        tok.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
