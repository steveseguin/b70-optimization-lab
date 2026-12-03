#!/usr/bin/env python3
"""universal_server.py — Zero-dependency (Python 3 stdlib only!) OpenAI-compatible HTTP server
wrapping b70_engine --serve + tokhelper for llama / qwen2 / qwen3 / phi3 GGUF models on Intel Arc Pro B70."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


class TokHelper:
    """Wraps bin/tokhelper (exact llama.cpp GGUF vocabulary tokenizer)."""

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

    def encode(self, text: str) -> list[int]:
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


def format_chat_prompt(arch: str, messages: list[dict[str, Any]], model_name: str = "") -> tuple[str, list[str]]:
    """Clean, architecture-accurate chat prompt formatter (zero jinja2 dependency)."""
    low = f"{arch} {model_name}".lower()
    if arch == "phi3":
        parts = []
        for m in messages:
            role = m.get("role", "user")
            content = str(m.get("content") or "")
            parts.append(f"<|{role}|>{content}<|end|>")
        parts.append("<|assistant|>")
        return "".join(parts), ["<|end|>", "<|endoftext|>"]
    if arch == "gemma4":
        parts = ["<bos>"]
        sys_txt = ""
        for m in messages:
            role = m.get("role", "user")
            content = str(m.get("content") or "")
            if role == "system":
                sys_txt += content + "\n\n"
            elif role == "user":
                parts.append(f"<|turn>user\n{sys_txt}{content}<turn|>\n")
                sys_txt = ""
            elif role == "assistant":
                parts.append(f"<|turn>model\n{content}<turn|>\n")
        parts.append("<|turn>model\n")
        return "".join(parts), ["<turn|>", "<eos>"]
    if arch in ("qwen2", "qwen3", "qwen35") and "deepseek" not in low:
        parts = []
        for m in messages:
            role = m.get("role", "user")
            content = str(m.get("content") or "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return "".join(parts), ["<|im_end|>", "<|endoftext|>"]
    if "deepseek" in low:
        parts = []
        for m in messages:
            role = m.get("role", "user")
            content = str(m.get("content") or "")
            if role == "system":
                parts.append(content + "\n")
            elif role == "user":
                parts.append(f"<｜User｜>{content}")
            elif role == "assistant":
                parts.append(f"<｜Assistant｜>{content}<｜end▁of▁sentence｜>")
        parts.append("<｜Assistant｜>")
        return "".join(parts), ["<｜end▁of▁sentence｜>"]
    if "mistral" in low:
        parts = []
        sys_txt = ""
        for m in messages:
            role = m.get("role", "user")
            content = str(m.get("content") or "")
            if role == "system":
                sys_txt = f"[SYSTEM_PROMPT]{content}[/SYSTEM_PROMPT]"
            elif role == "user":
                parts.append(f"[INST]{content}[/INST]")
            elif role == "assistant":
                parts.append(f"{content}</s>")
        return sys_txt + "".join(parts), ["</s>"]
    # Default Llama-3 style
    parts = ["<|begin_of_text|>"]
    for m in messages:
        role = m.get("role", "user")
        content = str(m.get("content") or "")
        parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>")
    parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    return "".join(parts), ["<|eot_id|>", "<|end_of_text|>"]


class EngineWorker:
    def __init__(self, engine_bin: str, on_card: str | None, card: int, cards: str, gguf: str, ctx: int, kv: str):
        card_spec = cards.strip() if cards.strip() else str(card)
        card_list = [c.strip() for c in card_spec.split(",") if c.strip()]
        is_multi = len(card_list) > 1
        if on_card and Path(on_card).is_file():
            if is_multi:
                # on-card.sh sets ONEAPI_DEVICE_SELECTOR="level_zero:c0;level_zero:c1;...", exposing 0..k-1 inside
                local_cards = ",".join(str(i) for i in range(len(card_list)))
                cmd = [on_card, card_spec, engine_bin, "--model", gguf, "--cards", local_cards, "--ctx", str(ctx), "--kv", kv, "--serve"]
            else:
                # on-card.sh isolates ONEAPI_DEVICE_SELECTOR=level_zero:<card>, so device index inside is 0
                cmd = [on_card, card_spec, engine_bin, "--model", gguf, "--card", "0", "--ctx", str(ctx), "--kv", kv, "--serve"]
        else:
            if is_multi:
                cmd = [engine_bin, "--model", gguf, "--cards", card_spec, "--ctx", str(ctx), "--kv", kv, "--serve"]
            else:
                cmd = [engine_bin, "--model", gguf, "--card", card_spec, "--ctx", str(ctx), "--kv", kv, "--serve"]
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
                self.ready = True
                break

    def generate(self, prompt_ids: list[int], max_tokens: int, stop_ids: list[int], on_token) -> tuple[int, str]:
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
            saw_eos = False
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
                    saw_eos = True
                elif line.startswith("@@DONE"):
                    break
                elif line.startswith("@@ERR"):
                    raise RuntimeError(line)
            reason = "length" if not saw_eos and gen_n >= max_tokens else "stop"
            return gen_n, reason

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
    ap = argparse.ArgumentParser(description="Pure-stdlib OpenAI server for b70_engine")
    ap.add_argument("--engine-bin", required=True)
    ap.add_argument("--tokhelper", required=True)
    ap.add_argument("--on-card", default="")
    ap.add_argument("--model", required=True, help="Path to GGUF file")
    ap.add_argument("--model-name", default="b70-model")
    ap.add_argument("--card", type=int, default=0)
    ap.add_argument("--cards", default="", help="Comma-separated card indices for Tensor Parallelism (e.g. 4,5)")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--kv", choices=("f16", "q8"), default="f16")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    args = ap.parse_args()

    tok = TokHelper(args.tokhelper, args.model)
    eng = EngineWorker(args.engine_bin, args.on_card or None, args.card, args.cards, args.model, args.ctx, args.kv)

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
            if self.path != "/v1/chat/completions":
                self._json(404, {"error": {"message": "Unsupported endpoint"}})
                return
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            messages = req.get("messages") or []
            max_tokens = int(req.get("max_tokens") or 512)
            stream = bool(req.get("stream", False))

            prompt_text, stop_strs = format_chat_prompt(eng.arch, messages, args.model_name)
            prompt_ids = tok.encode(prompt_text)
            stop_ids = [eng.eos_id] if eng.eos_id >= 0 else []
            for ss in stop_strs:
                enc = tok.encode(ss)
                if len(enc) == 1 and enc[0] not in stop_ids:
                    stop_ids.append(enc[0])

            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                buf = bytearray()

                def on_tok(tid: int) -> None:
                    buf.extend(tok.piece_bytes(tid))
                    try:
                        txt = buf.decode("utf-8")
                        buf.clear()
                    except UnicodeDecodeError:
                        return
                    ev = {
                        "id": cid, "object": "chat.completion.chunk", "created": created,
                        "model": args.model_name,
                        "choices": [{"index": 0, "delta": {"content": txt}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                _, reason = eng.generate(prompt_ids, max_tokens, stop_ids, on_tok)
                if buf:
                    txt = buf.decode("utf-8", errors="replace")
                    ev = {
                        "id": cid, "object": "chat.completion.chunk", "created": created,
                        "model": args.model_name,
                        "choices": [{"index": 0, "delta": {"content": txt}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                end_ev = {
                    "id": cid, "object": "chat.completion.chunk", "created": created,
                    "model": args.model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": reason}],
                }
                self.wfile.write(f"data: {json.dumps(end_ev)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
            else:
                out_bytes = bytearray()
                gen_n, reason = eng.generate(prompt_ids, max_tokens, stop_ids, lambda tid: out_bytes.extend(tok.piece_bytes(tid)))
                text = out_bytes.decode("utf-8", errors="replace")
                self._json(200, {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": args.model_name,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": reason,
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
    print(f"[universal_server] Ready: {args.model_name} ({eng.arch}, kv={eng.kv}) on http://{args.host}:{args.port}", file=sys.stderr, flush=True)
    try:
        srv.serve_forever(poll_interval=0.5)
    finally:
        srv.server_close()
        eng.close()
        tok.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
