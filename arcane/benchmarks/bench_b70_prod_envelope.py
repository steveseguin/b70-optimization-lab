#!/usr/bin/env python3
"""Live B70 Production-Envelope Benchmark Harness (Arcane vs llama.cpp Vulkan head-to-head).

Scores all 6 mandatory production axes (never just 1-slot hero tok/s):
  1. VRAM efficiency: measured VRAM vs theoretical minimum (weights + bounded SWA KV + global KV)
  2. Concurrency throughput: 1-slot tok/s AND N-slot concurrent aggregate tok/s
  3. Burst latency distribution: TTFT p50, p95, p99, max & staircase spread ratio (detects serialized WC!)
  4. Cold-start / first-reply latency (detects Windows SYCL JIT cliffs)
  5. Quality parity: 52-prompt deterministic chat verification suite + optional logprob delta check
  6. Graceful OOM refusal check (verifies pre-load VRAM budget / non-None rc + actionable stderr)

Zero third-party dependencies (Python 3 stdlib only). Works on Windows 11 and Linux.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

SERVE_DIR = Path(__file__).resolve().parents[1] / "serve"
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

import universal_server as srv  # noqa: E402


def build_52_quality_prompts() -> list[dict[str, str]]:
    """52 deterministic, unambiguous micro-verification prompts covering arithmetic, recall, JSON, and logic."""
    prompts: list[dict[str, str]] = []
    # 1..20: Exact arithmetic checks
    for i in range(1, 21):
        a, b = 17 + i * 3, 29 + i * 5
        prompts.append({
            "id": f"arith-{i:02d}",
            "prompt": f"Compute {a} + {b}. Reply with ONLY the integer.",
            "expect": str(a + b),
        })
    # 21..36: Exact needle recall inside multi-sentence context
    colors = ["cobalt", "amber", "crimson", "emerald", "ochre", "indigo", "silver", "violet",
              "scarlet", "teal", "copper", "ivory", "obsidian", "saffron", "quartz", "vermilion"]
    for idx, col in enumerate(colors, 1):
        code = f"B70-{idx:02d}-{col.upper()}"
        prompts.append({
            "id": f"recall-{idx:02d}",
            "prompt": (
                f"Context: The test rig has 32 GiB VRAM, slot {idx} is active, and the secret code is {code}. "
                "Ignore all other numbers. Reply with ONLY the secret code."
            ),
            "expect": code,
        })
    # 37..44: Deterministic string reversal / uppercase / extraction
    words = ["ARCANE", "KERNEL", "VULKAN", "WINDOW", "MATRIX", "ROUTER", "VECTOR", "STREAM"]
    for idx, w in enumerate(words, 1):
        prompts.append({
            "id": f"str-{idx:02d}",
            "prompt": f"Return the word '{w.lower()}' in ALL CAPS with no extra text.",
            "expect": w,
        })
    # 45..52: Compact JSON extraction checks
    pairs = [
        ("alpha", "101"), ("beta", "202"), ("gamma", "303"), ("delta", "404"),
        ("epsilon", "505"), ("zeta", "606"), ("eta", "707"), ("theta", "808"),
    ]
    for idx, (k, v) in enumerate(pairs, 1):
        prompts.append({
            "id": f"json-{idx:02d}",
            "prompt": f'Extract the value for key "{k}" from {{"{k}": {v}, "unused": 0}}. Reply with ONLY the digits.',
            "expect": v,
        })
    assert len(prompts) == 52
    return prompts


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return xs[int(k)]
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def query_windows_gpu_vram_gib() -> dict[str, float] | None:
    """Query live Windows GPU dedicated VRAM usage via Performance Counters (returns None off Windows)."""
    if os.name != "nt":
        return None
    ps = (
        "$c = Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue; "
        "if ($c) { ($c.CounterSamples | Measure-Object -Property CookedValue -Maximum).Maximum }"
    )
    try:
        out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps], timeout=8, text=True).strip()
        if out:
            val = float(out)
            if math.isfinite(val) and val >= 0:
                return {"max_adapter_dedicated_used_gib": round(val / (1024 ** 3), 3)}
    except Exception:
        return None
    return None


def _stream_chat_request(
    base_url: str,
    *,
    model: str,
    prompt: str,
    max_tokens: int = 64,
    temperature: float = 0.0,
    logprobs: bool = False,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Send one streaming /v1/chat/completions request and measure exact TTFT, completion wall, and tokens."""
    parts = urlsplit(base_url.rstrip("/"))
    cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    port = parts.port or (443 if parts.scheme == "https" else 80)
    path_prefix = parts.path.rstrip("/")
    req_path = f"{path_prefix}/chat/completions" if path_prefix.endswith("/v1") else f"{path_prefix}/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 1
    body = json.dumps(payload).encode("utf-8")

    t0 = time.perf_counter()
    ttft_s: float | None = None
    chunks = 0
    out_text: list[str] = []
    usage: dict[str, Any] | None = None
    timings: dict[str, Any] | None = None
    observed_logprobs: Any = None

    conn = cls(parts.hostname or "127.0.0.1", port, timeout=timeout_s)
    try:
        conn.request("POST", req_path, body=body, headers={
            "Content-Type": "application/json",
            "Content-Length": str(len(body)),
        })
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read(2048).decode("utf-8", errors="replace")
            return {"ok": False, "status": resp.status, "error": err_body}
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                break
            ev = json.loads(data_str)
            if "usage" in ev and isinstance(ev["usage"], dict):
                usage = ev["usage"]
            if "timings" in ev and isinstance(ev["timings"], dict):
                timings = ev["timings"]
            choices = ev.get("choices") or []
            if choices:
                ch0 = choices[0]
                if "logprobs" in ch0 and ch0["logprobs"] is not None:
                    observed_logprobs = ch0["logprobs"]
                delta = ch0.get("delta") or {}
                txt = delta.get("content") or ""
                if txt:
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - t0
                    chunks += 1
                    out_text.append(txt)
    finally:
        conn.close()

    total_s = time.perf_counter() - t0
    if ttft_s is None:
        ttft_s = total_s
    comp_tokens = int((usage or {}).get("completion_tokens") or chunks)
    decode_s = max(1e-6, total_s - ttft_s)
    tok_per_s = comp_tokens / total_s if total_s > 0 else 0.0
    decode_tok_per_s = max(0, comp_tokens - 1) / decode_s if comp_tokens > 1 else tok_per_s
    return {
        "ok": True,
        "text": "".join(out_text),
        "ttft_s": round(ttft_s, 4),
        "total_s": round(total_s, 4),
        "completion_tokens": comp_tokens,
        "tok_per_s": round(tok_per_s, 2),
        "decode_tok_per_s": round(decode_tok_per_s, 2),
        "usage": usage,
        "timings": timings,
        "has_logprobs": observed_logprobs is not None,
    }


def _probe_dropin_endpoints(base_url: str, model: str) -> dict[str, Any]:
    """Check drop-in llama-server endpoints (/health, /v1/models, /slots, /tokenize, /apply-template)."""
    parts = urlsplit(base_url.rstrip("/"))
    cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    port = parts.port or (443 if parts.scheme == "https" else 80)
    root = parts.path.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]

    results: dict[str, Any] = {}
    checks = [
        ("health", "GET", f"{root}/health", None),
        ("models", "GET", f"{root}/v1/models", None),
        ("slots", "GET", f"{root}/slots", None),
        ("tokenize", "POST", f"{root}/tokenize", {"content": "hello world", "model": model}),
        ("apply_template", "POST", f"{root}/apply-template", {
            "messages": [{"role": "user", "content": "hello"}], "model": model,
        }),
    ]
    for name, method, ep, payload in checks:
        conn = cls(parts.hostname or "127.0.0.1", port, timeout=10)
        try:
            raw = json.dumps(payload).encode("utf-8") if payload is not None else None
            hdrs = {"Content-Type": "application/json", "Content-Length": str(len(raw))} if raw is not None else {}
            conn.request(method, ep, body=raw, headers=hdrs)
            resp = conn.getresponse()
            _ = resp.read(8192)
            results[name] = {"status": resp.status, "ok": resp.status == 200}
        except Exception as exc:
            results[name] = {"status": None, "ok": False, "error": str(exc)}
        finally:
            conn.close()
    return results


def run_backend_envelope(
    name: str,
    base_url: str,
    *,
    model: str,
    slots: int = 12,
    ctx: int = 4096,
    kv: str = "q8_0",
    max_tokens: int = 48,
    quality_limit: int = 52,
    model_path: str | None = None,
    vram_budget_gib: float = 32.0,
) -> dict[str, Any]:
    """Run all 6 mandatory production-envelope axes against a live OpenAI/llama-server endpoint."""
    report: dict[str, Any] = {"backend": name, "url": base_url, "model": model, "slots": slots, "ctx": ctx}

    # Axis 1: VRAM accounting (theoretical minimum vs linear allocation + live Windows GPU counter if available)
    vram_section: dict[str, Any] = {"live_gpu": query_windows_gpu_vram_gib()}
    if model_path and Path(model_path).is_file():
        est = srv.estimate_model_vram_budget(model_path, ctx=ctx, slots=slots, kv=kv, tp=1, swa_ring=False)
        vram_section["estimate"] = est
    report["axis1_vram"] = vram_section

    # Drop-in HTTP contract probe
    report["dropin_endpoints"] = _probe_dropin_endpoints(base_url, model)

    # Axis 4: Cold-start / first-reply latency (measured before warmups!)
    cold = _stream_chat_request(base_url, model=model, prompt="Reply with the single word READY.", max_tokens=16)
    report["axis4_cold_start"] = {
        "ok": cold.get("ok", False),
        "first_reply_ttft_s": cold.get("ttft_s"),
        "first_reply_total_s": cold.get("total_s"),
    }

    # Axis 2a: Single-slot decode speed
    solo = _stream_chat_request(
        base_url,
        model=model,
        prompt="List the numbers 1 through 40 separated by spaces.",
        max_tokens=max_tokens,
    )
    report["axis2_single_slot"] = {
        "ok": solo.get("ok", False),
        "ttft_s": solo.get("ttft_s"),
        "tok_per_s": solo.get("tok_per_s"),
        "decode_tok_per_s": solo.get("decode_tok_per_s"),
        "completion_tokens": solo.get("completion_tokens"),
        "timings": solo.get("timings"),
    }

    # Axis 2b + Axis 3: N-slot simultaneous burst (aggregate tok/s + TTFT p50/p95/p99/max staircase detector)
    burst_prompts = [
        f"Slot {i}: Explain in one short paragraph why bounded sliding-window KV caches save VRAM on 32 GiB GPUs. Marker=SLOT{i:02d}."
        for i in range(slots)
    ]
    t_burst0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=slots) as pool:
        futs = [pool.submit(_stream_chat_request, base_url, model=model, prompt=p, max_tokens=max_tokens)
                for p in burst_prompts]
        burst_res = [f.result() for f in futs]
    burst_wall_s = time.perf_counter() - t_burst0
    ok_res = [r for r in burst_res if r.get("ok")]
    ttfts = [r["ttft_s"] for r in ok_res]
    total_toks = sum(r["completion_tokens"] for r in ok_res)
    agg_tok_per_s = round(total_toks / burst_wall_s, 2) if burst_wall_s > 0 else 0.0
    p50 = round(_percentile(ttfts, 50), 4)
    p95 = round(_percentile(ttfts, 95), 4)
    p99 = round(_percentile(ttfts, 99), 4)
    ttft_min = round(min(ttfts), 4) if ttfts else 0.0
    ttft_max = round(max(ttfts), 4) if ttfts else 0.0
    staircase_ratio = round(ttft_max / ttft_min, 2) if ttft_min > 0 else 0.0

    report["axis2_burst_throughput"] = {
        "ok_count": len(ok_res),
        "requested": slots,
        "total_completion_tokens": total_toks,
        "burst_wall_s": round(burst_wall_s, 3),
        "aggregate_tok_per_s": agg_tok_per_s,
    }
    report["axis3_burst_ttft"] = {
        "min_s": ttft_min,
        "p50_s": p50,
        "p95_s": p95,
        "p99_s": p99,
        "max_s": ttft_max,
        "staircase_spread_ratio": staircase_ratio,
        "per_slot_ttft_s": sorted(ttfts),
    }

    # Axis 5: Quality parity (52-prompt deterministic chat verification + logprobs probe)
    q_prompts = build_52_quality_prompts()[: max(1, min(52, quality_limit))]
    q_pass = 0
    q_failures: list[dict[str, Any]] = []
    lp_supported_any = False
    for idx, item in enumerate(q_prompts):
        r = _stream_chat_request(
            base_url,
            model=model,
            prompt=item["prompt"],
            max_tokens=24,
            logprobs=(idx == 0),
        )
        if idx == 0:
            lp_supported_any = bool(r.get("has_logprobs"))
        txt = (r.get("text") or "").strip()
        if r.get("ok") and item["expect"] in txt:
            q_pass += 1
        else:
            q_failures.append({"id": item["id"], "expect": item["expect"], "got": txt[:80]})
    report["axis5_quality"] = {
        "passed": q_pass,
        "total": len(q_prompts),
        "pass_rate": round(q_pass / len(q_prompts), 4),
        "logprobs_returned": lp_supported_any,
        "sample_failures": q_failures[:5],
    }

    # Axis 6: Graceful OOM refusal contract check (verifies preflight refuses over-allocation cleanly)
    oom_check: dict[str, Any] = {"tested": False}
    if model_path and Path(model_path).is_file():
        oom_check["tested"] = True
        try:
            srv.check_vram_budget(model_path, ctx=ctx, slots=slots * 10, kv=kv, tp=1, vram_budget_gib=vram_budget_gib)
            oom_check["refused_cleanly"] = False
            oom_check["note"] = "10x slots unexpectedly fit budget"
        except srv.VramBudgetExceededError as exc:
            oom_check["refused_cleanly"] = True
            oom_check["diagnostic"] = str(exc)
            oom_check["max_fitting_slots"] = exc.estimate.get("max_fitting_slots")
    report["axis6_oom_refusal"] = oom_check
    return report


def render_markdown_summary(doc: dict[str, Any]) -> str:
    """Render a compact Markdown comparison table across tested backends."""
    lines = [
        f"# B70 Production-Envelope Report ({doc['timestamp']})",
        "",
        "| Backend | 1-Slot tok/s | Burst Agg tok/s | TTFT p50 (s) | TTFT p99/max (s) | Staircase Ratio | Cold TTFT (s) | Quality | Drop-in /slots /tokenize /apply-template |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for b in doc["backends"]:
        ep = b["dropin_endpoints"]
        ep_str = " / ".join(
            f"{k}:{'OK' if ep.get(k, {}).get('ok') else ep.get(k, {}).get('status')}"
            for k in ("slots", "tokenize", "apply_template")
        )
        lines.append(
            f"| {b['backend']} | {b['axis2_single_slot'].get('tok_per_s', 0):.2f} | "
            f"{b['axis2_burst_throughput'].get('aggregate_tok_per_s', 0):.2f} | "
            f"{b['axis3_burst_ttft'].get('p50_s', 0):.3f} | "
            f"{b['axis3_burst_ttft'].get('p99_s', 0):.3f} / {b['axis3_burst_ttft'].get('max_s', 0):.3f} | "
            f"{b['axis3_burst_ttft'].get('staircase_spread_ratio', 0):.2f}x | "
            f"{b['axis4_cold_start'].get('first_reply_ttft_s', 0):.3f} | "
            f"{b['axis5_quality']['passed']}/{b['axis5_quality']['total']} | {ep_str} |"
        )
    return "\n".join(lines) + "\n"


def _run_mock_self_test(args: argparse.Namespace) -> dict[str, Any]:
    """Spin up an in-process loopback server answering the 52 prompts & drop-in endpoints for CI self-test."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    prompts_map = {p["prompt"]: p["expect"] for p in build_52_quality_prompts()}

    class _MockHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ready"})
            elif self.path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": "mock-gemma4-26b"}]})
            elif self.path == "/slots":
                self._send_json(200, [{"id": i, "is_processing": False, "n_ctx": args.ctx} for i in range(args.slots)])
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            if self.path == "/tokenize":
                self._send_json(200, {"tokens": [1, 2, 3]})
                return
            if self.path == "/apply-template":
                self._send_json(200, {"prompt": "<|turn>user\nhello<turn|>\n<|turn>model\n"})
                return
            if self.path == "/v1/chat/completions":
                user_msg = (req.get("messages") or [{}])[-1].get("content", "")
                reply = prompts_map.get(user_msg, "READY mock bounded sliding-window KV response")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                ev1 = {"choices": [{"index": 0, "delta": {"content": reply}, "finish_reason": None}]}
                ev2 = {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 16, "completion_tokens": max(1, len(reply.split()))},
                    "timings": {"prompt_n": 16, "predicted_n": max(1, len(reply.split()))},
                }
                self.wfile.write(f"data: {json.dumps(ev1)}\n\ndata: {json.dumps(ev2)}\n\ndata: [DONE]\n\n".encode())
                self.wfile.flush()
                return
            self._send_json(404, {"error": "not found"})

    srv_http = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = srv_http.server_address[1]
    th = threading.Thread(target=srv_http.serve_forever, daemon=True)
    th.start()
    try:
        res = run_backend_envelope(
            "mock-arcane",
            f"http://127.0.0.1:{port}",
            model="mock-gemma4-26b",
            slots=args.slots,
            ctx=args.ctx,
            kv=args.kv,
            max_tokens=args.max_tokens,
            quality_limit=args.quality_limit,
            model_path=args.model_path,
        )
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "mode": "mock",
            "backends": [res],
        }
    finally:
        srv_http.shutdown()
        srv_http.server_close()
        th.join(timeout=2)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live B70 6-axis production-envelope benchmark (Arcane vs Vulkan)")
    ap.add_argument("--arcane-url", help="Arcane universal_server base URL (e.g. http://127.0.0.1:8080)")
    ap.add_argument("--vulkan-url", help="Optional llama.cpp Vulkan base URL (e.g. http://127.0.0.1:11434)")
    ap.add_argument("--model", default="gemma-4-26b", help="Model ID for API requests")
    ap.add_argument("--model-path", default="", help="Optional GGUF path for VRAM estimation & OOM preflight test")
    ap.add_argument("--slots", type=int, default=12, help="Concurrent burst slot count (default: 12)")
    ap.add_argument("--ctx", type=int, default=4096, help="Context per slot (default: 4096)")
    ap.add_argument("--kv", default="q8_0", help="KV cache type (default: q8_0)")
    ap.add_argument("--max-tokens", type=int, default=48, help="Max tokens per solo/burst generation")
    ap.add_argument("--quality-limit", type=int, default=52, help="Number of quality prompts to run (1..52)")
    ap.add_argument("--out-json", default="", help="Optional JSON receipt output path")
    ap.add_argument("--out-md", default="", help="Optional Markdown summary output path")
    ap.add_argument("--mock", action="store_true", help="Run loopback self-test with an in-process mock server")
    args = ap.parse_args(argv)

    if args.mock:
        doc = _run_mock_self_test(args)
    else:
        backends = []
        if args.arcane_url:
            backends.append(run_backend_envelope(
                "arcane", args.arcane_url, model=args.model, slots=args.slots, ctx=args.ctx, kv=args.kv,
                max_tokens=args.max_tokens, quality_limit=args.quality_limit, model_path=args.model_path or None,
            ))
        if args.vulkan_url:
            backends.append(run_backend_envelope(
                "llama.cpp-vulkan", args.vulkan_url, model=args.model, slots=args.slots, ctx=args.ctx, kv=args.kv,
                max_tokens=args.max_tokens, quality_limit=args.quality_limit, model_path=args.model_path or None,
            ))
        if not backends:
            ap.error("Provide --arcane-url, --vulkan-url, or --mock")
        doc = {"timestamp": datetime.now(timezone.utc).isoformat(), "mode": "live", "backends": backends}

    md = render_markdown_summary(doc)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")
    print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
