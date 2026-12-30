#!/usr/bin/env python3
"""Qualify the full co-resident 1x B70 Arcane Studio stack (3 pinned LLMs + CPU arcane-voice).

Pure Python standard library. Uses arcane/serve/residency.py for config validation and
arcane/serve/ws_stdlib.py for loopback WebSocket connections. --self-test is strictly CPU-only
(no GPU, no journalctl, no model weights).
"""
from __future__ import annotations

import argparse
import array
import base64
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time
import wave
import zlib
import http.client
from typing import Any, Iterable
from urllib.parse import urlencode, urlsplit

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVE_DIR = REPO_ROOT / "arcane" / "serve"
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

import residency  # noqa: E402
import ws_stdlib  # noqa: E402

MODEL_IDS = ("muse-gsq-iq3xxs", "qwen3.5-4b-q4km", "qwen3-4b-q4km")
DEFAULT_MUSE_MODEL = (
    "/home/steve/.local/share/b70/models/ISTA-DASLab--Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/"
    "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
)
DEFAULT_QWEN35_MODEL = "/home/steve/.local/share/b70/models/unsloth--Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf"
DEFAULT_QWEN35_MMPROJ = "/home/steve/.local/share/b70/models/unsloth--Qwen3.5-4B-GGUF/mmproj-BF16.gguf"
DEFAULT_QWEN3_MODEL = "/mnt/raid-models/models/unsloth--Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf"
DEFAULT_SERVER_PY = "arcane/serve/universal_server.py"
DEFAULT_ENGINE_BIN = "arcane/build/b70_engine"
DEFAULT_VOICE_BIN = "/tmp/arcane-voice-matrix/portable/arcane-voice"
DEFAULT_VOICE_WEIGHTS = "/mnt/raid-models/models/voice"
DEFAULT_OUT_DIR = "/tmp/studio_coresident_live"
TARGET_LANGS = ["es", "fr", "de", "it", "pt", "ja", "ko", "zh"]
AUDIO_DELTA_TYPES = frozenset({"response.audio.delta", "response.output_audio.delta"})
STAGING_DIRS = ("/tmp", "/dev/shm")
GPU_FAULT_RE = re.compile(
    r"Fault response|\bCAT error\b|engine reset|job timed out|Timedout job|GPU HANG|GPU coredump|"
    r"coredump|Xe device coredump|GuC.*reset|catastrophic error|Engine error|"
    r"DEVICE_LOST|XE_EXEC_QUEUE|DRM_IOCTL|\bpage fault\b|"
    r"(?:\bxe\b|i915|xe_[a-z0-9_]+)[^\n]{0,120}(?:\bfault\b|fatal error|\berror\b)|"
    r"\b(?:fatal|uncorrectable|device)\s+(?:xe|gpu)\s+(?:fault|error)\b",
    re.IGNORECASE,
)
POST_WORKLOAD_CHECK_NAMES = (
    "wl1_main_llm",
    "wl2_local_vision",
    "wl3_multilingual_voice",
    "wl4_translate_live_8lang",
    "all_3_still_loaded_post",
    "zero_evictions_same_pids",
    "zero_leaked_arcane_img_files",
    "no_extra_orphan_engine_procs_while_running",
)
REQUIRED_CHECK_NAMES = (
    "studio_config_valid",
    "journal_cursor_readable_pre",
    "startup_all_ready_vision_voice",
    *POST_WORKLOAD_CHECK_NAMES,
    "zero_orphan_processes_after_cleanup",
    "total_new_gpu_faults_zero",
    "zero_log_gpu_faults",
    "zero_leaked_arcane_img_files_final",
    "token_file_0600",
)


# -----------------------------------------------------------------------------------------------------------
# Pure helpers (shared by live run and --self-test)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server-py", default=DEFAULT_SERVER_PY)
    ap.add_argument("--engine-bin", default=DEFAULT_ENGINE_BIN)
    ap.add_argument("--voice-bin", default=DEFAULT_VOICE_BIN)
    ap.add_argument("--voice-weights", default=DEFAULT_VOICE_WEIGHTS)
    ap.add_argument("--muse-model", default=DEFAULT_MUSE_MODEL)
    ap.add_argument("--qwen35-model", default=DEFAULT_QWEN35_MODEL)
    ap.add_argument("--qwen35-mmproj", default=DEFAULT_QWEN35_MMPROJ)
    ap.add_argument("--qwen3-model", default=DEFAULT_QWEN3_MODEL)
    ap.add_argument("--muse-prefill-chunk", type=int, default=None)
    ap.add_argument("--qwen35-prefill-chunk", type=int, default=64,
                    help="qwen3.5-4b B70_PREFILL_CHUNK (default 64; 0 omits the env var)")
    ap.add_argument("--card", default="0")
    ap.add_argument("--studio-port", type=int, default=0, help="0 = pick a free ephemeral loopback port")
    ap.add_argument("--voice-port", type=int, default=0, help="0 = pick a free ephemeral loopback port")
    ap.add_argument("--startup-timeout-s", type=float, default=300.0)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--self-test", action="store_true")
    return ap


def build_studio_config(args: argparse.Namespace, studio_port: int, token_path: Path) -> dict[str, Any]:
    muse_env = {
        "B70_MUSE_HOST_EMBED": "1",
        "B70_HOST_CACHE_MB": "4096",
        "B70_MUSE_HC_PINNED_STAGE": "0",
    }
    if args.muse_prefill_chunk is not None:
        muse_env["B70_PREFILL_CHUNK"] = str(args.muse_prefill_chunk)
    qwen35_env = {"B70_HOST_CACHE_MB": "512"}
    qwen35_chunk = getattr(args, "qwen35_prefill_chunk", 64)
    if qwen35_chunk:
        qwen35_env["B70_PREFILL_CHUNK"] = str(qwen35_chunk)
    card = str(args.card)
    return {
        "version": 1,
        "host": "127.0.0.1",
        "port": int(studio_port),
        "auth": {
            "token_env": "ARCANE_STUDIO_TOKEN",
            "token_file": str(token_path),
            "exempt_paths": ["/health", "/api/version"],
        },
        "cors": {"origins": [], "allow_private_network": False},
        "budget": {
            "card_total_mib": 32656,
            "vram_reserve_mib": 1024,
            "mem_available_floor_mib": 8192,
            "max_concurrent_loads": 1,
            "second_process_margin_mib": 512,
        },
        "lanes": {
            "interactive": {"rank": 0, "aging_s": 0},
            "translation": {"rank": 1, "aging_s": 10},
            "background": {"rank": 2, "aging_s": 30, "reserve_slots": 2},
        },
        "models": [
            {
                "id": "muse-gsq-iq3xxs",
                "roles": ["main"],
                "kind": "llm",
                "model_path": args.muse_model,
                "card": card,
                "ctx": 8192,
                "kv": "f16",
                "mode": "balanced",
                "slots": 4,
                "pin": True,
                "idle_ttl_s": 0,
                "vram_est_mib": 14336,
                "host_ram_est_mib": 6700,
                "default_lane": "interactive",
                "env": muse_env,
            },
            {
                "id": "qwen3.5-4b-q4km",
                "roles": ["fast", "vision"],
                "kind": "llm",
                "model_path": args.qwen35_model,
                "card": card,
                "ctx": 4096,
                "kv": "f16",
                "mode": "lossless",
                "slots": 1,
                "pin": True,
                "idle_ttl_s": 0,
                "vision_path": args.qwen35_mmproj,
                "vram_est_mib": 4608,
                "host_ram_est_mib": 1024,
                "default_lane": "interactive",
                "env": qwen35_env,
            },
            {
                "id": "qwen3-4b-q4km",
                "roles": ["translator"],
                "kind": "llm",
                "model_path": args.qwen3_model,
                "card": card,
                "ctx": 4096,
                "kv": "f16",
                "mode": "lossless",
                "slots": 8,
                "pin": True,
                "idle_ttl_s": 0,
                "vram_est_mib": 8192,
                "host_ram_est_mib": 1024,
                "default_lane": "translation",
                "env": {"B70_HOST_CACHE_MB": "512"},
            },
        ],
    }


def write_token_file(path: Path) -> str:
    """Write a fresh 32-byte hex token with mode 0600. Never logs the value."""
    token = secrets.token_hex(32)
    if path.exists() or path.is_symlink():
        path.unlink()
    fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, (token + "\n").encode("ascii"))
    finally:
        os.close(fd)
    if stat.S_IMODE(path.stat().st_mode) != 0o600:
        raise RuntimeError(f"token file mode is not 0600: {path}")
    return token


def redact(text: str, token: str) -> str:
    return text.replace(token, "<redacted-token>") if token else text


def unlink_token_file(path: Path) -> bool:
    """Remove the temporary studio.token file (idempotent); return True iff absent afterwards."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        return False
    return not (path.exists() or path.is_symlink())


def token_mode_0600(path: Path) -> bool:
    try:
        return path.is_file() and not path.is_symlink() and stat.S_IMODE(path.stat().st_mode) == 0o600
    except OSError:
        return False


def vision_color_ok(reply: str, expect: str) -> bool:
    low = (reply or "").lower()
    if expect == "red":
        return bool(re.search(r"\bred\b", low)) and not re.search(r"\bblue\b", low)
    if expect == "blue":
        return bool(re.search(r"\bblue\b", low)) and not re.search(r"\bred\b", low)
    return False


def barge_in_verdict(done_status: str | None, cancel_ms: float | None,
                     pre_done_audio_deltas: int, post_done_audio_deltas: int,
                     response_id: str | None = None) -> dict[str, Any]:
    return {
        "ok": (
            done_status == "cancelled"
            and cancel_ms is not None
            and post_done_audio_deltas == 0
        ),
        "done_status": done_status,
        "cancel_to_done_ms": cancel_ms,
        "pre_done_audio_deltas": pre_done_audio_deltas,
        "post_done_audio_deltas": post_done_audio_deltas,
        "response_id": response_id,
    }


def exclude_baseline_pids_from_engines(
    engines: dict[str, list[dict[str, int]]], baseline_pids: set[int]
) -> dict[str, list[dict[str, int]]]:
    """Drop pre-existing engine PIDs so only this run's engine processes are measured."""
    return {
        mid: [dict(p) for p in plist if p["pid"] not in baseline_pids]
        for mid, plist in engines.items()
    }


def evaluate_orphan_cleanup(
    cleanups: Iterable[dict[str, Any]],
    remaining_root_pids: Iterable[int] = (),
    remaining_engine_pids: Iterable[int] = (),
) -> tuple[list[int], bool]:
    clean_list = list(cleanups)
    surv = {int(pid) for c in clean_list for pid in (c.get("surviving_pids") or [])}
    orphans = sorted(surv | {int(p) for p in remaining_root_pids} | {int(p) for p in remaining_engine_pids})
    ok = not orphans and all(not c.get("surviving_pids") for c in clean_list)
    return orphans, ok


def finalize_pass(checks: dict[str, bool], fatal_error: str | None) -> bool:
    """Mark any unexecuted required check False; pass only with no fatal_error and every check True."""
    for name in REQUIRED_CHECK_NAMES:
        if name not in checks:
            checks[name] = False
    return fatal_error is None and bool(checks) and all(v is True for v in checks.values())


def install_signal_handlers() -> dict[int, Any]:
    """Route SIGTERM/SIGINT to KeyboardInterrupt so detached servers run finally cleanup."""
    def _on_signal(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt(f"received signal {signum}")

    saved: dict[int, Any] = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        saved[sig] = signal.signal(sig, _on_signal)
    return saved


def restore_signal_handlers(saved: dict[int, Any]) -> None:
    for sig, prev in saved.items():
        try:
            signal.signal(sig, prev)
        except (OSError, ValueError, TypeError):
            pass


def png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def make_solid_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    if width <= 0 or height <= 0:
        raise ValueError("PNG dimensions must be positive")
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(rgb) * width
    raw = row * height
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", ihdr)
        + png_chunk(b"IDAT", zlib.compress(raw))
        + png_chunk(b"IEND", b"")
    )


def inspect_png(raw: bytes) -> dict[str, Any]:
    """Validate PNG signature, chunk CRCs, IHDR and IDAT pixel bytes; return summary."""
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("bad PNG signature")
    pos = 8
    chunks: list[tuple[bytes, bytes]] = []
    while pos < len(raw):
        if pos + 12 > len(raw):
            raise ValueError("truncated PNG chunk header")
        (length,) = struct.unpack(">I", raw[pos:pos + 4])
        tag = raw[pos + 4:pos + 8]
        data = raw[pos + 8:pos + 8 + length]
        (crc,) = struct.unpack(">I", raw[pos + 8 + length:pos + 12 + length])
        if (zlib.crc32(tag + data) & 0xFFFFFFFF) != crc:
            raise ValueError(f"PNG CRC mismatch in {tag!r}")
        chunks.append((tag, data))
        pos += 12 + length
        if tag == b"IEND":
            break
    if pos != len(raw) or not chunks or chunks[-1][0] != b"IEND" or chunks[0][0] != b"IHDR":
        raise ValueError("PNG chunk sequence must be IHDR ... IEND with nothing after IEND")
    ihdr = chunks[0][1]
    width, height, depth, ctype, comp, filt, interlace = struct.unpack(">IIBBBBB", ihdr)
    if (depth, ctype, comp, filt, interlace) != (8, 2, 0, 0, 0):
        raise ValueError(f"unexpected IHDR format: {depth}, {ctype}")
    idat = zlib.decompress(b"".join(d for t, d in chunks if t == b"IDAT"))
    stride = 1 + width * 3
    if len(idat) != stride * height:
        raise ValueError("IDAT decoded size mismatch")
    return {"width": width, "height": height, "chunks": [t.decode() for t, _ in chunks], "raw_pixels": idat}


def pcm_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def read_wav_pcm(raw: bytes) -> tuple[bytes, int]:
    """Return (mono signed-16-bit little-endian PCM bytes, sample_rate)."""
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE payload")
    with wave.open(io.BytesIO(raw), "rb") as wf:
        channels, width, rate, frames = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        data = wf.readframes(frames)
    if width == 2:
        samples = list(array.array("h", data))
    elif width == 1:
        samples = [(b - 128) << 8 for b in data]
    elif width == 4:
        samples = [int(x >> 16) for x in array.array("i", data)]
    else:
        raise ValueError(f"unsupported WAV sample width {width}")
    if channels > 1:
        samples = [
            max(-32768, min(32767, sum(samples[i:i + channels]) // channels))
            for i in range(0, len(samples) - channels + 1, channels)
        ]
    out = array.array("h", samples)
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes(), rate


def resample_linear(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError("sample rates must be positive")
    if src_rate == dst_rate or not pcm:
        return pcm
    src = array.array("h")
    src.frombytes(pcm[: len(pcm) // 2 * 2])
    if sys.byteorder != "little":
        src.byteswap()
    if not src:
        return b""
    n_out = max(1, int(round(len(src) * dst_rate / src_rate)))
    out = array.array("h", [0]) * n_out
    scale = src_rate / dst_rate
    for i in range(n_out):
        pos = i * scale
        j = int(pos)
        if j >= len(src) - 1:
            out[i] = src[-1]
        else:
            frac = pos - j
            out[i] = int(src[j] * (1.0 - frac) + src[j + 1] * frac)
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def build_multipart(fields: dict[str, str], filename: str, file_bytes: bytes,
                    field_name: str = "file", content_type: str = "audio/wav") -> tuple[bytes, str]:
    boundary = "----ArcaneStudioBench" + secrets.token_hex(16)
    for key in fields:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", key):
            raise ValueError(f"invalid multipart field name {key!r}")
    if any(c in filename for c in ('"', "\r", "\n")):
        raise ValueError("invalid multipart filename")
    buf = io.BytesIO()
    for key, value in fields.items():
        buf.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n".encode("utf-8"))
    buf.write(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
    )
    buf.write(file_bytes)
    buf.write(f"\r\n--{boundary}--\r\n".encode("ascii"))
    return buf.getvalue(), f"multipart/form-data; boundary={boundary}"


def _event_from_sse_block(block: str) -> tuple[dict[str, Any] | None, bool]:
    """Parse one SSE event block. Completion marker: `data: [DONE]` or `event: done` (wire: data: [DONE])."""
    event_type = "message"
    data_lines: list[str] = []
    for raw_line in block.splitlines():
        if not raw_line or raw_line.startswith(":"):
            continue
        field, sep, val = raw_line.partition(":")
        if not sep:
            continue
        if val.startswith(" "):
            val = val[1:]
        if field == "event":
            event_type = val.strip()
        elif field == "data":
            data_lines.append(val)
    payload = "\n".join(data_lines).strip()
    if event_type == "done" or payload == "[DONE]":
        return None, True
    if not data_lines:
        return None, False
    obj = json.loads(payload)
    return (obj if isinstance(obj, dict) else None), False


def parse_sse_text(text: str) -> tuple[list[dict[str, Any]], bool]:
    """Parse complete blank-line-terminated SSE blocks; EOF without [DONE] yields saw_done=False."""
    norm = text.replace("\r\n", "\n").replace("\r", "\n")
    events: list[dict[str, Any]] = []
    saw_done = False
    parts = norm.split("\n\n")
    complete_blocks = parts[:-1]  # trailing fragment without a blank line is incomplete at EOF
    for block in complete_blocks:
        ev, done = _event_from_sse_block(block)
        if done:
            saw_done = True
            break
        if ev is not None:
            events.append(ev)
    return events, saw_done


def collect_live_sse(resp: http.client.HTTPResponse) -> tuple[list[dict[str, Any]], bool]:
    """Read SSE blocks from a live response until `data: [DONE]` / `event: done` (True) or EOF (False)."""
    events: list[dict[str, Any]] = []
    block_lines: list[str] = []
    while True:
        line_b = resp.readline()
        if not line_b:
            # Premature EOF: discard incomplete trailing block and report missing completion marker.
            return events, False
        line = line_b.decode("utf-8").rstrip("\r\n")
        if line == "":
            if block_lines:
                ev, done = _event_from_sse_block("\n".join(block_lines))
                block_lines = []
                if done:
                    return events, True
                if ev is not None:
                    events.append(ev)
            continue
        block_lines.append(line)


def summarize_translations(events: list[dict[str, Any]], target_langs: list[str],
                           saw_done: bool = False) -> dict[str, Any]:
    texts: dict[str, list[str]] = {lang: [] for lang in target_langs}
    finish: dict[str, str | None] = {lang: None for lang in target_langs}
    done_flags: dict[str, bool] = {lang: False for lang in target_langs}
    errors: list[str] = []
    for ev in events:
        if "error" in ev and ev["error"]:
            errors.append(str(ev["error"]))
        lang = ev.get("lang")
        if lang not in texts:
            continue
        if ev.get("delta"):
            texts[lang].append(str(ev["delta"]))
        if ev.get("done"):
            done_flags[lang] = True
            finish[lang] = ev.get("finish_reason") or "stop"
    per_lang: dict[str, Any] = {}
    completed = 0
    for lang in target_langs:
        text = "".join(texts[lang]).strip()
        ok = bool(text) and done_flags[lang]
        if ok:
            completed += 1
        per_lang[lang] = {"ok": ok, "done": done_flags[lang], "finish_reason": finish[lang], "text": text}
    return {
        "ok": completed == len(target_langs) and saw_done and not errors,
        "completed": completed,
        "requested": len(target_langs),
        "saw_done": saw_done,
        "errors": errors,
        "per_lang": per_lang,
    }


def mem_available_mib() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def arcane_img_names(dirs: Iterable[str] = STAGING_DIRS) -> set[str]:
    """Collect `arcane-img-*` entries across /tmp and /dev/shm as '<dir>/<name>' strings."""
    names: set[str] = set()
    for d in dirs:
        try:
            for p in Path(d).glob("arcane-img-*"):
                names.add(f"{d.rstrip('/')}/{p.name}")
        except OSError:
            continue
    return names


def leaked_img_names(before: set[str], after: set[str]) -> list[str]:
    return sorted(set(after) - set(before))


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# -----------------------------------------------------------------------------------------------------------
# Live I/O helpers (never called by --self-test)


def http_request(host: str, port: int, method: str, path: str, body: bytes | None = None,
                 headers: dict[str, str] | None = None, timeout_s: float = 120.0,
                 token: str = "") -> tuple[int, dict[str, str], bytes]:
    hdrs = dict(headers or {})
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, raw
    finally:
        conn.close()


def http_json(host: str, port: int, method: str, path: str, payload: dict[str, Any] | None = None,
              timeout_s: float = 120.0, token: str = "") -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"Content-Type": "application/json"} if body is not None else {}
    status, _, raw = http_request(host, port, method, path, body, hdrs, timeout_s, token)
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise RuntimeError(f"{method} {path} returned non-JSON HTTP {status}: {raw[:200]!r}") from exc
    return status, obj


def health_ready(health: dict[str, Any]) -> bool:
    models = health.get("models")
    if not isinstance(models, dict):
        return False
    for mid in MODEL_IDS:
        m = models.get(mid)
        if not isinstance(m, dict):
            return False
        if m.get("loaded") is True:
            continue
        if m.get("state") != "ready":
            return False
    return bool((health.get("capabilities") or {}).get("vision") is True and health.get("status") == "ready")


def health_model_snapshot(health: dict[str, Any]) -> dict[str, Any]:
    models = health.get("models") or {}
    return {
        "status": health.get("status"),
        "capabilities_vision": (health.get("capabilities") or {}).get("vision"),
        "replicas": health.get("replicas"),
        "ready_replicas": health.get("ready_replicas"),
        "models": {
            mid: {
                "state": (models.get(mid) or {}).get("state"),
                "loaded": (models.get(mid) or {}).get("loaded"),
                "pinned": (models.get(mid) or {}).get("pinned"),
                "vram_mib": (models.get(mid) or {}).get("vram_mib"),
                "vision": (models.get(mid) or {}).get("vision"),
                "roles": (models.get(mid) or {}).get("roles"),
            }
            for mid in MODEL_IDS
        },
    }


def parse_journal_json_lines(stdout: str, initial_cursor: str = "") -> tuple[str, list[str]]:
    """Strictly parse `journalctl -o json` lines. Raises RuntimeError on any malformed/non-dict line."""
    cursor = initial_cursor
    faults: list[str] = []
    for lineno, line in enumerate(stdout.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise RuntimeError(f"malformed journal JSON on line {lineno}: {line[:120]!r}") from exc
        if not isinstance(obj, dict):
            raise RuntimeError(f"non-object journal JSON on line {lineno}: {line[:120]!r}")
        if obj.get("__CURSOR"):
            cursor = str(obj["__CURSOR"])
        msg = obj.get("MESSAGE", "")
        if isinstance(msg, list):
            msg = bytes(msg).decode("utf-8", errors="replace")
        elif msg is None:
            msg = ""
        elif not isinstance(msg, str):
            msg = str(msg)
        if msg and GPU_FAULT_RE.search(msg):
            faults.append(msg[:300])
    return cursor, faults


def journal_cursor() -> str:
    cp = subprocess.run(
        ["journalctl", "-k", "-n", "1", "-o", "json", "--no-pager"],
        capture_output=True, text=True, timeout=20,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"journalctl -k unreadable (rc={cp.returncode}): {cp.stderr.strip()[:200]}")
    cursor, _ = parse_journal_json_lines(cp.stdout, "")
    if not cursor:
        # Empty kernel ring buffer: fall back to --show-cursor so an empty journal still fails closed only if unreadable.
        cp2 = subprocess.run(
            ["journalctl", "-k", "-n", "0", "--show-cursor", "--no-pager"],
            capture_output=True, text=True, timeout=20,
        )
        m = re.search(r"cursor:\s*(\S+)", cp2.stdout + "\n" + cp2.stderr)
        if cp2.returncode != 0 or not m:
            raise RuntimeError(f"could not obtain journalctl -k cursor: {cp.stderr.strip()[:200]}")
        cursor = m.group(1)
    return cursor


def journal_delta(cursor: str) -> tuple[str, list[str]]:
    """Return (new_cursor, matching GPU fault lines since cursor). Malformed output raises RuntimeError."""
    cp = subprocess.run(
        ["journalctl", "-k", "--after-cursor", cursor, "-o", "json", "--no-pager"],
        capture_output=True, text=True, timeout=20,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"journalctl delta failed (rc={cp.returncode}): {cp.stderr.strip()[:200]}")
    return parse_journal_json_lines(cp.stdout, cursor)


def read_proc_stat(pid: int) -> tuple[str, int, int] | None:
    """Return (state, ppid, starttime) for pid, or None."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
        rparen = raw.rfind(")")
        rest = raw[rparen + 2:].split()
        return rest[0], int(rest[1]), int(rest[19])
    except (OSError, ValueError, IndexError):
        return None


def find_engine_procs(model_paths: dict[str, str], engine_bin: str) -> dict[str, list[dict[str, int]]]:
    out: dict[str, list[dict[str, int]]] = {mid: [] for mid in model_paths}
    by_path = {str(Path(p).resolve()): mid for mid, p in model_paths.items()}
    eng_base = Path(engine_bin).name
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        args = [a.decode("utf-8", errors="replace") for a in argv if a]
        if not args or Path(args[0]).name != eng_base:
            continue
        model_arg = ""
        for i, a in enumerate(args[:-1]):
            if a == "--model":
                model_arg = args[i + 1]
                break
        try:
            key = str(Path(model_arg).resolve())
        except OSError:
            key = model_arg
        mid = by_path.get(key)
        if mid is None:
            continue
        st = read_proc_stat(pid)
        if st is None:
            continue
        out[mid].append({"pid": pid, "starttime": st[2], "ppid": st[1], "state": st[0]})
    return out


def descendant_pids(root_pid: int) -> set[int]:
    children: dict[int, list[int]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        st = read_proc_stat(int(entry.name))
        if st is not None:
            children.setdefault(st[1], []).append(int(entry.name))
    found: set[int] = set()
    stack = [root_pid]
    while stack:
        cur = stack.pop()
        for ch in children.get(cur, []):
            if ch not in found:
                found.add(ch)
                stack.append(ch)
    return found


def non_zombie_pids(pids: set[int]) -> list[int]:
    alive = []
    for pid in sorted(pids):
        st = read_proc_stat(pid)
        if st is not None and st[0] != "Z":
            alive.append(pid)
    return alive


def terminate_process_group(proc: subprocess.Popen | None, grace_s: float = 15.0) -> dict[str, Any]:
    """Root SIGTERM for graceful worker teardown -> group SIGTERM -> group/tracked SIGKILL."""
    info: dict[str, Any] = {
        "pid": proc.pid if proc else None,
        "root_sigterm_sent": False,
        "sigterm_sent": False,
        "sigkill_sent": False,
    }
    if proc is None:
        info["surviving_pids"] = []
        return info
    root_pid = proc.pid
    tracked = descendant_pids(root_pid) | {root_pid}
    try:
        os.kill(root_pid, signal.SIGTERM)
        info["root_sigterm_sent"] = True
    except ProcessLookupError:
        pass
    except OSError as exc:
        info["root_sigterm_error"] = str(exc)

    root_grace = min(5.0, max(1.0, grace_s * 0.35))
    deadline = time.monotonic() + root_grace
    while time.monotonic() < deadline:
        if proc.poll() is not None and not non_zombie_pids(tracked - {root_pid}):
            break
        time.sleep(0.1)

    if proc.poll() is None or non_zombie_pids(tracked):
        tracked |= descendant_pids(root_pid)
        try:
            os.killpg(root_pid, signal.SIGTERM)
            info["sigterm_sent"] = True
        except ProcessLookupError:
            pass
        except OSError as exc:
            info["sigterm_error"] = str(exc)
        deadline = time.monotonic() + max(0.5, grace_s - root_grace)
        while time.monotonic() < deadline:
            if proc.poll() is not None and not non_zombie_pids(tracked):
                break
            time.sleep(0.2)

    if proc.poll() is None or non_zombie_pids(tracked):
        info["sigkill_sent"] = True
        try:
            os.killpg(root_pid, signal.SIGKILL)
        except OSError:
            pass
        for pid in non_zombie_pids(tracked):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    try:
        proc.wait(timeout=5.0)
    except (subprocess.TimeoutExpired, OSError):
        pass
    time.sleep(0.3)
    info["surviving_pids"] = non_zombie_pids(tracked)
    info["root_alive"] = proc.poll() is None or root_pid in info["surviving_pids"]
    info["returncode"] = proc.poll()
    return info


def xpu_smi_snapshot(card: str) -> dict[str, Any]:
    exe = shutil.which("xpu-smi")
    if not exe:
        return {"available": False}
    out: dict[str, Any] = {"available": True}
    for cmd in ([exe, "stats", "-d", str(card)], [exe]):
        try:
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            out["command"] = cmd[1:]
            out["returncode"] = cp.returncode
            out["output"] = (cp.stdout + cp.stderr).strip()[-2000:]
            if cp.returncode == 0:
                break
        except (OSError, subprocess.TimeoutExpired) as exc:
            out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def chat_reply(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    return content if isinstance(content, str) else ""


class RealtimeWs:
    def __init__(self, url: str, token: str, timeout_s: float = 10.0) -> None:
        self.ws = ws_stdlib.ws_connect(
            url, protocols=("realtime",), headers={"Authorization": f"Bearer {token}"}, timeout=timeout_s,
        )

    def send(self, kind: str, **fields: Any) -> None:
        self.ws.send(json.dumps({"type": kind, **fields}))

    def next_event(self, timeout_s: float) -> dict[str, Any]:
        raw = self.ws.recv(timeout=max(0.01, timeout_s))
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        ev = json.loads(raw)
        return ev if isinstance(ev, dict) else {}

    def close(self) -> None:
        self.ws.close()


def _rt_session(rate: int, instructions: str, max_tokens: int) -> dict[str, Any]:
    return {
        "voice": "af_heart",
        "turn_detection": None,
        "input_audio_sample_rate": rate,
        "temperature": 0,
        "max_response_output_tokens": max_tokens,
        "instructions": instructions,
        "input_audio_transcription": {"language": "en"},
    }


def _rt_wait_session_updated(conn: RealtimeWs, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ev = conn.next_event(deadline - time.monotonic())
        if ev.get("type") == "session.updated":
            return
        if ev.get("type") == "error":
            raise RuntimeError(f"session.update error: {ev.get('error')}")
    raise TimeoutError("timed out waiting for session.updated")


def _rt_append_pcm(conn: RealtimeWs, pcm: bytes, rate: int) -> None:
    chunk = max(2, int(rate * 0.1) * 2)
    for pos in range(0, len(pcm), chunk):
        piece = pcm[pos:pos + chunk]
        conn.send("input_audio_buffer.append", audio=base64.b64encode(piece).decode("ascii"))


def run_realtime_turn_and_barge(port: int, token: str, pcm16: bytes, rate: int = 16000) -> dict[str, Any]:
    ws_url = f"ws://127.0.0.1:{port}/v1/realtime?{urlencode({'model': 'qwen3-4b-q4km'})}"

    # Clock A: commit -> first output audio delta, then response.done(completed).
    conn = RealtimeWs(ws_url, token, timeout_s=15.0)
    turn_out: dict[str, Any] = {}
    try:
        conn.next_event(15.0)  # session.created
        conn.send("session.update", session=_rt_session(
            rate, "You are a concise voice assistant. Reply briefly in English.", 96))
        _rt_wait_session_updated(conn, 30.0)
        _rt_append_pcm(conn, pcm16, rate)
        t0 = time.perf_counter()
        conn.send("input_audio_buffer.commit")
        conn.send("response.create")
        first_audio_ms = None
        done_status = None
        done_ms = None
        deadline = time.monotonic() + 180.0
        while time.monotonic() < deadline and done_status is None:
            t_ev_rem = deadline - time.monotonic()
            ev = conn.next_event(min(10.0, t_ev_rem))
            kind = ev.get("type")
            now_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if kind in AUDIO_DELTA_TYPES and first_audio_ms is None:
                first_audio_ms = now_ms
            elif kind == "response.done":
                done_status = (ev.get("response") or {}).get("status")
                done_ms = now_ms
            elif kind == "error":
                raise RuntimeError(f"realtime turn error: {ev.get('error')}")
        turn_out = {
            "commit_to_first_audio_delta_ms": first_audio_ms,
            "response_done_status": done_status,
            "turn_total_ms": done_ms,
            "ok": first_audio_ms is not None and done_status == "completed",
        }
    finally:
        conn.close()

    # Barge-in: interrupt an in-flight response and require response.done(status="cancelled").
    barge: dict[str, Any] = {"ok": False}
    bconn = RealtimeWs(ws_url, token, timeout_s=15.0)
    try:
        bconn.next_event(15.0)
        bconn.send("session.update", session=_rt_session(
            rate, "Count slowly from one to twenty in English, one number per phrase.", 128))
        _rt_wait_session_updated(bconn, 30.0)
        _rt_append_pcm(bconn, pcm16, rate)
        bconn.send("input_audio_buffer.commit")
        bconn.send("response.create")
        deadline = time.monotonic() + 180.0
        response_id = None
        while time.monotonic() < deadline:
            ev = bconn.next_event(min(10.0, deadline - time.monotonic()))
            kind = ev.get("type")
            if kind in AUDIO_DELTA_TYPES:
                response_id = ev.get("response_id")
                break
            if kind == "response.done":
                barge["error"] = f"response.done ({(ev.get('response') or {}).get('status')}) before audio delta"
                return {"clock_a": turn_out, "barge_in": barge}
            if kind == "error":
                raise RuntimeError(f"realtime barge-in error: {ev.get('error')}")
        if not response_id:
            barge["error"] = "no response_id before audio"
            return {"clock_a": turn_out, "barge_in": barge}
        t_cancel = time.perf_counter()
        bconn.send("response.cancel", response_id=response_id)
        done_status = None
        cancel_ms = None
        pre_done_audio_deltas = 0
        post_done_audio_deltas = 0
        cdeadline = time.monotonic() + 60.0
        while time.monotonic() < cdeadline and done_status is None:
            ev = bconn.next_event(min(5.0, cdeadline - time.monotonic()))
            kind = ev.get("type")
            if kind in AUDIO_DELTA_TYPES:
                pre_done_audio_deltas += 1
            elif kind == "response.done" and (ev.get("response") or {}).get("id") in (None, response_id):
                done_status = (ev.get("response") or {}).get("status")
                cancel_ms = round((time.perf_counter() - t_cancel) * 1000.0, 2)
        drain_end = time.monotonic() + 0.2
        while time.monotonic() < drain_end:
            try:
                ev = bconn.next_event(drain_end - time.monotonic())
            except TimeoutError:
                break
            if ev.get("type") in AUDIO_DELTA_TYPES:
                post_done_audio_deltas += 1
        barge = barge_in_verdict(
            done_status, cancel_ms, pre_done_audio_deltas, post_done_audio_deltas, response_id,
        )
    except Exception as exc:
        barge = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        bconn.close()
    return {"clock_a": turn_out, "barge_in": barge}


# -----------------------------------------------------------------------------------------------------------
# Receipts


def render_markdown(receipt: dict[str, Any]) -> str:
    passed = bool(receipt.get("pass"))
    lines = [
        "# Arcane Studio 1x B70 Co-Residency Qualification",
        "",
        f"- Overall: **{'PASS' if passed else 'FAIL'}**",
        f"- Timestamp: `{receipt.get('timestamp_utc', '')}`",
        f"- Card: `{receipt.get('card', '')}` | Studio: `{receipt.get('studio_url', '')}` | Voice: `{receipt.get('voice_url', '')}`",
        f"- Token file mode: `{receipt.get('token_file_mode', '')}` (token value never recorded)",
        "",
        "## Checks",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    details = receipt.get("check_details") or {}
    for name, ok in (receipt.get("checks") or {}).items():
        detail = str(details.get(name, "")).replace("|", "/").replace("\n", " ")[:200]
        lines.append(f"| `{name}` | {'PASS' if ok else 'FAIL'} | {detail} |")
    wl = receipt.get("workloads") or {}
    lines += ["", "## Workloads & Key Numbers", ""]
    for name, data in wl.items():
        if isinstance(data, dict):
            summary = {k: v for k, v in data.items()
                       if k in ("latency_ms", "commit_to_first_audio_delta_ms", "turn_total_ms", "total_ms",
                                "completed", "requested", "transcript", "reply", "replies", "token_counts", "done_status")}
            lines.append(f"- **{name}**: `ok={data.get('ok')}` {json.dumps(summary, ensure_ascii=False)[:600]}")
    co = receipt.get("coresident") or {}
    if co:
        lines += [
            "",
            "## Co-Residency & Hygiene",
            "",
            f"- Models still ready post-workload: `{co.get('all_still_ready')}`",
            f"- Evictions / reloads (engine PID set changed): `{co.get('evictions_or_reloads')}`",
            f"- Leaked `/tmp/arcane-img-*` files: `{co.get('leaked_img_files')}`",
            f"- `TOTAL_NEW_GPU_FAULTS` (kernel journal): `{co.get('TOTAL_NEW_GPU_FAULTS')}`",
            f"- GPU/Xe fault log matches: `{co.get('log_fault_count')}`",
            f"- Orphan processes after cleanup: `{co.get('orphan_processes')}`",
            "",
        ]
    return "\n".join(lines)


def write_receipts(out_dir: Path, receipt: dict[str, Any], token: str = "") -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    js = json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
    md = render_markdown(receipt)
    if token:
        if token in js or token in md:
            raise RuntimeError("refusing to write receipt containing token")
    jpath = out_dir / "studio_coresident_receipt.json"
    mpath = out_dir / "studio_coresident_receipt.md"
    jpath.write_text(js, encoding="utf-8")
    mpath.write_text(md, encoding="utf-8")
    return jpath, mpath


# -----------------------------------------------------------------------------------------------------------
# Live campaign


def run_live(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    token_path = out_dir / "studio.token"
    token = write_token_file(token_path)

    checks: dict[str, bool] = {}
    check_details: dict[str, Any] = {}
    try:
        receipt_mode = oct(stat.S_IMODE(token_path.stat().st_mode))
    except OSError:
        receipt_mode = "missing"
    receipt: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "card": str(args.card),
        "token_file_mode": receipt_mode,
        "token_file": str(token_path),
        "checks": checks,
        "check_details": check_details,
        "workloads": {},
        "config": {},
        "hygiene_pre": {},
        "coresident": {},
        "cleanup": {},
    }

    studio_proc: subprocess.Popen | None = None
    voice_proc: subprocess.Popen | None = None
    log_handles: list[Any] = []
    tracked_engine_pids: set[int] = set()
    baseline_pids_flat: set[int] = set()
    pre_cursor = ""
    img_before: set[str] = set()
    model_paths = {"muse-gsq-iq3xxs": args.muse_model, "qwen3.5-4b-q4km": args.qwen35_model,
                   "qwen3-4b-q4km": args.qwen3_model}
    t_start = time.perf_counter()
    try:
        saved_signals = install_signal_handlers()
    except ValueError:
        saved_signals = {}

    try:
        for label, p in [("--server-py", args.server_py), ("--engine-bin", args.engine_bin),
                         ("--voice-bin", args.voice_bin), ("--muse-model", args.muse_model),
                         ("--qwen35-model", args.qwen35_model), ("--qwen35-mmproj", args.qwen35_mmproj),
                         ("--qwen3-model", args.qwen3_model)]:
            rp = _resolve_existing(p)
            if label in ("--server-py", "--engine-bin", "--voice-bin"):
                if not rp.is_file():
                    raise RuntimeError(f"{label} not found: {p}")
        if not Path(args.voice_weights).is_dir():
            raise RuntimeError(f"--voice-weights directory not found: {args.voice_weights}")

        studio_port = args.studio_port if args.studio_port else pick_free_port()
        voice_port = args.voice_port if args.voice_port else pick_free_port()
        if studio_port == voice_port:
            voice_port = pick_free_port()
        base_host = "127.0.0.1"
        receipt["studio_url"] = f"http://{base_host}:{studio_port}"
        receipt["voice_url"] = f"http://{base_host}:{voice_port}"

        cfg = build_studio_config(args, studio_port, token_path)
        cfg_path = out_dir / "studio_config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        loaded_cfg = residency.load_studio_config(cfg_path)
        checks["studio_config_valid"] = len(loaded_cfg.models) == 3
        receipt["config"] = {
            "path": str(cfg_path),
            "models": [m["id"] for m in cfg["models"]],
            "muse_prefill_chunk": args.muse_prefill_chunk,
            "qwen35_prefill_chunk": getattr(args, "qwen35_prefill_chunk", 64),
            "studio_port": studio_port,
            "voice_port": voice_port,
        }

        # ONE immutable cursor captured BEFORE launching voice or studio. Never reassigned.
        pre_cursor = journal_cursor()
        checks["journal_cursor_readable_pre"] = True
        img_before = arcane_img_names()
        mem_pre = mem_available_mib()
        xpu_pre = xpu_smi_snapshot(args.card)
        baseline_engines = find_engine_procs(model_paths, args.engine_bin)
        baseline_pids_flat = {p["pid"] for plist in baseline_engines.values() for p in plist}
        receipt["hygiene_pre"] = {
            "arcane_img_count": len(img_before),
            "staging_dirs": list(STAGING_DIRS),
            "mem_available_mib": mem_pre,
            "xpu_smi": xpu_pre,
            "baseline_engine_pids": {k: [p["pid"] for p in v] for k, v in baseline_engines.items()},
        }

        env = dict(os.environ)
        eng_abs = str(_resolve_existing(args.engine_bin))
        env["ARCANE_STUDIO_TOKEN"] = token
        env["B70_ENGINE"] = eng_abs
        env["PATH"] = str(Path(eng_abs).parent) + os.pathsep + env.get("PATH", "")

        # Start CPU-only voice server first (load Whisper-base + Kokoro before Studio proxies to it).
        voice_log_path = out_dir / "voice_server.log"
        voice_log_f = open(voice_log_path, "w", buffering=1, encoding="utf-8", errors="replace")
        log_handles.append(voice_log_f)
        voice_cmd = [
            str(_resolve_existing(args.voice_bin)), "--serve", "--host", "127.0.0.1", "--port", str(voice_port),
            "--weights-dir", args.voice_weights, "--stt-model", "whisper-base", "--language", "auto",
            "--auth-token-file", str(token_path),
        ]
        voice_proc = subprocess.Popen(
            voice_cmd, stdin=subprocess.DEVNULL, stdout=voice_log_f, stderr=subprocess.STDOUT,
            env=env, cwd=str(REPO_ROOT), start_new_session=True,
        )
        receipt["voice_pid"] = voice_proc.pid

        # Start universal_server with all 3 pinned models; it preloads them before binding its HTTP listener.
        studio_log_path = out_dir / "studio_server.log"
        studio_log_f = open(studio_log_path, "w", buffering=1, encoding="utf-8", errors="replace")
        log_handles.append(studio_log_f)
        server_cmd = [
            sys.executable, str(_resolve_existing(args.server_py)),
            "--engine-bin", eng_abs,
            "--studio-config", str(cfg_path),
            "--host", "127.0.0.1", "--port", str(studio_port),
            "--voice-server", f"http://127.0.0.1:{voice_port}",
            "--auth-token-file", str(token_path),
        ]
        studio_proc = subprocess.Popen(
            server_cmd, stdin=subprocess.DEVNULL, stdout=studio_log_f, stderr=subprocess.STDOUT,
            env=env, cwd=str(REPO_ROOT), start_new_session=True,
        )
        receipt["studio_pid"] = studio_proc.pid

        # Startup poll: all 3 ready, vision capability true, voice reachable.
        boot_deadline = time.monotonic() + float(args.startup_timeout_s)
        last_poll = ""
        last_jcheck = time.monotonic()
        health_pre: dict[str, Any] = {}
        vhealth: dict[str, Any] = {}
        while time.monotonic() < boot_deadline:
            if voice_proc.poll() is not None:
                raise RuntimeError(f"arcane-voice exited early (rc={voice_proc.returncode}); see {voice_log_path}")
            if studio_proc.poll() is not None:
                raise RuntimeError(f"universal_server exited early (rc={studio_proc.returncode}); see {studio_log_path}")
            if time.monotonic() - last_jcheck >= 5.0:
                # Read delta from the original pre_cursor without overwriting it.
                _, kfaults = journal_delta(pre_cursor)
                last_jcheck = time.monotonic()
                if kfaults:
                    raise RuntimeError(f"kernel GPU fault during startup: {kfaults[0]}")
            try:
                vst, vhealth = http_json(base_host, voice_port, "GET", "/health", timeout_s=3.0)
                voice_ok = vst == 200 and vhealth.get("status") == "ready" and bool(vhealth.get("stt_enabled", True))
            except Exception as exc:
                voice_ok = False
                last_poll = f"voice health: {type(exc).__name__}"
            try:
                hst, health_pre = http_json(base_host, studio_port, "GET", "/health", timeout_s=5.0, token=token)
                studio_ok = hst == 200 and health_ready(health_pre)
                if not studio_ok:
                    last_poll = f"studio status={health_pre.get('status')} states={health_model_snapshot(health_pre)['models']}"
            except Exception as exc:
                studio_ok = False
                last_poll = f"studio health: {type(exc).__name__}"
            if voice_ok and studio_ok:
                break
            time.sleep(1.0)
        else:
            raise TimeoutError(f"startup timed out after {args.startup_timeout_s}s: {last_poll}")

        boot_s = round(time.perf_counter() - t_start, 2)
        checks["startup_all_ready_vision_voice"] = True
        engines_pre = exclude_baseline_pids_from_engines(
            find_engine_procs(model_paths, args.engine_bin), baseline_pids_flat,
        )
        for mid, plist in engines_pre.items():
            for p in plist:
                tracked_engine_pids.add(p["pid"])
        pre_eng_pids = {mid: sorted((p["pid"], p["starttime"]) for p in engines_pre.get(mid, [])) for mid in MODEL_IDS}
        receipt["startup"] = {
            "boot_s": boot_s,
            "health_models": health_model_snapshot(health_pre),
            "health_load_count_fields": {
                mid: {k: v for k, v in (health_pre.get("models", {}).get(mid, {}) or {}).items()
                      if "load" in k or "pid" in k or "count" in k}
                for mid in MODEL_IDS
            },
            "engine_pids": {mid: [p[0] for p in pre_eng_pids[mid]] for mid in MODEL_IDS},
            "voice_health_stt_model": vhealth.get("stt_model"),
        }

        # Workload 1: main LLM.
        def _wl_llm() -> dict[str, Any]:
            t0 = time.perf_counter()
            st, obj = http_json(base_host, studio_port, "POST", "/v1/chat/completions", {
                "model": "main",
                "messages": [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}],
                "temperature": 0, "max_tokens": 256, "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }, timeout_s=180.0, token=token)
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            reply = chat_reply(obj).strip()
            return {"ok": st == 200 and bool(reply), "http_status": st, "latency_ms": ms,
                    "reply": reply, "usage": obj.get("usage")}

        _run_workload(receipt, checks, check_details, "wl1_main_llm", _wl_llm, token)

        # Workload 2: local vision (Red then Blue PNG).
        def _wl_vision() -> dict[str, Any]:
            prompt = "Name the single dominant color in this image."
            out: dict[str, Any] = {}
            for name, rgb, expect in (("red", (255, 0, 0), "red"), ("blue", (0, 0, 255), "blue")):
                png = make_solid_png(224, 224, rgb)
                url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
                t0 = time.perf_counter()
                st, obj = http_json(base_host, studio_port, "POST", "/v1/chat/completions", {
                    "model": "vision",
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": url}},
                    ]}],
                    "temperature": 0, "max_tokens": 16, "stream": False,
                }, timeout_s=180.0, token=token)
                ms = round((time.perf_counter() - t0) * 1000.0, 2)
                reply = chat_reply(obj).strip()
                usage = obj.get("usage") or {}
                out[name] = {
                    "http_status": st, "latency_ms": ms, "reply": reply,
                    "token_counts": {"prompt": usage.get("prompt_tokens"), "completion": usage.get("completion_tokens")},
                    "ok": st == 200 and vision_color_ok(reply, expect),
                }
            out["ok"] = out["red"]["ok"] and out["blue"]["ok"]
            out["replies"] = {"red": out["red"]["reply"], "blue": out["blue"]["reply"]}
            return out

        _run_workload(receipt, checks, check_details, "wl2_local_vision", _wl_vision, token)

        # Workload 3: multilingual voice via Studio proxy + WS realtime.
        def _wl_voice() -> dict[str, Any]:
            vst, vobj = http_json(base_host, studio_port, "GET", "/v1/audio/voices", timeout_s=60.0, token=token)
            voices_list = vobj.get("voices") if isinstance(vobj, dict) else vobj
            voices_ok = vst == 200 and isinstance(voices_list, list) and len(voices_list) > 0

            tts_text = "Hello from Arcane Studio running live on one Intel Arc Pro B70."
            t0 = time.perf_counter()
            st_tts, _, wav_raw = http_request(
                base_host, studio_port, "POST", "/v1/audio/speech",
                json.dumps({"model": "kokoro-82m", "voice": "af_heart", "input": tts_text,
                            "response_format": "wav", "stream": False}).encode("utf-8"),
                {"Content-Type": "application/json"}, timeout_s=180.0, token=token,
            )
            tts_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if st_tts != 200 or wav_raw[:4] != b"RIFF" or wav_raw[8:12] != b"WAVE":
                raise RuntimeError(f"TTS failed: HTTP {st_tts}, first bytes {wav_raw[:16]!r}")
            pcm_native, native_rate = read_wav_pcm(wav_raw)
            pcm16 = resample_linear(pcm_native, native_rate, 16000)
            wav16 = pcm_to_wav(pcm16, 16000)
            (out_dir / "tts_prompt_16k.wav").write_bytes(wav16)

            stt_res: dict[str, Any] = {}
            for lang in ("en", "auto"):
                body, ctype = build_multipart({"language": lang, "response_format": "json"}, "tts_16k.wav", wav16)
                t1 = time.perf_counter()
                st, _, raw = http_request(base_host, studio_port, "POST", "/v1/audio/transcriptions",
                                          body, {"Content-Type": ctype}, timeout_s=180.0, token=token)
                ms = round((time.perf_counter() - t1) * 1000.0, 2)
                obj = json.loads(raw.decode("utf-8")) if st == 200 else {}
                text = str(obj.get("text") or "").strip()
                coherent = any(w in text.lower() for w in ("arcane", "studio", "hello"))
                stt_res[lang] = {"http_status": st, "latency_ms": ms, "transcript": text,
                                 "detected_language": obj.get("language"),
                                 "ok": st == 200 and bool(text) and coherent}

            rt = run_realtime_turn_and_barge(studio_port, token, pcm16, 16000)
            ok = (
                voices_ok and st_tts == 200 and bool(pcm16)
                and stt_res["en"]["ok"] and stt_res["auto"]["ok"]
                and bool(rt["clock_a"].get("ok")) and bool(rt["barge_in"].get("ok"))
            )
            return {
                "ok": ok,
                "voices_ok": voices_ok,
                "voices_count": len(voices_list) if isinstance(voices_list, list) else 0,
                "tts": {"http_status": st_tts, "latency_ms": tts_ms, "native_sample_rate": native_rate,
                        "native_samples": len(pcm_native) // 2, "samples_16k": len(pcm16) // 2,
                        "bytes_wav": len(wav_raw)},
                "stt": stt_res,
                "transcript": stt_res["auto"]["transcript"],
                "realtime": rt,
                "commit_to_first_audio_delta_ms": rt["clock_a"].get("commit_to_first_audio_delta_ms"),
            }

        _run_workload(receipt, checks, check_details, "wl3_multilingual_voice", _wl_voice, token)

        # Workload 4: 8-language live translation SSE on translator (slots=8).
        def _wl_translate() -> dict[str, Any]:
            payload = {
                "model": "translator",
                "source_text": "Good morning everyone, welcome to the live stream!",
                "source_lang": "en",
                "target_langs": TARGET_LANGS,
                "max_tokens": 96,
                "stream": True,
            }
            conn = http.client.HTTPConnection(base_host, studio_port, timeout=600.0)
            t0 = time.perf_counter()
            try:
                conn.request("POST", "/v1/translate/live", body=json.dumps(payload).encode("utf-8"),
                             headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
                resp = conn.getresponse()
                if resp.status != 200:
                    raw = resp.read()
                    raise RuntimeError(f"/v1/translate/live HTTP {resp.status}: {raw[:300]!r}")
                events, saw_done = collect_live_sse(resp)
            finally:
                conn.close()
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            summary = summarize_translations(events, TARGET_LANGS, saw_done=saw_done)
            return {
                "ok": summary["ok"],
                "saw_done": summary["saw_done"],
                "total_ms": total_ms,
                "latency_ms": total_ms,
                "completed": summary["completed"],
                "requested": summary["requested"],
                "per_lang": summary["per_lang"],
                "errors": summary["errors"],
            }

        _run_workload(receipt, checks, check_details, "wl4_translate_live_8lang", _wl_translate, token)

        # Post-workload co-residency: 0 evictions / same engine PIDs & ready state.
        hst, health_post = http_json(base_host, studio_port, "GET", "/health", timeout_s=15.0, token=token)
        engines_post = exclude_baseline_pids_from_engines(
            find_engine_procs(model_paths, args.engine_bin), baseline_pids_flat,
        )
        post_eng_pids = {mid: sorted((p["pid"], p["starttime"]) for p in engines_post.get(mid, [])) for mid in MODEL_IDS}
        same_pids = pre_eng_pids == post_eng_pids and all(bool(v) for v in post_eng_pids.values())
        all_still_ready = hst == 200 and health_ready(health_post)
        states_unchanged = all(
            health_pre["models"][mid].get("state") == health_post.get("models", {}).get(mid, {}).get("state") == "ready"
            for mid in MODEL_IDS
        )
        img_after_pre_cleanup = arcane_img_names()
        leaked_pre_cleanup = leaked_img_names(img_before, img_after_pre_cleanup)

        # Extra engine processes for our models beyond this run's pinned set (baseline already excluded)?
        extra_engine_pids = sorted({
            p["pid"] for mid in MODEL_IDS for p in engines_post.get(mid, [])
            if p["pid"] not in {x[0] for x in pre_eng_pids[mid]}
        })

        evictions = 0 if (same_pids and all_still_ready and states_unchanged) else 1
        checks["all_3_still_loaded_post"] = bool(all_still_ready and states_unchanged)
        checks["zero_evictions_same_pids"] = bool(same_pids and evictions == 0)
        checks["zero_leaked_arcane_img_files"] = len(leaked_pre_cleanup) == 0
        checks["no_extra_orphan_engine_procs_while_running"] = len(extra_engine_pids) == 0
        receipt["coresident"] = {
            "all_still_ready": bool(all_still_ready),
            "evictions": evictions,
            "evictions_or_reloads": 0 if evictions == 0 else 1,
            "engine_pids_pre": {mid: [p[0] for p in pre_eng_pids[mid]] for mid in MODEL_IDS},
            "engine_pids_post": {mid: [p[0] for p in post_eng_pids[mid]] for mid in MODEL_IDS},
            "health_post_models": health_model_snapshot(health_post),
            "leaked_img_files": len(leaked_pre_cleanup),
            "leaked_img_names": leaked_pre_cleanup,
            "extra_engine_pids": extra_engine_pids,
        }
    except BaseException as exc:
        receipt["fatal_error"] = redact(f"{type(exc).__name__}: {exc}", token)
        # Explicitly mark startup (if not completed) and every skipped post-workload check False.
        if checks.get("startup_all_ready_vision_voice") is not True:
            checks["startup_all_ready_vision_voice"] = False
        for name in POST_WORKLOAD_CHECK_NAMES:
            if name not in checks:
                checks[name] = False
    finally:
        try:
            # 1. Gather descendants before stopping servers; then terminate root PIDs first and escalate.
            for p in (studio_proc, voice_proc):
                if p is not None:
                    tracked_engine_pids |= descendant_pids(p.pid)
            v_clean = terminate_process_group(voice_proc, grace_s=15.0)
            s_clean = terminate_process_group(studio_proc, grace_s=20.0)
            for fh in log_handles:
                try:
                    fh.close()
                except OSError:
                    pass
            receipt["cleanup"]["voice"] = v_clean
            receipt["cleanup"]["studio"] = s_clean

            remaining_root_pids = non_zombie_pids({p.pid for p in (studio_proc, voice_proc) if p is not None})
            remaining_child_engine_pids: list[int] = []
            try:
                engines_cleanup = exclude_baseline_pids_from_engines(
                    find_engine_procs(model_paths, args.engine_bin), baseline_pids_flat,
                )
                remaining_child_engine_pids = non_zombie_pids(
                    {p["pid"] for plist in engines_cleanup.values() for p in plist}
                    | (tracked_engine_pids - baseline_pids_flat)
                )
            except OSError as exc:
                receipt["cleanup"]["engine_scan_error"] = f"{type(exc).__name__}: {exc}"
            orphans_after, orphans_ok = evaluate_orphan_cleanup(
                [v_clean, s_clean], remaining_root_pids, remaining_child_engine_pids,
            )
            checks["zero_orphan_processes_after_cleanup"] = orphans_ok and not receipt["cleanup"].get("engine_scan_error")
            receipt["cleanup"]["orphan_pids"] = orphans_after
            receipt["cleanup"]["remaining_root_pids"] = remaining_root_pids
            receipt["cleanup"]["remaining_child_engine_pids"] = remaining_child_engine_pids

            # 2. Final kernel journal delta always tallied from the immutable original pre_cursor.
            kfaults: list[str] = []
            journal_err = ""
            journal_ok = True
            try:
                if not pre_cursor:
                    raise RuntimeError("missing pre-launch journal cursor")
                _, kfaults = journal_delta(pre_cursor)
            except Exception as exc:
                journal_ok = False
                journal_err = f"{type(exc).__name__}: {exc}"
                kfaults = []
            receipt["coresident"]["journal_ok"] = journal_ok
            receipt["coresident"]["TOTAL_NEW_GPU_FAULTS"] = len(kfaults) if journal_ok else -1
            receipt["coresident"]["kernel_fault_lines"] = kfaults[:20]
            receipt["coresident"]["journal_delta_error"] = journal_err
            checks["total_new_gpu_faults_zero"] = bool(journal_ok and len(kfaults) == 0)

            log_faults: list[str] = []
            for log_name in ("studio_server.log", "voice_server.log"):
                lp = out_dir / log_name
                if lp.is_file():
                    for lineno, line in enumerate(lp.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                        if GPU_FAULT_RE.search(line):
                            log_faults.append(f"{log_name}:{lineno}")
            receipt["coresident"]["log_fault_count"] = len(log_faults)
            receipt["coresident"]["log_fault_locations"] = log_faults[:50]
            checks["zero_log_gpu_faults"] = len(log_faults) == 0

            img_final = arcane_img_names()
            leaked_final = leaked_img_names(img_before, img_final)
            checks["zero_leaked_arcane_img_files_final"] = len(leaked_final) == 0
            receipt["coresident"]["leaked_img_files_final"] = len(leaked_final)
            receipt["coresident"]["leaked_img_names_final"] = leaked_final
            mem_now = mem_available_mib()
            mem_pre_val = receipt.get("hygiene_pre", {}).get("mem_available_mib")
            receipt["hygiene_post"] = {
                "mem_available_mib": mem_now,
                "mem_available_delta_mib": (mem_now - mem_pre_val if mem_now is not None and mem_pre_val is not None else None),
                "xpu_smi": xpu_smi_snapshot(args.card),
            }
            receipt["coresident"]["orphan_processes"] = len(orphans_after)

            # 3. Verify 0600 token mode BEFORE unlinking it; keep token_file_0600 in receipt & checks.
            tok_0600 = token_mode_0600(token_path)
            try:
                receipt["token_file_mode"] = oct(stat.S_IMODE(token_path.stat().st_mode))
            except OSError:
                receipt["token_file_mode"] = "missing"
            checks["token_file_0600"] = tok_0600
            receipt["token_file_0600"] = tok_0600
            receipt["token_file_removed"] = unlink_token_file(token_path)

            receipt["pass"] = finalize_pass(checks, receipt.get("fatal_error"))
            receipt["elapsed_total_s"] = round(time.perf_counter() - t_start, 2)
            jpath, mpath = write_receipts(out_dir, receipt, token=token)
            print(json.dumps({
                "pass": receipt["pass"],
                "checks": checks,
                "fatal_error": receipt.get("fatal_error"),
                "receipt_json": str(jpath),
                "receipt_md": str(mpath),
            }, indent=2))
        finally:
            restore_signal_handlers(saved_signals)

    return 0 if receipt.get("pass") else 1


def _resolve_existing(path_str: str) -> Path:
    p = Path(path_str).expanduser()
    if p.is_absolute() or p.exists():
        return p
    cand = REPO_ROOT / p
    return cand if cand.exists() else p


def _run_workload(receipt: dict[str, Any], checks: dict[str, bool], details: dict[str, Any],
                  name: str, fn: Any, token: str) -> None:
    try:
        res = fn()
    except Exception as exc:
        res = {"ok": False, "error": redact(f"{type(exc).__name__}: {exc}", token)}
    receipt["workloads"][name] = res
    checks[name] = bool(res.get("ok"))


# -----------------------------------------------------------------------------------------------------------
# Strictly CPU-only self-test


def run_self_test(args: argparse.Namespace) -> int:
    passed: dict[str, bool] = {}

    def check(name: str, cond: bool) -> None:
        passed[name] = bool(cond)
        if not cond:
            raise AssertionError(f"self-test check failed: {name}")

    # 1. CLI parsing & defaults (including --qwen35-prefill-chunk default 64 / 0 omission).
    defaults = build_arg_parser().parse_args([])
    check("cli_defaults", (
        defaults.server_py == DEFAULT_SERVER_PY and defaults.engine_bin == DEFAULT_ENGINE_BIN
        and defaults.voice_bin == DEFAULT_VOICE_BIN and defaults.voice_weights == DEFAULT_VOICE_WEIGHTS
        and defaults.muse_model == DEFAULT_MUSE_MODEL and defaults.qwen35_model == DEFAULT_QWEN35_MODEL
        and defaults.qwen35_mmproj == DEFAULT_QWEN35_MMPROJ and defaults.qwen3_model == DEFAULT_QWEN3_MODEL
        and defaults.muse_prefill_chunk is None and defaults.qwen35_prefill_chunk == 64
        and defaults.card == "0"
        and defaults.studio_port == 0 and defaults.voice_port == 0
        and defaults.startup_timeout_s == 300 and defaults.out_dir == DEFAULT_OUT_DIR
    ))
    custom = build_arg_parser().parse_args([
        "--card", "2", "--studio-port", "12345", "--voice-port", "12346",
        "--muse-prefill-chunk", "512", "--startup-timeout-s", "120",
    ])
    check("cli_custom", custom.card == "2" and custom.muse_prefill_chunk == 512 and custom.studio_port == 12345)
    zero_q35 = build_arg_parser().parse_args(["--qwen35-prefill-chunk", "0"])
    check("qwen35_prefill_chunk_zero_arg", zero_q35.qwen35_prefill_chunk == 0)

    with tempfile.TemporaryDirectory(prefix="bench_studio_selftest_") as td:
        tmp = Path(td)
        # 2. 0600 token creation, verification, and unlink cleanup; value never echoed into files/receipts.
        tok_path = tmp / "studio.token"
        tok = write_token_file(tok_path)
        mode = stat.S_IMODE(tok_path.stat().st_mode)
        check("token_32_byte_hex_0600", len(tok) == 64 and len(bytes.fromhex(tok)) == 32 and mode == 0o600)
        check("token_never_in_config_or_token_echo", tok not in json.dumps(build_studio_config(custom, 12345, tok_path)))
        os.chmod(tok_path, 0o644)
        tok2 = write_token_file(tok_path)
        check("token_recreate_tightens_mode", stat.S_IMODE(tok_path.stat().st_mode) == 0o600 and len(tok2) == 64)
        check("redact_hides_token", tok2 not in redact(f"token={tok2}", tok2))

        unlink_path = tmp / "studio_unlink.token"
        write_token_file(unlink_path)
        mode_before_unlink = token_mode_0600(unlink_path)
        removed_ok = unlink_token_file(unlink_path)
        check("token_unlink_removes_file", (
            mode_before_unlink and removed_ok and not unlink_path.exists()
            and not unlink_path.is_symlink() and unlink_token_file(unlink_path)
        ))

        # 3. Studio JSON passes residency.load_studio_config() with exact per-model settings.
        cfg = build_studio_config(custom, 12345, tok_path)
        cfg_file = tmp / "studio_config.json"
        cfg_file.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        parsed = residency.load_studio_config(cfg_file)
        specs = {m.id: m for m in parsed.models}
        m0, m1, m2 = specs["muse-gsq-iq3xxs"], specs["qwen3.5-4b-q4km"], specs["qwen3-4b-q4km"]
        check("studio_config_schema_and_specs", (
            m0.roles == ("main",) and m0.ctx == 8192 and m0.kv == "f16" and m0.mode == "balanced"
            and m0.slots == 4 and m0.pin and m0.vram_est_mib == 14336 and m0.host_ram_est_mib == 6700
            and m0.default_lane == "interactive"
            and m0.env == {"B70_MUSE_HOST_EMBED": "1", "B70_HOST_CACHE_MB": "4096",
                           "B70_MUSE_HC_PINNED_STAGE": "0", "B70_PREFILL_CHUNK": "512"}
            and m1.roles == ("fast", "vision") and m1.ctx == 4096 and m1.kv == "f16" and m1.mode == "lossless"
            and m1.slots == 1 and m1.vision_path == custom.qwen35_mmproj and m1.vram_est_mib == 4608
            and m1.default_lane == "interactive"
            and m1.env == {"B70_HOST_CACHE_MB": "512", "B70_PREFILL_CHUNK": "64"}
            and m2.roles == ("translator",) and m2.ctx == 4096 and m2.kv == "f16" and m2.mode == "lossless"
            and m2.slots == 8 and m2.vram_est_mib == 8192 and m2.default_lane == "translation"
            and m2.env == {"B70_HOST_CACHE_MB": "512"}
            and all(m.card == "2" for m in (m0, m1, m2))
        ))
        cfg_def = build_studio_config(defaults, 12345, tok_path)
        cfg_q0 = build_studio_config(zero_q35, 12345, tok_path)
        check("muse_prefill_chunk_optional", "B70_PREFILL_CHUNK" not in cfg_def["models"][0]["env"])
        check("qwen35_prefill_chunk_default_64_and_0_omits", (
            cfg_def["models"][1]["env"] == {"B70_HOST_CACHE_MB": "512", "B70_PREFILL_CHUNK": "64"}
            and cfg_q0["models"][1]["env"] == {"B70_HOST_CACHE_MB": "512"}
        ))
        cfg_q0_file = tmp / "studio_config_q0.json"
        cfg_q0_file.write_text(json.dumps(cfg_q0, indent=2), encoding="utf-8")
        q0_specs = {m.id: m for m in residency.load_studio_config(cfg_q0_file).models}
        unlink_token_file(cfg_q0_file)
        check("qwen35_prefill_chunk_passes_residency_loader", (
            q0_specs["qwen3.5-4b-q4km"].env == {"B70_HOST_CACHE_MB": "512"}
            and not cfg_q0_file.exists()
        ))

        # 4. PNG encoder: signature, CRCs, IHDR, IDAT pixels, IEND.
        red_png = make_solid_png(224, 224, (255, 0, 0))
        blue_png = make_solid_png(224, 224, (0, 0, 255))
        ri, bi = inspect_png(red_png), inspect_png(blue_png)
        row_r = b"\x00" + bytes((255, 0, 0)) * 224
        row_b = b"\x00" + bytes((0, 0, 255)) * 224
        check("png_red_structure_and_pixels", (
            ri["width"] == 224 and ri["height"] == 224 and ri["chunks"] == ["IHDR", "IDAT", "IEND"]
            and ri["raw_pixels"] == row_r * 224 and red_png[-12:] == png_chunk(b"IEND", b"")
        ))
        check("png_blue_structure_and_pixels", bi["raw_pixels"] == row_b * 224 and red_png != blue_png)

        # 5. WAV parse + linear resample helpers.
        n_in = 4800  # 0.2 s at 24 kHz
        src_samples = array.array("h", [int(12000 * math.sin(2 * math.pi * 220 * i / 24000)) for i in range(n_in)])
        wav_raw = pcm_to_wav(src_samples.tobytes(), 24000)
        pcm_back, sr_back = read_wav_pcm(wav_raw)
        pcm_16k = resample_linear(pcm_back, sr_back, 16000)
        wav16 = pcm_to_wav(pcm_16k, 16000)
        pcm16_rt, sr16_rt = read_wav_pcm(wav16)
        check("wav_parse_and_resample", (
            sr_back == 24000 and len(pcm_back) == n_in * 2
            and sr16_rt == 16000 and len(pcm16_rt) == 3200 * 2 and pcm16_rt == pcm_16k
        ))

        # 6. Multipart builder: boundary, headers, binary payload, closing delimiter.
        body, ctype = build_multipart({"language": "en", "response_format": "json"}, "clip.wav", wav16)
        bval = ctype.split("boundary=", 1)[1]
        check("multipart_valid_boundary_and_fields", (
            ctype == f"multipart/form-data; boundary={bval}" and len(bval) > 20
            and b"--" + bval.encode() in body
            and b'name="language"\r\n\r\nen\r\n' in body
            and b'name="response_format"\r\n\r\njson\r\n' in body
            and b'name="file"; filename="clip.wav"\r\nContent-Type: audio/wav\r\n\r\n' + wav16 in body
            and body.endswith(f"\r\n--{bval}--\r\n".encode())
        ))

        # 7. SSE parser + 8-lang summary: completion marker required (never hardcoded True on EOF).
        chunks: list[str] = []
        for lang in TARGET_LANGS:
            chunks.append("data: " + json.dumps({"lang": lang, "delta": f"T_{lang}", "done": False}) + "\n\n")
            chunks.append("data: " + json.dumps({"lang": lang, "delta": "!", "done": True, "finish_reason": "stop"}) + "\n\n")
        body_without_done = "".join(chunks)
        full_sse = body_without_done + "data: [DONE]\n\n"
        evs, saw_done = parse_sse_text(full_sse)
        tsum = summarize_translations(evs, TARGET_LANGS, saw_done=saw_done)
        check("sse_parser_8lang_complete", (
            saw_done and tsum["ok"] and tsum["completed"] == 8 and tsum["requested"] == 8
            and tsum["per_lang"]["ja"]["text"] == "T_ja!" and tsum["per_lang"]["zh"]["finish_reason"] == "stop"
        ))
        partial_evs = [e for e in evs if e.get("lang") != "ko"]
        tsum_bad = summarize_translations(partial_evs, TARGET_LANGS, saw_done=True)
        check("sse_parser_detects_missing_lang", not tsum_bad["ok"] and tsum_bad["completed"] == 7)

        trunc_evs, trunc_done = parse_sse_text(body_without_done)
        check("sse_truncated_stream_rejected_parse_text", (
            not trunc_done and len(trunc_evs) == len(evs)
            and not summarize_translations(trunc_evs, TARGET_LANGS, saw_done=trunc_done)["ok"]
        ))
        live_evs, live_done = collect_live_sse(io.BytesIO(full_sse.encode("utf-8")))
        live_trunc_evs, live_trunc_done = collect_live_sse(io.BytesIO(body_without_done.encode("utf-8")))
        mid_block = body_without_done + 'data: {"lang": "es", "del'
        _, mid_done = collect_live_sse(io.BytesIO(mid_block.encode("utf-8")))
        ev_done_evs, ev_done_flag = parse_sse_text(
            'data: {"lang": "es", "delta": "hola", "done": true}\n\nevent: done\ndata: [DONE]\n\n'
        )
        check("sse_live_collector_done_and_premature_eof", (
            live_done and live_evs == evs
            and not live_trunc_done and len(live_trunc_evs) == len(evs)
            and not summarize_translations(live_trunc_evs, TARGET_LANGS, saw_done=live_trunc_done)["ok"]
            and not mid_done and ev_done_flag and len(ev_done_evs) == 1
        ))

        # 8. Health schema + strict GPU fault regex + strict journal JSON parsing.
        fake_health = {
            "status": "ready",
            "capabilities": {"vision": True},
            "models": {mid: {"state": "ready", "vram_mib": 1000} for mid in MODEL_IDS},
        }
        check("health_schema_ready_check", health_ready(fake_health))
        required_fault_samples = [
            "Timedout job on engine 0", "xe job timed out after 2000ms", "DEVICE_LOST during exec",
            "XE_EXEC_QUEUE submit failure", "DRM_IOCTL ioctl failed", "page fault at 0xdead",
            "Fault response from GuC", "CAT error in firmware", "engine reset failed", "GPU HANG detected",
            "GPU coredump captured", "Xe device coredump has been created", "GuC firmware reset",
            "catastrophic error on device", "Engine error status 0x10",
        ]
        check("gpu_fault_regex_matching", (
            all(bool(GPU_FAULT_RE.search(s)) for s in required_fault_samples)
            and bool(GPU_FAULT_RE.search("xe 0000:43:00.0: [drm] Xe fault response: job timed out"))
            and not GPU_FAULT_RE.search("[universal_server] Ready: studio models ready")
            and not GPU_FAULT_RE.search("loaded pinned model qwen3-4b-q4km")
        ))

        j_cursor, j_faults = parse_journal_json_lines(
            json.dumps({"__CURSOR": "c-1", "MESSAGE": "boot ok"}) + "\n"
            + json.dumps({"__CURSOR": "c-2", "MESSAGE": "xe: Timedout job"}) + "\n",
            "c-0",
        )
        bad_journal_rejected = 0
        for bad_text in (
            '{"__CURSOR": "c-9", "MESSAGE": "ok"}\nthis is not json\n',
            '["not", "a", "dict"]\n',
            '{unterminated\n',
        ):
            try:
                parse_journal_json_lines(bad_text, "c-0")
            except RuntimeError:
                bad_journal_rejected += 1
        check("journal_malformed_fails_closed_and_faults_parse", (
            j_cursor == "c-2" and len(j_faults) == 1 and bad_journal_rejected == 3
        ))

        # 9. P1 regressions: fatal_error cannot pass; barge-in stray deltas; colors; baseline/orphans; signals.
        partial_checks = {"startup_all_ready_vision_voice": True, "wl1_main_llm": True}
        fatal_pass = finalize_pass(partial_checks, "RuntimeError: post-startup failure")
        all_true_checks = {name: True for name in REQUIRED_CHECK_NAMES}
        check("fatal_error_after_startup_forces_pass_false", (
            not fatal_pass
            and all(partial_checks[name] is False for name in POST_WORKLOAD_CHECK_NAMES if name != "wl1_main_llm")
            and not finalize_pass(dict(all_true_checks), "RuntimeError: late failure")
            and not finalize_pass({"a": True}, None)
            and finalize_pass(dict(all_true_checks), None)
        ))

        barge_clean = barge_in_verdict("cancelled", 42.0, pre_done_audio_deltas=5, post_done_audio_deltas=0, response_id="r1")
        barge_stray = barge_in_verdict("cancelled", 42.0, pre_done_audio_deltas=2, post_done_audio_deltas=1, response_id="r1")
        barge_not_cancelled = barge_in_verdict("completed", 42.0, 0, 0, "r1")
        check("barge_in_pre_vs_post_done_deltas", (
            barge_clean["ok"] and barge_clean["pre_done_audio_deltas"] == 5
            and not barge_stray["ok"] and not barge_not_cancelled["ok"]
        ))

        check("vision_strict_color_words", (
            vision_color_ok("Red.", "red") and vision_color_ok("The color is blue", "blue")
            and not vision_color_ok("red or blue", "red") and not vision_color_ok("red or blue", "blue")
            and not vision_color_ok("colored", "red") and not vision_color_ok("colored", "blue")
            and not vision_color_ok("It is blue", "red") and not vision_color_ok("reddish", "red")
        ))

        baseline_pids = {101}
        raw_engines = {
            "qwen3.5-4b-q4km": [{"pid": 101, "starttime": 1, "ppid": 1, "state": "S"},
                                  {"pid": 202, "starttime": 2, "ppid": 50, "state": "S"}],
            "qwen3-4b-q4km": [{"pid": 101, "starttime": 1, "ppid": 1, "state": "S"}],
        }
        filtered_engines = exclude_baseline_pids_from_engines(raw_engines, baseline_pids)
        d_tmp = tmp / "fake_tmp"
        d_shm = tmp / "fake_dev_shm"
        d_tmp.mkdir()
        d_shm.mkdir()
        (d_tmp / "arcane-img-pre").write_text("old")
        pre_names = arcane_img_names([str(d_tmp), str(d_shm)])
        (d_shm / "arcane-img-leak").write_text("new")
        (d_shm / "other-file").write_text("ignore")
        post_names = arcane_img_names([str(d_tmp), str(d_shm)])
        leaks = leaked_img_names(pre_names, post_names)
        orphans1, ok_orph1 = evaluate_orphan_cleanup([{"surviving_pids": [555]}], [], [])
        orphans2, ok_orph2 = evaluate_orphan_cleanup([{"surviving_pids": []}], [4321], [8765])
        orphans3, ok_orph3 = evaluate_orphan_cleanup([{"surviving_pids": []}], [], [])
        check("baseline_pid_exclusion_and_tmp_shm_leak_helper", (
            [p["pid"] for p in filtered_engines["qwen3.5-4b-q4km"]] == [202]
            and filtered_engines["qwen3-4b-q4km"] == []
            and pre_names == {f"{d_tmp}/arcane-img-pre"}
            and leaks == [f"{d_shm}/arcane-img-leak"]
            and not ok_orph1 and orphans1 == [555]
            and not ok_orph2 and orphans2 == [4321, 8765]
            and ok_orph3 and orphans3 == []
        ))
        shutil.rmtree(d_tmp)
        shutil.rmtree(d_shm)

        orig_term = signal.getsignal(signal.SIGTERM)
        orig_int = signal.getsignal(signal.SIGINT)
        saved_sigs = install_signal_handlers()
        raised_kb = False
        try:
            installed = signal.getsignal(signal.SIGTERM)
            try:
                installed(signal.SIGTERM, None)  # type: ignore[operator]
            except KeyboardInterrupt:
                raised_kb = True
        finally:
            restore_signal_handlers(saved_sigs)
        check("signal_handlers_raise_keyboardinterrupt_and_restore", (
            raised_kb and signal.getsignal(signal.SIGTERM) == orig_term
            and signal.getsignal(signal.SIGINT) == orig_int and set(saved_sigs) == {signal.SIGTERM, signal.SIGINT}
        ))

        # 10. Receipt JSON + Markdown generation works and never leaks token.
        fake_receipt = {
            "timestamp_utc": "2026-12-29T00:00:00Z",
            "pass": True,
            "card": "0",
            "token_file_mode": "0o600",
            "checks": {"a": True, "b": True},
            "check_details": {"a": "ok", "b": "ok"},
            "workloads": {"wl1_main_llm": {"ok": True, "latency_ms": 12.3, "reply": "Paris"}},
            "coresident": {"all_still_ready": True, "evictions_or_reloads": 0, "leaked_img_files": 0,
                           "TOTAL_NEW_GPU_FAULTS": 0, "log_fault_count": 0, "orphan_processes": 0},
        }
        rp_dir = tmp / "receipts"
        jpath, mpath = write_receipts(rp_dir, fake_receipt, token=tok)
        back = json.loads(jpath.read_text(encoding="utf-8"))
        md_text = mpath.read_text(encoding="utf-8")
        check("receipt_json_and_md_written", (
            back["pass"] is True and "| Check | Result | Detail |" in md_text and "**PASS**" in md_text
            and tok not in jpath.read_text() and tok not in md_text
        ))
        expected_tmp_files = {
            tok_path, cfg_file, rp_dir / "studio_coresident_receipt.json",
            rp_dir / "studio_coresident_receipt.md",
        }
        check("zero_leaked_files_in_selftest_tmp", set(tmp.rglob("*")) - {rp_dir} == expected_tmp_files)

    # After TemporaryDirectory context exit, no self-test temp directory remains.
    leftover = [p for p in Path(tempfile.gettempdir()).glob("bench_studio_selftest_*") if p.exists()]
    check("zero_leaked_selftest_tempdirs", len(leftover) == 0)

    print(json.dumps({"self_test": "PASS", "checks": passed, "count": len(passed)}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        return run_self_test(args)
    return run_live(args)


if __name__ == "__main__":
    raise SystemExit(main())
