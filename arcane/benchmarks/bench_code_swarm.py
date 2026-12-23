#!/usr/bin/env python3
"""Reproducible 6-card Code-Swarm benchmark and profiler harness for Arcane.

Pure Python 3 stdlib (no aiohttp/httpx). Measures aggregate prompt processing,
aggregate output decode throughput, prefix-cache reuse, latency percentiles,
per-replica routing distribution, per-card VRAM, and kernel GPU faults across
multi-replica and continuous-batch (--slots) serving topologies.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import dataclass
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENGINE_BIN = REPO_ROOT / "arcane" / "build" / "b70_engine"
DEFAULT_SERVER_SCRIPT = REPO_ROOT / "arcane" / "serve" / "universal_server.py"
DEFAULT_SETVARS = "/opt/intel/oneapi/setvars.sh"
DEFAULT_NEO_DIR = "/mnt/fast-ai/neo-26.44/root/usr"

GPU_FAULT_RE = re.compile(
    r"xe .*fault|GPU hang|pagefault|catastrophic|CAT error|engine reset|reset failed|coredump|DMAR|AER|gpu_reset",
    re.IGNORECASE,
)

# Model presets matching local /mnt/fast-ai/llm-models layout.
MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "qwen4-xebit4": {
        "model": "/mnt/fast-ai/llm-models/Qwen4-35B-A3B-XeBit4",
        "dflash": "/mnt/fast-ai/llm-models/DBlaze-FT-Qwen4-35B-A3B",
        "drafter_kind": "dflash",
        "default_ctx": 16384,
        "arch": "qwen4exp",
    },
    "qwen4-q4kxl": {
        "model": "/mnt/fast-ai/llm-models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        "dflash": "/mnt/fast-ai/llm-models/DBlaze-FT-Qwen4-35B-A3B",
        "drafter_kind": "dflash",
        "default_ctx": 16384,
        "arch": "qwen4exp",
    },
    "inkling2": {
        "model": "/mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ4_XS.gguf",
        "draft": "/mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/dflash2-Inkling-2-Mini-Q8_0.gguf",
        "drafter_kind": "draft_single",
        "default_ctx": 16384,
        "arch": "inkling2",
    },
    "deepseek41-iq2": {
        "model": "/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf",
        "ple": "/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file",
        "draft": "/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf",
        "spec": 5,
        "drafter_kind": "dspark",
        "default_ctx": 32768,
        "arch": "deepseek41",
    },
    "deepseek41-q3kxl": {
        "model": "/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/UD-Q3_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q3_K_XL-00001-of-00008.gguf",
        "ple": "/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file",
        "draft": "/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf",
        "spec": 5,
        "drafter_kind": "dspark",
        "default_ctx": 32768,
        "arch": "deepseek41",
    },
}

TOPOLOGY_REPLICA_CARDS: dict[str, str] = {
    "6x1": "0;1;2;3;4;5",
    "3x2": "0,1;2,3;4,5",
    "1x6": "0,1,2,3,4,5",
    "2x2": "0,1;2,3",
    "1x4": "0,1,2,3",
    "1x2": "0,1",
    "1x1": "0",
}

TASK_TEMPLATES = (
    (
        "code_review",
        "Review the module excerpt above for concurrency bugs, off-by-one errors, "
        "integer overflow, and missing resource cleanup. List concrete issues with "
        "line-level fixes and provide a clean replacement snippet.",
    ),
    (
        "unit_test",
        "Write focused unit tests covering boundary conditions, malformed inputs, "
        "error propagation, and empty/single-element edge cases for the functions "
        "shown above. Output complete runnable test code with brief comments.",
    ),
    (
        "refactor",
        "Refactor the longest helper function above to reduce branching and eliminate "
        "repeated boilerplate while keeping behavior and error handling identical. "
        "Return the refactored function and explain the invariants preserved.",
    ),
    (
        "bug_fix",
        "Identify the most subtle failure mode under partial I/O, cancellation, or "
        "concurrent callers in the excerpt above. Provide a minimal unified diff "
        "style patch and explain why it prevents the failure without regressions.",
    ),
    (
        "optimize",
        "Suggest the highest-impact CPU/memory allocation or lookup optimization for "
        "the hot path in the excerpt above without changing observable semantics. "
        "Show the optimized implementation and state its complexity.",
    ),
    (
        "docstring_audit",
        "Document the public interface, thread-safety assumptions, ownership rules, "
        "and failure contracts for the classes and functions above. Output concise "
        "docstrings and type-checked signatures.",
    ),
)

_SYSTEM_PROMPT = (
    "You are a senior systems engineer working inside a GPU inference repository. "
    "Be precise, concise, and produce accurate C++/Python code without filler."
)

_CHARS_PER_TOKEN = 3.0
_SHARED_PREFIX_FRAC = 0.86


def _synthetic_source_chunks() -> list[tuple[str, str]]:
    chunks: list[tuple[str, str]] = []
    for idx in range(24):
        body_lines = [
            f"// Synthetic fallback module {idx:02d}",
            f"struct RingSlot{idx} {{",
            "    int id = -1;",
            "    int pos = 0;",
            "    bool active = false;",
            "    size_t capacity = 0;",
            "    double last_ts = 0.0;",
            "};",
            f"inline int advance_slot_{idx}(RingSlot{idx}& s, int n, int limit) {{",
            "    if (!s.active || n <= 0 || s.pos + n > limit) return -1;",
            "    const int prev = s.pos;",
            "    s.pos += n;",
            "    s.last_ts += static_cast<double>(n) * 0.125;",
            "    return prev;",
            "}",
            f"inline bool validate_window_{idx}(int start, int length, int ctx) {{",
            "    if (start < 0 || length < 0 || ctx <= 0) return false;",
            "    return start <= ctx && length <= ctx - start;",
            "}",
        ]
        chunks.append((f"synthetic/module_{idx:02d}.hpp", "\n".join(body_lines) + "\n"))
    return chunks


def load_source_corpus(root: Path = REPO_ROOT, max_file_bytes: int = 32768) -> list[tuple[str, str]]:
    """Load deterministic C++/Python source excerpts from arcane/ (or synthetic fallback)."""
    search_root = root / "arcane"
    exts = {".py", ".hpp", ".cpp", ".h"}
    skip_parts = {"build", "__pycache__", ".git", "node_modules"}
    corpus: list[tuple[str, str]] = []
    if search_root.is_dir():
        candidates: list[Path] = []
        for path in search_root.rglob("*"):
            if not path.is_file() or path.suffix not in exts:
                continue
            if any(part in skip_parts for part in path.parts):
                continue
            candidates.append(path)
        candidates.sort(key=lambda p: p.as_posix())
        for path in candidates:
            try:
                raw = path.read_bytes()[:max_file_bytes]
                text = raw.decode("utf-8", errors="replace").strip()
            except OSError:
                continue
            if len(text) < 256:
                continue
            # Skip dense lookup-table / hex-heavy files that tokenize far tighter than normal code.
            if text.count("0x") > 40 or sum(1 for ch in text if ch.isdigit()) > len(text) // 4:
                continue
            rel = path.relative_to(root).as_posix()
            corpus.append((rel, text + "\n"))
            if len(corpus) >= 160:
                break
    if not corpus:
        corpus = _synthetic_source_chunks()
    return corpus


def _slice_corpus_chars(
    corpus: list[tuple[str, str]],
    start_idx: int,
    target_chars: int,
    tag: str,
) -> str:
    """Deterministically pack repo file slices until target_chars is reached."""
    if target_chars <= 0:
        return ""
    parts: list[str] = []
    used = 0
    n = len(corpus)
    offset = 0
    cycle = 0
    while used < target_chars:
        rel, text = corpus[(start_idx + offset) % n]
        header = f"\n### File: {rel} (slice {tag}:{cycle})\n```\n"
        footer = "\n```\n"
        budget = target_chars - used - len(header) - len(footer)
        if budget <= 0:
            break
        snippet = text[:budget]
        if len(snippet) < len(text):
            nl = snippet.rfind("\n")
            if nl > max(0, budget // 2):
                snippet = snippet[: nl + 1]
        block = f"{header}{snippet}{footer}"
        parts.append(block)
        used += len(block)
        offset += 1
        if offset % n == 0:
            cycle += 1
    out = "".join(parts)
    if len(out) > target_chars:
        out = out[:target_chars]
    return out


def build_prompt_messages(
    *,
    workload: str,
    count: int,
    prompt_tokens: int,
    corpus: list[tuple[str, str]] | None = None,
    seed: int = 0,
) -> list[list[dict[str, str]]]:
    """Build deterministic code-swarm chat messages for independent or shared_prefix workloads."""
    if workload not in ("independent", "shared_prefix"):
        raise ValueError(f"Unsupported workload {workload!r}; expected 'independent' or 'shared_prefix'")
    if count < 1:
        raise ValueError(f"count must be >= 1 (got {count})")
    if prompt_tokens < 64:
        raise ValueError(f"prompt_tokens must be >= 64 (got {prompt_tokens})")
    src = corpus if corpus is not None else load_source_corpus()
    if not src:
        raise ValueError("load_source_corpus returned no entries")
    target_chars = max(256, int(round(prompt_tokens * _CHARS_PER_TOKEN)) - len(_SYSTEM_PROMPT))

    prompts: list[list[dict[str, str]]] = []
    if workload == "shared_prefix":
        prefix_chars = int(target_chars * _SHARED_PREFIX_FRAC)
        suffix_chars = max(256, target_chars - prefix_chars)
        shared_repo = _slice_corpus_chars(src, seed % len(src), prefix_chars, tag=f"shared-s{seed}")
        shared_header = (
            "Shared repository context bundle for swarm analysis:\n"
            f"{shared_repo}\n"
            "---\n"
        )
        for i in range(count):
            kind, instruction = TASK_TEMPLATES[(seed + i) % len(TASK_TEMPLATES)]
            task_id = hashlib.blake2b(f"shared:{seed}:{prompt_tokens}:{i}".encode(), digest_size=6).hexdigest()
            focus_start = (seed + i * 7 + len(src) // 2) % len(src)
            focus_budget = max(0, suffix_chars - len(instruction) - 180)
            focus_slice = _slice_corpus_chars(src, focus_start, focus_budget, tag=f"task-{i}") if focus_budget > 120 else ""
            user_text = (
                f"{shared_header}"
                f"Task ID: {task_id} | Category: {kind} | Request #{i}\n"
                f"{focus_slice}\n"
                f"Request: {instruction}\n"
                f"Tag your final answer header with [{task_id}]."
            )
            prompts.append([
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ])
    else:
        stride = max(3, len(src) // max(count, 1))
        for i in range(count):
            kind, instruction = TASK_TEMPLATES[(seed + i) % len(TASK_TEMPLATES)]
            task_id = hashlib.blake2b(f"indep:{seed}:{prompt_tokens}:{i}".encode(), digest_size=6).hexdigest()
            body_budget = max(128, target_chars - len(instruction) - 160)
            start_idx = (seed + i * stride) % len(src)
            # Unique task banner at the very front guarantees zero accidental shared prefix.
            user_text = (
                f"Task ID: {task_id} | Independent Swarm Job #{i} | Category: {kind}\n"
                f"{_slice_corpus_chars(src, start_idx, body_budget, tag=f'indep-{task_id}')}\n"
                f"Request: {instruction}\n"
                f"Tag your final answer header with [{task_id}]."
            )
            prompts.append([
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ])
    return prompts


def parse_int_list(raw: str) -> list[int]:
    vals: list[int] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        v = int(s)
        if v <= 0:
            raise ValueError(f"Expected positive integer, got {v}")
        vals.append(v)
    if not vals:
        raise ValueError(f"Empty integer list: {raw!r}")
    return vals


def parse_csv_choices(raw: str, valid: tuple[str, ...]) -> list[str]:
    vals: list[str] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        if s not in valid:
            raise ValueError(f"Invalid value {s!r}; expected one of {', '.join(valid)}")
        vals.append(s)
    if not vals:
        raise ValueError(f"Empty choice list: {raw!r}")
    return vals


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    rank = (pct / 100.0) * (len(xs) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (rank - lo)


def parse_topology(topology: str) -> tuple[str, list[int]]:
    if topology in TOPOLOGY_REPLICA_CARDS:
        rc = TOPOLOGY_REPLICA_CARDS[topology]
    elif ";" in topology or "," in topology:
        rc = topology.strip()
    else:
        raise ValueError(f"Unsupported topology {topology!r}; expected one of {', '.join(TOPOLOGY_REPLICA_CARDS)} or explicit replica-cards")
    card_ids: list[int] = []
    for grp in rc.split(";"):
        for c in grp.split(","):
            s = c.strip()
            if s.isdigit():
                card_ids.append(int(s))
    if not card_ids:
        raise ValueError(f"No valid card indices parsed from topology {topology!r}")
    return rc, sorted(set(card_ids))


def build_server_cmd(
    *,
    preset: str,
    topology: str,
    slots: int,
    mode: str,
    kv: str = "auto",
    drafter: str = "auto",
    ctx: int | None = None,
    host: str = "127.0.0.1",
    port: int = 8001,
    engine_bin: str | Path = DEFAULT_ENGINE_BIN,
    server_script: str | Path = DEFAULT_SERVER_SCRIPT,
    max_in_flight: int = 256,
    model_name: str | None = None,
    extra_server_args: list[str] | None = None,
) -> tuple[list[str], list[int]]:
    """Build a valid universal_server.py command line for a named preset."""
    if preset not in MODEL_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; expected one of {', '.join(MODEL_PRESETS)}")
    if slots < 1 or slots > 64:
        raise ValueError(f"slots must be 1..64 (got {slots})")
    if mode not in ("lossless", "balanced", "speed"):
        raise ValueError(f"Invalid mode {mode!r}")
    if kv not in ("auto", "f16", "q8", "q8_0"):
        raise ValueError(f"Invalid kv {kv!r}")
    if drafter not in ("auto", "none", "dflash", "dspark"):
        raise ValueError(f"Invalid drafter {drafter!r}")

    cfg = MODEL_PRESETS[preset]
    rc, card_ids = parse_topology(topology)
    n_replicas = len([g for g in rc.split(";") if g.strip()])
    eff_ctx = ctx if ctx is not None else int(cfg["default_ctx"])
    eff_name = model_name or preset

    cmd = [
        sys.executable,
        "-B",
        str(server_script),
        "--engine-bin", str(engine_bin),
        "--model", str(cfg["model"]),
        "--model-name", eff_name,
        "--replica-cards", rc,
        "--replicas", str(n_replicas),
        "--ctx", str(eff_ctx),
        "--slots", str(slots),
        "--mode", mode,
        "--host", host,
        "--port", str(port),
        "--max-in-flight", str(max_in_flight),
    ]
    if kv != "auto":
        cmd += ["--kv", kv]
    if cfg.get("ple"):
        cmd += ["--ple", str(cfg["ple"])]

    dkind = cfg["drafter_kind"]
    if cfg["arch"] == "deepseek41":
        if not 1 <= slots <= 32:
            raise ValueError(f"Preset {preset!r} supports --slots 1..32 (got {slots})")
        if kv in ("q8", "q8_0"):
            raise ValueError(f"Preset {preset!r} supports FP16 KV only (got --kv {kv})")
    if drafter == "none":
        cmd += ["--mtp", "0"]
    else:
        if dkind == "dflash" and drafter in ("auto", "dflash") and slots <= 8:
            cmd += ["--dflash", str(cfg["dflash"])]
        elif dkind == "draft_single" and drafter in ("auto", "dflash") and slots == 1:
            cmd += ["--draft", str(cfg["draft"])]
        elif dkind == "dspark" and drafter in ("auto", "dspark") and slots == 1:
            cmd += ["--draft", str(cfg["draft"]), "--spec", str(cfg["spec"])]
        elif drafter != "auto":
            raise ValueError(f"Drafter {drafter!r} is incompatible with preset {preset!r} and slots={slots}")
    if extra_server_args:
        cmd += list(extra_server_args)
    return cmd, card_ids


def build_runtime_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build runtime environment with oneAPI + Level Zero v2 + NEO 26.44 overrides."""
    env = dict(base_env if base_env is not None else os.environ)
    env["ZE_ENABLE_PCI_ID_DEVICE_ORDER"] = "1"
    env["ZES_ENABLE_SYSMAN"] = "1"
    env["SYCL_UR_USE_LEVEL_ZERO_V2"] = "1"
    env["UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD"] = "1"

    neo_lib = f"{DEFAULT_NEO_DIR}/lib/x86_64-linux-gnu"
    neo_local = f"{DEFAULT_NEO_DIR}/local/lib"
    neo_driver = f"{neo_lib}/libze_intel_gpu.so.1"
    if Path(neo_driver).is_file():
        old_ld = env.get("LD_LIBRARY_PATH", "")
        parts = [p for p in (neo_lib, neo_local) if Path(p).is_dir()]
        if old_ld:
            parts.append(old_ld)
        env["LD_LIBRARY_PATH"] = ":".join(parts)
        env["ZE_ENABLE_ALT_DRIVERS"] = neo_driver

    if Path(DEFAULT_SETVARS).is_file():
        try:
            proc = subprocess.run(
                [
                    "bash", "-c",
                    f"source {DEFAULT_SETVARS} --force >/dev/null 2>&1 && env -0",
                ],
                env=env,
                capture_output=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                for entry in proc.stdout.split(b"\0"):
                    if b"=" not in entry:
                        continue
                    k_b, v_b = entry.split(b"=", 1)
                    k = k_b.decode("utf-8", errors="ignore")
                    v = v_b.decode("utf-8", errors="ignore")
                    if k in ("LD_LIBRARY_PATH", "PATH", "ONEAPI_ROOT", "CMPLR_ROOT", "OCL_ICD_FILENAMES"):
                        if k == "LD_LIBRARY_PATH" and Path(neo_driver).is_file():
                            env[k] = f"{neo_lib}:{neo_local}:{v}"
                        else:
                            env[k] = v
        except (OSError, subprocess.TimeoutExpired):
            pass
    return env


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _get_journal_cursor() -> str | None:
    try:
        proc = subprocess.run(
            ["journalctl", "-k", "-n", "1", "--show-cursor", "--no-pager"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return None
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("-- cursor:"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.TimeoutExpired):
        return None
    return None


def _count_new_gpu_faults(cursor: str | None) -> tuple[int, list[str], bool]:
    if not cursor:
        return 0, [], False
    try:
        proc = subprocess.run(
            ["journalctl", "-k", f"--after-cursor={cursor}", "--no-pager"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0:
            return 0, [], False
        hits = [ln for ln in proc.stdout.splitlines() if GPU_FAULT_RE.search(ln)]
        return len(hits), hits[:20], True
    except (OSError, subprocess.TimeoutExpired):
        return 0, [], False


def probe_vram_gib(card_ids: list[int]) -> dict[str, float]:
    out: dict[str, float] = {}
    for cid in card_ids:
        try:
            proc = subprocess.run(
                ["xpu-smi", "stats", "-d", str(cid), "-j"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                continue
            data = json.loads(proc.stdout)
            mem = data.get("memory") or {}
            used_mib_obj = mem.get("used_mib") or {}
            vals: list[float] = []
            if isinstance(used_mib_obj, dict):
                for tile_val in used_mib_obj.values():
                    if isinstance(tile_val, dict) and isinstance(tile_val.get("current"), (int, float)):
                        vals.append(float(tile_val["current"]))
                    elif isinstance(tile_val, (int, float)):
                        vals.append(float(tile_val))
            if vals:
                out[str(cid)] = round(sum(vals) / 1024.0, 3)
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError, ValueError):
            continue
    return out


def _http_get_json(base_url: str, path: str, timeout: float = 15.0) -> dict[str, Any]:
    parsed = urlsplit(base_url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    if prefix.endswith("/v1"):
        prefix = prefix[:-3]
    full_path = f"{prefix}{path}"
    conn = conn_cls(parsed.hostname or "127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", full_path)
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"GET {full_path} returned HTTP {resp.status}: {body[:200]!r}")
        return json.loads(body.decode("utf-8"))
    finally:
        conn.close()


def _check_engine_idle() -> None:
    proc = subprocess.run(["pgrep", "-x", "b70_engine"], capture_output=True, text=True, timeout=5, check=False)
    if proc.returncode == 0 and proc.stdout.strip():
        raise RuntimeError(f"Existing b70_engine process(es) active: {proc.stdout.strip().replace(chr(10), ', ')}")


def wait_for_server_ready(
    base_url: str,
    timeout_s: float = 600.0,
    proc: subprocess.Popen[Any] | None = None,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server exited early with returncode={proc.returncode}")
        try:
            health = _http_get_json(base_url, "/health", timeout=5.0)
            replicas = int(health.get("replicas", 1))
            ready = int(health.get("ready_replicas", 0))
            if health.get("status") == "ready" and ready >= replicas:
                return health
            last_err = f"status={health.get('status')} ready={ready}/{replicas}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(1.0)
    raise TimeoutError(f"Server at {base_url} did not become ready within {timeout_s}s ({last_err})")


def _diff_health_stats(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, Any]:
    if not after:
        return {}
    b_map = {int(r.get("index", i)): r for i, r in enumerate((before or {}).get("replica_status") or [])}
    per_rep: dict[str, dict[str, int]] = {}
    totals = {
        "wide_steps": 0,
        "wide_chunk_steps": 0,
        "wide_mtp_tokens": 0,
        "wide_output_tokens": 0,
        "wide_prefill_positions": 0,
        "requests_delta": 0,
        "tokens_delta": 0,
        "max_batch_seen": 0,
    }
    for i, r in enumerate(after.get("replica_status") or []):
        idx = int(r.get("index", i))
        b = b_map.get(idx, {})
        d_req = int(r.get("requests_total", 0)) - int(b.get("requests_total", 0))
        d_tok = int(r.get("tokens_generated", 0)) - int(b.get("tokens_generated", 0))
        d_ws = int(r.get("wide_steps", 0)) - int(b.get("wide_steps", 0))
        d_wcs = int(r.get("wide_chunk_steps", 0)) - int(b.get("wide_chunk_steps", 0))
        d_wmt = int(r.get("wide_mtp_tokens", 0)) - int(b.get("wide_mtp_tokens", 0))
        d_wot = int(r.get("wide_output_tokens", 0)) - int(b.get("wide_output_tokens", 0))
        d_wpp = int(r.get("wide_prefill_positions", 0)) - int(b.get("wide_prefill_positions", 0))
        mb = int(r.get("max_batch_seen", 0))
        per_rep[str(idx)] = {
            "requests": d_req,
            "tokens": d_tok,
            "wide_steps": d_ws,
            "wide_chunk_steps": d_wcs,
            "wide_mtp_tokens": d_wmt,
            "max_batch_seen": mb,
        }
        totals["requests_delta"] += d_req
        totals["tokens_delta"] += d_tok
        totals["wide_steps"] += d_ws
        totals["wide_chunk_steps"] += d_wcs
        totals["wide_mtp_tokens"] += d_wmt
        totals["wide_output_tokens"] += d_wot
        totals["wide_prefill_positions"] += d_wpp
        totals["max_batch_seen"] = max(totals["max_batch_seen"], mb)
    return {"totals": totals, "per_replica": per_rep}


@dataclass
class RequestResult:
    idx: int
    ok: bool
    start_t: float
    first_tok_t: float | None
    end_t: float
    ttft_ms: float | None
    itl_ms: list[float]
    e2e_ms: float
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    replica: str
    finish_reason: str
    error: str = ""


def _build_chat_payload(
    *,
    model_name: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    reasoning_effort: str,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort == "off":
        payload["enable_thinking"] = False
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        payload["enable_thinking"] = True
        payload["reasoning_effort"] = reasoning_effort
        payload["chat_template_kwargs"] = {
            "enable_thinking": True,
            "reasoning_effort": reasoning_effort,
        }
    return payload


def run_streaming_request(
    *,
    base_url: str,
    model_name: str,
    idx: int,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    reasoning_effort: str,
    timeout_s: float = 300.0,
) -> RequestResult:
    parsed = urlsplit(base_url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    req_path = f"{prefix}/v1/chat/completions" if not prefix.endswith("/v1") else f"{prefix}/chat/completions"
    body = json.dumps(_build_chat_payload(
        model_name=model_name,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
    )).encode("utf-8")

    start_t = time.perf_counter()
    first_tok_t: float | None = None
    prev_tok_t: float | None = None
    itl_ms: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    saw_usage = False
    chunk_count = 0
    replica = ""
    finish_reason = ""
    saw_done = False
    deadline = start_t + timeout_s

    conn = conn_cls(parsed.hostname or "127.0.0.1", port, timeout=timeout_s)
    try:
        conn.request("POST", req_path, body=body, headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        resp = conn.getresponse()
        replica = resp.getheader("X-Arcane-Replica") or ""
        if resp.status != 200:
            err_raw = resp.read().decode("utf-8", errors="replace")[:400]
            end_t = time.perf_counter()
            return RequestResult(
                idx=idx, ok=False, start_t=start_t, first_tok_t=None, end_t=end_t,
                ttft_ms=None, itl_ms=[], e2e_ms=(end_t - start_t) * 1000.0,
                prompt_tokens=0, completion_tokens=0, cached_tokens=0,
                replica=replica, finish_reason="", error=f"HTTP {resp.status}: {err_raw}",
            )
        while True:
            if time.perf_counter() >= deadline:
                end_t = time.perf_counter()
                return RequestResult(
                    idx=idx, ok=False, start_t=start_t, first_tok_t=first_tok_t, end_t=end_t,
                    ttft_ms=(first_tok_t - start_t) * 1000.0 if first_tok_t is not None else None,
                    itl_ms=itl_ms, e2e_ms=(end_t - start_t) * 1000.0,
                    prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                    cached_tokens=cached_tokens, replica=replica, finish_reason=finish_reason,
                    error=f"overall request deadline exceeded ({timeout_s}s)",
                )
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                saw_done = True
                break
            try:
                ev = json.loads(data_str)
            except json.JSONDecodeError as exc:
                end_t = time.perf_counter()
                return RequestResult(
                    idx=idx, ok=False, start_t=start_t, first_tok_t=first_tok_t, end_t=end_t,
                    ttft_ms=(first_tok_t - start_t) * 1000.0 if first_tok_t is not None else None,
                    itl_ms=itl_ms, e2e_ms=(end_t - start_t) * 1000.0,
                    prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                    cached_tokens=cached_tokens, replica=replica, finish_reason=finish_reason,
                    error=f"malformed SSE JSON: {exc}: {data_str[:120]}",
                )
            if "error" in ev:
                end_t = time.perf_counter()
                return RequestResult(
                    idx=idx, ok=False, start_t=start_t, first_tok_t=first_tok_t, end_t=end_t,
                    ttft_ms=(first_tok_t - start_t) * 1000.0 if first_tok_t is not None else None,
                    itl_ms=itl_ms, e2e_ms=(end_t - start_t) * 1000.0,
                    prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                    cached_tokens=cached_tokens, replica=replica, finish_reason=finish_reason,
                    error=json.dumps(ev["error"])[:300],
                )
            usage = ev.get("usage")
            if usage is not None:
                if not isinstance(usage, dict):
                    raise ValueError("invalid SSE usage: expected object")
                prompt = usage.get("prompt_tokens")
                completion = usage.get("completion_tokens")
                if type(prompt) is not int or prompt < 0 or type(completion) is not int or completion < 0:
                    raise ValueError("invalid SSE usage: prompt_tokens and completion_tokens must be nonnegative integers")
                if "total_tokens" in usage:
                    total = usage["total_tokens"]
                    if type(total) is not int or total != prompt + completion:
                        raise ValueError("invalid SSE usage: total_tokens does not equal prompt + completion")
                ptd = usage.get("prompt_tokens_details")
                if ptd is not None and not isinstance(ptd, dict):
                    raise ValueError("invalid SSE usage: prompt_tokens_details must be an object")
                cached = ptd.get("cached_tokens") if ptd is not None else None
                if cached is not None and (type(cached) is not int or not 0 <= cached <= prompt):
                    raise ValueError("invalid SSE usage: cached_tokens must be an integer between zero and prompt_tokens")
                # Commit the counters together; zero is a real count, not a fallback.
                prompt_tokens, completion_tokens = prompt, completion
                cached_tokens = cached if cached is not None else 0
                saw_usage = True
            choices = ev.get("choices") or []
            if choices:
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    finish_reason = str(ch0["finish_reason"])
                delta = ch0.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    now = time.perf_counter()
                    chunk_count += 1
                    if first_tok_t is None:
                        first_tok_t = now
                    elif prev_tok_t is not None:
                        itl_ms.append((now - prev_tok_t) * 1000.0)
                    prev_tok_t = now
        end_t = time.perf_counter()
        if finish_reason == "error":
            return RequestResult(
                idx=idx, ok=False, start_t=start_t, first_tok_t=first_tok_t, end_t=end_t,
                ttft_ms=(first_tok_t - start_t) * 1000.0 if first_tok_t is not None else None,
                itl_ms=itl_ms, e2e_ms=(end_t - start_t) * 1000.0,
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                cached_tokens=cached_tokens, replica=replica, finish_reason=finish_reason,
                error="stream ended with finish_reason=error",
            )
        if not saw_done or not finish_reason:
            return RequestResult(
                idx=idx, ok=False, start_t=start_t, first_tok_t=first_tok_t, end_t=end_t,
                ttft_ms=(first_tok_t - start_t) * 1000.0 if first_tok_t is not None else None,
                itl_ms=itl_ms, e2e_ms=(end_t - start_t) * 1000.0,
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                cached_tokens=cached_tokens, replica=replica, finish_reason=finish_reason,
                error=f"incomplete stream (saw_done={saw_done}, finish_reason={finish_reason!r})",
            )
        if not saw_usage:
            return RequestResult(
                idx=idx, ok=False, start_t=start_t, first_tok_t=first_tok_t, end_t=end_t,
                ttft_ms=(first_tok_t - start_t) * 1000.0 if first_tok_t is not None else None,
                itl_ms=itl_ms, e2e_ms=(end_t - start_t) * 1000.0,
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                cached_tokens=cached_tokens, replica=replica, finish_reason=finish_reason,
                error="missing usage object in SSE stream",
            )
        return RequestResult(
            idx=idx, ok=True, start_t=start_t, first_tok_t=first_tok_t, end_t=end_t,
            ttft_ms=(first_tok_t - start_t) * 1000.0 if first_tok_t is not None else None,
            itl_ms=itl_ms, e2e_ms=(end_t - start_t) * 1000.0,
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            cached_tokens=cached_tokens, replica=replica, finish_reason=finish_reason,
        )
    except Exception as exc:
        end_t = time.perf_counter()
        return RequestResult(
            idx=idx, ok=False, start_t=start_t, first_tok_t=first_tok_t, end_t=end_t,
            ttft_ms=(first_tok_t - start_t) * 1000.0 if first_tok_t is not None else None,
            itl_ms=itl_ms, e2e_ms=(end_t - start_t) * 1000.0,
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            cached_tokens=cached_tokens, replica=replica, finish_reason=finish_reason,
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        conn.close()


def summarize_cell(
    results: list[RequestResult],
    *,
    wall_s: float,
    concurrency: int,
    workload: str,
    prompt_tokens_target: int,
    max_tokens: int,
    prime_ttft_ms: float | None = None,
    prime_prompt_tokens: int | None = None,
    prime_ok: bool | None = None,
    health_delta: dict[str, Any] | None = None,
    vram_gib_per_card: dict[str, float] | None = None,
    new_gpu_faults: int = 0,
    fault_probe_available: bool = True,
    gpu_fault_lines: list[str] | None = None,
) -> dict[str, Any]:
    ok_res = [r for r in results if r.ok]
    err_res = [r for r in results if not r.ok]
    total_prompt = sum(r.prompt_tokens for r in ok_res)
    total_comp = sum(r.completion_tokens for r in ok_res)
    total_cached = sum(min(r.cached_tokens, r.prompt_tokens) for r in ok_res)
    total_uncached = max(0, total_prompt - total_cached)

    ttfts = [r.ttft_ms for r in ok_res if r.ttft_ms is not None]
    all_itls = [x for r in ok_res for x in r.itl_ms]
    e2es = [r.e2e_ms for r in ok_res]

    first_tok_times = [r.first_tok_t for r in ok_res if r.first_tok_t is not None]
    start_times = [r.start_t for r in ok_res]
    end_times = [r.end_t for r in ok_res]

    if len(ok_res) > concurrency and ttfts:
        # Multi-wave requests (e.g. C=1, N=2): exclude intervening decode spans.
        prefill_span = max(1e-6, (sum(ttfts) / 1000.0) / max(1, concurrency))
    elif first_tok_times and start_times:
        prefill_span = max(1e-6, max(first_tok_times) - min(start_times))
    else:
        prefill_span = max(1e-6, wall_s)

    post_first_comp = sum(max(0, r.completion_tokens - 1) for r in ok_res if r.first_tok_t is not None)
    decode_span = (
        max(1e-6, max(end_times) - min(first_tok_times))
        if first_tok_times and end_times
        else max(1e-6, wall_s)
    )
    steady_decode = (post_first_comp / decode_span) if post_first_comp > 0 else 0.0

    replica_dist: dict[str, int] = {}
    for r in ok_res:
        key = r.replica if r.replica else "unknown"
        replica_dist[key] = replica_dist.get(key, 0) + 1

    # Request counts can be perfectly balanced while one replica finishes much
    # later. Use the existing client-side monotonic timestamps, not inferred
    # GPU completion or server-side queue timing. First measured start is zero.
    replica_rows: dict[str, list[RequestResult]] = {}
    for r in results:
        replica_rows.setdefault(r.replica or "unknown", []).append(r)
    origin = min((r.start_t for r in results), default=0.0)
    replica_timing = {}
    for key, rows in sorted(replica_rows.items()):
        good = [r for r in rows if r.ok]
        ttft = [r.ttft_ms for r in good if r.ttft_ms is not None]
        e2e = [r.e2e_ms for r in good]
        replica_timing[key] = {
            "requests_ok": len(good),
            "errors": len(rows) - len(good),
            "prompt_tokens": sum(r.prompt_tokens for r in good),
            "cached_tokens": sum(min(r.cached_tokens, r.prompt_tokens) for r in good),
            "completion_tokens": sum(r.completion_tokens for r in good),
            "first_start_offset_ms": round((min(r.start_t for r in rows) - origin) * 1000, 2),
            "last_end_offset_ms": round((max(r.end_t for r in rows) - origin) * 1000, 2),
            "last_success_end_offset_ms": round((max(r.end_t for r in good) - origin) * 1000, 2) if good else None,
            "ttft_p50_ms": round(percentile(ttft, 50.0), 2) if ttft else None,
            "ttft_p95_ms": round(percentile(ttft, 95.0), 2) if ttft else None,
            "e2e_p95_ms": round(percentile(e2e, 95.0), 2) if e2e else None,
        }

    # Keep the measured requests individually attributable. Equal replica
    # totals cannot tell whether the same prompt landed on the same worker
    # across runs. Do not store prompt or response text or raw errors here.
    request_timing = [
        {
            "idx": r.idx,
            "replica": r.replica or "unknown",
            "ok": r.ok,
            "prompt_tokens": r.prompt_tokens if r.ok else 0,
            "cached_tokens": min(r.cached_tokens, r.prompt_tokens) if r.ok else 0,
            "completion_tokens": r.completion_tokens if r.ok else 0,
            # Preserve protocol termination as bounded diagnostic evidence,
            # never arbitrary server-provided strings or inferred EOS.
            "finish_reason": (
                None if not r.finish_reason else r.finish_reason
                if r.finish_reason in ("stop", "length", "tool_calls", "content_filter", "function_call", "error")
                else "other"
            ),
            "start_offset_ms": round((r.start_t - origin) * 1000, 2),
            "first_token_offset_ms": round((r.first_tok_t - origin) * 1000, 2) if r.first_tok_t is not None else None,
            "end_offset_ms": round((r.end_t - origin) * 1000, 2),
        }
        for r in sorted(results, key=lambda row: row.idx)
    ]

    eff_wall = max(1e-6, wall_s)
    vram_map = vram_gib_per_card or {}
    return {
        "workload": workload,
        "prompt_tokens_target": prompt_tokens_target,
        "max_tokens": max_tokens,
        "concurrency": concurrency,
        "requests_total": len(results),
        "requests_ok": len(ok_res),
        "errors": len(err_res),
        "error_samples": [r.error for r in err_res[:5]],
        "wall_s": round(wall_s, 4),
        "prompt_tokens_sum": total_prompt,
        "prompt_tokens_avg": round(total_prompt / max(1, len(ok_res)), 1),
        "cached_tokens_sum": total_cached,
        "completion_tokens_sum": total_comp,
        "agg_output_tok_s": round(total_comp / eff_wall, 2),
        "steady_decode_tok_s": round(steady_decode, 2),
        "agg_prefill_tok_s": round(total_prompt / prefill_span, 2),
        "uncached_prefill_tok_s": round(total_uncached / prefill_span, 2),
        "prefix_cache_hit_pct": round(100.0 * total_cached / max(1, total_prompt), 2),
        "prefix_cache_hit_tok_s": round(total_cached / prefill_span, 2),
        "tasks_per_min": round(len(ok_res) * 60.0 / eff_wall, 2),
        "ttft_p50_ms": round(percentile(ttfts, 50.0), 2),
        "ttft_p95_ms": round(percentile(ttfts, 95.0), 2),
        "itl_p50_ms": round(percentile(all_itls, 50.0), 2),
        "itl_p95_ms": round(percentile(all_itls, 95.0), 2),
        "e2e_p50_ms": round(percentile(e2es, 50.0), 2),
        "e2e_p95_ms": round(percentile(e2es, 95.0), 2),
        "prime_ttft_ms": round(prime_ttft_ms, 2) if prime_ttft_ms is not None else None,
        "prime_prompt_tokens": prime_prompt_tokens,
        "prime_ok": prime_ok,
        "replica_request_dist": dict(sorted(replica_dist.items())),
        "replica_timing": replica_timing,
        "request_timing": request_timing,
        "health_delta": health_delta or {},
        "vram_gib_per_card": vram_map,
        "vram_max_gib": round(max(vram_map.values()), 3) if vram_map else None,
        "new_gpu_faults": new_gpu_faults,
        "fault_probe_available": fault_probe_available,
        "gpu_fault_lines": gpu_fault_lines or [],
    }


def _prompt_messages_sha256(messages: list[dict[str, str]]) -> str:
    # A stable fingerprint of generated chat messages, not native tokenizer
    # IDs or output parity evidence. Compute only outside measured intervals.
    return hashlib.sha256(json.dumps(
        messages, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")).hexdigest()


def run_swarm_cell(
    *,
    base_url: str,
    model_name: str,
    workload: str,
    prompt_tokens: int,
    max_tokens: int,
    concurrency: int,
    num_requests: int,
    temperature: float,
    reasoning_effort: str,
    timeout_s: float,
    corpus: list[tuple[str, str]],
    card_ids: list[int],
    seed: int,
    prime_shared: bool = True,
    probe_faults: bool = True,
    probe_vram: bool = True,
) -> dict[str, Any]:
    prompts = build_prompt_messages(
        workload=workload,
        count=num_requests + (1 if workload == "shared_prefix" and prime_shared else 0),
        prompt_tokens=prompt_tokens,
        corpus=corpus,
        seed=seed,
    )
    prime_ttft_ms: float | None = None
    prime_prompt_tokens: int | None = None
    prime_ok: bool | None = None
    prime_prompt = None
    prime_replica = None
    if workload == "shared_prefix" and prime_shared:
        prime_prompt = prompts.pop()
        prime_res = run_streaming_request(
            base_url=base_url,
            model_name=model_name,
            idx=-1,
            messages=prime_prompt,
            max_tokens=16,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            timeout_s=timeout_s,
        )
        prime_ok = prime_res.ok
        prime_replica = prime_res.replica or "unknown"
        if not prime_ok:
            print(f"[bench_code_swarm] WARN shared-prefix prime failed: {prime_res.error}", file=sys.stderr, flush=True)
        prime_ttft_ms = prime_res.ttft_ms
        prime_prompt_tokens = prime_res.prompt_tokens

    cursor = _get_journal_cursor() if probe_faults else None
    try:
        health_before = _http_get_json(base_url, "/health", timeout=10.0)
    except Exception:
        health_before = None

    t0 = time.perf_counter()
    results: list[RequestResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        futs = [
            ex.submit(
                run_streaming_request,
                base_url=base_url,
                model_name=model_name,
                idx=i,
                messages=msg,
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                timeout_s=timeout_s,
            )
            for i, msg in enumerate(prompts)
        ]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    wall_s = time.perf_counter() - t0
    results.sort(key=lambda r: r.idx)

    try:
        health_after = _http_get_json(base_url, "/health", timeout=10.0)
    except Exception:
        health_after = None

    vram_map = probe_vram_gib(card_ids) if (probe_vram and card_ids) else {}
    n_faults, fault_lines, probe_ok = _count_new_gpu_faults(cursor) if probe_faults else (0, [], True)

    cell = summarize_cell(
        results,
        wall_s=wall_s,
        concurrency=concurrency,
        workload=workload,
        prompt_tokens_target=prompt_tokens,
        max_tokens=max_tokens,
        prime_ttft_ms=prime_ttft_ms,
        prime_prompt_tokens=prime_prompt_tokens,
        prime_ok=prime_ok,
        health_delta=_diff_health_stats(health_before, health_after),
        vram_gib_per_card=vram_map,
        new_gpu_faults=n_faults,
        fault_probe_available=probe_ok,
        gpu_fault_lines=fault_lines,
    )
    cell["workload_seed"] = seed
    cell["prime_replica"] = prime_replica
    cell["prime_prompt_sha256"] = _prompt_messages_sha256(prime_prompt) if prime_prompt is not None else None
    for row in cell["request_timing"]:
        row["prompt_sha256"] = _prompt_messages_sha256(prompts[row["idx"]])
    return cell


def render_markdown_report(report: dict[str, Any]) -> str:
    meta = report.get("meta") or {}
    lines = [
        f"# Code-Swarm Benchmark: {meta.get('label', meta.get('model_name', 'arcane'))}",
        "",
        f"- **Preset / Model:** `{meta.get('preset') or meta.get('model_name')}`",
        f"- **Topology / Slots / Mode / KV:** `{meta.get('topology', '-')}` | `slots={meta.get('slots', '-')}` | `mode={meta.get('mode', '-')}` | `kv={meta.get('kv', '-')}` | `drafter={meta.get('drafter', '-')}` | `ctx={meta.get('ctx', '-')}`",
        f"- **Peak VRAM/card (GiB):** `{meta.get('vram_max_gib', '-')}`",
        f"- **Total new GPU faults:** `{report.get('total_new_gpu_faults', 0)}`",
        "",
        "| Workload | Prompt | C | N | Out tok/s | Steady tok/s | Prefill tok/s | Cache Hit % | Hit tok/s | Completed requests/min | TTFT p50/p95 ms | ITL p50/p95 ms | Err | Faults |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in report.get("cells") or []:
        workload = c["workload"]
        if c.get("prime_ok") is False:
            workload += " (prime failed)"
        lines.append(
            f"| {workload} | {c['prompt_tokens_avg']:.0f} | {c['concurrency']} | {c['requests_ok']}/{c['requests_total']} "
            f"| **{c['agg_output_tok_s']:.1f}** | {c['steady_decode_tok_s']:.1f} | {c['agg_prefill_tok_s']:.1f} "
            f"| {c['prefix_cache_hit_pct']:.1f}% | {c['prefix_cache_hit_tok_s']:.1f} | {c['tasks_per_min']:.1f} "
            f"| {c['ttft_p50_ms']:.0f}/{c['ttft_p95_ms']:.0f} | {c['itl_p50_ms']:.1f}/{c['itl_p95_ms']:.1f} "
            f"| {c['errors']} | {c['new_gpu_faults']} |"
        )
    lines.append("")
    return "\n".join(lines)


def _stop_server(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    # Signal universal_server.py alone first so it runs graceful Q\n worker shutdown.
    try:
        proc.terminate()
    except OSError:
        pass
    try:
        proc.wait(timeout=20)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def parse_env_overrides(entries: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in entries:
        if "=" not in raw:
            raise ValueError(f"Invalid --server-env {raw!r}; expected KEY=VAL")
        k, v = raw.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"Invalid --server-env {raw!r}; empty key")
        out[k] = v
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Arcane 6-card Code-Swarm benchmark harness (stdlib-only)")
    ap.add_argument("--url", default="", help="Benchmark an already-running OpenAI-compatible server URL")
    ap.add_argument("--preset", choices=tuple(MODEL_PRESETS), default="", help="Spawn universal_server.py using a model preset")
    ap.add_argument("--topology", default="6x1", help="6x1 | 3x2 | 1x6 | 2x2 | 1x4 | 1x2 | 1x1 or explicit replica-cards")
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--mode", choices=("lossless", "balanced", "speed"), default="balanced")
    ap.add_argument("--kv", choices=("auto", "f16", "q8", "q8_0"), default="auto")
    ap.add_argument("--drafter", choices=("auto", "none", "dflash", "dspark"), default="auto")
    ap.add_argument("--ctx", type=int, default=None)
    ap.add_argument("--model-name", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--engine-bin", default=str(DEFAULT_ENGINE_BIN))
    ap.add_argument("--server-log", default="")
    ap.add_argument("--max-in-flight", type=int, default=256)
    ap.add_argument("--ready-timeout", type=float, default=600.0)
    ap.add_argument("--req-timeout", type=float, default=300.0)
    ap.add_argument("--allow-busy", action="store_true", help="Skip idle b70_engine check before launching")
    ap.add_argument("--workloads", default="independent,shared_prefix")
    ap.add_argument("--prompt-tokens", default="2048")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--concurrencies", default="1,6,16,32")
    ap.add_argument("--requests-per-cell", type=int, default=0, help="0 => max(2, C) for C==1 else C")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--reasoning-effort", default="off", choices=("off", "low", "medium", "high", "xhigh"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--no-prime-shared", action="store_true")
    ap.add_argument("--no-fault-probe", action="store_true")
    ap.add_argument("--no-vram-probe", action="store_true")
    ap.add_argument("--extra-server-arg", action="append", default=[], help="Extra flag passed to universal_server.py")
    ap.add_argument("--server-env", action="append", default=[], metavar="KEY=VAL", help="Environment override passed to universal_server.py")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--md-out", default="")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if bool(args.url) == bool(args.preset):
        ap.error("Specify exactly one of --url or --preset")

    workloads = parse_csv_choices(args.workloads, ("independent", "shared_prefix"))
    prompt_lens = parse_int_list(args.prompt_tokens)
    concurrencies = parse_int_list(args.concurrencies)
    server_env_overrides = parse_env_overrides(args.server_env)
    corpus = load_source_corpus()

    proc: subprocess.Popen[Any] | None = None
    log_fh = None
    base_url = args.url.rstrip("/")
    card_ids: list[int] = []
    model_name = args.model_name or args.preset or "b70-model"
    health_start: dict[str, Any] | None = None
    vram_loaded: dict[str, float] = {}
    server_cmd: list[str] = []
    run_cursor = _get_journal_cursor() if not args.no_fault_probe else None

    def _handle_sig(_signum: int, _frame: Any) -> None:
        _stop_server(proc)
        raise SystemExit(143)

    prev_term = signal.signal(signal.SIGTERM, _handle_sig)
    prev_int = signal.signal(signal.SIGINT, _handle_sig)

    try:
        if args.preset:
            if not args.allow_busy:
                _check_engine_idle()
            port = _free_port()
            base_url = f"http://127.0.0.1:{port}"
            server_cmd, card_ids = build_server_cmd(
                preset=args.preset,
                topology=args.topology,
                slots=args.slots,
                mode=args.mode,
                kv=args.kv,
                drafter=args.drafter,
                ctx=args.ctx,
                port=port,
                engine_bin=args.engine_bin,
                max_in_flight=args.max_in_flight,
                model_name=model_name,
                extra_server_args=args.extra_server_arg,
            )
            env = build_runtime_env()
            env.update(server_env_overrides)
            log_path = args.server_log or f"/tmp/bench_code_swarm_{args.preset}_{args.topology}_{args.slots}_{args.mode}_{port}.log"
            log_fh = open(log_path, "w", encoding="utf-8")
            print(f"[bench_code_swarm] launching: {' '.join(server_cmd)}", file=sys.stderr, flush=True)
            print(f"[bench_code_swarm] server log: {log_path}", file=sys.stderr, flush=True)
            proc = subprocess.Popen(
                server_cmd,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            health_start = wait_for_server_ready(base_url, timeout_s=args.ready_timeout, proc=proc)
            if not args.no_vram_probe:
                vram_loaded = probe_vram_gib(card_ids)
        else:
            health_start = _http_get_json(base_url, "/health", timeout=10.0)
            if not args.model_name and health_start.get("model"):
                model_name = str(health_start["model"])

        if not args.no_warmup:
            warm_msgs = build_prompt_messages(workload="independent", count=1, prompt_tokens=256, corpus=corpus, seed=args.seed)
            warm = run_streaming_request(
                base_url=base_url,
                model_name=model_name,
                idx=-2,
                messages=warm_msgs[0],
                max_tokens=16,
                temperature=args.temperature,
                reasoning_effort=args.reasoning_effort,
                timeout_s=args.req_timeout,
            )
            if not warm.ok:
                print(f"[bench_code_swarm] WARN warmup failed: {warm.error}", file=sys.stderr, flush=True)

        cells: list[dict[str, Any]] = []
        total_faults = 0
        server_died = False
        peak_vram = max(vram_loaded.values()) if vram_loaded else None
        for plen in prompt_lens:
            for wl in workloads:
                for c in concurrencies:
                    if proc is not None and proc.poll() is not None:
                        print(
                            f"[bench_code_swarm] SERVER EXITED EARLY (rc={proc.returncode}) — aborting remaining cells!",
                            file=sys.stderr,
                            flush=True,
                        )
                        server_died = True
                        break
                    n_req = args.requests_per_cell if args.requests_per_cell > 0 else (2 if c == 1 else c)
                    print(
                        f"[bench_code_swarm] cell wl={wl} prompt={plen} C={c} N={n_req} max_tok={args.max_tokens}...",
                        file=sys.stderr,
                        flush=True,
                    )
                    cell = run_swarm_cell(
                        base_url=base_url,
                        model_name=model_name,
                        workload=wl,
                        prompt_tokens=plen,
                        max_tokens=args.max_tokens,
                        concurrency=c,
                        num_requests=n_req,
                        temperature=args.temperature,
                        reasoning_effort=args.reasoning_effort,
                        timeout_s=args.req_timeout,
                        corpus=corpus,
                        card_ids=card_ids,
                        seed=args.seed + plen * 17 + c * 31,
                        prime_shared=not args.no_prime_shared,
                        probe_faults=not args.no_fault_probe,
                        probe_vram=not args.no_vram_probe,
                    )
                    cells.append(cell)
                    total_faults += int(cell["new_gpu_faults"])
                    if cell["vram_max_gib"] is not None:
                        peak_vram = cell["vram_max_gib"] if peak_vram is None else max(peak_vram, cell["vram_max_gib"])
                    print(
                        f"  -> out={cell['agg_output_tok_s']:.1f} tok/s, prefill={cell['agg_prefill_tok_s']:.1f} tok/s, "
                        f"hit={cell['prefix_cache_hit_pct']:.1f}%, ttft_p50={cell['ttft_p50_ms']:.0f}ms, "
                        f"err={cell['errors']}, faults={cell['new_gpu_faults']}",
                        file=sys.stderr,
                        flush=True,
                    )
                    if cell["new_gpu_faults"] > 0:
                        print("[bench_code_swarm] GPU FAULT DETECTED — aborting remaining cells!", file=sys.stderr, flush=True)
                        break
                if total_faults > 0 or server_died:
                    break
            if total_faults > 0 or server_died:
                break

        run_faults, run_fault_lines, run_probe_ok = (
            _count_new_gpu_faults(run_cursor) if not args.no_fault_probe else (0, [], True)
        )
        total_faults = max(total_faults, run_faults)
        meta = {
            "label": args.label or f"{model_name} {args.topology} slots={args.slots} {args.mode}",
            "preset": args.preset or None,
            "model_name": model_name,
            "topology": args.topology if args.preset else (health_start or {}).get("cards"),
            "slots": (health_start or {}).get("slots", args.slots),
            "mode": (health_start or {}).get("mode", args.mode),
            "kv": (health_start or {}).get("kv", args.kv),
            "drafter": args.drafter if args.preset else (health_start or {}).get("spec"),
            "ctx": (health_start or {}).get("max_context", args.ctx),
            "arch": (health_start or {}).get("arch"),
            "vram_loaded_gib_per_card": vram_loaded,
            "vram_max_gib": peak_vram,
            "fault_probe_available": run_probe_ok,
            "run_gpu_fault_lines": run_fault_lines,
            "server_died_early": server_died,
            "server_env_overrides": server_env_overrides,
            "server_cmd": server_cmd,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        report = {
            "meta": meta,
            "total_new_gpu_faults": total_faults,
            "cells": cells,
        }
        md = render_markdown_report(report)
        if args.json_out:
            out_p = Path(args.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.md_out:
            md_p = Path(args.md_out)
            md_p.parent.mkdir(parents=True, exist_ok=True)
            md_p.write_text(md, encoding="utf-8")
        print(md)
        return 2 if total_faults > 0 else (1 if (server_died or any(c["errors"] > 0 for c in cells)) else 0)
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
        _stop_server(proc)
        if log_fh is not None:
            log_fh.close()


if __name__ == "__main__":
    raise SystemExit(main())
