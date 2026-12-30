#!/usr/bin/env python3
"""Wave-NC10 Track C live Card-0 ABBA benchmark runner for NemoChonk MqaV2 & per-position MTP taus.

Mirrors bench_nemochonk_nc9_abba.py: Card 0 pinned, fresh process per run, `--mode lossless --kv f16 --ctx 4096
--draft <mtp-Q8_0> --spec 3`, B70_PROF=0, B70_NEMOCHONK_PREWARM=ram, B70_NEMOCHONK_RAM_INTEGRITY=1,
B70_NEMOCHONK_LOOKAHEAD=0. PREWARM=ram drops OS page cache via fadvise(DONTNEED), so each fresh process reloads
~44.6 GiB of experts from host RAID (~270 s): default per-run timeout is 600 s.

Caller environment / oneAPI:
  - By default the runner sources /opt/intel/oneapi/setvars.sh in a subshell to populate LD_LIBRARY_PATH (or uses
    --setvars PATH). With --no-source-oneapi, or if setvars.sh is unavailable, it preserves caller LD_LIBRARY_PATH
    and appends existing /opt/intel/oneapi lib dirs when LD_LIBRARY_PATH has no oneAPI entry, printing a reminder
    to `source /opt/intel/oneapi/setvars.sh` if the binary fails to find SYCL/Level-Zero runtime libraries.

Fail-closed gates (live runs only):
  - Preflight: offline memory blocks == [53,54,56,57], MemAvailable >= 85 GiB, Card 0 idle (no b70_engine on card 0).
  - journalctl -k before & after EVERY run: GPU-fault multiset delta == 0 (unavailable journal fails closed/aborts;
    any new GPU fault aborts the campaign and reports TOTAL_NEW_GPU_FAULTS).
  - Exact `TOKENS ...` line SHA-256 (line itself, no trailing newline), token count == --gen, cross-arm SHA parity,
    strict banners (prewarm=ram, ram_integrity=1, mqa_v2=, mtp_tau_cont=, mtp_tau_verify=), DECODE cross-checks.

Arms (`--arm`):
  mqa-ab        : B70_NEMOCHONK_MQA_V2=0 vs =1 with TAU_CONT=0, TAU_VERIFY=0, CONF_TAU=0
  tau-sweep     : B70_NEMOCHONK_MQA_V2=1 sweeping --configs (default `0:0,1.8:0,0:2.5,1.8:2.5`, each `TAU_CONT:TAU_VERIFY`)
  combined-abba : 0 -> 1 -> 1 -> 0 ABBA comparing baseline (MQA_V2=0, TAU_CONT=0, TAU_VERIFY=0) against candidate
                  (MQA_V2=1, --tau-cont, --tau-verify; defaults 1.8 and 2.5).

Offline self-test (pure CPU, zero GPU / journalctl / engine dependency):
  python3 -B arcane/tests/bench_nemochonk_nc10_abba.py --self-test
"""
from __future__ import annotations

import argparse
import atexit
from collections import Counter
import contextlib
from datetime import datetime, timezone
import glob
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BIN = "arcane/build/b70_engine"
FALLBACK_BIN = str(Path.home() / ".local" / "bin" / "b70_engine")
DEFAULT_MODEL = ("/mnt/raid-models/models/unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/"
                 "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf")
DEFAULT_DRAFT = ("/mnt/raid-models/models/unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/"
                 "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf")
DEFAULT_OUT = str(REPO_ROOT / "results" / "nemochonk-1x-nc10-abba.json")

CARD, CARD_BDF = 0, "0000:43:00.0"
DEFAULT_CTX, DEFAULT_SPEC, DEFAULT_KV, DEFAULT_MODE, DEFAULT_GEN = 4096, 3, "f16", "lossless", 128
RUN_TIMEOUT_S, MIN_MEM_GIB, K_MAX_SPEC = 600, 85.0, 5
REQUIRED_OFFLINE_BLOCKS = [53, 54, 56, 57]
SCHEMA = "nemochonk-nc10-abba-v1"
DEFAULT_CONFIGS = "0:0,1.8:0,0:2.5,1.8:2.5"

LONG_P1024_SEED = (
    "In distributed systems engineering, careful capacity planning accounts for tail latency, "
    "memory hierarchy bandwidth, cache coherence traffic, PCIe DMA overlap, and error recovery. "
    "A single node serving large mixture-of-experts models must partition dense attention layers, "
    "shared experts, KV caches, and staging buffers inside device VRAM while streaming cold routed "
    "experts from pinned or anonymous host RAM over the PCIe bus. When the working set of routed "
    "experts exceeds the device cache capacity, eviction policies and speculative prefetching "
    "determine how much of the transfer latency can be hidden behind GPU compute kernels. "
)
LONG_P1024 = (" ".join([LONG_P1024_SEED] * 10)).strip() + " Summarize the key hardware trade-offs:"

GOLDEN_PROMPT_ID = "golden_france"
LONG_PROMPT_ID = "long_p1024"
PROMPTS: dict[str, str] = {GOLDEN_PROMPT_ID: "The capital of France is", LONG_PROMPT_ID: LONG_P1024}
GOLDEN_SHAS_128 = {
    GOLDEN_PROMPT_ID: "46ccaa3797d7d17ecd1cd49aaa3711ba3186fa8953e24fa203b8061757253e1f",
    LONG_PROMPT_ID: "2ff286e126fae3afe6f607800bb42d20e0f49aee96aa09e27a7927ab05a3bfbb",
}
REAL_GOLDEN_TOKENS_LINE = (
    "TOKENS 13125,1046,3339,1460,1327,24996,11205,1320,10188,1413,2906,1398,1327,4633,39062,31052,1320,1327,7451,1046,13125,"
    "1460,10540,1476,3644,140680,182055,4078,1569,1327,208758,62802,1044,1327,180207,28203,1044,1413,49737,137597,158347,1046,"
    "3339,1460,3216,1263,23099,1476,3145,1044,39215,1044,1413,11844,1044,159894,30117,1398,129034,4091,6280,1369,1377,8217,1460,"
    "1327,9056,1398,10188,2726,2599,9056,1398,10188,1460,13125,1046,3339,1460,1327,24996,11205,1320,10188,1413,2906,1398,1327,"
    "4633,39062,31052,1320,1327,7451,1046,13125,1460,10540,1476,3644,140680,182055,4078,1569,1327,208758,62802,1044,1327,180207,"
    "28203,1044,1413,49737,137597,158347,1046,3339,1460,3216,1263,23099,1476,3145,1044,39215,1044,1413"
)
REAL_LONG_TOKENS_LINE = (
    "TOKENS 201739,87437,38071,1511,25103,14948,1044,218232,38071,188174,14469,1044,1413,1327,8178,1398,17343,66623,193552,"
    "1517,2043,15096,62413,1369,1377,12562,33881,104405,1266,1045,201739,87437,1460,1263,171799,1824,1476,17343,36207,1059,"
    "1511,25103,14948,33978,4087,5750,29650,2093,1527,77875,1517,206411,1452,1045,1388,88484,14469,48272,122006,87399,83053,"
    "1721,68966,1724,57031,9953,1044,4770,188174,14469,20452,154872,51311,1721,176877,1327,44709,1452,1045,43321,66623,193552,"
    "8524,4515,29650,10692,213296,1044,35748,1684,10002,51584,14469,17271,2643,15462,2043,15096,29419,1476,2167,9933,58327,"
    "14600,1452,1045,1879,24423,18703,28988,1517,1327,17014,1398,17343,9953,3107,1376,10938,3107,1059,3575,29650,1907,6989,"
    "1044,201739,103391"
)

PROF_ENV, PREWARM_ENV, RAM_INTEGRITY_ENV = "B70_PROF", "B70_NEMOCHONK_PREWARM", "B70_NEMOCHONK_RAM_INTEGRITY"
LOOKAHEAD_ENV, MQA_V2_ENV = "B70_NEMOCHONK_LOOKAHEAD", "B70_NEMOCHONK_MQA_V2"
TAU_CONT_ENV, TAU_VERIFY_ENV, MTP_CONF_TAU_ENV = (
    "B70_NEMOCHONK_MTP_TAU_CONT", "B70_NEMOCHONK_MTP_TAU_VERIFY", "B70_NEMOCHONK_MTP_CONF_TAU")
PINNED_ENV = {PROF_ENV: "0", PREWARM_ENV: "ram", RAM_INTEGRITY_ENV: "1", LOOKAHEAD_ENV: "0"}

RE_CARD_LINE = re.compile(r"^\[nemochonk\][ \t]+card[ \t]+(\d+):")
RE_EXPERT_CACHE_LINE = re.compile(r"^\[nemochonk\][ \t]+expert cache:")
RE_PREWARM = re.compile(r"(?:^|\s)prewarm=(0|mmap|ram)(?=\s|$)")
RE_PREWARM_RAW = re.compile(r"(?:^|\s)prewarm=")
RE_RAM_LINE = re.compile(r"^\[nemochonk\][ \t]+ram_integrity:.*$", re.M)
RE_RAM_OK = re.compile(r"(?:^|\s)ok=(0|1)(?=\s|$)")
RE_DECODE_ANY = re.compile(r"^DECODE\b[^\n]*$", re.M)
RE_DECODE = re.compile(r"^DECODE[ \t]+(\d+)[ \t]+tok[ \t]+in[ \t]+([0-9]+(?:\.[0-9]+)?)[ \t]+ms[ \t]+\(([0-9]+(?:\.[0-9]+)?)[ \t]+tok/s\)")
RE_TOKENS = re.compile(r"^TOKENS[ \t]+([0-9]+(?:,[0-9]+)*)[ \t]*$", re.M)
RE_TOKENS_RAW = re.compile(r"^TOKENS\b[^\n]*$", re.M)
RE_TEXT_START = re.compile(r"^TEXT[ \t]", re.M)
RE_LOADED_LINE = re.compile(r"^\[b70_engine\][ \t]+Loaded\b[^\n]*$", re.M)
RE_LOADED_CTX = re.compile(r"\bctx=(\d+)\b")
RE_ARC_CARD = re.compile(r"^\[arcane\][ \t]+card=(\d+)\b[^\n]*$", re.M)
RE_STEPS, RE_STEPS_RAW = re.compile(r"(?:^|[\s,\[])steps=(\d+)(?=[\s,\]]|$)"), re.compile(r"(?:^|[\s,\[])steps=")
RE_TPS, RE_TPS_RAW = re.compile(r"(?:^|[\s,\[])tok/step=([0-9]+(?:\.[0-9]+)?)(?=[\s,\]]|$)"), re.compile(r"(?:^|[\s,\[])tok/step=")
RE_ACCEPT, RE_ACCEPT_RAW = re.compile(r"(?:^|[\s,\[])accept=(\d+)/(\d+)(?=[\s,\]]|$)"), re.compile(r"(?:^|[\s,\[])accept=")
JOURNAL_FAULT_RE = re.compile(r"GPU HANG|page fault|Engine reset|xe.*fault|CAT error|Timedout|Fault response|coredump", re.I)
_FLOAT_PAT = r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_FLT_MAX = 3.4028234663852886e38
_FLT_MIN_SUB = 1.401298464324817e-45
_ACTIVE_PROCS: set[subprocess.Popen[str]] = set()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def expected_sha(prompt_id: str, gen: int) -> str | None:
    return GOLDEN_SHAS_128.get(prompt_id) if gen == DEFAULT_GEN else None


def sha256_tokens_line(tokens_line: str) -> str:
    """SHA-256 of the `TOKENS ...` line itself (no trailing newline)."""
    return hashlib.sha256(tokens_line.rstrip("\r").encode("utf-8")).hexdigest()


def sha256_tokens(tokens: list[int]) -> str:
    return sha256_tokens_line("TOKENS " + ",".join(str(t) for t in tokens))


# ---- Tau / config parsing --------------------------------------------------------------------------------------------


def parse_tau_float_list(text: str, name: str = "tau", max_items: int = K_MAX_SPEC) -> list[float]:
    """Strict comma-separated finite non-negative float list (no whitespace, no empty segments, -0.0 -> +0.0)."""
    if not isinstance(text, str) or text == "":
        raise ValueError(f"{name}: expected non-empty comma-separated float list, got {text!r}")
    toks = text.split(",")
    if not (1 <= len(toks) <= max_items):
        raise ValueError(f"{name}: entry count {len(toks)} not in 1..{max_items}: {text!r}")
    out: list[float] = []
    for tok in toks:
        if not tok or tok != tok.strip() or any(ch.isspace() for ch in tok) or re.fullmatch(_FLOAT_PAT, tok) is None:
            raise ValueError(f"{name}: malformed float token {tok!r} in {text!r}")
        v = float(tok)
        if not math.isfinite(v) or v < 0.0 or v > _FLT_MAX or (v != 0.0 and v < _FLT_MIN_SUB):
            raise ValueError(f"{name}: expected finite float32 >= 0, got {tok!r}")
        out.append(0.0 if v == 0.0 else v)   # normalize -0.0 to +0.0
    return out


def expand_tau_list(vals: list[float], n: int = K_MAX_SPEC) -> list[float]:
    if not vals or n < 1:
        raise ValueError("expand_tau_list requires non-empty vals and n >= 1")
    return [vals[i] if i < len(vals) else vals[-1] for i in range(n)]


def _split_config_entries(text: str) -> list[str]:
    """Split `--configs` into entries. Default form `0:0,1.8:0` uses commas between entries; multi-element lists
    may use `;` between entries (`1.8,2.2:0,1;0:2.5`) or bracketed lists (`[1.8,2.2]:[0,1]`)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"--configs must be a non-empty string, got {text!r}")
    if "[" in text or "]" in text:
        if ";" in text:
            raw_entries = text.split(";")
        else:
            # Split `]:[` boundaries on commas between complete bracketed pairs.
            raw_entries = re.split(r"(?<=\])\s*,\s*(?=\[)", text)
        entries = [e.strip() for e in raw_entries]
        if any(not e for e in entries):
            raise ValueError(f"--configs contains an empty entry: {text!r}")
        return entries

    entries: list[str] = []
    for chunk in text.split(";"):
        if chunk.strip() == "" or chunk != chunk.strip():
            raise ValueError(f"--configs malformed segment {chunk!r} in {text!r}")
        parts = chunk.split(",")
        if any(p == "" for p in parts):
            raise ValueError(f"--configs has empty comma token in {chunk!r}")
        cur = parts[0]
        for part in parts[1:]:
            if ":" in part and ":" in cur:
                entries.append(cur)
                cur = part
            else:
                cur += "," + part
        entries.append(cur)
    if not entries:
        raise ValueError(f"--configs produced no entries: {text!r}")
    return entries


def parse_configs(text: str, max_items: int = K_MAX_SPEC) -> list[tuple[str, str, list[float], list[float]]]:
    out: list[tuple[str, str, list[float], list[float]]] = []
    for e in _split_config_entries(text):
        if e.count(":") != 1:
            raise ValueError(f"--configs entry {e!r} must be exactly TAU_CONT_LIST:TAU_VERIFY_LIST")
        c_raw, v_raw = (s.strip() for s in e.split(":", 1))
        if (c_raw.startswith("[") != c_raw.endswith("]")) or (v_raw.startswith("[") != v_raw.endswith("]")):
            raise ValueError(f"--configs unbalanced brackets in {e!r}")
        c_inner = c_raw[1:-1].strip() if c_raw.startswith("[") else c_raw
        v_inner = v_raw[1:-1].strip() if v_raw.startswith("[") else v_raw
        if "," in c_inner and " " in c_inner:
            c_inner = ",".join(x.strip() for x in c_inner.split(","))
        if "," in v_inner and " " in v_inner:
            v_inner = ",".join(x.strip() for x in v_inner.split(","))
        c_vals = parse_tau_float_list(c_inner, "TAU_CONT_LIST", max_items)
        v_vals = parse_tau_float_list(v_inner, "TAU_VERIFY_LIST", max_items)
        out.append((c_inner, v_inner, c_vals, v_vals))
    return out


# ---- Process lifecycle, journal & preflight --------------------------------------------------------------------------


def terminate_leader(proc: subprocess.Popen[Any] | None, grace_s: float = 20.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    for action, wait_s in ((proc.terminate, grace_s), (proc.kill, 10.0)):
        try:
            action()
            proc.wait(timeout=wait_s)
            return
        except (OSError, subprocess.TimeoutExpired):
            continue


def cleanup_all_procs() -> None:
    for p in list(_ACTIVE_PROCS):
        terminate_leader(p, grace_s=10.0)


atexit.register(cleanup_all_procs)


def _handle_signal(signum: int, _frame: Any) -> None:
    cleanup_all_procs()
    raise SystemExit(128 + signum)


def read_kernel_journal() -> tuple[list[str] | None, str | None]:
    pw_file = next((p for p in (Path("/home/steve/SUDOPASSWORD.txt"), Path("/home/steve/SUDO_PASSWORD.txt"))
                    if p.is_file() and os.access(p, os.R_OK)), None)
    pw = pw_file.read_text(encoding="utf-8").strip() if pw_file else None
    cmds = [(["journalctl", "-k", "-b", "--no-pager"], None)]
    if pw is not None:
        cmds.append((["sudo", "-S", "-p", "", "journalctl", "-k", "-b", "--no-pager"], pw + "\n"))
    for cmd, inp in cmds:
        try:
            res = subprocess.run(cmd, input=inp, text=True, capture_output=True, timeout=60, check=False)
            lines = (res.stdout or "").splitlines()
            if res.returncode == 0 and any(ln.strip() and not ln.startswith("-- ") for ln in lines):
                return lines, None
        except (OSError, subprocess.SubprocessError):
            pass
    return None, "kernel journal unavailable (fail-closed)"


def fault_counter(lines: list[str] | None) -> Counter[str] | None:
    return None if lines is None else Counter(ln for ln in lines if JOURNAL_FAULT_RE.search(ln))


def counter_delta_count(base: Counter[str] | None, cur: Counter[str] | None) -> int | None:
    return None if base is None or cur is None else sum((cur - base).values())


def read_mem_available_gib(meminfo_path: str | Path = "/proc/meminfo") -> float | None:
    try:
        for ln in Path(meminfo_path).read_text(encoding="utf-8").splitlines():
            if ln.startswith("MemAvailable:"):
                return float(ln.split()[1]) / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        pass
    return None


def offline_memory_blocks(sysfs_root: str | Path = "/sys/devices/system/memory") -> list[int]:
    out: list[int] = []
    for p in glob.glob(str(Path(sysfs_root) / "memory*" / "state")):
        m = re.search(r"memory(\d+)[/\\]state$", p)
        try:
            if m and Path(p).read_text(encoding="utf-8").strip() != "online":
                out.append(int(m.group(1)))
        except OSError:
            continue
    return sorted(out)


def card0_processes(proc_root: str | Path = "/proc") -> list[int]:
    """PIDs of b70_engine processes targeting Card 0 (explicit --card 0 or default)."""
    pids: list[int] = []
    for entry in glob.glob(str(Path(proc_root) / "[0-9]*")):
        pid_s = Path(entry).name
        if not pid_s.isdigit() or int(pid_s) == os.getpid():
            continue
        try:
            args = [a for a in (Path(entry) / "cmdline").read_bytes().decode("utf-8", errors="replace").split("\x00") if a]
        except OSError:
            continue
        if args and Path(args[0]).name == "b70_engine":
            cards = [args[i + 1] for i, a in enumerate(args[:-1]) if a == "--card"]
            if not cards or all(c == str(CARD) for c in cards):
                pids.append(int(pid_s))
    return sorted(pids)


def preflight(sysfs_root: str | Path = "/sys/devices/system/memory", meminfo_path: str | Path = "/proc/meminfo",
              proc_root: str | Path = "/proc") -> dict[str, Any]:
    offline, mem_gib, pids = offline_memory_blocks(sysfs_root), read_mem_available_gib(meminfo_path), card0_processes(proc_root)
    if offline != REQUIRED_OFFLINE_BLOCKS:
        raise RuntimeError(f"PREFLIGHT offline memory blocks {offline} != {REQUIRED_OFFLINE_BLOCKS}")
    if mem_gib is None or not is_finite(mem_gib) or mem_gib < MIN_MEM_GIB:
        raise RuntimeError(f"PREFLIGHT MemAvailable {mem_gib} GiB < {MIN_MEM_GIB} GiB")
    if pids:
        raise RuntimeError(f"PREFLIGHT Card 0 busy: b70_engine PIDs {pids}")
    return {"offline_blocks": offline, "mem_available_gib": round(mem_gib, 3), "card0_busy_pids": pids}


def ensure_ld_library_path(
    env: dict[str, str],
    *,
    candidate_dirs: list[str] | None = None,
) -> tuple[dict[str, str], str]:
    """Gracefully ensure oneAPI runtime dirs are on LD_LIBRARY_PATH without clobbering caller entries."""
    out = dict(env)
    cur = out.get("LD_LIBRARY_PATH", "")
    if "/opt/intel/oneapi/" in cur:
        return out, f"LD_LIBRARY_PATH already includes oneAPI ({cur.split(':')[0]})"
    candidates = candidate_dirs if candidate_dirs is not None else [
        "/opt/intel/oneapi/compiler/latest/lib", "/opt/intel/oneapi/tcm/latest/lib",
        "/opt/intel/oneapi/umf/latest/lib", "/opt/intel/oneapi/mkl/latest/lib",
    ]
    extra = [p for p in candidates if Path(p).is_dir()]
    parts = [p for p in cur.split(":") if p]
    merged: list[str] = []
    for p in extra + parts:
        if p not in merged:
            merged.append(p)
    if merged:
        out["LD_LIBRARY_PATH"] = ":".join(merged)
        if extra:
            return out, ("LD_LIBRARY_PATH augmented with oneAPI lib dirs; if runtime libs still fail to load, "
                         "run `source /opt/intel/oneapi/setvars.sh` first")
        return out, "WARNING: no oneAPI lib dirs found; preserved caller LD_LIBRARY_PATH"
    return out, "WARNING: no oneAPI lib dirs found; source /opt/intel/oneapi/setvars.sh and check LD_LIBRARY_PATH"


def source_oneapi_env(setvars: str | None, no_source: bool) -> tuple[dict[str, str], str]:
    env = os.environ.copy()
    if no_source:
        out, note = ensure_ld_library_path(env)
        return out, f"oneAPI sourcing skipped (--no-source-oneapi); {note}"
    sv = setvars or os.environ.get("ONEAPI_SETVARS") or "/opt/intel/oneapi/setvars.sh"
    if Path(sv).is_file():
        try:
            res = subprocess.run(["bash", "-c", 'source "$1" >/dev/null 2>&1 && env -0', "bash", sv],
                                 capture_output=True, timeout=90, check=False)
            if res.returncode == 0 and res.stdout:
                out = dict(it.split("=", 1) for it in res.stdout.decode("utf-8", errors="replace").split("\x00") if "=" in it)
                if out:
                    out, note = ensure_ld_library_path(out)
                    return out, f"sourced {sv}; {note}"
        except (OSError, subprocess.SubprocessError):
            pass
    out, note = ensure_ld_library_path(env)
    return out, f"setvars {sv} unavailable; using caller env; {note}"


# ---- Arm plans, child env & command ----------------------------------------------------------------------------------


def _tau_arm(label: str, group: str, mqa_v2: int, tau_cont: str, tau_verify: str,
             conf_tau: str = "0") -> dict[str, Any]:
    return {
        "label": label, "group": group, "mqa_v2": mqa_v2, "tau_cont": tau_cont, "tau_verify": tau_verify,
        "env": {MQA_V2_ENV: str(mqa_v2), TAU_CONT_ENV: tau_cont, TAU_VERIFY_ENV: tau_verify,
                MTP_CONF_TAU_ENV: conf_tau},
        "expect": {"mqa_v2": mqa_v2, "tau_cont": tau_cont, "tau_verify": tau_verify, "lookahead": 0},
    }


def build_arm_plan(args: argparse.Namespace) -> list[dict[str, Any]]:
    arm = args.arm
    if arm == "mqa-ab":
        return [_tau_arm("mqa0", "mqa0", 0, "0", "0"), _tau_arm("mqa1", "mqa1", 1, "0", "0")]
    if arm == "tau-sweep":
        cfgs = parse_configs(str(getattr(args, "configs", DEFAULT_CONFIGS)))
        return [_tau_arm(f"sweep{i}", f"sweep{i}", 1, c, v) for i, (c, v, _, _) in enumerate(cfgs)]
    if arm == "combined-abba":
        tc, tv = str(getattr(args, "tau_cont", "1.8")), str(getattr(args, "tau_verify", "2.5"))
        parse_tau_float_list(tc, "--tau-cont")
        parse_tau_float_list(tv, "--tau-verify")
        base = _tau_arm("A_base_0", "baseline", 0, "0", "0")
        cand1 = _tau_arm("B_cand_1", "candidate", 1, tc, tv)
        cand2 = _tau_arm("B_cand_2", "candidate", 1, tc, tv)
        base3 = _tau_arm("A_base_3", "baseline", 0, "0", "0")
        return [base, cand1, cand2, base3]
    raise ValueError(f"unknown --arm {arm!r}")


def child_env(base_env: dict[str, str], arm_spec: dict[str, Any]) -> dict[str, str]:
    env = {k: v for k, v in base_env.items() if not (k.startswith("B70_NEMOCHONK_") or k == PROF_ENV)}
    env.update(PINNED_ENV)
    env.update(arm_spec["env"])
    env["ONEAPI_DEVICE_SELECTOR"] = f"level_zero:{CARD}"
    return env


def build_engine_cmd(bin_path: str, *, model: str, draft: str, prompt_text: str, gen: int,
                     ctx: int = DEFAULT_CTX, kv: str = DEFAULT_KV, mode: str = DEFAULT_MODE,
                     spec: int = DEFAULT_SPEC) -> list[str]:
    return [str(bin_path), "--model", model, "--card", str(CARD), "--ctx", str(ctx), "--kv", kv,
            "--mode", mode, "--gen", str(gen), "--prompt", prompt_text, "--draft", draft, "--spec", str(spec)]


# ---- Strict output parsing -------------------------------------------------------------------------------------------


def _strict_int(line: str, name: str, lo: int, hi: int) -> int | None:
    raws = list(re.finditer(r"(?:^|\s)" + re.escape(name) + r"=", line))
    vals = [int(m.group(1)) for m in re.finditer(r"(?:^|\s)" + re.escape(name) + r"=(\d+)(?=\s|$)", line)]
    return vals[0] if len(raws) == 1 and len(vals) == 1 and lo <= vals[0] <= hi else None


def _strict_float(line: str, name: str) -> float | None:
    raws = list(re.finditer(r"(?:^|\s)" + re.escape(name) + r"=", line))
    vals = [float(m.group(1)) for m in re.finditer(r"(?:^|\s)" + re.escape(name) + r"=(" + _FLOAT_PAT + r")(?=\s|$)", line)]
    return vals[0] if len(raws) == 1 and len(vals) == 1 and math.isfinite(vals[0]) else None


def _strict_float_list(line: str, name: str) -> list[float] | None:
    """Parse `name=v1,v2,...` or `name=[v1, v2, ...]` (exactly one occurrence, finite non-negative floats)."""
    raws = list(re.finditer(r"(?:^|\s)" + re.escape(name) + r"=", line))
    ms = list(re.finditer(r"(?:^|\s)" + re.escape(name) + r"=(\[[^\]]*\]|[^\s\[\]]+)(?=\s|$)", line))
    if len(raws) != 1 or len(ms) != 1:
        return None
    body = ms[0].group(1)
    if body.startswith("["):
        body = body[1:-1].strip()
        parts = [p.strip() for p in body.split(",")] if "," in body else body.split()
    else:
        parts = body.split(",")
    if not (1 <= len(parts) <= 64) or any(not p or re.fullmatch(_FLOAT_PAT, p) is None for p in parts):
        return None
    vals = [float(p) for p in parts]
    if any(not math.isfinite(v) or v < 0.0 for v in vals):
        return None
    return [0.0 if v == 0.0 else v for v in vals]


def parse_banner(stderr: str, stdout: str = "") -> tuple[dict[str, Any], list[str]]:
    errs: list[str] = []
    b: dict[str, Any] = {}
    card_lines = [ln for ln in stderr.splitlines() if RE_CARD_LINE.match(ln)]
    card_line = card_lines[0] if len(card_lines) == 1 else ""
    if len(card_lines) != 1 or int(RE_CARD_LINE.match(card_line).group(1)) != CARD:
        errs.append(f"expected 1 '[nemochonk] card {CARD}:' banner line, found {len(card_lines)}")
    arc_cards = [int(m.group(1)) for m in RE_ARC_CARD.finditer(stderr)]
    if any(c != CARD for c in arc_cards):
        errs.append(f"[arcane] card lines show non-zero card: {arc_cards}")
    bdf_m = re.search(r"pci_bdf=([0-9a-fA-F:.]+)", stderr)
    if bdf_m and bdf_m.group(1).lower() != CARD_BDF:
        errs.append(f"pci_bdf {bdf_m.group(1)} != {CARD_BDF}")

    b["ram_integrity"] = _strict_int(card_line, "ram_integrity", 0, 1)
    if b["ram_integrity"] != 1:
        errs.append(f"card banner ram_integrity={b['ram_integrity']} != 1")
    for ln in RE_RAM_LINE.findall(stderr):
        oks = [m.group(1) for m in RE_RAM_OK.finditer(ln)]
        if (oks or "ok=" in ln) and oks != ["1"]:
            errs.append(f"ram_integrity line ok flag not 1: {ln[:120]}")

    carrying = [ln for ln in stderr.splitlines() if RE_EXPERT_CACHE_LINE.match(ln) and RE_PREWARM_RAW.search(ln)]
    if len(carrying) != 1:
        errs.append(f"expected 1 expert-cache line with prewarm=, found {len(carrying)}")
        b["prewarm"] = None
    else:
        vals = [m.group(1) for m in RE_PREWARM.finditer(carrying[0])]
        b["prewarm"] = vals[0] if len(vals) == 1 and len(RE_PREWARM_RAW.findall(carrying[0])) == 1 else None
    if b["prewarm"] != "ram":
        errs.append(f"prewarm={b['prewarm']!r} != 'ram'")

    nc_lines = [ln for ln in stderr.splitlines() if ln.startswith("[nemochonk]")]
    for name, kind, lo, hi in (("mqa_v2", "int", 0, 1), ("lookahead", "int", 0, 1), ("mtp_conf_tau", "float", -1e9, 1e9)):
        fn = (lambda ln, n=name, lo=lo, hi=hi: _strict_int(ln, n, lo, hi)) if kind == "int" else (lambda ln, n=name: _strict_float(ln, n))
        raw_rx = re.compile(r"(?:^|\s)" + name + r"=")
        required = name == "mqa_v2"
        if raw_rx.search(card_line):
            val = fn(card_line)
            if val is None:
                errs.append(f"card banner {name}= malformed/duplicate/out-of-range")
        else:
            vals = [fn(ln) for ln in nc_lines if raw_rx.search(ln)]
            val = vals[0] if vals and all(v is not None and v == vals[0] for v in vals) else None
            if val is None and required:
                errs.append(f"{name}= missing/malformed/conflicting in [nemochonk] banners ({vals})")
        b[name] = val

    for name in ("mtp_tau_cont", "mtp_tau_verify"):
        raw_rx = re.compile(r"(?:^|\s)" + name + r"=")
        if raw_rx.search(card_line):
            val = _strict_float_list(card_line, name)
            if val is None:
                errs.append(f"card banner {name}= malformed/duplicate/negative")
        else:
            vals = [_strict_float_list(ln, name) for ln in nc_lines if raw_rx.search(ln)]
            val = vals[0] if vals and all(v is not None and v == vals[0] for v in vals) else None
            if val is None:
                errs.append(f"{name}= missing/malformed/conflicting in [nemochonk] banners ({vals})")
        b[name] = val

    if b["lookahead"] is not None and b["lookahead"] != 0:
        errs.append(f"banner lookahead={b['lookahead']} != 0 (pinned off)")

    summary_pool = stderr.splitlines() + RE_DECODE_ANY.findall(stdout)
    for name in ("la_prefetched", "la_hits", "la_wasted"):
        lines = [ln for ln in summary_pool if re.search(r"(?:^|\s)" + name + r"=", ln)]
        b[name] = _strict_int(lines[-1], name, 0, 2**62) if lines else None
        if lines and b[name] is None:
            errs.append(f"{name}= malformed/duplicate on summary line")

    hr_vals = []
    for ln in (ln for ln in nc_lines if re.search(r"(?:^|\s)hit_rate=", ln)):
        m = re.findall(r"(?:^|\s)hit_rate=([0-9]+(?:\.[0-9]+)?)%?(?=\s|$)", ln)
        hr_vals.append(float(m[0]) if len(m) == 1 and len(re.findall(r"(?:^|\s)hit_rate=", ln)) == 1 else None)
    b["hit_rate"] = hr_vals[-1] if hr_vals else None
    if b["hit_rate"] is not None and not (0.0 <= b["hit_rate"] <= 100.0):
        b["hit_rate"] = None
        errs.append("hit_rate out of [0,100]")
    pcie_lines = [ln for ln in summary_pool if re.search(r"(?:^|\s)pcie_h2d_MiB=", ln)]
    b["pcie_h2d_MiB"] = _strict_float(pcie_lines[-1], "pcie_h2d_MiB") if pcie_lines else None
    if b["pcie_h2d_MiB"] is not None and b["pcie_h2d_MiB"] < 0.0:
        b["pcie_h2d_MiB"] = None
        errs.append("pcie_h2d_MiB negative")
    return b, errs


def parse_decode(pre_text: str) -> tuple[dict[str, Any] | None, list[str]]:
    lines = RE_DECODE_ANY.findall(pre_text)
    if len(lines) != 1:
        return None, [f"expected 1 DECODE line in pre-TEXT stdout, found {len(lines)}"]
    ln = lines[0]
    ms = list(RE_DECODE.finditer(ln))
    if len(ms) != 1:
        return None, ["DECODE line malformed"]
    errs: list[str] = []
    n, dec_ms, tok_s = int(ms[0].group(1)), float(ms[0].group(2)), float(ms[0].group(3))
    grabs = []
    for rx, raw_rx, label in ((RE_STEPS, RE_STEPS_RAW, "steps="), (RE_TPS, RE_TPS_RAW, "tok/step="),
                              (RE_ACCEPT, RE_ACCEPT_RAW, "accept=")):
        r, v = list(raw_rx.finditer(ln)), list(rx.finditer(ln))
        if len(r) != 1 or len(v) != 1 or len(r) != len(v):
            errs.append(f"DECODE {label} missing/malformed/duplicate")
        grabs.append(v[0] if len(v) == 1 and len(r) == 1 else None)
    if errs or any(g is None for g in grabs):
        return None, errs
    steps, tps = int(grabs[0].group(1)), float(grabs[1].group(1))
    acc_a, acc_b = int(grabs[2].group(1)), int(grabs[2].group(2))
    if not (dec_ms > 0 and tok_s > 0 and steps >= 1 and n >= 2):
        errs.append(f"DECODE non-positive n/ms/tok_s/steps: n={n} ms={dec_ms} tok/s={tok_s} steps={steps}")
    if acc_a > acc_b or acc_b < 0 or (acc_b == 0 and (acc_a != 0 or steps != n - 1)):
        errs.append(f"DECODE invalid accept={acc_a}/{acc_b} (steps={steps}, n={n})")
    if not errs and acc_a != (n - 1) - steps:
        errs.append(f"DECODE accept={acc_a} != (n-1)-steps {(n - 1) - steps}")
    if not errs and abs(tps - (n - 1) / steps) > 0.011:
        errs.append(f"tok/step {tps} != (n-1)/steps {(n - 1) / steps:.4f}")
    if not errs and abs(tok_s - (n - 1) * 1000.0 / dec_ms) > 0.05:
        errs.append(f"tok/s {tok_s} != (n-1)*1000/ms {(n - 1) * 1000.0 / dec_ms:.4f}")
    if errs:
        return None, errs
    return {"n": n, "ms": dec_ms, "tok_s": tok_s, "ms_step": dec_ms / steps, "steps": steps,
            "tok_per_step": tps, "accept_a": acc_a, "accept_b": acc_b,
            "accept_pct": (100.0 * acc_a / acc_b) if acc_b > 0 else 0.0}, errs


def parse_engine_output(stdout: str, stderr: str, ctx: int = DEFAULT_CTX) -> dict[str, Any]:
    tm = RE_TEXT_START.search(stdout)
    pre_text = stdout[:tm.start()] if tm else stdout
    banner, banner_errs = parse_banner(stderr, stdout)
    dec, dec_errs = parse_decode(pre_text)
    raw_lines, tok_ms = RE_TOKENS_RAW.findall(pre_text), RE_TOKENS.findall(pre_text)
    t_errs: list[str] = []
    tokens, sha = None, None
    if len(raw_lines) != 1 or len(tok_ms) != 1 or len(raw_lines) != len(tok_ms):
        t_errs.append(f"expected 1 TOKENS line in pre-TEXT stdout, found raw={len(raw_lines)}")
    else:
        tokens = [int(x) for x in tok_ms[0].split(",")]
        sha = sha256_tokens_line(raw_lines[0])
        if sha != sha256_tokens(tokens):
            t_errs.append("TOKENS line SHA disagrees with canonical token CSV SHA")
    ctx_vals = [int(m.group(1)) for lm in RE_LOADED_LINE.finditer(stderr + "\n" + pre_text) for m in RE_LOADED_CTX.finditer(lm.group(0))]
    if not ctx_vals or any(v != ctx for v in ctx_vals):
        t_errs.append(f"Loaded ctx values {ctx_vals} != {ctx}")
    for k in ("la_prefetched", "la_hits", "la_wasted"):
        if banner.get(k) is None:
            banner[k] = 0
    metrics = None if dec is None else {
        "tok_s": dec["tok_s"], "ms_step": dec["ms_step"], "tok_per_step": dec["tok_per_step"],
        "accept_pct": dec["accept_pct"], "hit_rate_pct": banner["hit_rate"], "pcie_h2d_MiB": banner["pcie_h2d_MiB"],
    }
    return {"errors": banner_errs + dec_errs + t_errs, "banner": banner, "decode": dec, "metrics": metrics,
            "tokens_count": len(tokens) if tokens is not None else None, "tokens_sha256": sha,
            "loaded_ctx": ctx_vals[-1] if ctx_vals else None}


def _flag_values(cmd: Any, flag: str) -> list[str]:
    if not isinstance(cmd, list) or not all(isinstance(x, str) for x in cmd):
        return []
    return [cmd[i + 1] for i, tok in enumerate(cmd[:-1]) if tok == flag]


def _tau_banner_matches(got: list[float] | None, env_str: str) -> bool:
    if got is None or len(got) != K_MAX_SPEC:
        return False
    try:
        exp = expand_tau_list(parse_tau_float_list(env_str), K_MAX_SPEC)
    except ValueError:
        return False
    return all(abs(g - e) <= 5e-4 * max(1.0, abs(e)) for g, e in zip(got, exp))


def banner_expected_errors(b: dict[str, Any], exp: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if b.get("mqa_v2") != exp["mqa_v2"]:
        errs.append(f"banner mqa_v2={b.get('mqa_v2')!r} != expected {exp['mqa_v2']}")
    if not _tau_banner_matches(b.get("mtp_tau_cont"), exp["tau_cont"]):
        errs.append(f"banner mtp_tau_cont={b.get('mtp_tau_cont')!r} != expected from env {exp['tau_cont']!r}")
    if not _tau_banner_matches(b.get("mtp_tau_verify"), exp["tau_verify"]):
        errs.append(f"banner mtp_tau_verify={b.get('mtp_tau_verify')!r} != expected from env {exp['tau_verify']!r}")
    if b.get("lookahead") not in (None, exp.get("lookahead", 0)):
        errs.append(f"banner lookahead={b.get('lookahead')!r} != expected {exp.get('lookahead', 0)}")
    return errs


def verify_record(rec: dict[str, Any], *, arm_spec: dict[str, Any], prompt_id: str, gen: int,
                  model: str, draft: str, ctx: int = DEFAULT_CTX, kv: str = DEFAULT_KV,
                  mode: str = DEFAULT_MODE, spec: int = DEFAULT_SPEC) -> tuple[list[str], bool]:
    """Pure fail-closed re-verification from raw stdout/stderr/cmd/env. Returns (errors, sha_ok)."""
    errs: list[str] = []
    if rec.get("returncode") != 0 or type(rec.get("returncode")) is not int:
        errs.append(f"returncode={rec.get('returncode')!r} != 0")
    if rec.get("timed_out") is not False:
        errs.append(f"timed_out={rec.get('timed_out')!r} is not False")
    if type(rec.get("new_gpu_faults")) is not int or rec["new_gpu_faults"] != 0:
        errs.append(f"new_gpu_faults={rec.get('new_gpu_faults')!r} != 0")
    if prompt_id not in PROMPTS:
        errs.append(f"unknown prompt_id {prompt_id!r}")
    want_flags = {"--model": model, "--draft": draft, "--card": str(CARD), "--ctx": str(ctx), "--kv": kv,
                  "--mode": mode, "--spec": str(spec), "--gen": str(gen)}
    if prompt_id in PROMPTS:
        want_flags["--prompt"] = PROMPTS[prompt_id]
    for flag, want in want_flags.items():
        if _flag_values(rec.get("cmd"), flag) != [want]:
            errs.append(f"cmd {flag} values {_flag_values(rec.get('cmd'), flag)} != [{want!r}]")

    env_s = rec.get("env_summary") or {}
    want_env = {**PINNED_ENV, **arm_spec["env"], "ONEAPI_DEVICE_SELECTOR": f"level_zero:{CARD}"}
    for k, v in want_env.items():
        if env_s.get(k) != v:
            errs.append(f"env {k}={env_s.get(k)!r} != {v!r}")

    parsed = parse_engine_output(rec.get("stdout", ""), rec.get("stderr", ""), ctx=ctx)
    errs.extend(f"parse: {e}" for e in parsed["errors"])
    errs.extend(banner_expected_errors(parsed["banner"], arm_spec["expect"]))
    loaded_lines = RE_LOADED_LINE.findall(rec.get("stderr", "") + "\n" + rec.get("stdout", ""))
    if not loaded_lines:
        errs.append("missing [b70_engine] Loaded line")
    else:
        last_loaded = loaded_lines[-1]
        for key, want_val in (("kv", kv), ("mode", mode), ("mtp", str(spec))):
            ms = re.findall(rf"\b{key}=([^\s|]+)", last_loaded)
            if ms != [want_val]:
                errs.append(f"Loaded banner {key}={ms} != [{want_val!r}]")
    dec = parsed["decode"]
    if dec is not None and dec["accept_b"] > dec["steps"] * spec:
        errs.append(f"DECODE accept_b={dec['accept_b']} > steps*spec={dec['steps'] * spec}")
    if dec is not None and parsed["tokens_count"] is not None and dec["n"] != parsed["tokens_count"]:
        errs.append(f"DECODE n={dec['n']} != tokens_count={parsed['tokens_count']}")
    if parsed["tokens_count"] != gen:
        errs.append(f"tokens_count={parsed['tokens_count']} != gen={gen}")
    want_sha, got_sha = expected_sha(prompt_id, gen), parsed["tokens_sha256"]
    sha_ok = got_sha is not None and parsed["tokens_count"] == gen and (want_sha is None or got_sha == want_sha)
    if want_sha is not None and got_sha != want_sha:
        errs.append(f"TOKENS SHA {got_sha!r} != known {want_sha}")
    if rec.get("sha_ok") != sha_ok or rec.get("tokens_sha256") != got_sha:
        errs.append("stored sha_ok / tokens_sha256 disagrees with raw re-parse")
    return errs, bool(sha_ok)


# ---- Live campaign ---------------------------------------------------------------------------------------------------


def run_subprocess(cmd: list[str], env: dict[str, str], timeout_s: int) -> tuple[int | None, bool, str, str, float]:
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    _ACTIVE_PROCS.add(p)
    timed_out = False
    try:
        out, err = p.communicate(timeout=timeout_s)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        terminate_leader(p, grace_s=20.0)
        try:
            out, err = p.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            out, err = "", ""
        rc = p.returncode
    finally:
        _ACTIVE_PROCS.discard(p)
    return rc, timed_out, out or "", err or "", time.monotonic() - t0


def resolve_bin(bin_arg: str) -> str:
    p = Path(bin_arg)
    if p.is_file():
        return str(p)
    rp = REPO_ROOT / bin_arg
    if rp.is_file():
        return str(rp)
    if bin_arg == DEFAULT_BIN and Path(FALLBACK_BIN).is_file():
        return FALLBACK_BIN
    return str(rp) if bin_arg == DEFAULT_BIN else bin_arg


def print_summary_table(
    runs: list[dict[str, Any]],
    total_faults: int | None,
    final_pass: bool,
    arm: str = "",
    *,
    observed_faults: int | None = None,
    measured_windows: int | None = None,
    expected_windows: int | None = None,
    campaign_status: str | None = None,
) -> None:
    print("\t".join(("arm", "group", "tok/s", "ms/step", "tok/step", "accept%", "hit_rate%", "pcie_h2d_MiB",
                     "sha_ok", "new_gpu_faults")))
    for r in runs:
        m = r.get("metrics") or {}
        f = lambda k: f"{m[k]:.2f}" if is_finite(m.get(k)) else "NA"
        print("\t".join([str(r.get("arm_label")), str(r.get("group", "")), f("tok_s"), f("ms_step"), f("tok_per_step"),
                         f("accept_pct"), f("hit_rate_pct"), f("pcie_h2d_MiB"), str(r.get("sha_ok")),
                         str(r.get("new_gpu_faults"))]))
    if arm == "combined-abba" and final_pass:
        groups: dict[str, list[float]] = {}
        for r in runs:
            if is_finite((r.get("metrics") or {}).get("tok_s")):
                groups.setdefault(str(r.get("group")), []).append(float(r["metrics"]["tok_s"]))
        if groups.get("baseline") and groups.get("candidate"):
            b_mean, c_mean = statistics.mean(groups["baseline"]), statistics.mean(groups["candidate"])
            print(f"ABBA_GROUP_MEAN_TOK_S baseline={b_mean:.3f} candidate={c_mean:.3f} "
                  f"speedup={c_mean / b_mean:.4f}x")
    total_str = "null" if total_faults is None else str(total_faults)
    print(f"TOTAL_NEW_GPU_FAULTS={total_str}")
    if measured_windows is not None and expected_windows is not None:
        obs_str = "null" if observed_faults is None else str(observed_faults)
        status_str = campaign_status or ("complete" if measured_windows == expected_windows else "incomplete")
        print(f"FAULT_COVERAGE={measured_windows}/{expected_windows} OBSERVED_MIN_GPU_FAULTS={obs_str} CAMPAIGN_STATUS={status_str}")
    print(f"FINAL_PASS={1 if final_pass else 0}")


def run_campaign(
    args: argparse.Namespace,
    *,
    journal_reader: Any = None,
    proc_runner: Any = None,
    preflight_fn: Any = None,
    env_loader: Any = None,
    install_signals: bool = True,
) -> int:
    if install_signals:
        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)
    prompt_ids = list(dict.fromkeys(p.strip() for p in args.prompts.split(",") if p.strip()))
    if not prompt_ids or any(p not in PROMPTS for p in prompt_ids):
        raise SystemExit(f"--prompts must be non-empty ids from {sorted(PROMPTS)}, got {args.prompts!r}")
    if args.gen < 2 or args.reps < 1 or args.timeout < 60 or args.ctx < 64 or args.spec < 1 or args.spec > 3:
        raise SystemExit("require --gen >= 2, --reps >= 1, --timeout >= 60, --ctx >= 64, 1 <= --spec <= 3")
    arms = build_arm_plan(args)
    bin_path = resolve_bin(args.bin)
    if proc_runner is None:
        if not Path(bin_path).is_file():
            raise SystemExit(f"--bin {bin_path!r} not found; build b70_engine first or pass --bin PATH")
        for label, fpath in (("--model", args.model), ("--draft", args.draft)):
            if not Path(fpath).is_file():
                raise SystemExit(f"{label} {fpath!r} not found")

    _read_journal = journal_reader or read_kernel_journal
    _run_proc = proc_runner or run_subprocess
    _preflight = preflight_fn or preflight
    _load_env = env_loader or source_oneapi_env
    base_env, oneapi_note = _load_env(args.setvars, args.no_source_oneapi)
    print(f"[nc10] oneAPI env: {oneapi_note}", flush=True)
    pf = _preflight()
    if "offline_blocks" in pf and "mem_available_gib" in pf:
        print(f"PREFLIGHT_OK offline={pf['offline_blocks']} MemAvailable={pf['mem_available_gib']:.2f} GiB Card0_idle=1",
              flush=True)
    expected_windows = args.reps * len(prompt_ids) * len(arms)
    receipt: dict[str, Any] = {
        "schema": SCHEMA, "created_utc": utc_now(), "arm": args.arm, "bin": bin_path, "model": args.model, "draft": args.draft,
        "ctx": args.ctx, "spec": args.spec, "kv": args.kv, "mode": args.mode, "gen": args.gen,
        "tau_cont": args.tau_cont, "tau_verify": args.tau_verify, "configs": args.configs,
        "prompts": prompt_ids, "oneapi_note": oneapi_note, "preflight": pf,
        "timeout_s": args.timeout, "runs": [],
        "expected_windows": expected_windows,
        "completed_windows": 0,
        "measured_fault_windows": 0,
        "fault_log_unavailable": False,
        "observed_new_gpu_faults": 0,
        "TOTAL_NEW_GPU_FAULTS": None,
        "campaign_status": "in_progress",
        "final_pass": False,
    }

    observed_faults, measured_windows, fault_log_unavailable, aborted = 0, 0, False, False

    def _compute_aggregate_faults(observed: int, measured: int, unavailable: bool) -> int | None:
        if unavailable:
            return None
        if observed > 0:
            return observed
        return 0 if measured == expected_windows else None

    def _sync_fault_state(campaign_status: str | None = None) -> None:
        receipt["completed_windows"] = len(receipt["runs"])
        receipt["measured_fault_windows"] = measured_windows
        receipt["fault_log_unavailable"] = fault_log_unavailable
        receipt["observed_new_gpu_faults"] = observed_faults
        receipt["TOTAL_NEW_GPU_FAULTS"] = _compute_aggregate_faults(
            observed_faults, measured_windows, fault_log_unavailable
        )
        if campaign_status is not None:
            receipt["campaign_status"] = campaign_status

    def save() -> None:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
        tmp_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        os.replace(tmp_p, out_p)

    j_campaign_base, err_base = _read_journal()
    if j_campaign_base is None:
        fault_log_unavailable = True
        receipt["abort_reason"], aborted = f"kernel journal unavailable at campaign start: {err_base}", True
        _sync_fault_state("aborted_fault_log_unavailable")
        save()
        print_summary_table(
            receipt["runs"],
            receipt["TOTAL_NEW_GPU_FAULTS"],
            False,
            arm=args.arm,
            observed_faults=receipt["observed_new_gpu_faults"],
            measured_windows=measured_windows,
            expected_windows=expected_windows,
            campaign_status=receipt["campaign_status"],
        )
        return 1
    c_last = fault_counter(j_campaign_base)
    for rep in range(args.reps):
        for pid in prompt_ids:
            for arm_spec in arms:
                if aborted:
                    break
                env = child_env(base_env, arm_spec)
                cmd = build_engine_cmd(bin_path, model=args.model, draft=args.draft, prompt_text=PROMPTS[pid],
                                       gen=args.gen, ctx=args.ctx, kv=args.kv, mode=args.mode, spec=args.spec)
                j_b, err_b = _read_journal()
                if j_b is None:
                    fault_log_unavailable = True
                    receipt["abort_reason"], aborted = f"kernel journal unavailable before run: {err_b}", True
                    _sync_fault_state("aborted_fault_log_unavailable")
                    save()
                    break
                c_b = fault_counter(j_b)
                gap_delta = counter_delta_count(c_last, c_b)
                if gap_delta is None:
                    fault_log_unavailable = True
                    receipt["abort_reason"], aborted = f"inter-run GPU fault delta=None before {arm_spec['label']}", True
                    _sync_fault_state("aborted_fault_log_unavailable")
                    save()
                    break
                if gap_delta > 0:
                    observed_faults += gap_delta
                    receipt["abort_reason"], aborted = f"inter-run GPU fault delta={gap_delta} before {arm_spec['label']}", True
                    _sync_fault_state("aborted")
                    save()
                    break
                rc, timed_out, out, err, wall_s = _run_proc(cmd, env, args.timeout)
                j_a, err_a = _read_journal()
                c_a = fault_counter(j_a)
                delta = counter_delta_count(c_b, c_a)
                c_last = c_a if c_a is not None else c_last
                if delta is None:
                    fault_log_unavailable = True
                    receipt["abort_reason"], aborted = f"kernel journal unavailable after run: {err_a}", True
                else:
                    measured_windows += 1
                    observed_faults += delta
                    if delta > 0:
                        receipt["abort_reason"], aborted = f"{delta} new GPU faults detected during run", True
                if timed_out or rc != 0:
                    receipt["abort_reason"], aborted = f"run failed rc={rc} timed_out={timed_out}", True

                parsed = parse_engine_output(out, err, ctx=args.ctx)
                env_s = {k: v for k, v in env.items()
                         if k in PINNED_ENV or k == "ONEAPI_DEVICE_SELECTOR" or k in arm_spec["env"]}
                want_sha = expected_sha(pid, args.gen)
                rec: dict[str, Any] = {
                    "arm_label": arm_spec["label"], "group": arm_spec["group"], "rep": rep, "prompt_id": pid,
                    "gen": args.gen, "cmd": cmd, "env_summary": env_s, "returncode": rc, "timed_out": timed_out,
                    "wall_s": round(wall_s, 3), "new_gpu_faults": delta, "tokens_sha256": parsed["tokens_sha256"],
                    "tokens_count": parsed["tokens_count"], "metrics": parsed["metrics"], "decode": parsed["decode"],
                    "banner": parsed["banner"], "stdout": out, "stderr": err,
                }
                rec["sha_ok"] = (rec["tokens_sha256"] is not None and rec["tokens_count"] == args.gen
                                 and (want_sha is None or rec["tokens_sha256"] == want_sha))
                verrs, rec["sha_ok"] = verify_record(rec, arm_spec=arm_spec, prompt_id=pid, gen=args.gen,
                                                     model=args.model, draft=args.draft, ctx=args.ctx, kv=args.kv,
                                                     mode=args.mode, spec=args.spec)
                rec["verify_errors"] = verrs
                receipt["runs"].append(rec)
                _sync_fault_state()
                save()
                print(f"[nc10] {arm_spec['label']} {pid} rep={rep} tok/s={(rec['metrics'] or {}).get('tok_s')} "
                      f"sha_ok={rec['sha_ok']} faults={delta} verrs={len(verrs)}", flush=True)

    parity_errs = [f"{pid}: cross-arm SHAs diverge" for pid in prompt_ids
                   if len({r["tokens_sha256"] for r in receipt["runs"] if r["prompt_id"] == pid and r["tokens_sha256"]}) > 1]
    receipt["cross_arm_parity_errors"] = parity_errs
    _sync_fault_state()
    receipt["final_pass"] = (not aborted and not fault_log_unavailable and not parity_errs
                             and measured_windows == expected_windows and len(receipt["runs"]) == expected_windows
                             and all(not r["verify_errors"] and r["sha_ok"] for r in receipt["runs"])
                             and receipt["TOTAL_NEW_GPU_FAULTS"] == 0)
    if receipt["final_pass"]:
        receipt["campaign_status"] = "complete"
    elif fault_log_unavailable:
        receipt["campaign_status"] = "aborted_fault_log_unavailable"
    elif aborted:
        receipt["campaign_status"] = "aborted"
    else:
        receipt["campaign_status"] = "failed_verification"
    save()
    print_summary_table(
        receipt["runs"],
        receipt["TOTAL_NEW_GPU_FAULTS"],
        receipt["final_pass"],
        arm=args.arm,
        observed_faults=receipt["observed_new_gpu_faults"],
        measured_windows=measured_windows,
        expected_windows=expected_windows,
        campaign_status=receipt["campaign_status"],
    )
    return 0 if receipt["final_pass"] else 1


# ---- Offline self-test -----------------------------------------------------------------------------------------------

REAL_CARD_LINE = (
    "[nemochonk] card 0: 29.39 GiB on the card, 44.62 GiB of MXFP4 experts in host RAM, staging 2 x 30 experts (191 MiB), "
    "kv=f16 xetile16=1 prefetch=1 direct_dma=1 cache_slots=7116 mtp=3 hnorm_post=1 q8_fast=1 shadow=2 gdp_fuse=1 "
    "ram_interleave=0 async_h2d=1 l0_h2d=1 q8_fuse=1 batched_argmax=1 down_retile=0 hc_fuse=1 fast_route=1 q8_v2=1 "
    "gdp_v2=1 hc_v2=1 h2d_pipelined=1 ram_integrity=1 ram_verify_h2d=0 lookahead=0 lookahead_k=1 mtp_conf_tau=0 "
    "mqa_v2=1 mtp_tau_cont=0,0,0,0,0 mtp_tau_verify=0,0,0,0,0"
)
REAL_SUMMARY_LINE = ("[nemochonk] expert cache: slots=7116 resident=5475 hits=31085 misses=5475 evictions=0 overflow=0 "
                     "hit_rate=85.02% pcie_h2d_MiB=17451.6")


def _synth_io(bline: str = REAL_CARD_LINE, summary: str = REAL_SUMMARY_LINE, prewarm: str = "ram",
              tok_line: str = REAL_GOLDEN_TOKENS_LINE, ctx: int = DEFAULT_CTX, spec: int = DEFAULT_SPEC) -> tuple[str, str]:
    n = len(tok_line.split()[1].split(","))
    steps = 73 if n == 128 else max(1, (n - 1) // 2)
    dec_ms = (n - 1) * 1000.0 / 42.63
    tps, tok_s = (n - 1) / steps, 42.63
    stdout = (f"DECODE  {n} tok in {dec_ms:.2f} ms ({tok_s:.2f} tok/s) [kv=f16, tp=1, slots=1, nemochonk-mtp={spec}, "
              f"steps={steps}, tok/step={tps:.2f}, accept=54/215 (25.1%), mode=lossless]\n{tok_line}\nTEXT  sample\n")
    stderr = ("[arcane] card=0 name=Intel(R) Arc(TM) Pro B70 Graphics pci_bdf=0000:43:00.0\n"
              "[nemochonk] ram_integrity: experts=14336 bytes=44.62 GiB hash_ms=787.5 verify_ms=781.8 ok=1\n" + bline + "\n"
              f"[nemochonk] expert cache: 22682 MiB, advise=1 prewarm={prewarm}\n"
              f"[b70_engine] Loaded NemoChonk-Nano-95B-A7B-Preview (arch=nemochonk) on card(s) 0 | ctx={ctx} slots=1 kv=f16 mode=lossless mtp={spec} | 272.91s\n"
              f"{summary}\n")
    return stdout, stderr


def run_self_tests() -> int:
    checks, fails = 0, []

    def check(cond: bool, what: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            fails.append(what)

    # 1. Tau list parser & broadcast-last.
    check(parse_tau_float_list("1.8") == [1.8], "parser single float")
    check(parse_tau_float_list("1.8,2.2") == [1.8, 2.2], "parser two floats")
    check(parse_tau_float_list("1.8,1.8,0") == [1.8, 1.8, 0.0], "parser full 3-list")
    z = parse_tau_float_list("-0.0,0")[0]
    check(z == 0.0 and not math.copysign(1.0, z) < 0, "parser -0.0 normalized to +0.0")
    check(expand_tau_list([1.8]) == [1.8] * 5, "expand broadcast single")
    check(expand_tau_list(parse_tau_float_list("1.8,2.2")) == [1.8, 2.2, 2.2, 2.2, 2.2], "expand broadcast last")
    for bad in ("", "1,,2", ",1", "1,", " 1", "1 ", "1.0x", "abc", "-0.1", "nan", "NaN", "inf", "-inf",
                "1,2,3,4,5,6", "1;2"):
        try:
            parse_tau_float_list(bad)
            check(False, f"parser must reject {bad!r}")
        except ValueError:
            check(True, f"parser rejects {bad!r}")

    # 2. Config parsing (default scalar list, `;` list lists, bracketed lists, strict failures).
    cfgs = parse_configs(DEFAULT_CONFIGS)
    check([(c, v) for c, v, _, _ in cfgs] == [("0", "0"), ("1.8", "0"), ("0", "2.5"), ("1.8", "2.5")],
          f"default --configs parsing: {cfgs}")
    cfgs2 = parse_configs("1.8,2.2:0,1;0:2.5")
    check(cfgs2[0][2] == [1.8, 2.2] and cfgs2[0][3] == [0.0, 1.0] and cfgs2[1][0] == "0",
          f"semicolon-separated list configs: {cfgs2}")
    cfgs3 = parse_configs("[1.8,2.2]:[0,1],[0]:[2.5,3]")
    check(len(cfgs3) == 2 and cfgs3[0][2] == [1.8, 2.2] and cfgs3[1][3] == [2.5, 3.0],
          f"bracketed list configs without semicolons: {cfgs3}")
    for bad_cfg in ("0", "0:0:0", "-1:0", "0:nan", "1,,2:0", "0:", ":0", "", "1,2,3,4,5,6:0", "0:0,,1:0"):
        try:
            parse_configs(bad_cfg)
            check(False, f"parse_configs must reject {bad_cfg!r}")
        except ValueError:
            check(True, f"parse_configs rejects {bad_cfg!r}")

    # 3. Arm plans & child_env.
    ns = lambda **kw: argparse.Namespace(**kw)
    mqa_plan = build_arm_plan(ns(arm="mqa-ab"))
    check([a["env"][MQA_V2_ENV] for a in mqa_plan] == ["0", "1"]
          and all(a["env"][TAU_CONT_ENV] == "0" and a["env"][TAU_VERIFY_ENV] == "0"
                  and a["env"][MTP_CONF_TAU_ENV] == "0" for a in mqa_plan), "mqa-ab plan")

    sweep_plan = build_arm_plan(ns(arm="tau-sweep", configs=DEFAULT_CONFIGS))
    check(len(sweep_plan) == 4 and [a["env"][TAU_CONT_ENV] for a in sweep_plan] == ["0", "1.8", "0", "1.8"]
          and [a["env"][TAU_VERIFY_ENV] for a in sweep_plan] == ["0", "0", "2.5", "2.5"]
          and all(a["env"][MQA_V2_ENV] == "1" and a["env"][MTP_CONF_TAU_ENV] == "0" for a in sweep_plan), "tau-sweep plan")

    comb_plan = build_arm_plan(ns(arm="combined-abba", tau_cont="1.8,2.2", tau_verify="2.5"))
    check([a["env"][MQA_V2_ENV] for a in comb_plan] == ["0", "1", "1", "0"]
          and [a["group"] for a in comb_plan] == ["baseline", "candidate", "candidate", "baseline"]
          and comb_plan[1]["env"][TAU_CONT_ENV] == "1.8,2.2" and comb_plan[1]["env"][TAU_VERIFY_ENV] == "2.5"
          and comb_plan[0]["env"][TAU_CONT_ENV] == "0" and comb_plan[0]["env"][TAU_VERIFY_ENV] == "0",
          "combined-abba 0->1->1->0 plan and env")

    arm1 = mqa_plan[1]
    env = child_env({"PATH": "/bin", LOOKAHEAD_ENV: "1", "B70_NEMOCHONK_X": "1", "LD_LIBRARY_PATH": "/custom/lib"}, arm1)
    check("B70_NEMOCHONK_X" not in env and env[LOOKAHEAD_ENV] == "0" and env[MQA_V2_ENV] == "1"
          and env[PREWARM_ENV] == "ram" and env[PROF_ENV] == "0" and env[RAM_INTEGRITY_ENV] == "1"
          and env["ONEAPI_DEVICE_SELECTOR"] == "level_zero:0" and env["LD_LIBRARY_PATH"] == "/custom/lib",
          "child_env pins & strips ambient B70_NEMOCHONK_* while keeping LD_LIBRARY_PATH")

    with tempfile.TemporaryDirectory(prefix="nc10_oneapi_") as fake_oneapi_td:
        fake_lib = str(Path(fake_oneapi_td) / "compiler_lib")
        Path(fake_lib).mkdir()
        e_ld, note_ld = ensure_ld_library_path({"LD_LIBRARY_PATH": "/custom/lib"}, candidate_dirs=[fake_lib])
        check(fake_lib in e_ld["LD_LIBRARY_PATH"] and "/custom/lib" in e_ld["LD_LIBRARY_PATH"] and note_ld,
              "ensure_ld_library_path augments without dropping caller LD_LIBRARY_PATH")
    e_ld2, _ = ensure_ld_library_path({"LD_LIBRARY_PATH": "/opt/intel/oneapi/custom/lib:/x"})
    check(e_ld2["LD_LIBRARY_PATH"] == "/opt/intel/oneapi/custom/lib:/x", "ensure_ld_library_path idempotent on oneAPI path")
    e_ns, note_ns = source_oneapi_env("/nonexistent/setvars.sh", False)
    check(isinstance(e_ns, dict) and bool(note_ns) and "LD_LIBRARY_PATH" in note_ns, "source_oneapi_env graceful fallback")

    # 4. SHA oracles and prompt constants.
    check(PROMPTS[GOLDEN_PROMPT_ID] == "The capital of France is", "golden_france prompt text")
    check(PROMPTS[LONG_PROMPT_ID] == LONG_P1024 and LONG_P1024.startswith(LONG_P1024_SEED)
          and LONG_P1024.count(LONG_P1024_SEED.strip()) >= 10
          and LONG_P1024.endswith(" Summarize the key hardware trade-offs:"), "long_p1024 prompt text seed x10 + suffix")
    check(sha256_tokens_line(REAL_GOLDEN_TOKENS_LINE) == GOLDEN_SHAS_128[GOLDEN_PROMPT_ID], "golden 128 line SHA oracle")
    check(sha256_tokens_line(REAL_LONG_TOKENS_LINE) == GOLDEN_SHAS_128[LONG_PROMPT_ID], "long_p1024 128 line SHA oracle")
    check(sha256_tokens([1, 2, 3]) == sha256_tokens_line("TOKENS 1,2,3"), "canonical SHA helper")
    check(expected_sha(GOLDEN_PROMPT_ID, 128) == GOLDEN_SHAS_128[GOLDEN_PROMPT_ID]
          and expected_sha(LONG_PROMPT_ID, 128) == GOLDEN_SHAS_128[LONG_PROMPT_ID]
          and expected_sha(GOLDEN_PROMPT_ID, 32) is None, "expected_sha oracle selection")

    # 5. Banner regexes & parse_engine_output.
    bline_tau = REAL_CARD_LINE.replace("mqa_v2=1 mtp_tau_cont=0,0,0,0,0 mtp_tau_verify=0,0,0,0,0",
                                       "mqa_v2=1 mtp_tau_cont=1.8,2.2,2.2,2.2,2.2 mtp_tau_verify=0,2.5,0,0,0")
    out_b, err_b = _synth_io(bline=bline_tau)
    p = parse_engine_output(out_b, err_b)
    b = p["banner"]
    check(not p["errors"] and b["mqa_v2"] == 1 and b["mtp_tau_cont"] == [1.8, 2.2, 2.2, 2.2, 2.2]
          and b["mtp_tau_verify"] == [0.0, 2.5, 0.0, 0.0, 0.0] and b["prewarm"] == "ram" and b["ram_integrity"] == 1,
          f"banner parse clean tau lists: {p['errors']}")
    check(not banner_expected_errors(b, {"mqa_v2": 1, "tau_cont": "1.8,2.2", "tau_verify": "0,2.5,0"}),
          "banner_expected_errors broadcast-last env match")
    check(bool(banner_expected_errors(b, {"mqa_v2": 1, "tau_cont": "1.8,2.3", "tau_verify": "0,2.5,0"})),
          "banner_expected_errors rejects mismatched tau_cont")
    check(bool(banner_expected_errors(b, {"mqa_v2": 0, "tau_cont": "1.8,2.2", "tau_verify": "0,2.5,0"})),
          "banner_expected_errors rejects mismatched mqa_v2")

    b_br = parse_banner(REAL_CARD_LINE.replace("mtp_tau_cont=0,0,0,0,0", "mtp_tau_cont=[0, 0, 0]")
                        .replace("mtp_tau_verify=0,0,0,0,0", "mtp_tau_verify=[0,0,0]"))[0]
    check(b_br["mtp_tau_cont"] == [0.0, 0.0, 0.0] and b_br["mtp_tau_verify"] == [0.0, 0.0, 0.0],
          "banner bracketed float list syntax accepted")
    for bad_bline, what in (
        (REAL_CARD_LINE.replace("mqa_v2=1", "mqa_v2=2"), "mqa_v2 out of range"),
        (REAL_CARD_LINE.replace("mqa_v2=1", "mqa_v2=1 mqa_v2=1"), "duplicate mqa_v2"),
        (REAL_CARD_LINE.replace(" mtp_tau_verify=0,0,0,0,0", ""), "missing mtp_tau_verify"),
        (REAL_CARD_LINE.replace("mtp_tau_cont=0,0,0,0,0", "mtp_tau_cont=-1,0"), "negative mtp_tau_cont"),
        (REAL_CARD_LINE.replace("mtp_tau_verify=0,0,0,0,0", "mtp_tau_verify=nan,0"), "nan mtp_tau_verify"),
        (REAL_CARD_LINE.replace("lookahead=0", "lookahead=1"), "lookahead=1 banner"),
    ):
        _, be = parse_banner(bad_bline + "\n" + REAL_SUMMARY_LINE + " prewarm=ram")
        check(bool(be), f"banner rejects {what}")

    # 6. Journal counter & preflight on fake trees (no real GPU/journal access).
    j0 = ["normal boot", "old page fault logged earlier"]
    check(counter_delta_count(fault_counter(j0), fault_counter(j0 + ["xe: Fault response: -EFAULT"])) == 1
          and counter_delta_count(fault_counter(j0), fault_counter(j0)) == 0
          and counter_delta_count(None, fault_counter(j0)) is None, "journal fault multiset delta")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        sysm = root / "sys"; sysm.mkdir()
        for bn in range(50, 60):
            d = sysm / f"memory{bn}"; d.mkdir()
            (d / "state").write_text("offline\n" if bn in REQUIRED_OFFLINE_BLOCKS else "online\n")
        mi = root / "meminfo"; mi.write_text("MemAvailable: 100000000 kB\n")
        pr = root / "proc"; (pr / "4242").mkdir(parents=True)
        pf_ok = preflight(sysm, mi, pr)
        check(pf_ok["offline_blocks"] == REQUIRED_OFFLINE_BLOCKS, "preflight clean fake tree")
        for cmdline, reason in ((b"/x/b70_engine\x00--card\x000\x00", "card 0 busy"), (b"/x/b70_engine\x00", "default card busy")):
            (pr / "4242" / "cmdline").write_bytes(cmdline)
            try:
                preflight(sysm, mi, pr)
                check(False, f"preflight must reject {reason}")
            except RuntimeError:
                check(True, f"preflight rejects {reason}")
        (pr / "4242" / "cmdline").write_bytes(b"/x/b70_engine\x00--card\x003\x00")
        check(preflight(sysm, mi, pr)["card0_busy_pids"] == [], "card 3 engine allowed")
        mi.write_text("MemAvailable: 80000000 kB\n")
        try:
            preflight(sysm, mi, pr)
            check(False, "low MemAvailable must reject")
        except RuntimeError:
            check(True, "low MemAvailable rejected")
        mi.write_text("MemAvailable: 100000000 kB\n")
        (sysm / "memory55" / "state").write_text("offline\n")
        try:
            preflight(sysm, mi, pr)
            check(False, "extra offline block must reject")
        except RuntimeError:
            check(True, "offline blocks mismatch rejected")

    # 7. verify_record clean pass & fail-closed mutations.
    out, err = _synth_io()
    cmd = build_engine_cmd("/fake/b70_engine", model=DEFAULT_MODEL, draft=DEFAULT_DRAFT,
                           prompt_text=PROMPTS[GOLDEN_PROMPT_ID], gen=128)
    base_rec = {"returncode": 0, "timed_out": False, "new_gpu_faults": 0, "cmd": cmd,
                "env_summary": {**PINNED_ENV, **arm1["env"], "ONEAPI_DEVICE_SELECTOR": "level_zero:0"},
                "stdout": out, "stderr": err, "tokens_sha256": GOLDEN_SHAS_128[GOLDEN_PROMPT_ID],
                "tokens_count": 128, "sha_ok": True}
    verrs, sha_ok = verify_record(base_rec, arm_spec=arm1, prompt_id=GOLDEN_PROMPT_ID, gen=128,
                                  model=DEFAULT_MODEL, draft=DEFAULT_DRAFT)
    check(not verrs and sha_ok, f"clean mqa1 golden record verifies: {verrs}")

    long_spec = sweep_plan[3]
    out_l, err_l = _synth_io(
        bline=REAL_CARD_LINE.replace("mtp_tau_cont=0,0,0,0,0", "mtp_tau_cont=1.8,1.8,1.8,1.8,1.8")
        .replace("mtp_tau_verify=0,0,0,0,0", "mtp_tau_verify=2.5,2.5,2.5,2.5,2.5"),
        tok_line=REAL_LONG_TOKENS_LINE)
    cmd_l = build_engine_cmd("/fake/b70_engine", model=DEFAULT_MODEL, draft=DEFAULT_DRAFT,
                             prompt_text=PROMPTS[LONG_PROMPT_ID], gen=128)
    rec_l = {"returncode": 0, "timed_out": False, "new_gpu_faults": 0, "cmd": cmd_l,
             "env_summary": {**PINNED_ENV, **long_spec["env"], "ONEAPI_DEVICE_SELECTOR": "level_zero:0"},
             "stdout": out_l, "stderr": err_l, "tokens_sha256": GOLDEN_SHAS_128[LONG_PROMPT_ID],
             "tokens_count": 128, "sha_ok": True}
    verrs_l, sha_ok_l = verify_record(rec_l, arm_spec=long_spec, prompt_id=LONG_PROMPT_ID, gen=128,
                                      model=DEFAULT_MODEL, draft=DEFAULT_DRAFT)
    check(not verrs_l and sha_ok_l, f"clean tau-sweep long_p1024 record verifies: {verrs_l}")

    def mut_sha(r: dict[str, Any]) -> None:
        toks = REAL_GOLDEN_TOKENS_LINE.split()[1].split(",")
        toks[5] = str(int(toks[5]) + 1)
        r["stdout"] = r["stdout"].replace(REAL_GOLDEN_TOKENS_LINE, "TOKENS " + ",".join(toks))
        r["tokens_sha256"] = parse_engine_output(r["stdout"], r["stderr"])["tokens_sha256"]

    s_rep = lambda a, b_: (lambda r: r.update(stderr=r["stderr"].replace(a, b_)))
    o_rep = lambda a, b_: (lambda r: r.update(stdout=r["stdout"].replace(a, b_)))
    e_set = lambda k, v: (lambda r: r["env_summary"].__setitem__(k, v))
    mutations = [
        ("sha mismatch", mut_sha), ("mqa_v2 banner", s_rep("mqa_v2=1", "mqa_v2=0")),
        ("mtp_tau_cont nonzero", s_rep("mtp_tau_cont=0,0,0,0,0", "mtp_tau_cont=1.8,1.8,1.8,1.8,1.8")),
        ("mtp_tau_verify nonzero", s_rep("mtp_tau_verify=0,0,0,0,0", "mtp_tau_verify=2.5,0,0,0,0")),
        ("missing mtp_tau_verify", s_rep(" mtp_tau_verify=0,0,0,0,0", "")),
        ("mqa_v2=2 banner", s_rep("mqa_v2=1", "mqa_v2=2")),
        ("prewarm=0", s_rep("prewarm=ram", "prewarm=0")), ("ram_integrity=0", s_rep("ram_integrity=1", "ram_integrity=0")),
        ("ram ok=0", s_rep("ok=1", "ok=0")), ("steps mismatch", o_rep("steps=73", "steps=72")),
        ("ctx mismatch", s_rep("ctx=4096", "ctx=8192")),
        ("card=1 cmd", lambda r: r["cmd"].__setitem__(r["cmd"].index("--card") + 1, "1")),
        ("spec cmd flag", lambda r: r["cmd"].__setitem__(r["cmd"].index("--spec") + 1, "2")),
        ("ctx cmd flag", lambda r: r["cmd"].__setitem__(r["cmd"].index("--ctx") + 1, "2048")),
        ("env PREWARM=0", e_set(PREWARM_ENV, "0")), ("env MQA_V2=0", e_set(MQA_V2_ENV, "0")),
        ("env TAU_VERIFY", e_set(TAU_VERIFY_ENV, "1.8")), ("env LOOKAHEAD=1", e_set(LOOKAHEAD_ENV, "1")),
        ("new_gpu_faults=1", lambda r: r.update(new_gpu_faults=1)),
        ("new_gpu_faults=None", lambda r: r.update(new_gpu_faults=None)),
        ("timed_out", lambda r: r.update(timed_out=True)), ("rc=1", lambda r: r.update(returncode=1)),
        ("sha_ok tamper", lambda r: r.update(sha_ok=False)),
    ]
    for name, fn in mutations:
        r = json.loads(json.dumps(base_rec))
        fn(r)
        e, ok = verify_record(r, arm_spec=arm1, prompt_id=GOLDEN_PROMPT_ID, gen=128,
                              model=DEFAULT_MODEL, draft=DEFAULT_DRAFT)
        check(bool(e) and (not ok if name == "sha mismatch" else True), f"mutation rejected: {name} (errs={e})")

    # CLI defaults & combined-abba ABBA summary format.
    check(main_parse_defaults_ok(), "CLI defaults match spec (--bin, --ctx, --kv, --mode, --spec, --gen, --timeout)")
    buf = io.StringIO()
    fake_runs = [
        {"arm_label": "A_base_0", "group": "baseline", "metrics": {"tok_s": 40.0}, "sha_ok": True, "new_gpu_faults": 0},
        {"arm_label": "B_cand_1", "group": "candidate", "metrics": {"tok_s": 44.0}, "sha_ok": True, "new_gpu_faults": 0},
        {"arm_label": "B_cand_2", "group": "candidate", "metrics": {"tok_s": 46.0}, "sha_ok": True, "new_gpu_faults": 0},
        {"arm_label": "A_base_3", "group": "baseline", "metrics": {"tok_s": 42.0}, "sha_ok": True, "new_gpu_faults": 0},
    ]
    with contextlib.redirect_stdout(buf):
        print_summary_table(fake_runs, 0, True, arm="combined-abba")
    check("tok/s" in buf.getvalue() and "TOTAL_NEW_GPU_FAULTS=0" in buf.getvalue() and "FINAL_PASS=1" in buf.getvalue()
          and "speedup=1.0976x" in buf.getvalue(), "summary table + ABBA mean ratio")

    # 8. #778 aggregate fault-coverage & inter-run fault semantics (injected journal & fake proc, no real GPU/journalctl).
    with tempfile.TemporaryDirectory(prefix="nc10_778_") as td:
        def _run_fake_campaign(name: str, journal_seq: list[tuple[list[str] | None, str | None]],
                               proc_fn: Any = None, reps: int = 1) -> tuple[int, dict[str, Any], str]:
            it = iter(journal_seq)
            def _jreader():
                return next(it)
            def _default_proc(cmd, env, timeout):
                mqa_val = env.get(MQA_V2_ENV, "1")
                bline = REAL_CARD_LINE.replace("mqa_v2=1", f"mqa_v2={mqa_val}")
                out_s, err_s = _synth_io(bline=bline)
                return 0, False, out_s, err_s, 1.0
            out_path = Path(td) / f"{name}.json"
            c_args = argparse.Namespace(
                arm="mqa-ab", bin="/fake/b70_engine", out=str(out_path),
                prompts=GOLDEN_PROMPT_ID, gen=128, ctx=DEFAULT_CTX, kv=DEFAULT_KV,
                mode=DEFAULT_MODE, spec=DEFAULT_SPEC, configs=DEFAULT_CONFIGS,
                tau_cont="1.8", tau_verify="2.5", reps=reps, timeout=60,
                model=DEFAULT_MODEL, draft=DEFAULT_DRAFT, setvars=None, no_source_oneapi=True,
            )
            cap = io.StringIO()
            with contextlib.redirect_stdout(cap):
                rc = run_campaign(
                    c_args,
                    journal_reader=_jreader,
                    proc_runner=proc_fn or _default_proc,
                    preflight_fn=lambda: {"fake": True},
                    env_loader=lambda _s, _n: ({"PATH": "/bin"}, "fake"),
                    install_signals=False,
                )
            return rc, json.loads(out_path.read_text(encoding="utf-8")), cap.getvalue()

        # 8a) Campaign-start journal unavailable -> 0 runs, TOTAL_NEW_GPU_FAULTS=null (not 0), FINAL_PASS=0.
        rc0, j0_r, s0 = _run_fake_campaign("start_unavail", [(None, "permission denied")])
        check(rc0 == 1 and j0_r["TOTAL_NEW_GPU_FAULTS"] is None and j0_r["final_pass"] is False
              and j0_r["fault_log_unavailable"] is True and j0_r["completed_windows"] == 0
              and j0_r["measured_fault_windows"] == 0 and j0_r["expected_windows"] == 2
              and j0_r["campaign_status"] == "aborted_fault_log_unavailable"
              and "TOTAL_NEW_GPU_FAULTS=null" in s0 and "TOTAL_NEW_GPU_FAULTS=0" not in s0
              and "FINAL_PASS=0" in s0, "778 nc10: campaign-start unavailable -> null, no false zero")

        # 8b) First before-run journal unavailable -> 0 runs, TOTAL_NEW_GPU_FAULTS=null, FINAL_PASS=0.
        rc1, j1_r, s1 = _run_fake_campaign("before_unavail", [([], None), (None, "journal died")])
        check(rc1 == 1 and j1_r["TOTAL_NEW_GPU_FAULTS"] is None and j1_r["final_pass"] is False
              and j1_r["fault_log_unavailable"] is True and j1_r["completed_windows"] == 0
              and j1_r["measured_fault_windows"] == 0 and j1_r["expected_windows"] == 2
              and j1_r["campaign_status"] == "aborted_fault_log_unavailable"
              and "TOTAL_NEW_GPU_FAULTS=null" in s1 and "TOTAL_NEW_GPU_FAULTS=0" not in s1
              and "FINAL_PASS=0" in s1, "778 nc10: first before unavailable -> null, no false zero")

        # 8c) After-run journal unavailable -> run new_gpu_faults is None, aggregate is null, FINAL_PASS=0.
        rc2, j2_r, s2 = _run_fake_campaign("after_unavail", [([], None), ([], None), (None, "journal vanished")])
        check(rc2 == 1 and len(j2_r["runs"]) == 1 and j2_r["runs"][0]["new_gpu_faults"] is None
              and j2_r["TOTAL_NEW_GPU_FAULTS"] is None and j2_r["measured_fault_windows"] == 0
              and j2_r["completed_windows"] == 1 and j2_r["expected_windows"] == 2
              and j2_r["campaign_status"] == "aborted_fault_log_unavailable"
              and "TOTAL_NEW_GPU_FAULTS=null" in s2 and "FINAL_PASS=0" in s2,
              "778 nc10: after unavailable -> run null & aggregate null")

        # 8d) Completed clean campaign (2/2 windows) -> TOTAL_NEW_GPU_FAULTS == 0, FINAL_PASS=1.
        rc3, j3_r, s3 = _run_fake_campaign("clean_complete", [([], None)] * 5)
        check(rc3 == 0 and j3_r["TOTAL_NEW_GPU_FAULTS"] == 0 and j3_r["observed_new_gpu_faults"] == 0
              and j3_r["measured_fault_windows"] == 2 and j3_r["completed_windows"] == 2
              and j3_r["expected_windows"] == 2 and j3_r["campaign_status"] == "complete"
              and "TOTAL_NEW_GPU_FAULTS=0" in s3 and "FINAL_PASS=1" in s3,
              "778 nc10: completed clean campaign stays exact zero")

        # 8e) Clean run 1 followed by 4 new inter-run faults before run 2 -> persisted & printed TOTAL_NEW_GPU_FAULTS=4!
        inter_run_faults = [
            "xe 0000:43:00.0: [drm] *ERROR* GPU HANG detected",
            "xe 0000:43:00.0: [drm] *ERROR* page fault 1",
            "xe 0000:43:00.0: [drm] *ERROR* page fault 2",
            "xe 0000:43:00.0: [drm] *ERROR* Engine reset triggered",
        ]
        rc4, j4_r, s4 = _run_fake_campaign(
            "inter_run_positive_fault",
            [([], None), ([], None), ([], None), (inter_run_faults, None)],
        )
        check(rc4 == 1 and len(j4_r["runs"]) == 1 and j4_r["TOTAL_NEW_GPU_FAULTS"] == 4
              and j4_r["observed_new_gpu_faults"] == 4 and j4_r["measured_fault_windows"] == 1
              and j4_r["completed_windows"] == 1 and j4_r["expected_windows"] == 2
              and j4_r["campaign_status"] == "aborted"
              and "TOTAL_NEW_GPU_FAULTS=4" in s4 and "TOTAL_NEW_GPU_FAULTS=0" not in s4
              and "FINAL_PASS=0" in s4,
              "778 nc10: positive inter-run fault delta copied into saved receipt & summary (4, never 0)")

        # 8f) Positive fault delta during run 1 -> aborts with TOTAL_NEW_GPU_FAULTS=2, FINAL_PASS=0.
        in_run_faults = inter_run_faults[:2]
        rc5, j5_r, s5 = _run_fake_campaign("in_run_positive_fault", [([], None), ([], None), (in_run_faults, None)])
        check(rc5 == 1 and j5_r["TOTAL_NEW_GPU_FAULTS"] == 2 and j5_r["observed_new_gpu_faults"] == 2
              and j5_r["measured_fault_windows"] == 1 and j5_r["expected_windows"] == 2
              and j5_r["campaign_status"] == "aborted"
              and "TOTAL_NEW_GPU_FAULTS=2" in s5 and "FINAL_PASS=0" in s5,
              "778 nc10: positive in-run fault delta preserved on abort")

        # 8g) Clean run 1 followed by unavailable journal before run 2 -> null aggregate, observed_min=0, FAULT_COVERAGE=1/2.
        rc6, j6_r, s6 = _run_fake_campaign("clean_then_unavail", [([], None), ([], None), ([], None), (None, "no journal")])
        check(rc6 == 1 and j6_r["TOTAL_NEW_GPU_FAULTS"] is None and j6_r["observed_new_gpu_faults"] == 0
              and j6_r["measured_fault_windows"] == 1 and j6_r["completed_windows"] == 1
              and j6_r["expected_windows"] == 2 and j6_r["fault_log_unavailable"] is True
              and "TOTAL_NEW_GPU_FAULTS=null" in s6 and "FAULT_COVERAGE=1/2" in s6
              and "FINAL_PASS=0" in s6,
              "778 nc10: unavailable after prior clean window -> null aggregate + observed_min=0")

        # 8h) Clean complete fault coverage (2/2) with verification failure -> TOTAL_NEW_GPU_FAULTS=0, FINAL_PASS=0.
        def _bad_sha_proc(cmd, env, timeout):
            mqa_val = env.get(MQA_V2_ENV, "1")
            bline = REAL_CARD_LINE.replace("mqa_v2=1", f"mqa_v2={mqa_val}")
            out_s, err_s = _synth_io(bline=bline, tok_line="TOKENS " + ",".join(["42"] * 128))
            return 0, False, out_s, err_s, 1.0
        rc7, j7_r, s7 = _run_fake_campaign("verify_fail_clean_faults", [([], None)] * 5, proc_fn=_bad_sha_proc)
        check(rc7 == 1 and j7_r["TOTAL_NEW_GPU_FAULTS"] == 0 and j7_r["measured_fault_windows"] == 2
              and j7_r["campaign_status"] == "failed_verification"
              and "TOTAL_NEW_GPU_FAULTS=0" in s7 and "FINAL_PASS=0" in s7,
              "778 nc10: verification failure kept separate from clean complete fault coverage")

    if fails:
        print(f"SELF-TEST FAIL ({len(fails)}/{checks}):")
        for f in fails:
            print("  FAIL:", f)
        return 1
    print(f"SELF-TEST PASS checks={checks}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true", help="pure-CPU tests (no GPU/journal/engine)")
    p.add_argument("--arm", choices=("mqa-ab", "tau-sweep", "combined-abba"), default="mqa-ab")
    p.add_argument("--bin", default=DEFAULT_BIN, help=f"b70_engine path (default {DEFAULT_BIN})")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--prompts", default=",".join(PROMPTS), help="comma-separated prompt ids")
    p.add_argument("--gen", type=int, default=DEFAULT_GEN, help="tokens per run (default 128)")
    p.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    p.add_argument("--kv", default=DEFAULT_KV)
    p.add_argument("--mode", default=DEFAULT_MODE)
    p.add_argument("--spec", type=int, default=DEFAULT_SPEC)
    p.add_argument("--configs", default=DEFAULT_CONFIGS,
                   help="tau-sweep configs as TAU_CONT_LIST:TAU_VERIFY_LIST (default " + DEFAULT_CONFIGS + ")")
    p.add_argument("--tau-cont", default="1.8", help="combined-abba candidate B70_NEMOCHONK_MTP_TAU_CONT")
    p.add_argument("--tau-verify", default="2.5", help="combined-abba candidate B70_NEMOCHONK_MTP_TAU_VERIFY")
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--timeout", type=int, default=RUN_TIMEOUT_S)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--draft", default=DEFAULT_DRAFT)
    p.add_argument("--setvars", default=None)
    p.add_argument("--no-source-oneapi", action="store_true")
    return p


def main_parse_defaults_ok() -> bool:
    a = build_parser().parse_args([])
    return (a.bin == "arcane/build/b70_engine" and a.ctx == 4096 and a.kv == "f16" and a.mode == "lossless"
            and a.spec == 3 and a.gen == 128 and a.timeout == 600 and a.configs == DEFAULT_CONFIGS)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_self_tests() if args.self_test else run_campaign(args)


if __name__ == "__main__":
    sys.exit(main())
