#!/usr/bin/env python3
"""Issue #682 Muse Roles SLM V2 live qualification harness (1x Arc Pro B70, Card 0 by default).

Compares Wave-2Z Roles SLM V2 (`B70_MUSE_GQA16_Q8_SLM_V2=1`) against the Wave-2Y SLM baseline
(`B70_MUSE_GQA16_Q8_SLM_V2=0`) using the existing installed `b70_engine` on a FRESH `--serve`
process per arm-run (never an engine rebuild, never a shared cache across runs).

Live example (GPU, Card 0):
  python3 -B arcane/tests/bench_muse_682_roles_slm.py

Post-fix verification of a binary with SLM_V2 opt-in and M1_FAST independent of it (own receipt; the pre-fix one stays):
  python3 -B arcane/tests/bench_muse_682_roles_slm.py --postfix

CPU-only offline self-test (zero GPU, zero subprocess, zero journalctl, zero model files):
  python3 -B arcane/tests/bench_muse_682_roles_slm.py --self-test

Engine facts verified read-only against this repository's sources:
  * `arcane/src/models/muse_glimmer_gqa16_decode.hpp`:
      - line 33 `kGqa16RowSplitFloats = 128 + 2` (130); `kGqa16Tile = 8` (line 34);
      - line 42 `gqa16_max_splits(rows, n_heads) = min(kGqaSplitkMaxSplits=32,
        kGqaSplitkRowCapFloats=2097152 / (rows * n_heads * 130))` (`xe2_gqa_splitk.hpp:21,24`);
      - line 845 `gqa16_xmx_splits(M, tiles)`: `most = min(tiles, gqa16_max_splits(M, 32))`,
        `s = 1`; while `s < most and (s + 1)^2 <= 2 * tiles`: `++s`;
      - line 2543 (`gqa16_xmx_q8_prepare`): `tiles = a.prefix + gqa16_tail_tiles<WIDE>(M)` with
        `prefix = (kv_pos - lo_min + 15) // 16` (global layers have `lo_min = 0`) and
        `tail = (M + 15) // 16` for WIDE else `1` (line 313); `a.splits = gqa16_xmx_splits(M, tiles)`;
      - line 1880 `EsimdGqa16SplitKQ8Roles::fit_splits`: `min(a.splits, a.M > 16 ? 8 : 16)`
        (applied at line 2442 when `v2 && slm && n_kv_heads == 2 && SLM_TWG && SLM_V2` and H_WG=16, GRF=128, AHEAD=1);
      - line 2558 `gqa16_m1_auto_splits(keys)` (with `q8s8::kKeys = 32`, `muse_glimmer_fa2_128.hpp:821`):
        `tiles = max(1, (keys + 31) // 32)`,
        `want = max(min(tiles // 4, 64), min(tiles // 32, 128))`, `return bit_floor(max(1, want))`;
      - `try_launch_gqa16_xmx_q8_as` (`gqa16_m1_fast_takes_step`, `muse_glimmer_gqa16_policy.hpp`): `m1_fast` takes
        `EsimdGqa16M1S8Kernel` only when `!WIDE && m1_fast && use_s8_dpas && M == 1 && !meta && n_kv_heads == 2` and
        SPLITK, S8_V2, SLM and SLM_TWG are on. SLM_V2 is NOT a condition since the #682 fix (it was before, and SLM_V2 was on by default);
        otherwise `submit_gqa16_xmx_q8_s8` runs Roles when `SLM_V2=1`, or Wave-2Y `EsimdGqa16SplitKQ8Slm`
        (`SLM_TWG=1`: T_WG=1 up to M=8, T_WG=2 above) when `SLM_V2=0`.
  * `arcane/tools/b70_engine.cpp` + `arcane/tests/bench_muse_695_bypass_live.py`:
      - `--kv f16|q8_0`, `--mode lossless|speed`, `--ctx`, `--card`, `--draft <gguf> --spec 15`, `--mtp 0` accepted;
        Muse REJECTS `--spec 0` (`b70_engine.cpp:3668`) and `--mtp` outside {-1, 0} (`b70_engine.cpp:3663`).
        No-draft runs therefore pass NO `--draft`, NO `--spec`, and `--mtp 0` (`b695.build_serve_cmd`).
      - `@@READY` carries `ctx`, `kv`, `kv_layout` (`f16`, `q8_0`, or `hybrid(39f16+13q8)` per
        `muse_kv_layout.hpp:77-94`), `eos`, `spec` (`dflash2` with `--draft`, `none` target-only) and `mode`.
      - Tokenize: `E <hex-utf8>` -> `@@IDS ...` (`tokenizer_pipe.hpp:56-70`; `RawServeClient.encode`).
        Decode preview: `D <ids...>` -> `@@HEX <hex>` (`tokenizer_pipe.hpp:140-150`).
      - Prefill `F <ids>` -> `@@FED n pending ms ...`; decode `G2 <max_new>` -> `@@TOK` / `@@EOS` then
        `@@DONE n ms [reason=...]` (`b70_engine.cpp:1354,1821`). `finish_request()` runs AFTER `@@DONE`
        and prints `[Muse] DFlash-2 steps=.. guessed=.. kept=..` and `[B70_PROF:muse_decode]` blocks
        (`muse_glimmer_graph.hpp:3679-3701`), so a synchronous `R` (`@@OK`) barrier after `@@DONE`
        and before reading the stderr slice is mandatory.
      - `B70_PROF` `muse_decode` attention bucket label is `attention` (`muse_glimmer_graph.hpp:5421`
        `prof.span("attention")` -> `add_sync_pair` into `ProfAccum::rows`, `device.hpp:318,358`).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
import time
from typing import Any, Callable, Sequence

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import bench_wave_p0_cancel_live as p0  # noqa: E402  (pure helpers + RawServeClient + FaultJournal)
import bench_muse_695_bypass_live as b695  # noqa: E402  (MuseServeClient + build_serve_cmd)

ARCANE_DIR = TESTS_DIR.parent
REPO_ROOT = ARCANE_DIR.parent

SCHEMA = "muse-682-roles-slm-live-v1"
ISSUE_REF = "#682"

DEFAULT_BINARY = "arcane/build/b70_engine"
DEFAULT_MODEL_REL = (
    ".local/share/b70/models/unsloth--Muse-Glimmer-1.5-30B-GGUF/"
    "Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf"
)
DEFAULT_DRAFT_REL = (
    ".local/share/b70/models/unsloth--Muse-Glimmer-1.5-30B-GGUF/"
    "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
)
DEFAULT_OUT_JSON = "results/muse-682-roles-slm-live-steve-b70s.json"
DEFAULT_OUT_MD = "results/muse-682-roles-slm-live-steve-b70s.md"
DEFAULT_LOG_DIR = "/tmp/w682_live"
# The post-fix campaign runs another binary, so it has a receipt of its own.
POSTFIX_OUT_JSON = "results/muse-682-roles-slm-postfix-steve-b70s.json"
POSTFIX_OUT_MD = "results/muse-682-roles-slm-postfix-steve-b70s.md"
POSTFIX_LOG_DIR = "/tmp/w682_postfix"

GROUP_CHOICES = (
    "draft_q8_abba",
    "nodraft_q8",
    "fp16_ref",
    "lossless_fp16_sanity",
    "prof_attn",
)
POSTFIX_GROUP_CHOICES = ("postfix_m1", "postfix_drafted", "postfix_lossless")
EXACT_PARITY_GROUPS = ("fp16_ref", "lossless_fp16_sanity", "postfix_lossless")   # token IDs must match across arms
LOSSLESS_GROUPS = ("lossless_fp16_sanity", "postfix_lossless")                   # and vram_limited is no excuse
P_LENGTHS = (16384, 32768, 65536, 131072)
SPEC_DRAFT = 15
N_HEADS = 32
N_KV_HEADS = 2

# Header constants (muse_glimmer_gqa16_decode.hpp, xe2_gqa_splitk.hpp, fa2_128.hpp).
K_GQA16_ROW_SPLIT_FLOATS = 128 + 2
K_GQA_SPLITK_MAX_SPLITS = 32
K_GQA_SPLITK_ROW_CAP_FLOATS = 2097152
K_XMX_KEYS = 16
K_GQA16_TILE = 8
K_GQA16_M1_MAX_SPLITS = 256
Q8S8_K_KEYS = 32

# KV layouts reported in @@READY for Muse Glimmer 1.5 (52 layers = 39 SWA + 13 global).
KV_LAYOUT_Q8_HYBRID = "hybrid(39f16+13q8)"
KV_LAYOUT_Q8_FULL = "q8_0"
KV_LAYOUT_F16 = "f16"

# Ambient Muse switches stripped from os.environ before applying each arm's explicit overrides.
MUSE_ENV_UNSET_BASE = (
    "B70_MUSE_HYBRID_KV", "B70_MUSE_GLOBAL_KV_FP4", "B70_MUSE_GLOBAL_KV_FP4_FMT",
    "B70_MUSE_GQA16_Q8_SLM", "B70_MUSE_GQA16_Q8_SLM_V2", "B70_MUSE_GQA16_Q8_SLM_TWG",
    "B70_MUSE_GQA16_Q8_S8_V2", "B70_MUSE_GQA16_M1_FAST", "B70_MUSE_GQA16_XMX",
    "B70_MUSE_Q8_KV_S8_DPAS", "B70_MUSE_Q8_KV_S8_Q4K",
    "B70_MUSE_WIDE_TREE", "B70_MUSE_WIDE_ADAPT", "B70_MUSE_DDTREE", "B70_MUSE_DDTREE_NODES",
    "B70_MUSE_PL_BYPASS", "B70_MUSE_BAL_SPEC", "B70_MUSE_SPEED_SPEC", "B70_MUSE_ADAPT",
    "B70_MUSE_STEPK_CALIB", "B70_MUSE_LL_ADAPT", "B70_MUSE_HOST_EMBED", "B70_MUSE_FAST_LOAD",
    "B70_PROF", "B70_VRAM_CAP_MIB", "B70_MUSE_DF2_HEAD_TOPK",
)

RE_DF2_LINE = b695.RE_DF2_LINE
RE_MUSE_ATTN_KV = re.compile(r"\[Muse\]\s+attention:\s+K/V\s+([^,\s]+)")
RE_M1_FAST_BANNER = re.compile(r"\[Muse\]\s+gqa16_m1_fast=(on|off)\b")
RE_VRAM_LOADED = re.compile(r"\bVRAM=([0-9]+(?:\.[0-9]+)?)\s+GiB\b")
RE_OOM_VRAM = re.compile(
    r"VRAM reserve limit exceeded|sycl::malloc_device OOM|aligned_alloc_device OOM|"
    r"VMM device VRAM reserve exceeded|out of memory|out_of_memory|OutOfMemory|"
    r"memory_allocation|insufficient (?:free )?(?:device )?(?:VRAM|memory)|"
    r"cannot allocate (?:enough )?(?:device )?memory|\bOOM\b",
    re.IGNORECASE,
)
_HOME_PATH_RE = re.compile(r"/home/[^/\s`'\")]+")
RE_PROF_DECODE_HDR = re.compile(
    r"^\[B70_PROF:muse_decode\] steps=(\d+) tokens=(\d+) .*?"
    r"wall=([0-9]+(?:\.[0-9]+)?) ms/step .*?gpu_busy=([0-9]+(?:\.[0-9]+)?) ms/step",
    re.M,
)
RE_PROF_DECODE_ROW = re.compile(
    r"^\[B70_PROF:muse_decode\] (\S+)\s+([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)%",
    re.M,
)


class CampaignFaultAbort(RuntimeError):
    """Immediate campaign abort: non-zero NEW_FAULTS, failed-closed journal read, or unreaped process."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_finite_nonneg(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) and x >= 0


# --------------------------------------------------------------------------------------------------
# Pure split-count math mirroring muse_glimmer_gqa16_decode.hpp
# --------------------------------------------------------------------------------------------------
def gqa16_max_splits(M: int, n_heads: int = N_HEADS) -> int:
    if M <= 0 or n_heads <= 0:
        raise ValueError(f"M and n_heads must be positive, got M={M}, n_heads={n_heads}")
    return min(
        K_GQA_SPLITK_MAX_SPLITS,
        K_GQA_SPLITK_ROW_CAP_FLOATS // (M * n_heads * K_GQA16_ROW_SPLIT_FLOATS),
    )


def gqa16_xmx_splits(M: int, tiles: int) -> int:
    if tiles < 1:
        raise ValueError(f"tiles must be >= 1, got {tiles}")
    most = min(tiles, gqa16_max_splits(M, N_HEADS))
    s = 1
    while s < most and (s + 1) * (s + 1) <= 2 * tiles:
        s += 1
    return s


def roles_fit_splits(M: int, auto_splits: int) -> int:
    return min(int(auto_splits), 8 if M > 16 else 16)


def gqa16_m1_auto_splits(keys: int) -> int:
    tiles = max(1, (int(keys) + Q8S8_K_KEYS - 1) // Q8S8_K_KEYS)
    want = max(min(tiles // 4, 64), min(tiles // 32, 128))
    want = max(1, want)
    return int(1 << (want.bit_length() - 1))  # std::bit_floor(unsigned(max(1, want)))


def compute_active_splits(
    kv: str,
    M: int,
    pos: int,
    slm_v2: int | bool,
    m1_fast: int | bool,
    wide: int | bool,
    *,
    slm_enabled: bool = True,
    slm_twg: bool = True,
    s8_v2: bool = True,
) -> dict[str, Any]:
    """Return `active_splits`, `auto_splits`, `active_kernel`, `tiles`, `split_schedule_note`.

    `pos` is the decode-start `kv_pos` proxy (nominal prompt length); global Q8 layers have no SWA
    window so `prefix = ceil(pos / 16)` and `lo_min = 0`. For M=1 `EsimdGqa16M1S8Kernel` keys are
    `kv_pos + 1` (`pos + 1`) per `try_launch_gqa16_m1_s8`.
    """
    if M < 1 or pos < 0:
        raise ValueError(f"M >= 1 and pos >= 0 required, got M={M}, pos={pos}")
    prefix_tiles = (int(pos) + K_XMX_KEYS - 1) // K_XMX_KEYS
    tail_tiles = (M + K_XMX_KEYS - 1) // K_XMX_KEYS if wide else 1
    tiles = prefix_tiles + tail_tiles

    if kv != "q8_0":
        # FP16 KV never dispatches the Q8 SLM / Roles / M1_FAST Q8 kernels. Report the FP16 XMX split
        # schedule reference (or M=1 linear reference) and state clearly SLM_V2 is Q8-only.
        auto_s = gqa16_xmx_splits(M, tiles)
        active_s = auto_s
        note = (
            f"kv={kv}: SLM_V2/M1_FAST are Q8-only switches (inert on FP16 KV); "
            f"reporting FP16 split-K reference gqa16_xmx_splits(M={M}, tiles={tiles})={auto_s}."
        )
        return {
            "active_splits": active_s,
            "auto_splits": auto_s,
            "active_kernel": "F16_GQA16_SplitK_or_FA2(Q8-only switches N/A)",
            "tiles": tiles,
            "split_schedule_note": note,
        }

    xmx_auto = gqa16_xmx_splits(M, tiles)
    m1_auto = gqa16_m1_auto_splits(pos + 1)
    slm_ok = bool(slm_enabled and slm_twg and s8_v2 and N_KV_HEADS == 2)
    roles_ok = bool(slm_ok and slm_v2)

    if slm_ok and (not wide) and M == 1 and m1_fast:   # whatever slm_v2 says, as gqa16_m1_fast_takes_step()
        m1_tiles = max(1, (pos + 1 + 31) // 32)
        return {
            "active_splits": m1_auto,
            "auto_splits": m1_auto,
            "active_kernel": "EsimdGqa16M1S8Kernel",
            "tiles": m1_tiles,
            "split_schedule_note": (
                f"M1_FAST path (SLM=1, SLM_TWG=1, S8_V2=1; independent of SLM_V2): gqa16_m1_auto_splits(keys={pos + 1})"
                f"={m1_auto} (32-key tiles={m1_tiles}; xmx 16-key auto_splits would be {xmx_auto})."
            ),
        }

    if roles_ok:
        active_s = roles_fit_splits(M, xmx_auto)
        return {
            "active_splits": active_s,
            "auto_splits": xmx_auto,
            "active_kernel": "EsimdGqa16SplitKQ8Roles",
            "tiles": tiles,
            "split_schedule_note": (
                f"Roles SLM_V2 fit_splits: min(gqa16_xmx_splits({M}, {tiles})={xmx_auto}, "
                f"{8 if M > 16 else 16}) = {active_s}."
            ),
        }

    if slm_enabled:
        if slm_twg:
            kernel = (
                "EsimdGqa16SplitKQ8Slm<AHEAD=2,T_WG=1>" if M <= 8
                else "EsimdGqa16SplitKQ8Slm<AHEAD=2,T_WG=2>"
            )
        else:
            kernel = "EsimdGqa16SplitKQ8Slm<T_WG=1>"
        reason = "Wave-2Y SLM (SLM_V2=0)" if not slm_v2 else "Wave-2Y SLM (Roles override off)"
        return {
            "active_splits": xmx_auto,
            "auto_splits": xmx_auto,
            "active_kernel": kernel,
            "tiles": tiles,
            "split_schedule_note": (
                f"{reason}: active = auto gqa16_xmx_splits(M={M}, tiles={tiles}) = {xmx_auto} (no fit_splits cap)."
            ),
        }

    return {
        "active_splits": xmx_auto,
        "auto_splits": xmx_auto,
        "active_kernel": "EsimdGqa16SplitKQ8_S8_or_S8V2(non-SLM)",
        "tiles": tiles,
        "split_schedule_note": f"SLM disabled: active = gqa16_xmx_splits(M={M}, tiles={tiles}) = {xmx_auto}.",
    }


# --------------------------------------------------------------------------------------------------
# Pure stderr / wire parsers and metrics helpers
# --------------------------------------------------------------------------------------------------
def parse_df2_line(line: str) -> dict[str, int] | None:
    """Parse `[Muse] DFlash-2 steps=... guessed=... kept=...` (extra fields allowed); None otherwise."""
    m = RE_DF2_LINE.search(line or "")
    if not m:
        return None
    return {"steps": int(m.group(1)), "guessed": int(m.group(2)), "kept": int(m.group(3))}


def parse_df2_records(text: str) -> list[dict[str, int]]:
    return [rec for rec in (parse_df2_line(ln) for ln in (text or "").splitlines()) if rec is not None]


def parse_prof_decode(text: str) -> dict[str, Any]:
    """Extract instrumented `[B70_PROF:muse_decode]` `attention` (aka dec_attn) ms/step and prof wall ms/step.

    Multiple blocks (if present) are combined weighted by their step counts. Never mixes with wire metrics.
    """
    lines = (text or "").splitlines()
    blocks: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for ln in lines:
        hm = re.match(
            r"^\[B70_PROF:muse_decode\] steps=(\d+) tokens=(\d+) .*?"
            r"wall=([0-9]+(?:\.[0-9]+)?) ms/step .*?gpu_busy=([0-9]+(?:\.[0-9]+)?) ms/step",
            ln,
        )
        if hm:
            cur = {
                "steps": int(hm.group(1)),
                "tokens": int(hm.group(2)),
                "prof_wall_ms_per_step": float(hm.group(3)),
                "prof_gpu_busy_ms_per_step": float(hm.group(4)),
                "dec_attn_ms_per_step": None,
                "attention_bucket_label": None,
            }
            blocks.append(cur)
            continue
        if cur is None:
            continue
        rm = re.match(r"^\[B70_PROF:muse_decode\] (\S+)\s+([0-9]+(?:\.[0-9]+)?)\s+", ln)
        if rm and rm.group(1) in ("attention", "dec_attn") and cur["dec_attn_ms_per_step"] is None:
            cur["dec_attn_ms_per_step"] = float(rm.group(2))
            cur["attention_bucket_label"] = rm.group(1)

    total_steps = sum(b["steps"] for b in blocks if b["steps"] > 0)
    total_tokens = sum(b["tokens"] for b in blocks if b["steps"] > 0)

    def _wavg(key: str) -> float | None:
        num = sum(float(b[key]) * b["steps"] for b in blocks if b["steps"] > 0 and b.get(key) is not None)
        den = sum(b["steps"] for b in blocks if b["steps"] > 0 and b.get(key) is not None)
        return round(num / den, 4) if den > 0 else None

    return {
        "present": bool(blocks),
        "blocks": len(blocks),
        "steps_total": total_steps,
        "tokens_total": total_tokens,
        "prof_wall_ms_per_step": _wavg("prof_wall_ms_per_step"),
        "prof_gpu_busy_ms_per_step": _wavg("prof_gpu_busy_ms_per_step"),
        "dec_attn_ms_per_step": _wavg("dec_attn_ms_per_step"),
        "attention_bucket_label": next(
            (b["attention_bucket_label"] for b in reversed(blocks) if b["attention_bucket_label"]), None
        ),
    }


def parse_ready_fields(ready_line: str) -> dict[str, str]:
    words = (ready_line or "").split()
    out: dict[str, str] = {}
    for w in words[1:] if words and words[0] == "@@READY" else words:
        k, sep, v = w.partition("=")
        if k and sep:
            out[k] = v
    return out


def parse_stderr_kv_layout(stderr_text: str | None) -> str | None:
    if not stderr_text:
        return None
    matches = RE_MUSE_ATTN_KV.findall(stderr_text)
    return matches[-1] if matches else None


def verify_ready_fields(
    ready_line: str,
    *,
    expected_kv: str,
    expected_kv_layout: str,
    expected_ctx: int,
    expected_spec: str,
    expected_eos: int | None = None,
    expected_mode: str | None = None,
    stderr_text: str | None = None,
) -> tuple[dict[str, str], list[str]]:
    fields = parse_ready_fields(ready_line)
    errors: list[str] = []
    for key in ("kv", "eos", "spec", "ctx"):
        if key not in fields:
            errors.append(f"@@READY missing required field {key}=")
    # Accept kv_layout= from @@READY (Wave AC+), else fall back to [Muse] attention: K/V <layout>, on stderr.
    kv_layout = fields.get("kv_layout")
    if not kv_layout:
        kv_layout = parse_stderr_kv_layout(stderr_text)
        if kv_layout:
            fields["kv_layout"] = kv_layout
            fields["kv_layout_source"] = "stderr_banner"
    else:
        fields["kv_layout_source"] = "ready_line"
    if not kv_layout:
        errors.append(
            "missing required kv_layout (neither @@READY kv_layout= nor [Muse] attention: K/V ... banner found)"
        )
    if not errors or "kv" in fields:
        if fields.get("kv") != expected_kv:
            errors.append(f"ready kv={fields.get('kv')!r} != expected {expected_kv!r}")
        if kv_layout and kv_layout != expected_kv_layout:
            errors.append(f"kv_layout={kv_layout!r} != expected {expected_kv_layout!r}")
        if fields.get("spec") != expected_spec:
            errors.append(f"ready spec={fields.get('spec')!r} != expected {expected_spec!r}")
        try:
            rctx = int(fields.get("ctx", ""))
        except ValueError:
            rctx = -1
        if rctx != int(expected_ctx):
            errors.append(f"ready ctx={fields.get('ctx')!r} != expected {expected_ctx}")
        try:
            eos = int(fields.get("eos", ""))
        except ValueError:
            eos = -1
        if eos < 0:
            errors.append(f"ready eos={fields.get('eos')!r} is not a non-negative integer")
        elif expected_eos is not None and eos != int(expected_eos):
            errors.append(f"ready eos={eos} != campaign expected_eos={expected_eos}")
        if expected_mode is not None and "mode" in fields and fields["mode"] != expected_mode:
            errors.append(f"ready mode={fields['mode']!r} != expected {expected_mode!r}")
    return fields, errors


def parse_m1_fast_banner(stderr_text: str | None) -> str | None:
    """`on` / `off` of the last `[Muse] gqa16_m1_fast=` startup line; None when there is none."""
    matches = RE_M1_FAST_BANNER.findall(stderr_text or "")
    return matches[-1] if matches else None


def verify_m1_fast_banner(stderr_text: str | None, expected: str | None) -> tuple[str | None, list[str]]:
    """Return `(banner, errors)`. `expected=None` records the banner without checking it."""
    got = parse_m1_fast_banner(stderr_text)
    if expected is None or got == expected:
        return got, []
    return got, [f"startup banner gqa16_m1_fast={got!r} != expected {expected!r}"]


def parse_vram_gib(text: str) -> float | None:
    matches = RE_VRAM_LOADED.findall(text or "")
    return float(matches[-1]) if matches else None


def compute_steps(*, drafted: bool, df2: dict[str, int] | None, output_token_count: int) -> int:
    if drafted and df2 is not None and int(df2.get("steps", 0)) > 0:
        return int(df2["steps"])
    return max(1, int(output_token_count) - 1)


def compute_wall_ms_per_step(decode_ms: float | None, steps: int) -> float | None:
    if decode_ms is None or not math.isfinite(float(decode_ms)) or steps <= 0 or decode_ms < 0:
        return None
    return round(float(decode_ms) / steps, 6)


def finish_reason_for(
    *,
    max_new: int,
    output_token_count: int,
    eos_count: int,
    done_reasons: Sequence[str],
    ok: bool,
) -> str:
    if not ok:
        return "error"
    reasons = set(done_reasons)
    if reasons and "reason=cancelled" in reasons:
        return "error"
    if output_token_count <= 0 and eos_count <= 0:
        return "error"
    if eos_count > 0:
        return "eos"
    if "reason=context" in reasons or output_token_count >= max_new:
        return "length"
    # Engine finished short of max_new without reason=context (e.g. natural stop path).
    return "eos"


def assemble_run_metrics(
    *,
    prompt_len: int,
    max_new: int,
    token_ids: Sequence[int],
    eos_tokens: Sequence[int],
    done_ms: float | None,
    done_reasons: Sequence[str],
    prefill_ms: float | None,
    df2: dict[str, int] | None,
    drafted: bool,
    ok: bool,
) -> dict[str, Any]:
    n_out = len(token_ids)
    # Token 0 is produced by prefill; decode executes n_decoded = max(0, n_out - 1) tokens (matches b70_engine).
    n_decoded = max(0, n_out - 1)
    steps = compute_steps(drafted=drafted, df2=df2, output_token_count=n_out)
    prefill_ok = prefill_ms is not None and math.isfinite(float(prefill_ms)) and prefill_ms > 0
    prefill_tok_s = round(prompt_len * 1000.0 / float(prefill_ms), 4) if prefill_ok and prompt_len > 0 else None
    dec_ok = ok and done_ms is not None and math.isfinite(float(done_ms)) and done_ms > 0
    decode_ms = round(float(done_ms), 4) if dec_ok and done_ms is not None else (round(float(done_ms), 4) if done_ms is not None and math.isfinite(float(done_ms)) else None)
    decode_tok_s = round(n_decoded * 1000.0 / decode_ms, 4) if (dec_ok and decode_ms and decode_ms > 0) else None
    wall_ms_step = compute_wall_ms_per_step(decode_ms if dec_ok else None, steps)
    guessed = int(df2["guessed"]) if df2 is not None else 0
    kept = int(df2["kept"]) if df2 is not None else 0
    accept_rate = (kept / guessed) if guessed > 0 else None
    mean_tps = round(n_decoded / steps, 6) if steps > 0 else None
    reason = finish_reason_for(
        max_new=max_new,
        output_token_count=n_out,
        eos_count=len(eos_tokens),
        done_reasons=done_reasons,
        ok=ok,
    )
    if reason != "error" and ok and (decode_ms is None or prefill_ms is None):
        reason = "error"
    return {
        "prefill_ms": round(float(prefill_ms), 4) if prefill_ms is not None and math.isfinite(float(prefill_ms)) else None,
        "prefill_tok_s": prefill_tok_s,
        "decode_ms": decode_ms,
        "decode_tok_s": decode_tok_s,
        "steps": steps,
        "wall_ms_per_step": wall_ms_step,
        "guessed_tokens": guessed,
        "accepted_tokens": kept,
        "accept_rate": accept_rate,
        "mean_tokens_per_step": mean_tps,
        "output_token_count": n_out,
        "finish_reason": reason,
        "token_ids": [int(t) for t in token_ids],
        "tokens_sha256": p0.sha_ids(token_ids),
        "df2_present": df2 is not None,
    }


def abba_sequence(repeats: int) -> list[int]:
    """Balanced ABBA sequence of `repeats` runs per arm: repeats=2 -> [0, 1, 1, 0]."""
    n = max(1, int(repeats))
    base = [0, 1, 1, 0]
    seq = (base * ((n + 1) // 2))[: 2 * n]
    return seq


def is_oom_vram_text(text: str) -> bool:
    return bool(RE_OOM_VRAM.search(text or ""))


def classify_failure_kind(
    *,
    stderr_text: str,
    error_text: str,
    close_info: dict[str, Any] | None,
    new_faults: int,
) -> str:
    """Return 'vram_limited' or 'error'. Never returns vram_limited when new_faults != 0."""
    if new_faults != 0:
        return "error"
    ci = close_info or {}
    rc = ci.get("rc")
    unreaped = bool(ci.get("unreaped", True))
    sig_forced = bool(ci.get("sigterm_sent") or ci.get("sigkill_sent"))
    clean_exit = (not unreaped) and isinstance(rc, int) and rc >= 0 and not sig_forced
    if not clean_exit:
        return "error"
    if is_oom_vram_text(stderr_text) or is_oom_vram_text(error_text):
        return "vram_limited"
    return "error"


# --------------------------------------------------------------------------------------------------
# Deterministic varied natural-language long prompt builder (token-ID exact via engine `E`)
# --------------------------------------------------------------------------------------------------
CLOSING_QUESTION = (
    "\n\nEngineering review question: Based on the systems notes above, explain step by step how an "
    "inference runtime should qualify a new attention split schedule on a single GPU. Identify which "
    "measurements separate memory-bandwidth effects from compute effects, and how exact token parity "
    "gates should be enforced before adopting a default. Give a concise checklist."
)

_TOPICS = (
    "cache line coalescing across warp lanes", "TLB reach and huge-page backing for KV arenas",
    "asynchronous DMA overlap with subgroup reductions", "Xe core vector engine occupancy limits",
    "L3 latency under sustained mixed read streams", "shared local memory bank conflict avoidance",
    "split-K partial-sum reduction ordering and FP32 rounding", "online softmax maximum rescaling stability",
    "Q8_0 block scale quantization error bounds", "rotary phase alignment for long-context positions",
    "sliding-window ring buffer eviction policy", "speculative draft acceptance and rollback accounting",
    "command queue submission batching overhead", "barrier placement versus memory dependency hazards",
    "PCIe peer-to-peer aperture mapping", "host pinned staging buffer reuse and alignment",
    "weight prepacking layouts for DPAS systolic tiles", "register file pressure and thread-buffer spills",
    "instruction cache locality in large unrolled kernels", "prefetch distance tuning for HBM streams",
    "power-state residency and sustained clock throttling", "page-table fault storms during sparse allocation",
    "memory pool fragmentation after repeated context resets", "hash-based prefix cache lookup invariants",
    "deterministic greedy argmax tie-breaking rules", "kernel fusion trade-offs for elementwise epilogues",
)
_QUALITIES = (
    "measured", "observed", "estimated", "verified", "instrumented", "profiled", "cross-checked",
    "audited", "benchmarked", "replayed", "correlated", "reconciled",
)
_ACTIONS = (
    "improves", "reduces", "shifts", "preserves", "bounds", "trades off against", "interacts with",
    "stabilizes", "bottlenecks", "overlaps", "saturates", "serializes",
)
_SYSTEMS = (
    "scheduler", "allocator", "prefill pipeline", "verify step", "drafter head", "merge pass",
    "gather engine", "KV arena", "ring manager", "command graph", "telemetry collector", "sample loop",
)


def _sentence_for_index(i: int) -> str:
    t0 = _TOPICS[i % len(_TOPICS)]
    t1 = _TOPICS[(i * 7 + 11) % len(_TOPICS)]
    q0 = _QUALITIES[(i * 3) % len(_QUALITIES)]
    q1 = _QUALITIES[(i * 5 + 2) % len(_QUALITIES)]
    a0 = _ACTIONS[(i * 11) % len(_ACTIONS)]
    s0 = _SYSTEMS[(i * 13) % len(_SYSTEMS)]
    s1 = _SYSTEMS[(i * 17 + 5) % len(_SYSTEMS)]
    n0 = (i * 7919) % 100003
    n1 = (i * 104729 + 37) % 999983
    n2 = ((i * 37) % 900) / 10.0 + 10.0
    return (
        f"Record {i:05d} ({q0}): on {t0}, the {s0} {a0} end-to-end throughput while {t1} shifts under "
        f"load; batch tag B{(i * 53) % 997:03d} logged {n0} events and {n1} cache probes at {n2:.1f} GB/s, "
        f"a {q1} margin the {s1} must account for before merging candidate {i % 29} with profile {i % 17}. "
    )


class PromptBuilder:
    """Builds exact-token-ID prompts from a growing pool of individually encoded natural sentences.

    Uses only `encode(text) -> Sequence[int]` (on live runs `client.encode`, which issues `E <hex>`).
    The same deterministic pool and closing-question token IDs produce the identical token-ID list for
    a given target length P, so every arm at length P receives byte-identical token IDs.
    """

    def __init__(self, encode: Callable[[str], Sequence[int]]) -> None:
        self._encode = encode
        self._sentences: list[str] = []
        self._pool_ids: list[int] = []
        self._closing_ids: list[int] | None = None

    def _ensure_pool(self, min_tokens: int) -> None:
        while len(self._pool_ids) < min_tokens:
            next_i = len(self._sentences)
            # Encode sentences in batches of text to bound round trips while keeping unique prose.
            chunk_sents = [_sentence_for_index(next_i + k) for k in range(32)]
            self._sentences.extend(chunk_sents)
            for s in chunk_sents:
                ids = [int(t) for t in self._encode(s)]
                if not ids:
                    raise RuntimeError(f"engine tokenizer returned empty encoding for sentence: {s[:80]!r}")
                self._pool_ids.extend(ids)

    def build(self, target_tokens: int) -> dict[str, Any]:
        if target_tokens < 64:
            raise ValueError(f"target_tokens too small ({target_tokens} < 64)")
        if self._closing_ids is None:
            self._closing_ids = [int(t) for t in self._encode(CLOSING_QUESTION)]
        q_ids = list(self._closing_ids)
        need = int(target_tokens) - len(q_ids)
        if need <= 0:
            raise RuntimeError("closing question tokenized longer than target prompt")
        self._ensure_pool(need)
        ids = list(self._pool_ids[:need]) + q_ids
        assert len(ids) == int(target_tokens)
        return {
            "prompt_len": len(ids),
            "prompt_ids": ids,
            "prompt_sha256": p0.sha_ids(ids),
            "closing_question": CLOSING_QUESTION,
            "closing_token_count": len(q_ids),
            "closing_ids_sha256": p0.sha_ids(q_ids),
            "unique_sentences_tokenized": len(self._sentences),
        }


def build_prompt_token_ids(encode: Callable[[str], Sequence[int]], target_tokens: int) -> list[int]:
    return PromptBuilder(encode).build(target_tokens)["prompt_ids"]


# --------------------------------------------------------------------------------------------------
# Serve command, environment and group parsing
# --------------------------------------------------------------------------------------------------
def build_serve_cmd(
    binary: Path,
    model: Path,
    *,
    card: int,
    ctx: int,
    kv: str,
    mode: str = "speed",
    draft: Path | None = None,
    spec: int | None = None,
) -> list[str]:
    """Thin wrapper over `b695.build_serve_cmd` (verified against b70_engine.cpp CLI rules)."""
    cmd = b695.build_serve_cmd(
        Path(binary), Path(model), card=int(card), ctx=int(ctx), kv=kv, mode=mode, draft=draft, spec=spec
    )
    if draft is None:
        assert "--draft" not in cmd and "--spec" not in cmd and "--mtp" in cmd
    else:
        assert "--draft" in cmd and "--spec" in cmd
    assert cmd[-1] == "--serve"
    return cmd


def build_muse_env(overrides: dict[str, str]) -> dict[str, str]:
    return b695.child_env_for(overrides, extra_unset=tuple(k for k in MUSE_ENV_UNSET_BASE if k not in overrides))


def parse_groups(raw: str) -> list[str]:
    parts = [p.strip() for p in (raw or "").split(",") if p.strip()]
    if not parts:
        raise ValueError("Empty --groups (expected 'all' or comma-separated group names)")
    if "all" in parts:
        if any(p in POSTFIX_GROUP_CHOICES for p in parts):
            raise ValueError("postfix_* groups have a receipt of their own; do not mix with 'all'")
        if any(p not in (*GROUP_CHOICES, "all") for p in parts):
            bad = [p for p in parts if p not in (*GROUP_CHOICES, "all")]
            raise ValueError(f"Unknown --groups entries {bad}")
        return list(GROUP_CHOICES)
    allowed = (*GROUP_CHOICES, *POSTFIX_GROUP_CHOICES)
    bad = [p for p in parts if p not in allowed]
    if bad:
        raise ValueError(f"Unknown --groups entries {bad}; allowed: {', '.join((*allowed, 'all'))}")
    chosen = [g for g in allowed if g in parts]
    if is_postfix(chosen) and any(g in GROUP_CHOICES for g in chosen):
        raise ValueError("postfix_* groups have a receipt of their own; run them apart from the pre-fix groups")
    return chosen


def is_postfix(groups: Sequence[str]) -> bool:
    return any(g in POSTFIX_GROUP_CHOICES for g in groups)


def postfix_output_errors(out_json: Path, out_md: Path) -> list[str]:
    """Why a post-fix campaign must not write there: the paths of the pre-fix receipt, or a JSON that is not a post-fix receipt."""
    errors: list[str] = []
    prefix_paths = {(REPO_ROOT / p).resolve() for p in (DEFAULT_OUT_JSON, DEFAULT_OUT_MD)}
    for p in (Path(out_json), Path(out_md)):
        if p.resolve() in prefix_paths:
            errors.append(f"{p} is the pre-fix W2Z vs W2Y receipt")
    if not errors and Path(out_json).exists():
        try:
            doc = json.loads(Path(out_json).read_text(encoding="utf-8"))
            groups = doc.get("groups") if isinstance(doc, dict) else None
            if not isinstance(groups, dict) or not groups:
                errors.append(f"{out_json} exists and lacks a non-empty 'groups' dict")
                foreign = []
            else:
                foreign = [g for g in groups if g not in POSTFIX_GROUP_CHOICES]
        except (OSError, ValueError, AttributeError) as exc:
            errors.append(f"{out_json} exists and is no receipt of this harness ({type(exc).__name__})")
        else:
            if foreign:
                errors.append(f"{out_json} holds other groups: {foreign}")
    return errors


def prefix_receipt_reference(path: Path) -> dict[str, Any] | None:
    """Identity of the pre-fix receipt, for the post-fix one. It is read only."""
    try:
        raw = Path(path).read_bytes()
        doc = json.loads(raw)
        return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "created_utc": doc.get("created_utc"),
                "overall_ok": doc.get("overall_ok")}
    except (OSError, ValueError, AttributeError):
        return None


def ctx_for_prompt(p_len: int, ctx_131k: int) -> int:
    if p_len == 16384:
        return 32768
    if p_len == 32768:
        return 65536
    if p_len == 65536:
        return 131072
    if p_len == 131072:
        return int(ctx_131k)
    raise ValueError(f"Unsupported prompt length {p_len}")


@dataclass(frozen=True)
class MatrixConfig:
    repeats: int = 2
    nodraft_repeats: int = 2
    fp16_repeats: int = 1
    ctx_131k: int = 147456


@dataclass(frozen=True)
class PlannedRun:
    group: str
    cell_id: str
    arm_label: str
    P: int
    ctx: int
    kv: str
    mode: str
    kv_layout_expected: str
    slm_v2: int
    m1_fast: int
    M: int
    wide: bool
    wide_tree_env: str
    wide_adapt_env: str
    drafted: bool
    spec: int | None
    spec_env_label: str  # requested --spec value (15) or none
    prof: bool
    hybrid_kv: bool
    sched_pos: int
    rep_idx: int
    gen: int = 64
    # Switches left out of the environment, so that the defaults of the engine decide. slm_v2 and m1_fast above are then these defaults.
    unset_env: tuple[str, ...] = ()
    m1_banner_expected: str | None = None   # on | off: what [Muse] gqa16_m1_fast= must say at startup; None: not checked

    @property
    def expected_spec_kind(self) -> str:
        return "dflash2" if self.drafted else "none"

    @property
    def expected_mode(self) -> str:
        return self.mode

    def env_overrides(self) -> dict[str, str]:
        env: dict[str, str] = {
            "B70_MUSE_HOST_EMBED": "1",
            "B70_MUSE_FAST_LOAD": "1",
            "B70_MUSE_GQA16_Q8_SLM_V2": str(self.slm_v2),
            "B70_MUSE_GQA16_M1_FAST": str(self.m1_fast),
            "B70_PROF": "1" if self.prof else "0",
            "B70_MUSE_GLOBAL_KV_FP4": "0",
        }
        if self.kv == "q8_0":
            env.update({
                "B70_MUSE_HYBRID_KV": "1" if self.hybrid_kv else "0",
                "B70_MUSE_GQA16_Q8_SLM": "1",
                "B70_MUSE_GQA16_Q8_SLM_TWG": "1",
                "B70_MUSE_GQA16_Q8_S8_V2": "1",
                "B70_MUSE_Q8_KV_S8_DPAS": "1",
            })
        env["B70_MUSE_WIDE_TREE"] = self.wide_tree_env
        if self.wide or self.wide_adapt_env != "":
            env["B70_MUSE_WIDE_ADAPT"] = self.wide_adapt_env or "0"
        for name in self.unset_env:
            env.pop(name, None)   # build_muse_env() drops the ambient value too
        return env


# Every GQA16 Q8 switch. A post-fix arm sets at most the one it is about.
POSTFIX_UNSET_ENV = (
    "B70_MUSE_GQA16_Q8_SLM_V2", "B70_MUSE_GQA16_M1_FAST", "B70_MUSE_GQA16_Q8_SLM", "B70_MUSE_GQA16_Q8_SLM_TWG",
    "B70_MUSE_GQA16_Q8_S8_V2", "B70_MUSE_Q8_KV_S8_DPAS",
)
POSTFIX_DRAFTS = (
    ("narrow", 15, 16, False, "0"),
    ("wide", 15, 32, True, "1"),
)   # label, --spec, nominal rows, wide, B70_MUSE_WIDE_TREE


def plan_postfix_runs(group: str, cfg: MatrixConfig, gen: int = 64) -> list[PlannedRun]:
    """Arm A is the engine default (nothing set), arm B sets one switch. ABBA.

    Matches the pre-fix #682 matrix apples-to-apples:
    - postfix_m1: hybrid K/V (real shipped `--mode speed --kv q8_0` default, hybrid(39f16+13q8)).
    - postfix_drafted: hybrid K/V at P={65536,131072}, narrow (--spec 15, M=16, WIDE_TREE=0) and
      wide (--spec 15, M=32, WIDE_TREE=1, WIDE_ADAPT=0), exercising Wave-2Y T_WG=2 vs opt-in Roles.
    """
    def arm(opt_in: str | None) -> dict[str, Any]:
        return {
            "arm_label": {None: "default", "B70_MUSE_GQA16_M1_FAST": "m1_fast_0", "B70_MUSE_GQA16_Q8_SLM_V2": "slm_v2_1"}[opt_in],
            "slm_v2": 1 if opt_in == "B70_MUSE_GQA16_Q8_SLM_V2" else 0,
            "m1_fast": 0 if opt_in == "B70_MUSE_GQA16_M1_FAST" else 1,
            "unset_env": tuple(k for k in POSTFIX_UNSET_ENV if k != opt_in),
        }

    shared = dict(group=group, wide_adapt_env="0", prof=False, gen=gen)
    nodraft = dict(M=1, wide=False, wide_tree_env="0", drafted=False, spec=None, spec_env_label="none")
    slm_v2_arms = (arm(None), arm("B70_MUSE_GQA16_Q8_SLM_V2"))
    out: list[PlannedRun] = []
    if group == "postfix_m1":
        arms = (arm(None), arm("B70_MUSE_GQA16_M1_FAST"))
        for pos, i in enumerate(abba_sequence(cfg.nodraft_repeats)):
            out.append(PlannedRun(
                **shared, **nodraft, **arms[i], cell_id="postfix_m1_P131072", P=131072, ctx=ctx_for_prompt(131072, cfg.ctx_131k),
                kv="q8_0", mode="speed", kv_layout_expected=KV_LAYOUT_Q8_HYBRID, hybrid_kv=True,
                m1_banner_expected=("on", "off")[i], sched_pos=pos, rep_idx=pos // 2,
            ))
    elif group == "postfix_drafted":
        for p_len in (65536, 131072):
            for label, spec, rows, is_wide, wt_env in POSTFIX_DRAFTS:
                for pos, i in enumerate(abba_sequence(cfg.repeats)):
                    out.append(PlannedRun(
                        **shared, **slm_v2_arms[i], cell_id=f"postfix_drafted_P{p_len}_{label}_spec{spec}", P=p_len,
                        ctx=ctx_for_prompt(p_len, cfg.ctx_131k), M=rows, wide=is_wide, wide_tree_env=wt_env,
                        drafted=True, spec=spec, spec_env_label=str(spec),
                        kv="q8_0", mode="speed", kv_layout_expected=KV_LAYOUT_Q8_HYBRID, hybrid_kv=True,
                        m1_banner_expected="on", sched_pos=pos, rep_idx=pos // 2,
                    ))
    elif group == "postfix_lossless":
        for pos in (0, 1):
            out.append(PlannedRun(
                **shared, **nodraft, **slm_v2_arms[pos], cell_id="postfix_lossless_P65536", P=65536,
                ctx=ctx_for_prompt(65536, cfg.ctx_131k), kv="f16", mode="lossless", kv_layout_expected=KV_LAYOUT_F16, hybrid_kv=False,
                m1_banner_expected="off", sched_pos=pos, rep_idx=0,   # no layer has Q8_0 K/V
            ))
    else:
        raise ValueError(f"Unknown post-fix group {group!r}")
    return out


def _draft_q8_base(m1_fast: int = 1) -> dict[str, Any]:
    return dict(kv="q8_0", mode="speed", kv_layout_expected=KV_LAYOUT_Q8_HYBRID, m1_fast=m1_fast,
                spec_env_label="15", prof=False, hybrid_kv=True)


def plan_group_runs(group: str, cfg: MatrixConfig, gen: int = 64) -> list[PlannedRun]:
    if group in POSTFIX_GROUP_CHOICES:
        return plan_postfix_runs(group, cfg, gen)
    out: list[PlannedRun] = []
    ctx_131k = int(cfg.ctx_131k)

    def add(
        *, group: str, cell_id: str, arm_label: str, p_len: int, ctx: int, kv: str, mode: str,
        kv_layout_expected: str, slm_v2: int, m1_fast: int, m_rows: int, wide: bool,
        wide_tree_env: str, wide_adapt_env: str, drafted: bool, spec: int | None,
        spec_env_label: str, prof: bool, hybrid_kv: bool, sched_pos: int, rep_idx: int,
    ) -> None:
        out.append(PlannedRun(
            group=group, cell_id=cell_id, arm_label=arm_label, P=p_len, ctx=ctx, kv=kv, mode=mode,
            kv_layout_expected=kv_layout_expected, slm_v2=slm_v2, m1_fast=m1_fast, M=m_rows, wide=wide,
            wide_tree_env=wide_tree_env, wide_adapt_env=wide_adapt_env, drafted=drafted, spec=spec,
            spec_env_label=spec_env_label, prof=prof, hybrid_kv=hybrid_kv, sched_pos=sched_pos,
            rep_idx=rep_idx, gen=gen,
        ))

    if group == "draft_q8_abba":
        seq = abba_sequence(cfg.repeats)
        for p_len in P_LENGTHS:
            ctx = ctx_for_prompt(p_len, ctx_131k)
            for wide in (False, True):
                tree_label = "wide" if wide else "narrow"
                wt = "1" if wide else "0"
                m_rows = 32 if wide else 16
                cell_id = f"draft_q8_abba_P{p_len}_{tree_label}"
                for pos, sv in enumerate(seq):
                    arm_label = f"slm_v2_{sv}"
                    add(
                        group=group, cell_id=cell_id, arm_label=arm_label, p_len=p_len, ctx=ctx,
                        **_draft_q8_base(m1_fast=1), slm_v2=sv, m_rows=m_rows, wide=wide,
                        wide_tree_env=wt, wide_adapt_env="0", drafted=True, spec=SPEC_DRAFT,
                        sched_pos=pos, rep_idx=pos // 2,
                    )
    elif group == "nodraft_q8":
        arms = (
            ("w2y_m1", 0, 0),
            ("roles_m1_nom1fast", 1, 0),
            ("roles_m1_fast", 1, 1),
        )
        reps = max(1, int(cfg.nodraft_repeats))
        for p_len in P_LENGTHS:
            ctx = ctx_for_prompt(p_len, ctx_131k)
            cell_id = f"nodraft_q8_P{p_len}_m1"
            sched = 0
            for r in range(reps):
                order = arms if r % 2 == 0 else tuple(reversed(arms))
                for arm_label, sv, mf in order:
                    add(
                        group=group, cell_id=cell_id, arm_label=arm_label, p_len=p_len, ctx=ctx,
                        kv="q8_0", mode="speed", kv_layout_expected=KV_LAYOUT_Q8_HYBRID,
                        slm_v2=sv, m1_fast=mf, m_rows=1, wide=False, wide_tree_env="0",
                        wide_adapt_env="0", drafted=False, spec=None, spec_env_label="none",
                        prof=False, hybrid_kv=True, sched_pos=sched, rep_idx=r,
                    )
                    sched += 1
    elif group == "fp16_ref":
        reps = max(1, int(cfg.fp16_repeats))
        for p_len in P_LENGTHS:
            ctx = ctx_for_prompt(p_len, ctx_131k)
            # No-draft f16 pair: SLM_V2=0 vs 1.
            cell_nd = f"fp16_ref_nodraft_P{p_len}"
            for pos, sv in enumerate([0, 1] * reps):
                add(
                    group=group, cell_id=cell_nd, arm_label=f"slm_v2_{sv}", p_len=p_len, ctx=ctx,
                    kv="f16", mode="speed", kv_layout_expected=KV_LAYOUT_F16, slm_v2=sv, m1_fast=0,
                    m_rows=1, wide=False, wide_tree_env="0", wide_adapt_env="0", drafted=False,
                    spec=None, spec_env_label="none", prof=False, hybrid_kv=False,
                    sched_pos=pos, rep_idx=pos // 2,
                )
            # Drafted f16 cells: 16K & 32K narrow+wide; 64K & 131K narrow (vram_limited allowed).
            wide_list = (False, True) if p_len in (16384, 32768) else (False,)
            for wide in wide_list:
                tree_label = "wide" if wide else "narrow"
                cell_id = f"fp16_ref_draft_P{p_len}_{tree_label}"
                m_rows = 32 if wide else 16
                seq = ([0, 1] if reps == 1 else abba_sequence(reps))[: 2 * reps]
                for pos, sv in enumerate(seq):
                    add(
                        group=group, cell_id=cell_id, arm_label=f"slm_v2_{sv}", p_len=p_len, ctx=ctx,
                        kv="f16", mode="speed", kv_layout_expected=KV_LAYOUT_F16, slm_v2=sv, m1_fast=0,
                        m_rows=m_rows, wide=wide, wide_tree_env="1" if wide else "0",
                        wide_adapt_env="0", drafted=True, spec=SPEC_DRAFT, spec_env_label="15",
                        prof=False, hybrid_kv=False, sched_pos=pos, rep_idx=pos // 2,
                    )
    elif group == "lossless_fp16_sanity":
        for pos, sv in enumerate((0, 1)):
            add(
                group=group, cell_id="lossless_fp16_sanity_P16384", arm_label=f"slm_v2_{sv}",
                p_len=16384, ctx=ctx_for_prompt(16384, ctx_131k), kv="f16", mode="lossless",
                kv_layout_expected=KV_LAYOUT_F16, slm_v2=sv, m1_fast=0, m_rows=1, wide=False,
                wide_tree_env="0", wide_adapt_env="0", drafted=False, spec=None, spec_env_label="none",
                prof=False, hybrid_kv=False, sched_pos=pos, rep_idx=0,
            )
    elif group == "prof_attn":
        spot = (
            (32768, True, 32, "wide"),
            (131072, False, 16, "narrow"),
        )
        for p_len, wide, m_rows, tree_label in spot:
            ctx = ctx_for_prompt(p_len, ctx_131k)
            cell_id = f"prof_attn_P{p_len}_{tree_label}"
            for pos, sv in enumerate((0, 1)):
                add(
                    group=group, cell_id=cell_id, arm_label=f"slm_v2_{sv}", p_len=p_len, ctx=ctx,
                    kv="q8_0", mode="speed", kv_layout_expected=KV_LAYOUT_Q8_HYBRID, slm_v2=sv,
                    m1_fast=1, m_rows=m_rows, wide=wide, wide_tree_env="1" if wide else "0",
                    wide_adapt_env="0", drafted=True, spec=SPEC_DRAFT, spec_env_label="15",
                    prof=True, hybrid_kv=True, sched_pos=pos, rep_idx=0,
                )
    else:
        raise ValueError(f"Unknown group {group!r}")
    return out


# --------------------------------------------------------------------------------------------------
# Pure group aggregation and decision summary
# --------------------------------------------------------------------------------------------------
def _mean_or_none(vals: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(statistics.mean(clean), 6) if clean else None


def _pct_delta(v0: float | None, v1: float | None) -> float | None:
    if v0 is None or v1 is None or v0 <= 0:
        return None
    return round((v1 - v0) * 100.0 / v0, 4)


def _arm_summary(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    ok_runs = [r for r in runs if r.get("status") == "ok"]
    vl_runs = [r for r in runs if r.get("status") == "vram_limited"]
    hashes = [r.get("tokens_sha256") for r in ok_runs]
    within_repeatable = (len(set(hashes)) <= 1) if len(ok_runs) >= 2 else None
    s0 = runs[0]
    split_info = compute_active_splits(
        s0["kv"], int(s0["M"]), int(s0["P"]), s0["slm_v2"], s0["m1_fast"], bool(s0["wide"])
    )
    return {
        "arm_label": s0["arm_label"],
        "slm_v2": int(s0["slm_v2"]),
        "m1_fast": int(s0["m1_fast"]),
        "n_runs": len(runs),
        "n_ok": len(ok_runs),
        "n_vram_limited": len(vl_runs),
        "statuses": [r.get("status") for r in runs],
        "within_arm_repeatable": within_repeatable,
        "wall_ms_per_step_mean": _mean_or_none([r.get("wall_ms_per_step") for r in ok_runs]),
        "decode_tok_s_mean": _mean_or_none([r.get("decode_tok_s") for r in ok_runs]),
        "prefill_tok_s_mean": _mean_or_none([r.get("prefill_tok_s") for r in ok_runs]),
        "mean_tokens_per_step_mean": _mean_or_none([r.get("mean_tokens_per_step") for r in ok_runs]),
        "accept_rate_mean": _mean_or_none([r.get("accept_rate") for r in ok_runs]),
        "dec_attn_ms_per_step_mean": _mean_or_none([
            (r.get("prof_decode") or {}).get("dec_attn_ms_per_step") for r in ok_runs
        ]),
        "prof_wall_ms_per_step_mean": _mean_or_none([
            (r.get("prof_decode") or {}).get("prof_wall_ms_per_step") for r in ok_runs
        ]),
        "active_splits": s0.get("active_splits", split_info["active_splits"]),
        "auto_splits": s0.get("auto_splits", split_info["auto_splits"]),
        "active_kernel": s0.get("active_kernel", split_info["active_kernel"]),
        "tokens_sha256_set": sorted(set(h for h in hashes if h)),
    }


def aggregate_group(group: str, runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    cells: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        cells.setdefault(str(r.get("cell_id")), []).append(r)

    cell_summaries: list[dict[str, Any]] = []
    errors: list[str] = []
    any_vram_limited = False

    for cell_id in sorted(cells, key=lambda cid: (int(cells[cid][0]["P"]), cid)):
        cruns = cells[cell_id]
        arms_map: dict[str, list[dict[str, Any]]] = {}
        for r in cruns:
            arms_map.setdefault(str(r["arm_label"]), []).append(r)
        arm_order = sorted(arms_map.keys(), key=lambda k: min(int(x.get("sched_pos", 0)) for x in arms_map[k]))
        # Deterministic semantic order for known arms.
        preferred = [k for k in ("slm_v2_0", "w2y_m1", "roles_m1_nom1fast", "roles_m1_fast", "m1_fast_0", "default", "slm_v2_1") if k in arms_map]
        arm_order = preferred + [k for k in arm_order if k not in preferred]
        arms = [_arm_summary(arms_map[k]) for k in arm_order]
        non_ok_non_vl = [
            r for r in cruns if r.get("status") not in ("ok", "vram_limited")
        ]
        vl_only_arms = [a["arm_label"] for a in arms if a["n_ok"] == 0 and a["n_vram_limited"] > 0]
        if vl_only_arms:
            any_vram_limited = True
        for r in non_ok_non_vl:
            errors.append(f"{cell_id}/{r.get('arm_label')} status={r.get('status')}: {r.get('error', '')[:200]}")

        # Cross-arm token parity among arms that produced OK runs (baseline = first preferred arm).
        ok_arms = [a for a in arms if a["n_ok"] > 0]
        cross_bit_identical: bool | None = None
        if len(ok_arms) >= 2 and all(a["tokens_sha256_set"] for a in ok_arms):
            all_hashes = {h for a in ok_arms for h in a["tokens_sha256_set"]}
            cross_bit_identical = len(all_hashes) == 1

        # Repeats must also be self-consistent per arm when >1 OK run exists.
        for a in arms:
            if a["within_arm_repeatable"] is False:
                errors.append(f"{cell_id}/{a['arm_label']} repeats are not token-identical (within_arm_repeatable=False)")

        if group in EXACT_PARITY_GROUPS:
            # Exact token-ID match is a HARD quality gate for FP16 reference and lossless sanity.
            all_ok = [r for r in cruns if r.get("status") == "ok"]
            if len({r.get("tokens_sha256") for r in all_ok}) > 1 or len({len(r.get("token_ids", [])) for r in all_ok}) > 1:
                if len(all_ok) >= 2:
                    cross_bit_identical = False
                    errors.append(f"{cell_id}: exact FP16/lossless token-ID parity violated across SLM_V2 arms")
            elif len(all_ok) < 2 and (group in LOSSLESS_GROUPS or not vl_only_arms):
                cross_bit_identical = False
                errors.append(f"{cell_id}: insufficient OK runs to verify exact FP16/lossless token-ID parity")
            elif group in LOSSLESS_GROUPS and cross_bit_identical is not True:
                errors.append(f"{cell_id}: {group} requires cross_arm_bit_identical=True")

        base_arm = arms[0]
        deltas_vs_base: dict[str, dict[str, Any]] = {}
        for a in arms:
            a["wall_delta_pct_vs_base"] = _pct_delta(base_arm["wall_ms_per_step_mean"], a["wall_ms_per_step_mean"])
            a["tok_s_delta_pct_vs_base"] = _pct_delta(base_arm["decode_tok_s_mean"], a["decode_tok_s_mean"])
            deltas_vs_base[a["arm_label"]] = {
                "wall_ms_per_step_delta_pct": a["wall_delta_pct_vs_base"],
                "decode_tok_s_delta_pct": a["tok_s_delta_pct_vs_base"],
            }

        cs = {
            "cell_id": cell_id,
            "P": int(cruns[0]["P"]),
            "ctx": int(cruns[0]["ctx"]),
            "wide": bool(cruns[0]["wide"]),
            "wide_tree_env": str(cruns[0]["wide_tree_env"]),
            "M_nominal": int(cruns[0]["M"]),
            "drafted": bool(cruns[0]["drafted"]),
            "spec": cruns[0].get("spec"),
            "spec_env_label": str(cruns[0].get("spec_env_label", "none")),
            "kv": str(cruns[0]["kv"]),
            "mode": str(cruns[0]["mode"]),
            "prof": bool(cruns[0]["prof"]),
            "arms": arms,
            "within_arm_repeatable_all": all(
                a["within_arm_repeatable"] is not False for a in arms
            ),
            "cross_arm_bit_identical": cross_bit_identical,
            "vram_limited_arms": vl_only_arms,
            "deltas_vs_base": deltas_vs_base,
            "pass": not non_ok_non_vl and not any(
                "token-ID parity" in e or "within_arm_repeatable=False" in e for e in errors
                if e.startswith(f"{cell_id}")
            ) and not any(e.startswith(f"{cell_id}:") for e in errors),
        }
        cell_summaries.append(cs)

    return {
        "runs": list(runs),
        "cells": cell_summaries,
        "pass": not errors,
        "vram_limited_present": any_vram_limited,
        "errors": errors,
    }


def build_decision_summary(receipt: dict[str, Any]) -> dict[str, Any]:
    groups = receipt.get("groups") or {}
    summary: dict[str, Any] = {
        "principle": (
            "Compare equivalent work: decode wall ms/step = decode_ms / steps alongside decode tok/s "
            "(and mean_tokens_per_step) at matched prompt length P, tree mode (narrow M=16 vs wide M=32), "
            "KV layout and --spec. ABBA numbers below are UNINSTRUMENTED (B70_PROF=0); prof_attn rows are "
            "B70_PROF=1 instrumented diagnostics and excluded from speed claims."
        ),
        "engine_defaults_policy": (
            "Harness never changes engine defaults. Lossy defaults remain owner-decision-only; this receipt "
            "only reports measurements and exact-parity gates for issue #682 review."
        ),
        "draft_q8_abba_equivalent_work": [],
        "nodraft_q8_m1_isolation": [],
        "fp16_ref_exact_parity": [],
        "lossless_fp16_sanity_exact": None,
        "prof_attn_instrumented": [],
        "vram_limited_cells": [],
    }

    g = groups.get("draft_q8_abba")
    if g:
        for c in g.get("cells", []):
            a = c["arms"]
            if len(a) >= 2:
                summary["draft_q8_abba_equivalent_work"].append({
                    "P": c["P"],
                    "tree": "wide" if c["wide"] else "narrow",
                    "wide_tree_env": c["wide_tree_env"],
                    "spec": c["spec"],
                    "ctx": c["ctx"],
                    "M_nominal": c["M_nominal"],
                    "active_splits_slm_v2_0": a[0]["active_splits"],
                    "active_splits_slm_v2_1": a[1]["active_splits"],
                    "wall_ms_per_step_0": a[0]["wall_ms_per_step_mean"],
                    "wall_ms_per_step_1": a[1]["wall_ms_per_step_mean"],
                    "wall_ms_step_delta_pct_v1_vs_v0": _pct_delta(
                        a[0]["wall_ms_per_step_mean"], a[1]["wall_ms_per_step_mean"]
                    ),
                    "decode_tok_s_0": a[0]["decode_tok_s_mean"],
                    "decode_tok_s_1": a[1]["decode_tok_s_mean"],
                    "decode_tok_s_delta_pct_v1_vs_v0": _pct_delta(
                        a[0]["decode_tok_s_mean"], a[1]["decode_tok_s_mean"]
                    ),
                    "cross_arm_bit_identical": c["cross_arm_bit_identical"],
                    "vram_limited_arms": c["vram_limited_arms"],
                })

    g = groups.get("nodraft_q8")
    if g:
        for c in g.get("cells", []):
            by_name = {a["arm_label"]: a for a in c["arms"]}
            w = by_name.get("w2y_m1", {})
            r = by_name.get("roles_m1_nom1fast", {})
            f = by_name.get("roles_m1_fast", {})
            summary["nodraft_q8_m1_isolation"].append({
                "P": c["P"],
                "ctx": c["ctx"],
                "w2y_m1": {"splits": w.get("active_splits"), "wall_ms_per_step": w.get("wall_ms_per_step_mean"),
                           "decode_tok_s": w.get("decode_tok_s_mean"), "slm_v2": 0, "m1_fast": 0},
                "roles_m1_nom1fast": {"splits": r.get("active_splits"), "wall_ms_per_step": r.get("wall_ms_per_step_mean"),
                                      "decode_tok_s": r.get("decode_tok_s_mean"), "slm_v2": 1, "m1_fast": 0},
                "roles_m1_fast": {"splits": f.get("active_splits"), "wall_ms_per_step": f.get("wall_ms_per_step_mean"),
                                  "decode_tok_s": f.get("decode_tok_s_mean"), "slm_v2": 1, "m1_fast": 1},
                "pure_roles_delta_wall_pct (roles_nom1fast vs w2y)": _pct_delta(
                    w.get("wall_ms_per_step_mean"), r.get("wall_ms_per_step_mean")
                ),
                "m1_fast_delta_wall_pct (roles_m1_fast vs roles_nom1fast)": _pct_delta(
                    r.get("wall_ms_per_step_mean"), f.get("wall_ms_per_step_mean")
                ),
                "combined_delta_wall_pct (roles_m1_fast vs w2y)": _pct_delta(
                    w.get("wall_ms_per_step_mean"), f.get("wall_ms_per_step_mean")
                ),
            })

    g = groups.get("fp16_ref")
    if g:
        for c in g.get("cells", []):
            summary["fp16_ref_exact_parity"].append({
                "cell_id": c["cell_id"],
                "P": c["P"],
                "drafted": c["drafted"],
                "tree": ("wide" if c["wide"] else "narrow") if c["drafted"] else "no-draft",
                "cross_arm_bit_identical": c["cross_arm_bit_identical"],
                "vram_limited_arms": c["vram_limited_arms"],
            })
        summary["fp16_ref_all_exact_or_vram_limited"] = bool(g.get("pass"))

    g = groups.get("lossless_fp16_sanity")
    if g:
        summary["lossless_fp16_sanity_exact"] = {
            "pass": bool(g.get("pass")),
            "cross_arm_bit_identical": (g.get("cells") or [{}])[0].get("cross_arm_bit_identical"),
            "errors": g.get("errors", []),
        }

    g = groups.get("prof_attn")
    if g:
        for c in g.get("cells", []):
            for a in c["arms"]:
                summary["prof_attn_instrumented"].append({
                    "cell_id": c["cell_id"],
                    "P": c["P"],
                    "tree": "wide" if c["wide"] else "narrow",
                    "slm_v2": a["slm_v2"],
                    "active_splits": a["active_splits"],
                    "dec_attn_ms_per_step_instrumented": a.get("dec_attn_ms_per_step_mean"),
                    "prof_decode_wall_ms_per_step_instrumented": a.get("prof_wall_ms_per_step_mean"),
                })

    postfix = [(gname, c) for gname in POSTFIX_GROUP_CHOICES for c in (groups.get(gname) or {}).get("cells", [])]
    if postfix:
        summary["postfix_verification"] = [{
            "group": gname,
            "cell_id": c["cell_id"],
            "P": c["P"],
            "spec": c["spec"],
            "M_nominal": c["M_nominal"],
            "base_arm": c["arms"][0]["arm_label"],
            "arms": {a["arm_label"]: {
                "active_kernel": a["active_kernel"],
                "wall_ms_per_step": a["wall_ms_per_step_mean"],
                "decode_tok_s": a["decode_tok_s_mean"],
                "wall_delta_pct_vs_base": a["wall_delta_pct_vs_base"],
                "tok_s_delta_pct_vs_base": a["tok_s_delta_pct_vs_base"],
            } for a in c["arms"]},
            "cross_arm_bit_identical": c["cross_arm_bit_identical"],
            "pass": c["pass"],
        } for gname, c in postfix]

    vram_cells = sorted({
        f"{gname}:{c['cell_id']}:{','.join(c['vram_limited_arms'])}"
        for gname, gv in groups.items() for c in gv.get("cells", []) if c.get("vram_limited_arms")
    })
    summary["vram_limited_cells"] = vram_cells
    return summary


# --------------------------------------------------------------------------------------------------
# Home-path sanitization and strict JSON / Markdown writers
# --------------------------------------------------------------------------------------------------
def _sanitize_home_paths(obj: Any) -> Any:
    if isinstance(obj, str):
        return _HOME_PATH_RE.sub("$HOME", obj)
    if isinstance(obj, Path):
        return _HOME_PATH_RE.sub("$HOME", str(obj))
    if isinstance(obj, list):
        return [_sanitize_home_paths(x) for x in obj]
    if isinstance(obj, tuple):
        return [_sanitize_home_paths(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _sanitize_home_paths(v) for k, v in obj.items()}
    return obj


def write_outputs(receipt: dict[str, Any], out_json: Path, out_md: Path) -> None:
    """Sanitize $HOME on both JSON and MD, serialize with allow_nan=False, atomic replace."""
    out_json = Path(out_json)
    out_md = Path(out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_home_paths(receipt)
    json_text = json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    md_text = _sanitize_home_paths(render_md(clean))
    tmp_json = out_json.with_suffix(out_json.suffix + ".tmp")
    tmp_md = out_md.with_suffix(out_md.suffix + ".tmp")
    tmp_json.write_text(json_text, encoding="utf-8")
    tmp_md.write_text(md_text, encoding="utf-8")
    os.replace(tmp_json, out_json)
    os.replace(tmp_md, out_md)


# --------------------------------------------------------------------------------------------------
# Markdown report
# --------------------------------------------------------------------------------------------------
def _f(v: Any, nd: int = 3) -> str:
    if v is None or isinstance(v, bool):
        return "NA" if v is None else str(v)
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(fv):
        return "NA"
    return f"{fv:.{nd}f}"


def _pct(v: Any) -> str:
    return "NA" if v is None else f"{_f(v, 2)}%"


def _render_postfix_sections(receipt: dict[str, Any]) -> list[str]:
    groups = receipt.get("groups") or {}
    pre = receipt.get("prefix_receipt")
    pre_s = f"`{pre['path']}` (sha256 `{pre['sha256']}`, created `{pre['created_utc']}`)" if pre else "not found"
    lines = [
        f"- Pre-fix W2Z vs W2Y receipt, not changed by this run: {pre_s}",
        "- Binary check: the tokenizer process ran with `SLM_V2=0` and `M1_FAST` unset, and its banner had to say `gqa16_m1_fast=on`. "
        f"A binary from before the fix says `off` there. Banner: `{receipt.get('postfix_binary_banner')}`",
    ]
    notes = {
        "postfix_m1": "No draft, one row, hybrid K/V (`hybrid(39f16+13q8)`, matching the shipped `--mode speed --kv q8_0` default and pre-fix "
                      "`nodraft_q8`). `default` sets no switch, `m1_fast_0` is the rollback `B70_MUSE_GQA16_M1_FAST=0`.",
        "postfix_drafted": "Hybrid K/V (`hybrid(39f16+13q8)`), matching the 4 regressed pre-fix cells. `default` sets no switch (Wave-2Y SLM), "
                           "`slm_v2_1` opts in to Roles. Narrow uses `--spec 15`, nominal `M=16`, `WIDE_TREE=0`; wide uses `--spec 15`, "
                           "nominal `M=32`, `WIDE_TREE=1`, `WIDE_ADAPT=0`.",
        "postfix_lossless": "`--mode lossless --kv f16`, no draft. The token IDs of the two arms must be the same.",
    }
    for i, gname in enumerate(POSTFIX_GROUP_CHOICES, 1):
        lines += [
            "", f"## {i}. `{gname}`", "", notes[gname], "",
            "| Cell | ctx | M | Arm | Kernel | Splits | Banner | wall ms/step | Δ wall | tok/s | Δ tok/s | Accept | Repeatable | Same tokens across arms | Status |",
            "|---|---:|---:|---|---|---:|---|---:|---:|---:|---:|---:|---|---|---|",
        ]
        g = groups.get(gname)
        if not g:
            lines.append("| — | — | — | — | — | — | — | — | — | — | — | — | — | — | not run |")
            continue
        for c in g.get("cells", []):
            for a in c["arms"]:
                banners = sorted({str(r.get("m1_fast_banner")) for r in g.get("runs", [])
                                  if r.get("cell_id") == c["cell_id"] and r.get("arm_label") == a["arm_label"]})
                accept = "NA" if a["accept_rate_mean"] is None else f"{100.0 * a['accept_rate_mean']:.1f}%"
                status = "vram_limited" if a["arm_label"] in c["vram_limited_arms"] else ("ok" if c["pass"] else "FAIL")
                lines.append(
                    f"| `{c['cell_id']}` | {c['ctx']} | {c['M_nominal']} | `{a['arm_label']}` | `{a['active_kernel']}` | {a['active_splits']} | "
                    f"{'/'.join(banners)} | {_f(a['wall_ms_per_step_mean'])} | {_pct(a['wall_delta_pct_vs_base'])} | "
                    f"{_f(a['decode_tok_s_mean'], 2)} | {_pct(a['tok_s_delta_pct_vs_base'])} | {accept} | {a['within_arm_repeatable']} | "
                    f"{c['cross_arm_bit_identical']} | {status} |"
                )
        lines += ["", "Δ is against the first arm of the cell; a negative Δ wall is faster."]
        lines += [f"- ERROR: {e}" for e in g.get("errors", [])]
    return lines


def render_md(receipt: dict[str, Any]) -> str:
    postfix = is_postfix([*(receipt.get("groups_selected") or []), *(receipt.get("groups") or {})])
    spec_s = ", ".join(str(d[1]) for d in POSTFIX_DRAFTS) if postfix else str(SPEC_DRAFT)
    lines: list[str] = [
        "# Muse #682 — Post-fix Verification: M1_FAST without SLM_V2, Roles Opt-in (1x Arc Pro B70)" if postfix else
        "# Muse #682 — Roles SLM V2 vs Wave-2Y SLM Qualification (1x Arc Pro B70)",
        "",
        f"- Overall OK: **`{receipt.get('overall_ok')}`** · Status: **`{receipt.get('status', 'unknown')}`**",
        f"- Created (UTC): `{receipt.get('created_utc', 'NA')}` · Updated: `{receipt.get('updated_utc', 'NA')}`",
        f"- Card: `{receipt.get('card')}` · `TOTAL_NEW_GPU_FAULTS`: **`{receipt.get('TOTAL_NEW_GPU_FAULTS')}`** "
        f"(`faults_clean={receipt.get('faults_clean')}`, journal_ok=`{receipt.get('journal_ok')}`)",
        f"- Binary: `{receipt.get('binary')}` · Model: `{receipt.get('model')}`",
        f"- Draft: `{receipt.get('draft')}` · Gen: `{receipt.get('gen')}` · Spec (drafted): `{spec_s}`",
        f"- Groups completed: `{', '.join(receipt.get('groups_completed') or []) or 'none'}` · "
        f"Groups selected: `{', '.join(receipt.get('groups_selected') or []) or 'all'}`",
        "- Campaign policy: fresh `--serve` process per arm-run, never re-baselined journal cursor, synchronous `R` "
        "barrier after `@@DONE` before reading stderr slices, leader-only cleanup (no `killpg`).",
    ]
    if receipt.get("fatal_error"):
        lines.append(f"- **FATAL / ABORT:** `{receipt['fatal_error']}`")
    if postfix:
        return "\n".join(lines + _render_postfix_sections(receipt)) + "\n"
    m2p = receipt.get("merged_from_two_parts")
    if isinstance(m2p, dict):
        lines.append(
            f"- **Merged provenance:** Part 1 (`{', '.join(m2p.get('part1_groups') or [])}`) + "
            f"Part 2 (`{', '.join(m2p.get('part2_groups') or [])}`, stderr logs under `part2/`); "
            f"`prompts_sha256_identical_across_parts={m2p.get('prompts_sha256_identical_across_parts')}`."
        )

    groups = receipt.get("groups") or {}

    lines += [
        "", "## 1. `draft_q8_abba` — equivalent-work wall ms/step vs tok/s (UNINSTRUMENTED ABBA `[0,1,1,0]`)",
        "",
        "`SLM_V2=0` = Wave-2Y SLM (`w2y`), `SLM_V2=1` = Roles SLM V2. Narrow uses nominal `M=16` (`--spec 15`, `WIDE_TREE=0`), "
        "wide uses nominal `M=32` (`WIDE_TREE=1`, `WIDE_ADAPT=0`). Δ columns are `v1` (Roles) relative to `v0` (W2Y); "
        "negative wall-ms delta = faster. `decode tok/s` counts decoded tokens (`output_tokens - 1`, excluding prefill token 0). "
        "Active splits are nominal (`M=16/32`); the final verification step shrinks rows near `max_new` "
        "(e.g. `P65536` wide baseline verified `148` rows across `6` steps vs `192` implied by fixed `M=32`). "
        "Where `bit parity = True` accompanies different `accept` / `tok/s` (e.g. `P32768` narrow `12/51` vs `13/50`; "
        "`P65536` wide `6/57` vs `7/56`), split-K rounding shifted draft acceptance by 1 step while target greedy IDs remained identical.",
        "",
        "| P | Tree | ctx | spec | M | Active splits 0→1 | wall ms/step 0 | wall ms/step 1 | Δ wall ms/step | tok/s 0 | tok/s 1 | Δ tok/s | accept 0→1 | bit parity | Status |",
        "|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    g = groups.get("draft_q8_abba")
    if g:
        for c in g.get("cells", []):
            a = c["arms"]
            if len(a) < 2:
                continue
            vl = c["vram_limited_arms"]
            st = "vram_limited" if vl else ("ok" if c["pass"] else "check")
            acc0 = f"{100.0 * a[0]['accept_rate_mean']:.1f}%" if a[0]["accept_rate_mean"] is not None else "NA"
            acc1 = f"{100.0 * a[1]['accept_rate_mean']:.1f}%" if a[1]["accept_rate_mean"] is not None else "NA"
            parity = "NA" if c["cross_arm_bit_identical"] is None else str(c["cross_arm_bit_identical"])
            tree_s = "**wide**" if c["wide"] else "narrow"
            lines.append(
                f"| {c['P']} | {tree_s} | {c['ctx']} | {c['spec']} | {c['M_nominal']} | "
                f"{a[0]['active_splits']}→{a[1]['active_splits']} | {_f(a[0]['wall_ms_per_step_mean'])} | "
                f"{_f(a[1]['wall_ms_per_step_mean'])} | {_pct(_pct_delta(a[0]['wall_ms_per_step_mean'], a[1]['wall_ms_per_step_mean']))} | "
                f"{_f(a[0]['decode_tok_s_mean'], 2)} | {_f(a[1]['decode_tok_s_mean'], 2)} | "
                f"{_pct(_pct_delta(a[0]['decode_tok_s_mean'], a[1]['decode_tok_s_mean']))} | {acc0}→{acc1} | {parity} | {st} |"
            )
    else:
        lines.append("| — | — | — | — | — | — | — | — | — | — | — | — | — | — | not run |")

    lines += [
        "", "## 2. `nodraft_q8` — strict target-only M=1 3-arm controls (`M1_FAST` isolation)",
        "",
        "All three arms use `--mode speed --kv q8_0 --mtp 0` with NO `--draft` and NO `--spec` (`spec=none`), "
        "and `B70_MUSE_HYBRID_KV=1`. Comparing `roles_m1_nom1fast` against `w2y_m1` isolates pure Roles M=1 "
        "(`M1_FAST=0` on both); comparing `roles_m1_fast` against `roles_m1_nom1fast` isolates `M1_FAST` "
        "(`EsimdGqa16M1S8Kernel`) on top of `SLM_V2=1`.",
        "",
        "| P | ctx | Arm | SLM_V2 | M1_FAST | Kernel | Active splits (auto) | wall ms/step | tok/s | tok/step | Accept % | Repeatable | Δ wall vs w2y | Isolation reading |",
        "|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    g = groups.get("nodraft_q8")
    if g:
        for c in g.get("cells", []):
            for a in c["arms"]:
                name = a["arm_label"]
                iso = {
                    "w2y_m1": "baseline W2Y M=1 (`SLM_V2=0, M1_FAST=0`)",
                    "roles_m1_nom1fast": "pure Roles M=1 vs w2y (M1_FAST off)",
                    "roles_m1_fast": "combined Roles+M1_FAST vs w2y (incremental M1_FAST delta in Sec. 6)",
                }.get(name, name)
                vl = "vram_limited" if a["n_ok"] == 0 and a["n_vram_limited"] > 0 else ""
                wall_s = "vram_limited" if vl else _f(a["wall_ms_per_step_mean"])
                acc_s = f"{100.0 * a['accept_rate_mean']:.1f}" if a["accept_rate_mean"] is not None else "NA"
                delta_s = "vram_limited" if vl else _pct(a.get("wall_delta_pct_vs_base"))
                lines.append(
                    f"| {c['P']} | {c['ctx']} | `{name}` | {a['slm_v2']} | {a['m1_fast']} | `{a['active_kernel']}` | "
                    f"{a['active_splits']} ({a['auto_splits']}) | {wall_s} | {_f(a['decode_tok_s_mean'], 2)} | "
                    f"{_f(a['mean_tokens_per_step_mean'], 3)} | {acc_s} | {a['within_arm_repeatable']} | "
                    f"{delta_s} | {iso} |"
                )

    lines += [
        "", "## 3. `fp16_ref` — FP16 KV reference (`--mode speed --kv f16`, no `B70_MUSE_HYBRID_KV`)",
        "",
        "Exact token-ID equality between `SLM_V2=0` and `SLM_V2=1` is required for every non-`vram_limited` pair "
        "(Q8 SLM switches do not dispatch on FP16 KV). `vram_limited` is reported cleanly when a draft/FP16 layout "
        "refuses VRAM at `NEW_FAULTS=0`.",
        "",
        "| Cell | P | Draft | Tree | ctx | wall ms/step 0 | wall ms/step 1 | Δ wall % | Exact token match | Status |",
        "|---|---:|---|---|---:|---:|---:|---:|---|---|",
    ]
    g = groups.get("fp16_ref")
    if g:
        for c in g.get("cells", []):
            a = c["arms"]
            a0 = a[0] if a else {}
            a1 = a[1] if len(a) > 1 else {}
            vl = bool(c["vram_limited_arms"])
            st = "vram_limited" if vl else ("ok" if c["pass"] else "FAIL")
            lines.append(
                f"| `{c['cell_id']}` | {c['P']} | {c['drafted']} | {('wide' if c['wide'] else 'narrow') if c['drafted'] else 'no-draft'} | "
                f"{c['ctx']} | {_f(a0.get('wall_ms_per_step_mean'))} | {_f(a1.get('wall_ms_per_step_mean'))} | "
                f"{_pct(_pct_delta(a0.get('wall_ms_per_step_mean'), a1.get('wall_ms_per_step_mean')))} | "
                f"{c['cross_arm_bit_identical']} | {st} |"
            )

    lines += [
        "", "## 4. `lossless_fp16_sanity` — `--mode lossless --kv f16 --mtp 0` at P=16384",
        "",
        "| SLM_V2 | Output tokens | Steps | wall ms/step | tokens_sha256 |",
        "|---:|---:|---:|---:|---|",
    ]
    g = groups.get("lossless_fp16_sanity")
    if g:
        ok_rows = [r for r in g.get("runs", []) if r.get("status") == "ok"]
        for r in sorted(ok_rows, key=lambda x: x.get("slm_v2", 0)):
            lines.append(
                f"| {r.get('slm_v2')} | {r.get('output_token_count')} | {r.get('steps')} | "
                f"{_f(r.get('wall_ms_per_step'))} | `{r.get('tokens_sha256')}` |"
            )
        lg = g.get("lossless_exact_match")
        lines += ["", f"- Exact 100% token-ID match: **`{g.get('cells', [{}])[0].get('cross_arm_bit_identical')}`** · group pass: **`{g.get('pass')}`**"]
        _ = lg
    else:
        lines.append("| — | — | — | — | not run |")

    lines += [
        "", "## 5. `prof_attn` — INSTRUMENTED spot check (`B70_PROF=1`, Speed Hybrid Q8-KV drafted)",
        "",
        "**DIAGNOSTICS ONLY — instrumented with `B70_PROF=1`.** `dec_attn` is the `[B70_PROF:muse_decode]` "
        "`attention` bucket (GPU event/sync-pair ms/step), `prof wall ms/step` is the profiler's internal "
        "`wall` per step, and `wire wall ms/step` (`decode_ms / steps`) is also measured under `B70_PROF=1`. "
        "NONE of these numbers are comparable to uninstrumented ABBA timings.",
        "",
        "| P | Tree | SLM_V2 | Active splits | dec_attn (`attention`) ms/step (instr.) | Prof decode wall ms/step (instr.) | Wire wall ms/step (B70_PROF=1) | Steps | Status |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    g = groups.get("prof_attn")
    if g:
        for r in sorted(g.get("runs", []), key=lambda x: (int(x.get("P", 0)), int(x.get("slm_v2", 0)))):
            pr = r.get("prof_decode") or {}
            st = r.get("status", "NA")
            lines.append(
                f"| {r.get('P')} | {'wide' if r.get('wide') else 'narrow'} | {r.get('slm_v2')} | {r.get('active_splits')} | "
                f"{_f(pr.get('dec_attn_ms_per_step'))} | {_f(pr.get('prof_wall_ms_per_step'))} | "
                f"{_f(r.get('wall_ms_per_step'))} | {r.get('steps') if r.get('status') == 'ok' else 'NA'} | {st} |"
            )

    ds = receipt.get("decision_summary") or build_decision_summary(receipt)
    lines += [
        "", "## 6. Objective `decision_summary`",
        "",
        f"- **Equivalent-work rule:** {ds.get('principle')}",
        f"- **Engine defaults:** {ds.get('engine_defaults_policy')}",
        f"- **`fp16_ref` exact parity all satisfied (or `vram_limited`):** `{ds.get('fp16_ref_all_exact_or_vram_limited', 'NA')}`",
        f"- **`lossless_fp16_sanity` pass:** `{(ds.get('lossless_fp16_sanity_exact') or {}).get('pass', 'NA')}`",
        f"- **vram_limited cells:** `{', '.join(ds.get('vram_limited_cells') or []) or 'none'}`",
        "",
        "### `draft_q8_abba` equivalent-work deltas (`SLM_V2=1` vs `0`)",
        "",
        "| P | Tree | spec | Splits 0→1 | wall ms/step 0→1 | Δ wall ms/step | Δ decode tok/s | Bit identical |",
        "|---:|---|---:|---|---|---:|---:|---|",
    ]
    for row in ds.get("draft_q8_abba_equivalent_work") or []:
        lines.append(
            f"| {row['P']} | {row['tree']} | {row['spec']} | {row['active_splits_slm_v2_0']}→{row['active_splits_slm_v2_1']} | "
            f"{_f(row['wall_ms_per_step_0'])}→{_f(row['wall_ms_per_step_1'])} | "
            f"{_pct(row['wall_ms_step_delta_pct_v1_vs_v0'])} | {_pct(row['decode_tok_s_delta_pct_v1_vs_v0'])} | "
            f"{row['cross_arm_bit_identical']} |"
        )
    lines += [
        "",
        "### `nodraft_q8` `M1_FAST` isolation deltas (wall ms/step %, negative = faster)",
        "",
        "| P | Pure Roles vs W2Y (`M1_FAST=0`) | M1_FAST on Roles (`roles_m1_fast` vs `roles_nom1fast`) | Combined Roles+M1_FAST vs W2Y |",
        "|---:|---:|---:|---:|",
    ]
    for row in ds.get("nodraft_q8_m1_isolation") or []:
        lines.append(
            f"| {row['P']} | {_pct(row['pure_roles_delta_wall_pct (roles_nom1fast vs w2y)'])} | "
            f"{_pct(row['m1_fast_delta_wall_pct (roles_m1_fast vs roles_nom1fast)'])} | "
            f"{_pct(row['combined_delta_wall_pct (roles_m1_fast vs w2y)'])} |"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------------
# Kernel journal fail-closed guard (baseline cursor NEVER re-baselined mid-run)
# --------------------------------------------------------------------------------------------------
class KernelJournalGuard:
    """Wraps `p0.FaultJournal`; polls journalctl no faster than `fault_poll_s` unless forced."""

    def __init__(self, fault_poll_s: float = 15.0, journal: Any = None, *, _fake_for_test: bool = False) -> None:
        self.fault_poll_s = max(0.1, float(fault_poll_s))
        self.journal = journal if journal is not None else p0.FaultJournal(fake=_fake_for_test)
        self.cursor = self.journal.cursor
        self._last_poll_mono = 0.0
        self._cached_lines: list[str] | None = None
        self._cached_err: str | None = None

    def _read(self) -> list[str] | None:
        try:
            lines = self.journal.since_cursor()
        except Exception as exc:  # noqa: BLE001 - fail closed
            self._cached_err = f"{type(exc).__name__}: {exc}"
            self._cached_lines = None
            return None
        self._cached_lines = lines
        self._cached_err = None if lines is not None else "since_cursor() returned None"
        return lines

    def poll_lines(self, *, force: bool = False) -> list[str] | None:
        now = time.monotonic()
        if force or self._cached_lines is None and self._last_poll_mono == 0.0 or (now - self._last_poll_mono) >= self.fault_poll_s:
            self._last_poll_mono = now
            return self._read()
        return self._cached_lines

    def abort_reasons(self) -> list[str]:
        """Non-empty on any journal GPU fault or read failure; suitable for client extra_abort_check."""
        lines = self.poll_lines(force=False)
        if lines is None:
            return [f"kernel journal read failed (fail-closed): {self._cached_err}"]
        if lines:
            return [f"kernel journal has {len(lines)} GPU fault line(s) since campaign baseline: {lines[:2]}"]
        return []

    def assert_clean_before_run(self) -> None:
        lines = self.poll_lines(force=True)
        if lines is None:
            raise CampaignFaultAbort(f"kernel journal read failure before run (fail-closed): {self._cached_err}")
        if lines:
            raise CampaignFaultAbort(f"kernel journal already dirty before run ({len(lines)} fault lines)")


# --------------------------------------------------------------------------------------------------
# Live per-run execution (fresh --serve per run, leader-only cleanup, R barrier)
# --------------------------------------------------------------------------------------------------
def _prefill_timed(client: Any, ids: Sequence[int], timeout_s: float) -> dict[str, Any]:
    p0._check_client_abort(client)
    t0 = time.monotonic_ns()
    client.send("F " + " ".join(str(int(i)) for i in ids) + "\n")
    deadline = time.monotonic() + timeout_s
    while True:
        p0._check_client_abort(client)
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError(f"F prefill timed out after {timeout_s}s")
        try:
            line, t_arr = client.receive_line(min(deadline, now + 0.5))
        except TimeoutError:
            if time.monotonic() >= deadline:
                raise
            continue
        s = line.decode("utf-8", errors="replace")
        if s.startswith("@@ERR"):
            raise RuntimeError(f"F rejected: {s}")
        if s.startswith("@@FED"):
            info = p0.parse_fed(s)
            if not info.get("ok") or info.get("n") != len(ids):
                raise RuntimeError(f"unexpected FED reply {s!r}")
            info["ttfed_ms"] = (t_arr - t0) / 1e6
            return info
        raise RuntimeError(f"unexpected wire line during F: {line[:120]!r}")


def _generate_timed(client: Any, max_new: int, timeout_s: float) -> dict[str, Any]:
    p0._check_client_abort(client)
    client.send(f"G2 {max_new}\n")
    deadline = time.monotonic() + timeout_s
    tokens: list[int] = []
    eos_tokens: list[int] = []
    done_fields: list[str] = []
    while True:
        p0._check_client_abort(client)
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError(f"G2 generate timed out after {timeout_s}s")
        try:
            line, _ = client.receive_line(min(deadline, now + 0.5))
        except TimeoutError:
            if time.monotonic() >= deadline:
                raise
            continue
        if line.startswith(b"@@TOK "):
            tokens.append(int(line.split()[1]))
        elif line.startswith(b"@@EOS"):
            parts = line.split()
            eos_tokens.append(int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else -1)
        elif line.startswith(b"@@DONE"):
            done_fields = line.decode("utf-8", errors="replace").split()
            break
        elif line.startswith(b"@@ERR"):
            raise RuntimeError(f"G2 rejected: {line.decode('utf-8', errors='replace')}")
        else:
            raise RuntimeError(f"unexpected wire line during G2: {line[:120]!r}")
    if len(done_fields) < 3:
        raise RuntimeError(f"malformed @@DONE fields: {done_fields!r}")
    done_n = int(done_fields[1])
    done_ms = float(done_fields[2])
    if done_n != len(tokens):
        raise RuntimeError(f"@@DONE count {done_n} != emitted @@TOK list length {len(tokens)}")
    return {
        "tokens": tokens,
        "eos_tokens": eos_tokens,
        "done_n": done_n,
        "done_ms": done_ms,
        "done_reasons": [w for w in done_fields[3:] if w.startswith("reason=")],
    }


def _decode_preview(client: Any, token_ids: Sequence[int]) -> str:
    if not token_ids:
        return ""
    try:
        head = list(token_ids[:64])
        reply = client.command("D " + " ".join(str(t) for t in head), "@@HEX", timeout=30.0)
        parts = reply.split(None, 1)
        if len(parts) == 2 and parts[1]:
            raw = bytes.fromhex(parts[1].strip())
            return raw.decode("utf-8", errors="replace")[:240]
    except Exception:
        return ""
    return ""


def _base_run_record(pr: PlannedRun, tag: str, env_overrides: dict[str, str]) -> dict[str, Any]:
    sp = compute_active_splits(pr.kv, pr.M, pr.P, pr.slm_v2, pr.m1_fast, pr.wide)
    rec: dict[str, Any] = {
        "group": pr.group,
        "cell_id": pr.cell_id,
        "arm_label": pr.arm_label,
        "tag": tag,
        "P": pr.P,
        "ctx": pr.ctx,
        "kv": pr.kv,
        "mode": pr.mode,
        "slm_v2": pr.slm_v2,
        "m1_fast": pr.m1_fast,
        "M": pr.M,
        "wide": pr.wide,
        "wide_tree_env": pr.wide_tree_env,
        "wide_adapt_env": pr.wide_adapt_env,
        "drafted": pr.drafted,
        "spec": pr.spec if pr.drafted else None,
        "spec_env_label": pr.spec_env_label,
        "prof": pr.prof,
        "hybrid_kv": pr.hybrid_kv,
        "sched_pos": pr.sched_pos,
        "rep_idx": pr.rep_idx,
        "gen": pr.gen,
        "env_overrides": dict(env_overrides),
        "unset_env": list(pr.unset_env),
        "m1_fast_banner": None,
        "status": "error",
        "error": "",
        "ready_line": "",
        "ready_fields": {},
        "ready_checks_pass": False,
        "load_s": None,
        "kv_layout": None,
        "text_preview": "",
        "vram_gib": None,
        "active_splits": sp["active_splits"],
        "auto_splits": sp["auto_splits"],
        "active_kernel": sp["active_kernel"],
        "tiles": sp["tiles"],
        "split_schedule_note": sp["split_schedule_note"],
        "prof_decode": None,
        "NEW_FAULTS": 0,
        "TOTAL_NEW_GPU_FAULTS": 0,
        "close_info": None,
        "local_fault_lines": [],
        "stderr_slice_file": None,
        # Metric defaults (all present on vram_limited and error rows too).
        "prefill_ms": None,
        "prefill_tok_s": None,
        "decode_ms": None,
        "decode_tok_s": None,
        "steps": 1,
        "wall_ms_per_step": None,
        "guessed_tokens": 0,
        "accepted_tokens": 0,
        "accept_rate": None,
        "mean_tokens_per_step": None,
        "output_token_count": 0,
        "finish_reason": "error",
        "token_ids": [],
        "tokens_sha256": p0.sha_ids([]),
        "df2_present": False,
    }
    return rec


def execute_planned_run(
    pr: PlannedRun,
    *,
    seq: int,
    args: argparse.Namespace,
    binary: Path,
    model: Path,
    draft_path: Path,
    prompt_ids: Sequence[int],
    journal_guard: KernelJournalGuard,
    log_dir: Path,
    expected_eos_ref: list[int | None],
    client_factory: Callable[..., Any] | None = None,
    total_faults_so_far: int = 0,
) -> tuple[dict[str, Any], bool]:
    """Run one fresh process. Returns `(record, campaign_must_abort)`.

    Never returns normally with `NEW_FAULTS != 0` without `campaign_must_abort=True`.
    """
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"w682_s{seq:04d}_{pr.cell_id}_{pr.arm_label}_{pr.sched_pos}")[:180]
    env_overrides = pr.env_overrides()
    rec = _base_run_record(pr, tag, env_overrides)
    cmd_preview = build_serve_cmd(
        binary, model, card=args.card, ctx=pr.ctx, kv=pr.kv, mode=pr.mode,
        draft=draft_path if pr.drafted else None, spec=pr.spec if pr.drafted else None,
    )
    rec["cmd"] = cmd_preview

    # Fail-closed pre-run journal check (never re-baselines).
    try:
        journal_guard.assert_clean_before_run()
    except CampaignFaultAbort as exc:
        rec["error"] = str(exc)
        rec["NEW_FAULTS"] = -1
        rec["TOTAL_NEW_GPU_FAULTS"] = total_faults_so_far
        return rec, True

    factory = client_factory or b695.MuseServeClient
    stderr_path = Path(log_dir) / f"{tag}.stderr.log"
    client: Any = None
    close_info: dict[str, Any] | None = None
    close_recs_before = len(p0._CLOSE_RECORDS)
    pre_j_count = 0
    try:
        pre_lines = journal_guard.poll_lines(force=True)
        if pre_lines is None:
            raise CampaignFaultAbort(f"journal read failure before launch: {journal_guard._cached_err}")
        if pre_lines:
            raise CampaignFaultAbort(f"journal already dirty before launch ({len(pre_lines)} fault lines)")
        pre_j_count = len(pre_lines)

        env_full = build_muse_env(env_overrides)
        client = factory(
            binary, model,
            card=args.card, ctx=pr.ctx, kv=pr.kv, mode=pr.mode,
            draft=draft_path if pr.drafted else None,
            spec=pr.spec if pr.drafted else None,
            out_dir=log_dir, tag=tag, env=env_full,
            startup_timeout_s=float(args.load_timeout_s),
            extra_abort_check=journal_guard.abort_reasons,
        )
        rec["load_s"] = round(float(client.load_s), 4)
        rec["ready_line"] = client.ready_line
        if client.stderr_fh and not client.stderr_fh.closed:
            client.stderr_fh.flush()
        ready_stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.is_file() else ""
        ready_fields, ready_errors = verify_ready_fields(
            client.ready_line,
            expected_kv=pr.kv,
            expected_kv_layout=pr.kv_layout_expected,
            expected_ctx=pr.ctx,
            expected_spec=pr.expected_spec_kind,
            expected_eos=expected_eos_ref[0],
            expected_mode=pr.expected_mode,
            stderr_text=ready_stderr_text,
        )
        rec["m1_fast_banner"], banner_errors = verify_m1_fast_banner(ready_stderr_text, pr.m1_banner_expected)
        ready_errors += banner_errors
        rec["ready_fields"] = ready_fields
        rec["kv_layout"] = ready_fields.get("kv_layout")
        if expected_eos_ref[0] is None and "eos" in ready_fields:
            try:
                expected_eos_ref[0] = int(ready_fields["eos"])
            except ValueError:
                pass
        rec["ready_checks_pass"] = not ready_errors
        if ready_errors:
            raise RuntimeError("@@READY verification failed: " + "; ".join(ready_errors))
        if client.abort_check and client.abort_check():
            raise CampaignFaultAbort("client abort_check tripped right after @@READY")

        # Fresh reset before prefill, capture stderr offset AFTER it.
        client.command("R", "@@OK", timeout=float(args.timeout_s))
        if client.stderr_fh and not client.stderr_fh.closed:
            client.stderr_fh.flush()
        stderr_offset = os.fstat(client.stderr_fh.fileno()).st_size

        fed = _prefill_timed(client, prompt_ids, float(args.timeout_s))
        gen_res = _generate_timed(client, int(pr.gen), float(args.timeout_s))
        # Mandatory R barrier: finish_request() prints DFlash-2 + prof stderr AFTER @@DONE, BEFORE next cmd.
        client.command("R", "@@OK", timeout=float(args.timeout_s))

        with stderr_path.open("rb") as fh:
            fh.seek(stderr_offset)
            raw_chunk = fh.read()
        chunk_text = raw_chunk.decode("utf-8", errors="replace")
        slice_path = Path(log_dir) / f"{tag}.req0.stderr_slice.log"
        slice_path.write_bytes(raw_chunk)
        rec["stderr_slice_file"] = slice_path.name
        rec["vram_gib"] = parse_vram_gib(stderr_path.read_text(encoding="utf-8", errors="replace"))
        local_faults = p0.count_fault_lines(chunk_text)
        rec["local_fault_lines"] = local_faults[:20]

        post_lines = journal_guard.poll_lines(force=True)
        if post_lines is None:
            raise CampaignFaultAbort("journal read failure after request (fail-closed)")
        new_j = list(post_lines[pre_j_count:]) if len(post_lines) >= pre_j_count else list(post_lines)
        total_f, clean_f = p0.combine_fault_total(
            journal_lines=new_j, stderr_lines=local_faults, stdout_lines=client.stdout_fault_lines()
        )
        rec["NEW_FAULTS"] = total_f
        if total_f != 0 or not clean_f:
            rec["error"] = f"non-zero NEW_FAULTS={total_f} after request"
            rec["TOTAL_NEW_GPU_FAULTS"] = total_faults_so_far + max(0, total_f)
            rec.update(assemble_run_metrics(
                prompt_len=pr.P, max_new=pr.gen, token_ids=gen_res["tokens"], eos_tokens=gen_res["eos_tokens"],
                done_ms=gen_res["done_ms"], done_reasons=gen_res["done_reasons"],
                prefill_ms=float(fed["ms"]), df2=None, drafted=pr.drafted, ok=False,
            ))
            return rec, True

        df2_records = parse_df2_records(chunk_text)
        df2 = df2_records[-1] if df2_records else None
        metrics = assemble_run_metrics(
            prompt_len=pr.P, max_new=pr.gen, token_ids=gen_res["tokens"], eos_tokens=gen_res["eos_tokens"],
            done_ms=gen_res["done_ms"], done_reasons=gen_res["done_reasons"],
            prefill_ms=float(fed["ms"]), df2=df2, drafted=pr.drafted, ok=True,
        )
        rec.update(metrics)
        if pr.prof:
            rec["prof_decode"] = parse_prof_decode(chunk_text)
        rec["text_preview"] = _decode_preview(client, rec["token_ids"])

        # Clean leader-only exit via Q in RawServeClient.close() (never os.killpg).
        close_info = client.close()
        client = None
        rec["close_info"] = close_info
        if close_info.get("unreaped"):
            rec["error"] = "unreaped process after close"
            rec["TOTAL_NEW_GPU_FAULTS"] = total_faults_so_far
            return rec, True
        if not close_info.get("clean") or rec["finish_reason"] == "error":
            rec["status"] = "error"
            rec["error"] = rec["error"] or f"close/finish not clean: close={close_info} finish={rec['finish_reason']}"
        elif pr.drafted and rec["output_token_count"] > 1 and df2 is None:
            rec["status"] = "error"
            rec["error"] = "missing DFlash-2 telemetry for drafted run"
        elif pr.prof and (rec.get("prof_decode") or {}).get("dec_attn_ms_per_step") is None:
            rec["status"] = "error"
            rec["error"] = "missing B70_PROF dec_attn telemetry for prof_attn run"
        else:
            rec["status"] = "ok"
        rec["TOTAL_NEW_GPU_FAULTS"] = total_faults_so_far
        return rec, False

    except Exception as exc:  # noqa: BLE001 - classified below with fail-closed journal check
        err_text = f"{type(exc).__name__}: {exc}"
        rec["error"] = err_text
        if client is not None:
            close_info = p0._safe_close_client(client)
            client = None
        else:
            # Constructor failed after closing its own client internally; read its close record if present.
            own_closes = [
                c for c in p0._CLOSE_RECORDS[close_recs_before:]
                if isinstance(c, dict) and c.get("tag") == tag
            ]
            close_info = own_closes[-1] if own_closes else {"rc": None, "unreaped": False, "clean": False, "tag": tag}
        rec["close_info"] = close_info

        stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else ""
        local_faults = p0.count_fault_lines(stderr_text)
        rec["local_fault_lines"] = local_faults[:20]
        if not rec["vram_gib"]:
            rec["vram_gib"] = parse_vram_gib(stderr_text)

        post_lines = journal_guard.poll_lines(force=True)
        journal_failed = post_lines is None
        new_j: list[str] | None = (
            (list(post_lines[pre_j_count:]) if len(post_lines) >= pre_j_count else list(post_lines))
            if post_lines is not None else None
        )
        total_f, clean_f = p0.combine_fault_total(
            journal_lines=new_j, stderr_lines=local_faults, stdout_lines=[]
        )
        rec["NEW_FAULTS"] = total_f
        must_abort = False
        if journal_failed or total_f != 0 or not clean_f or isinstance(exc, (CampaignFaultAbort, p0._CampaignAbortError)):
            must_abort = True
            if journal_failed or total_f < 0:
                rec["NEW_FAULTS"] = -1
            rec["TOTAL_NEW_GPU_FAULTS"] = total_faults_so_far + max(0, rec["NEW_FAULTS"])
            rec["status"] = "error"
            return rec, True

        kind = classify_failure_kind(
            stderr_text=stderr_text, error_text=err_text, close_info=close_info, new_faults=rec["NEW_FAULTS"]
        )
        rec["status"] = kind
        if kind == "vram_limited":
            rec["finish_reason"] = "error"
        unreaped = bool(close_info and close_info.get("unreaped"))
        rec["TOTAL_NEW_GPU_FAULTS"] = total_faults_so_far
        if unreaped:
            rec["error"] = f"{err_text} (unreaped process after cleanup)"
            return rec, True
        return rec, must_abort
    finally:
        if client is not None:
            p0._safe_close_client(client)


# --------------------------------------------------------------------------------------------------
# Campaign driver
# --------------------------------------------------------------------------------------------------
def run_campaign(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    groups_selected = parse_groups(args.groups)
    postfix = is_postfix(groups_selected)
    cfg = MatrixConfig(
        repeats=max(1, int(args.repeats)),
        nodraft_repeats=max(1, int(args.nodraft_repeats)),
        fp16_repeats=max(1, int(args.fp16_repeats)),
        ctx_131k=int(args.ctx_131k),
    )
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    journal_guard = KernelJournalGuard(fault_poll_s=float(args.fault_poll_s))
    binary = b695.resolve_binary(args.binary)
    model = Path(args.model).expanduser()
    draft_path = Path(args.draft).expanduser()

    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "issue": ISSUE_REF,
        "title": "Muse post-fix verification: M1_FAST without SLM_V2, Roles opt-in" if postfix else
                 "Muse Roles SLM V2 (B70_MUSE_GQA16_Q8_SLM_V2=1) vs W2Y SLM (=0) qualification",
        "created_utc": utc_now(),
        "updated_utc": utc_now(),
        "status": "running",
        "overall_ok": False,
        "card": int(args.card),
        "binary": str(binary),
        "model": str(model),
        "draft": str(draft_path),
        "gen": int(args.gen),
        "args": {k: v for k, v in vars(args).items() if k != "self_test"},
        "groups_selected": groups_selected,
        "groups_completed": [],
        "groups": {},
        "TOTAL_NEW_GPU_FAULTS": 0,
        "faults_clean": False,
        "journal_ok": True,
        "journal_cursor_initial": journal_guard.cursor,
        "prompts": {},
        "prompt_tokenization_note": "Exact token IDs built from engine `E <hex>` tokenized unique natural sentences "
                                    "+ fixed closing question; identical token-ID list per P across all arms.",
        "vram_limited_policy": "status=vram_limited only when process exited cleanly on its own with OOM/VRAM refusal "
                               "text and NEW_FAULTS == 0; NEW_FAULTS != 0 always aborts the campaign immediately.",
        "fatal_error": None,
        "unreaped_or_aborted": False,
    }

    if postfix:
        receipt["prefix_receipt"] = prefix_receipt_reference(REPO_ROOT / DEFAULT_OUT_JSON)
        receipt["postfix_binary_banner"] = None

    total_faults = 0
    seq = 0
    expected_eos_ref: list[int | None] = [None]

    def persist() -> None:
        receipt["updated_utc"] = utc_now()
        receipt["TOTAL_NEW_GPU_FAULTS"] = total_faults
        receipt["journal_ok"] = journal_guard._cached_err is None
        receipt["faults_clean"] = (total_faults == 0 and journal_guard._cached_err is None)
        receipt["decision_summary"] = build_decision_summary(receipt)
        write_outputs(receipt, out_json, out_md)

    # Build prompts on a dedicated tokenizer/serve session? Use a short-lived --serve with smallest ctx to tokenize
    # all four P prompts up front via `E` (tokenizer only, zero decode steps), then close cleanly before benchmark runs.
    prompt_map: dict[int, list[int]] = {}
    max_p = max(P_LENGTHS)
    tok_client: Any = None
    tok_tag = "w682_tokenizer_init"
    try:
        journal_guard.assert_clean_before_run()
        tok_client = b695.MuseServeClient(
            binary, model, card=int(args.card), ctx=32768, kv="q8_0", mode="speed",
            draft=None, spec=None, out_dir=log_dir, tag=tok_tag,
            env=build_muse_env({
                "B70_MUSE_HYBRID_KV": "1", "B70_MUSE_GQA16_Q8_SLM": "1", "B70_MUSE_GQA16_Q8_SLM_V2": "0" if postfix else "1",
                "B70_MUSE_GQA16_Q8_SLM_TWG": "1", "B70_MUSE_GQA16_Q8_S8_V2": "1", "B70_MUSE_Q8_KV_S8_DPAS": "1",
                "B70_MUSE_HOST_EMBED": "1", "B70_MUSE_FAST_LOAD": "1", "B70_PROF": "0",
            }),
            startup_timeout_s=float(args.load_timeout_s),
            extra_abort_check=journal_guard.abort_reasons,
        )
        if tok_client.stderr_fh and not tok_client.stderr_fh.closed:
            tok_client.stderr_fh.flush()
        tok_stderr_path = Path(log_dir) / f"{tok_tag}.stderr.log"
        tok_stderr_text = tok_stderr_path.read_text(encoding="utf-8", errors="replace") if tok_stderr_path.is_file() else ""
        ready_fields, ready_errors = verify_ready_fields(
            tok_client.ready_line, expected_kv="q8_0", expected_kv_layout=KV_LAYOUT_Q8_HYBRID,
            expected_ctx=32768, expected_spec="none", expected_mode="speed",
            stderr_text=tok_stderr_text,
        )
        if postfix:
            # On a binary from before the fix the unset SLM_V2 means 1: both arms of postfix_drafted would run Roles and agree.
            # SLM_V2=0 with M1_FAST unset tells the two apart: only the fixed one has M1_FAST on.
            receipt["postfix_binary_banner"], banner_errors = verify_m1_fast_banner(tok_stderr_text, "on")
            ready_errors += [f"{e} with SLM_V2=0: this binary does not have the #682 fix" for e in banner_errors]
        if ready_errors:
            raise RuntimeError("tokenizer bootstrap @@READY mismatch: " + "; ".join(ready_errors))
        expected_eos_ref[0] = int(ready_fields["eos"])
        pb = PromptBuilder(tok_client.encode)
        for p_len in P_LENGTHS:
            built = pb.build(p_len)
            prompt_map[p_len] = built["prompt_ids"]
            receipt["prompts"][str(p_len)] = {
                "prompt_len": built["prompt_len"],
                "prompt_sha256": built["prompt_sha256"],
                "closing_token_count": built["closing_token_count"],
                "closing_ids_sha256": built["closing_ids_sha256"],
                "unique_sentences_tokenized": built["unique_sentences_tokenized"],
            }
        close_info = tok_client.close()
        tok_client = None
        receipt["tokenizer_bootstrap_close"] = close_info
        if close_info.get("unreaped"):
            raise CampaignFaultAbort("tokenizer bootstrap process unreaped")
        journal_guard.assert_clean_before_run()
        persist()
    except Exception as exc:  # noqa: BLE001
        if tok_client is not None:
            p0._safe_close_client(tok_client)
            tok_client = None
        jlines = journal_guard.poll_lines(force=True)
        j_faults = len(jlines) if jlines is not None else -1
        if j_faults != 0:
            total_faults += max(0, j_faults)
            receipt["journal_ok"] = jlines is not None
        receipt["status"] = "aborted"
        receipt["overall_ok"] = False
        receipt["fatal_error"] = f"prompt tokenization / bootstrap failed: {type(exc).__name__}: {exc}"
        persist()
        return 2, receipt

    campaign_aborted = False
    exit_code = 0
    try:
        for gname in groups_selected:
            planned = plan_group_runs(gname, cfg, gen=int(args.gen))
            grows: list[dict[str, Any]] = []
            receipt["groups"][gname] = {"runs": grows, "cells": [], "pass": True, "errors": []}
            for pr in planned:
                seq += 1
                pids = prompt_map[pr.P]
                rec, must_abort = execute_planned_run(
                    pr, seq=seq, args=args, binary=binary, model=model, draft_path=draft_path,
                    prompt_ids=pids, journal_guard=journal_guard, log_dir=log_dir,
                    expected_eos_ref=expected_eos_ref, total_faults_so_far=total_faults,
                )
                if rec.get("NEW_FAULTS", 0) and rec["NEW_FAULTS"] > 0:
                    total_faults += int(rec["NEW_FAULTS"])
                rec["TOTAL_NEW_GPU_FAULTS"] = total_faults
                grows.append(rec)
                print(
                    f"[#682] {pr.group} {pr.cell_id} {pr.arm_label} sched={pr.sched_pos} "
                    f"status={rec['status']} wall_ms/step={rec.get('wall_ms_per_step')} "
                    f"NEW_FAULTS={rec.get('NEW_FAULTS')} total_faults={total_faults}",
                    flush=True,
                )
                # Persist partial progress on EVERY run too (group-level incremental is a superset guarantee).
                receipt["groups"][gname] = aggregate_group(gname, grows)
                persist()
                if must_abort or int(rec.get("NEW_FAULTS", 0)) != 0:
                    campaign_aborted = True
                    receipt["unreaped_or_aborted"] = bool((rec.get("close_info") or {}).get("unreaped")) or rec.get("NEW_FAULTS") != 0
                    receipt["fatal_error"] = (
                        f"Immediate campaign abort at {pr.cell_id}/{pr.arm_label}: "
                        f"NEW_FAULTS={rec.get('NEW_FAULTS')}, error={rec.get('error', '')[:300]}"
                    )
                    break
            agg = aggregate_group(gname, grows)
            if gname == "lossless_fp16_sanity" and agg["cells"]:
                agg["lossless_exact_match"] = agg["cells"][0]["cross_arm_bit_identical"]
            receipt["groups"][gname] = agg
            if not campaign_aborted:
                receipt["groups_completed"].append(gname)
            persist()
            if campaign_aborted:
                break

        if campaign_aborted:
            receipt["status"] = "aborted"
            receipt["overall_ok"] = False
            exit_code = 2
        else:
            # Final post-campaign journal check against the ORIGINAL cursor (never re-baselined).
            jlines = journal_guard.poll_lines(force=True)
            if jlines is None:
                receipt["journal_ok"] = False
                receipt["fatal_error"] = "final journalctl read failed (fail-closed)"
                receipt["status"] = "aborted"
                receipt["overall_ok"] = False
                exit_code = 2
            elif jlines:
                # Fault lines already counted per run would match here; recompute exact campaign journal fault count.
                total_faults = max(total_faults, len(jlines))
                receipt["TOTAL_NEW_GPU_FAULTS"] = total_faults
                receipt["fatal_error"] = f"{len(jlines)} journal GPU fault line(s) present at final check"
                receipt["status"] = "aborted"
                receipt["overall_ok"] = False
                exit_code = 2
            else:
                all_pass = all(bool(g.get("pass")) for g in receipt["groups"].values())
                receipt["status"] = "complete" if all_pass else "complete_with_gate_failures"
                receipt["overall_ok"] = bool(all_pass and total_faults == 0)
                exit_code = 0 if receipt["overall_ok"] else 1
        persist()
    except CampaignFaultAbort as exc:
        receipt["status"] = "aborted"
        receipt["overall_ok"] = False
        receipt["fatal_error"] = f"CampaignFaultAbort: {exc}"
        persist()
        exit_code = 2
    return exit_code, receipt


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------
def default_model_path() -> str:
    return str(Path.home() / DEFAULT_MODEL_REL)


def default_draft_path() -> str:
    return str(Path.home() / DEFAULT_DRAFT_REL)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--binary", default=DEFAULT_BINARY, help="Path to existing b70_engine binary")
    ap.add_argument("--model", default=default_model_path(), help="Target GGUF path (defaults to Path.home() relative)")
    ap.add_argument("--draft", default=default_draft_path(), help="DFlash-2 draft GGUF path (Path.home() relative default)")
    ap.add_argument("--card", type=int, default=0, help="Single GPU card index (default 0)")
    ap.add_argument("--gen", type=int, default=64, help="Max new tokens per G2 request (default 64)")
    ap.add_argument("--repeats", type=int, default=2, help="Repeats per SLM_V2 arm in draft_q8_abba (default 2 -> ABBA [0,1,1,0])")
    ap.add_argument("--nodraft-repeats", type=int, default=2, help="Paired repeats per arm in nodraft_q8 (default 2)")
    ap.add_argument("--fp16-repeats", type=int, default=1, help="Repeats per arm in fp16_ref (default 1)")
    ap.add_argument("--ctx-131k", type=int, default=147456,
                    help="Context size for P=131072 cells (default 147456; pass 262144 to probe 262144)")
    ap.add_argument("--groups", default="all",
                    help="Comma-separated choices from draft_q8_abba,nodraft_q8,fp16_ref,lossless_fp16_sanity,prof_attn or all (these five); "
                         "or from postfix_m1,postfix_drafted,postfix_lossless")
    ap.add_argument("--postfix", action="store_true",
                    help="Verify a binary with the #682 fix: all postfix_* groups, or those of --groups")
    ap.add_argument("--out-json", default=None, help=f"Default {DEFAULT_OUT_JSON}, post-fix {POSTFIX_OUT_JSON}")
    ap.add_argument("--out-md", default=None, help=f"Default {DEFAULT_OUT_MD}, post-fix {POSTFIX_OUT_MD}")
    ap.add_argument("--log-dir", default=DEFAULT_LOG_DIR)
    ap.add_argument("--timeout-s", type=float, default=900.0, help="Per-request wire timeout seconds (default 900)")
    ap.add_argument("--fault-poll-s", type=float, default=15.0, help="journalctl poll cadence seconds during runs (default 15)")
    ap.add_argument("--load-timeout-s", type=float, default=180.0, help="Model load / @@READY timeout seconds (default 180)")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only offline self-test and exit")
    return ap


def resolve_campaign_args(args: argparse.Namespace) -> None:
    """Settle --groups, the output paths and the log directory. ValueError on a contradiction or a receipt to protect."""
    if args.postfix and args.groups == "all":
        args.groups = ",".join(POSTFIX_GROUP_CHOICES)
    postfix = is_postfix(parse_groups(args.groups))
    if args.postfix and not postfix:
        raise ValueError(f"--postfix takes only the groups {', '.join(POSTFIX_GROUP_CHOICES)}")
    args.out_json = args.out_json or (POSTFIX_OUT_JSON if postfix else DEFAULT_OUT_JSON)
    args.out_md = args.out_md or (POSTFIX_OUT_MD if postfix else DEFAULT_OUT_MD)
    if postfix:
        if args.log_dir == DEFAULT_LOG_DIR:
            args.log_dir = POSTFIX_LOG_DIR
        errors = postfix_output_errors(Path(args.out_json), Path(args.out_md))
        if errors:
            raise ValueError("post-fix output refused: " + "; ".join(errors))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()
    try:
        resolve_campaign_args(args)
    except ValueError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
    if int(args.card) < 0 or int(args.gen) < 1 or int(args.ctx_131k) <= 131072:
        raise SystemExit("ERROR: require --card >= 0, --gen >= 1 and --ctx-131k > 131072")
    rc, _ = run_campaign(args)
    return rc


# --------------------------------------------------------------------------------------------------
# CPU-only offline --self-test (zero GPU, zero subprocess, zero journalctl, zero model files)
# --------------------------------------------------------------------------------------------------
def _fake_encode(text: str) -> list[int]:
    """Deterministic pure-Python pseudo-BPE over whitespace/punctuation chunks (CPU-only)."""
    out: list[int] = []
    for tok in re.findall(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]", text):
        h = 0
        for ch in tok.encode("utf-8"):
            h = (h * 131 + ch + 17) % 60000
        out.append(100 + h)
    return out


def _synthetic_ok_run(pr: PlannedRun, wall_ms: float, tokens: Sequence[int]) -> dict[str, Any]:
    rec = _base_run_record(pr, f"mock_{pr.sched_pos}", pr.env_overrides())
    rec.update({
        "status": "ok",
        "prefill_ms": 5000.0,
        "prefill_tok_s": round(pr.P * 1000.0 / 5000.0, 4),
        "decode_ms": wall_ms * 16.0,
        "decode_tok_s": round(len(tokens) / (wall_ms * 16.0) * 1000.0, 4),
        "steps": 16,
        "wall_ms_per_step": wall_ms,
        "guessed_tokens": 180 if pr.drafted else 0,
        "accepted_tokens": 48 if pr.drafted else 0,
        "accept_rate": (48.0 / 180.0) if pr.drafted else None,
        "mean_tokens_per_step": round(len(tokens) / 16.0, 6),
        "output_token_count": len(tokens),
        "finish_reason": "length",
        "token_ids": list(tokens),
        "tokens_sha256": p0.sha_ids(tokens),
        "text_preview": "Synthetic engineering answer preview.",
        "vram_gib": 28.5,
        "kv_layout": pr.kv_layout_expected,
        "load_s": 12.3,
        "ready_line": (
            f"@@READY arch=muse-glimmer ctx={pr.ctx} kv={pr.kv} kv_layout={pr.kv_layout_expected} "
            f"eos=200001 spec={pr.expected_spec_kind} mode={pr.mode}"
        ),
        "ready_fields": parse_ready_fields(
            f"@@READY arch=muse-glimmer ctx={pr.ctx} kv={pr.kv} kv_layout={pr.kv_layout_expected} "
            f"eos=200001 spec={pr.expected_spec_kind} mode={pr.mode}"
        ),
        "ready_checks_pass": True,
        "prof_decode": (
            {"present": True, "blocks": 1, "steps_total": 16, "tokens_total": 32,
             "prof_wall_ms_per_step": wall_ms + 2.0, "prof_gpu_busy_ms_per_step": wall_ms - 4.0,
             "dec_attn_ms_per_step": 1.234 + pr.slm_v2 * 0.05, "attention_bucket_label": "attention"}
            if pr.prof else None
        ),
    })
    return rec


def self_test() -> int:
    checks = 0
    failures: list[str] = []

    def check(cond: bool, label: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            failures.append(label)

    # 1. Header constants and exact split-count formulas.
    check(K_GQA16_ROW_SPLIT_FLOATS == 130, "kGqa16RowSplitFloats == 130")
    check(K_GQA_SPLITK_MAX_SPLITS == 32 and K_GQA_SPLITK_ROW_CAP_FLOATS == 2097152, "splitK max=32 cap=2097152")
    check(gqa16_max_splits(1, 32) == 32, "max_splits M=1 -> 32")
    check(gqa16_max_splits(16, 32) == 31, "max_splits M=16 -> 31 (2097152//66560=31)")
    check(gqa16_max_splits(32, 32) == 15, "max_splits M=32 -> 15 (2097152//133120=15)")
    check(gqa16_m1_auto_splits(1) == 1, "m1_auto_splits(1) == 1 static_assert")
    check(gqa16_m1_auto_splits(2048) == 16, "m1_auto_splits(2048) == 16 static_assert")
    check(gqa16_m1_auto_splits(65536) == 64, "m1_auto_splits(65536) == 64 static_assert")
    check(gqa16_m1_auto_splits(131072) == 128, "m1_auto_splits(131072) == 128 static_assert")
    check(gqa16_m1_auto_splits(262144) == 128, "m1_auto_splits(262144) == 128 static_assert")
    check(gqa16_m1_auto_splits(1 << 20) == 128, "m1_auto_splits(1<<20) == 128 static_assert")
    check(roles_fit_splits(32, 31) == 8 and roles_fit_splits(16, 31) == 16, "roles fit caps: M>16 -> 8 else 16")
    check(gqa16_xmx_splits(16, 1) == 1, "xmx_splits never exceeds tiles (tiles=1 -> 1)")

    expected_m1 = {
        16384: (32, 16, 64),
        32768: (32, 16, 64),
        65536: (32, 16, 64),
        131072: (32, 16, 128),
    }
    for p_len, (w_s, r_s, f_s) in expected_m1.items():
        w = compute_active_splits("q8_0", 1, p_len, 0, 0, False)
        r = compute_active_splits("q8_0", 1, p_len, 1, 0, False)
        f = compute_active_splits("q8_0", 1, p_len, 1, 1, False)
        check(w["active_splits"] == w_s and "Slm" in w["active_kernel"], f"W2Y M=1 P={p_len} splits={w_s}")
        check(r["active_splits"] == r_s and r["active_kernel"] == "EsimdGqa16SplitKQ8Roles",
              f"Roles M=1 no-m1fast P={p_len} splits={r_s}")
        check(f["active_splits"] == f_s and f["active_kernel"] == "EsimdGqa16M1S8Kernel",
              f"M1_FAST P={p_len} splits={f_s}")
    for m_rows, expected_role_cap in ((16, 16), (32, 8)):
        for p_len in P_LENGTHS:
            w = compute_active_splits("q8_0", m_rows, p_len, 0, 1, wide=(m_rows == 32))
            r = compute_active_splits("q8_0", m_rows, p_len, 1, 1, wide=(m_rows == 32))
            check(w["active_splits"] == w["auto_splits"], f"W2Y no fit cap M={m_rows} P={p_len}")
            check(r["active_splits"] == min(w["auto_splits"], expected_role_cap),
                  f"Roles fit cap M={m_rows} P={p_len} -> {r['active_splits']}")
    check(compute_active_splits("f16", 16, 16384, 0, 0, False)["active_splits"]
          == compute_active_splits("f16", 16, 16384, 1, 1, False)["active_splits"],
          "f16 active splits independent of SLM_V2")

    # 2. Prompt builder determinism & exact token lengths (pure fake encode, zero files).
    pb1 = PromptBuilder(_fake_encode)
    pb2 = PromptBuilder(_fake_encode)
    built_a = {p: pb1.build(p) for p in P_LENGTHS}
    built_b = {p: pb2.build(p) for p in reversed(P_LENGTHS)}
    for p_len in P_LENGTHS:
        check(len(built_a[p_len]["prompt_ids"]) == p_len, f"prompt exact length P={p_len}")
        check(built_a[p_len]["prompt_ids"] == built_b[p_len]["prompt_ids"],
              f"prompt deterministic regardless of build order P={p_len}")
        check(built_a[p_len]["prompt_ids"][-built_a[p_len]["closing_token_count"]:]
              == _fake_encode(CLOSING_QUESTION), f"closing question tokens at tail P={p_len}")
        check(len(set(built_a[p_len]["prompt_ids"])) > 500, f"prompt token variety non-degenerate P={p_len}")
    check(len(built_a[16384]["prompt_sha256"]) == 64, "prompt sha256 is 64 hex chars")
    one_shot = build_prompt_token_ids(_fake_encode, 16384)
    check(one_shot == built_a[16384]["prompt_ids"], "build_prompt_token_ids matches PromptBuilder")

    # 3. DFlash-2 parser, finish_reason, wall_ms_per_step and run metric assembly.
    df = parse_df2_line("[Muse] DFlash-2 steps=12 guessed=90 kept=55 prefix=8 bypass=1/2/3")
    check(df == {"steps": 12, "guessed": 90, "kept": 55}, "parse_df2_line extracts steps/guessed/kept")
    check(parse_df2_line("[b70_engine] Loaded model") is None, "parse_df2_line ignores non-DF2 lines")
    recs = parse_df2_records("noise\n[Muse] DFlash-2 steps=3 guessed=20 kept=11 prefix=3\n[Muse] DFlash-2 steps=9 guessed=70 kept=44 prefix=5\n")
    check(len(recs) == 2 and recs[-1]["steps"] == 9 and recs[-1]["kept"] == 44, "parse_df2_records order")
    check(finish_reason_for(max_new=64, output_token_count=40, eos_count=1, done_reasons=[], ok=True) == "eos",
          "finish_reason eos on @@EOS")
    check(finish_reason_for(max_new=64, output_token_count=64, eos_count=0, done_reasons=[], ok=True) == "length",
          "finish_reason length on max_new")
    check(finish_reason_for(max_new=64, output_token_count=30, eos_count=0, done_reasons=["reason=context"], ok=True) == "length",
          "finish_reason length on reason=context")
    check(finish_reason_for(max_new=64, output_token_count=10, eos_count=0, done_reasons=[], ok=False) == "error",
          "finish_reason error on failure")
    check(abs((compute_wall_ms_per_step(320.0, 16) or 0.0) - 20.0) < 1e-9, "wall_ms_per_step = decode_ms/steps")
    check(compute_wall_ms_per_step(None, 10) is None and compute_wall_ms_per_step(10.0, 0) is None,
          "wall_ms_per_step None guards")
    m_ok = assemble_run_metrics(
        prompt_len=16384, max_new=64, token_ids=list(range(64)), eos_tokens=[], done_ms=640.0,
        done_reasons=[], prefill_ms=8000.0, df2={"steps": 20, "guessed": 200, "kept": 44}, drafted=True, ok=True,
    )
    check(m_ok["steps"] == 20 and m_ok["wall_ms_per_step"] == 32.0 and abs(m_ok["accept_rate"] - 44 / 200) < 1e-12,
          "drafted metrics use df2_steps and kept/guessed")
    check(m_ok["mean_tokens_per_step"] == round(63 / 20, 6) and len(m_ok["tokens_sha256"]) == 64,
          "mean_tokens_per_step (decoded=n_out-1) and 64-char tokens_sha256")
    m_nd = assemble_run_metrics(
        prompt_len=16384, max_new=64, token_ids=list(range(64)), eos_tokens=[], done_ms=640.0,
        done_reasons=[], prefill_ms=8000.0, df2=None, drafted=False, ok=True,
    )
    check(m_nd["steps"] == 63 and m_nd["accept_rate"] is None and m_nd["guessed_tokens"] == 0,
          "no-draft fallback steps=max(1, n-1) and accept_rate None")

    # 4. vram_limited classification vs NEW_FAULTS != 0 abort.
    oom_err = "[b70_engine] FATAL: VRAM reserve limit exceeded on card 0 (requested +512 MiB; in_use=31800 MiB, limit=32256 MiB)"
    ci_clean_exit = {"rc": 1, "unreaped": False, "clean": True, "sigterm_sent": False, "sigkill_sent": False}
    check(classify_failure_kind(stderr_text=oom_err, error_text="EOFError", close_info=ci_clean_exit, new_faults=0) == "vram_limited",
          "clean OOM refusal with NEW_FAULTS=0 -> vram_limited")
    check(classify_failure_kind(stderr_text=oom_err, error_text="EOFError", close_info=ci_clean_exit, new_faults=3) != "vram_limited",
          "OOM stderr with NEW_FAULTS!=0 is NOT vram_limited")
    check(classify_failure_kind(stderr_text=oom_err, error_text="EOFError", close_info=ci_clean_exit, new_faults=-1) != "vram_limited",
          "journal read failure NEW_FAULTS=-1 is NOT vram_limited")
    check(classify_failure_kind(stderr_text=oom_err, error_text="killed", close_info={"rc": -9, "unreaped": False}, new_faults=0) == "error",
          "signal-killed process not classified vram_limited")
    check(classify_failure_kind(stderr_text="some other parse error", error_text="RuntimeError", close_info=ci_clean_exit, new_faults=0) == "error",
          "non-OOM clean exit error not classified vram_limited")
    check(is_oom_vram_text("sycl::malloc_device OOM on card 0") and not is_oom_vram_text("CUDA_ERROR"), "OOM regex scope")

    # Fake journal guard to verify fail-closed guard behavior without journalctl.
    class _FakeJournal:
        cursor = "FAKE-CURSOR"

        def __init__(self, lines: list[str] | None):
            self.lines = lines

        def since_cursor(self) -> list[str] | None:
            return self.lines

    jg_clean = KernelJournalGuard(fault_poll_s=15.0, journal=_FakeJournal([]))
    check(jg_clean.abort_reasons() == [] and jg_clean.cursor == "FAKE-CURSOR", "clean fake journal guard no abort")
    jg_bad = KernelJournalGuard(fault_poll_s=15.0, journal=_FakeJournal([" Fault response: engine reset"]))
    check(len(jg_bad.abort_reasons()) > 0, "journal GPU fault line triggers abort reasons")
    jg_none = KernelJournalGuard(fault_poll_s=15.0, journal=_FakeJournal(None))
    check(len(jg_none.abort_reasons()) > 0, "journal None read fails closed")

    # 5. Serve command & env construction and exact @@READY verification.
    cmd_d = build_serve_cmd(Path("/x/b70_engine"), Path("/m.gguf"), card=0, ctx=32768, kv="q8_0",
                            mode="speed", draft=Path("/d.gguf"), spec=15)
    check("--draft" in cmd_d and cmd_d[cmd_d.index("--spec") + 1] == "15" and "--mtp" not in cmd_d,
          "drafted serve cmd has --draft/--spec 15 and omits --mtp")
    cmd_nd = build_serve_cmd(Path("/x/b70_engine"), Path("/m.gguf"), card=0, ctx=32768, kv="q8_0",
                             mode="speed", draft=None, spec=None)
    check("--draft" not in cmd_nd and "--spec" not in cmd_nd and cmd_nd[cmd_nd.index("--mtp") + 1] == "0"
          and cmd_nd[-1] == "--serve", "no-draft serve cmd uses --mtp 0 and no --draft/--spec")
    check(build_muse_env({"B70_MUSE_GQA16_Q8_SLM_V2": "1"}).get("B70_MUSE_HYBRID_KV") is None,
          "fp16/m1 clean env omits B70_MUSE_HYBRID_KV unless overridden")
    good_ready = ("@@READY arch=muse-glimmer ctx=32768 kv=q8_0 kv_layout=hybrid(39f16+13q8) vocab=262144 "
                  "eos=200001 spec=dflash2 mode=speed")
    rf, errs = verify_ready_fields(good_ready, expected_kv="q8_0", expected_kv_layout=KV_LAYOUT_Q8_HYBRID,
                                   expected_ctx=32768, expected_spec="dflash2", expected_eos=200001, expected_mode="speed")
    check(not errs and rf["kv_layout"] == KV_LAYOUT_Q8_HYBRID, "valid @@READY passes exact field checks")
    _, errs_bad = verify_ready_fields(good_ready.replace("ctx=32768", "ctx=65536"),
                                      expected_kv="q8_0", expected_kv_layout=KV_LAYOUT_Q8_HYBRID,
                                      expected_ctx=32768, expected_spec="dflash2", expected_eos=200001)
    check(any("ctx" in e for e in errs_bad), "wrong @@READY ctx rejected")
    _, errs_spec = verify_ready_fields(good_ready.replace("spec=dflash2", "spec=none"),
                                       expected_kv="q8_0", expected_kv_layout=KV_LAYOUT_Q8_HYBRID,
                                       expected_ctx=32768, expected_spec="dflash2")
    check(len(errs_spec) > 0, "wrong @@READY spec rejected")

    # 6. ABBA order, group parsing and matrix plans.
    check(abba_sequence(2) == [0, 1, 1, 0], "ABBA repeats=2 -> [0,1,1,0]")
    s3 = abba_sequence(3)
    check(len(s3) == 6 and s3.count(0) == 3 and s3.count(1) == 3, "ABBA repeats=3 balanced 3/3")
    check(parse_groups("all") == list(GROUP_CHOICES), "parse_groups all canonical order")
    check(parse_groups("prof_attn,nodraft_q8,nodraft_q8") == ["nodraft_q8", "prof_attn"], "parse_groups dedup canonical")
    try:
        parse_groups("bogus_group")
        check(False, "parse_groups should reject unknown group")
    except ValueError:
        check(True, "parse_groups rejects unknown group")

    mcfg = MatrixConfig(repeats=2, nodraft_repeats=2, fp16_repeats=1, ctx_131k=147456)
    p_draft = plan_group_runs("draft_q8_abba", mcfg, gen=64)
    check(len(p_draft) == 8 * 4 and sum(1 for x in p_draft if x.slm_v2 == 0) == 16,
          "draft_q8_abba 8 cells x ABBA 4 runs = 32")
    check(all(x.ctx == 147456 for x in p_draft if x.P == 131072) and all(x.spec == 15 for x in p_draft),
          "draft_q8_abba ctx=147456 at P=131072 and spec=15")
    check(sum(1 for x in p_draft if x.wide and x.M == 32) == 16 and sum(1 for x in p_draft if not x.wide and x.M == 16) == 16,
          "draft_q8_abba wide M=32 and narrow M=16 nominal rows")
    p_nd = plan_group_runs("nodraft_q8", mcfg, gen=64)
    check(len(p_nd) == 4 * 3 * 2 and all(not x.drafted and x.spec is None and x.m1_fast in (0, 1) for x in p_nd),
          "nodraft_q8 3 arms x 2 repeats x 4 lengths, no draft")
    p_fp = plan_group_runs("fp16_ref", mcfg, gen=64)
    check(all(x.kv == "f16" and not x.hybrid_kv and "B70_MUSE_HYBRID_KV" not in x.env_overrides() for x in p_fp),
          "fp16_ref kv=f16 and NO B70_MUSE_HYBRID_KV in env")
    p_ls = plan_group_runs("lossless_fp16_sanity", mcfg, gen=64)
    check(len(p_ls) == 2 and all(x.mode == "lossless" and x.P == 16384 for x in p_ls), "lossless_fp16_sanity shape")
    p_pr = plan_group_runs("prof_attn", mcfg, gen=64)
    check(len(p_pr) == 4 and all(x.prof and x.kv == "q8_0" and x.drafted for x in p_pr)
          and {x.P for x in p_pr} == {32768, 131072}, "prof_attn P=32768 wide & P=131072 narrow B70_PROF=1")

    # 7. aggregate_group parity, repeatability, M1_FAST isolation and vram_limited non-fatal behavior.
    t0 = list(range(64))
    t1 = list(range(100, 164))
    cell_nd_runs: list[dict[str, Any]] = []
    for pr in p_nd:
        if pr.cell_id != "nodraft_q8_P16384_m1":
            continue
        w = 50.0 if pr.arm_label == "w2y_m1" else (42.0 if pr.arm_label == "roles_m1_nom1fast" else 30.0)
        # Use identical tokens for all runs so exact-repeat properties are clean here.
        cell_nd_runs.append(_synthetic_ok_run(pr, w, t0))
    agg_nd = aggregate_group("nodraft_q8", cell_nd_runs)
    check(agg_nd["pass"] and agg_nd["cells"][0]["cross_arm_bit_identical"] is True,
          "nodraft synthetic aggregation pass & parity")
    check(agg_nd["cells"][0]["arms"][2]["active_splits"] == 64
          and agg_nd["cells"][0]["arms"][1]["active_splits"] == 16
          and agg_nd["cells"][0]["arms"][0]["active_splits"] == 32,
          "nodraft 3-arm active splits 32 / 16 / 64 at 16K")

    # FP16 exact-match gate catches mismatch; vram_limited rows pass without error.
    fp_cell_planned = [pr for pr in plan_group_runs("fp16_ref", mcfg) if pr.cell_id == "fp16_ref_draft_P131072_narrow"]
    vl_runs = []
    for pr in fp_cell_planned:
        r = _base_run_record(pr, f"vl_{pr.sched_pos}", pr.env_overrides())
        r["status"] = "vram_limited"
        r["NEW_FAULTS"] = 0
        vl_runs.append(r)
    agg_fp_vl = aggregate_group("fp16_ref", vl_runs)
    check(agg_fp_vl["pass"] and agg_fp_vl["vram_limited_present"], "vram_limited fp16 cell does not fail group")

    fp_nd_planned = [pr for pr in plan_group_runs("fp16_ref", mcfg) if pr.cell_id == "fp16_ref_nodraft_P16384"]
    good_fp = [_synthetic_ok_run(pr, 40.0, t0) for pr in fp_nd_planned]
    check(aggregate_group("fp16_ref", good_fp)["pass"], "fp16_ref matching token IDs pass")
    bad_fp = [_synthetic_ok_run(fp_nd_planned[0], 40.0, t0), _synthetic_ok_run(fp_nd_planned[1], 41.0, t1)]
    check(not aggregate_group("fp16_ref", bad_fp)["pass"], "fp16_ref token mismatch fails exact parity gate")
    ls_planned = plan_group_runs("lossless_fp16_sanity", mcfg)
    bad_ls = [_synthetic_ok_run(ls_planned[0], 40.0, t0), _synthetic_ok_run(ls_planned[1], 41.0, t1)]
    check(not aggregate_group("lossless_fp16_sanity", bad_ls)["pass"],
          "lossless_fp16_sanity token mismatch fails gate")

    # prof_attn parser extracts dec_attn and separates prof wall.
    prof_text = (
        "\n[B70_PROF:muse_decode] steps=16 tokens=32 (2.00 tok/step) | wall=41.500 ms/step (20.750 ms/tok) | "
        "gpu_span=38.000 ms/step | gpu_busy=30.000 ms/step (78.9% of span) | span-busy=8.000 ms/step (tp_sync=0.000 + idle_gaps=8.000) | "
        "host_outside_gpu=3.500 ms/step | launches=100.0/step\n"
        "[B70_PROF:muse_decode] bucket                    ms/step     ms/tok   %wall lnch/stp   us/lnch      GB/s\n"
        "[B70_PROF:muse_decode] attention                   2.345     1.173   5.65%     52.0    45.10     800.0\n"
        "[B70_PROF:muse_decode] qkv_gate                    4.100     2.050   9.88%     16.0   256.25    1200.0\n"
    )
    pd = parse_prof_decode(prof_text)
    check(pd["present"] and pd["dec_attn_ms_per_step"] == 2.345 and pd["prof_wall_ms_per_step"] == 41.5
          and pd["steps_total"] == 16 and pd["attention_bucket_label"] == "attention", "parse_prof_decode dec_attn & wall")

    # 8. _sanitize_home_paths on BOTH JSON and MD, allow_nan=False strictness, incremental write pattern.
    clean_s = _sanitize_home_paths({"a": "/home/steve/x.json", "b": ["/home/alice/y"], "c": Path("/home/bob/z")})
    check(clean_s == {"a": "$HOME/x.json", "b": ["$HOME/y"], "c": "$HOME/z"}, "_sanitize_home_paths recursive")

    # Build a full mocked receipt across ALL groups for render_md + write_outputs verification.
    groups_mock: dict[str, Any] = {}
    for gname in GROUP_CHOICES:
        grows_m: list[dict[str, Any]] = []
        for pr in plan_group_runs(gname, mcfg):
            base_w = {0: 60.0, 1: 52.0}[pr.slm_v2] + (pr.P / 65536.0) * 5.0
            if gname == "nodraft_q8":
                base_w = {"w2y_m1": 50.0, "roles_m1_nom1fast": 44.0, "roles_m1_fast": 31.0}[pr.arm_label]
            # Make SLM_V2=0 and SLM_V2=1 share tokens for fp16/lossless exact gates.
            toks = t0
            grows_m.append(_synthetic_ok_run(pr, base_w, toks))
        agg = aggregate_group(gname, grows_m)
        if gname == "lossless_fp16_sanity":
            agg["lossless_exact_match"] = agg["cells"][0]["cross_arm_bit_identical"]
        groups_mock[gname] = agg

    receipt_mock: dict[str, Any] = {
        "schema": SCHEMA, "issue": ISSUE_REF, "created_utc": "2026-12-30T00:00:00+00:00",
        "updated_utc": "2026-12-30T00:01:00+00:00", "status": "complete", "overall_ok": True,
        "card": 0, "binary": "/home/steve/b70-optimization-lab/arcane/build/b70_engine",
        "model": default_model_path(), "draft": default_draft_path(), "gen": 64,
        "groups_selected": list(GROUP_CHOICES), "groups_completed": list(GROUP_CHOICES),
        "groups": groups_mock, "TOTAL_NEW_GPU_FAULTS": 0, "faults_clean": True, "journal_ok": True,
        "fatal_error": None,
        "model_alias_check": default_model_path(),
    }
    receipt_mock["decision_summary"] = build_decision_summary(receipt_mock)
    md_raw = render_md(receipt_mock)
    check("#682" in md_raw and "`TOTAL_NEW_GPU_FAULTS`" in md_raw and "0" in md_raw, "render_md headline & faults")
    check("M1_FAST" in md_raw and "pure Roles" in md_raw and "INSTRUMENTED" in md_raw,
          "render_md includes M1_FAST isolation and instrumented labels")
    check("equivalent-work" in md_raw and "decision_summary" in md_raw and "wide" in md_raw,
          "render_md trajectory and decision_summary present")
    check("/home/steve" not in _sanitize_home_paths(md_raw), "render_md sanitized removes /home/<user>")

    with tempfile.TemporaryDirectory(prefix="muse682_selftest_") as td:
        oj = Path(td) / "out.json"
        om = Path(td) / "out.md"
        write_outputs(receipt_mock, oj, om)
        jtxt = oj.read_text(encoding="utf-8")
        mtxt = om.read_text(encoding="utf-8")
        check("/home/" not in jtxt and "/home/" not in mtxt and "$HOME" in jtxt and "$HOME" in mtxt,
              "write_outputs sanitizes BOTH JSON and MD ($HOME present)")
        loaded = json.loads(jtxt)
        check(loaded["overall_ok"] is True and loaded["TOTAL_NEW_GPU_FAULTS"] == 0
              and len(loaded["decision_summary"]["draft_q8_abba_equivalent_work"]) == 8,
              "strict JSON round-trip with decision_summary")

        # Incremental partial write (one group done, rest pending) also valid JSON.
        partial = dict(receipt_mock)
        partial["status"] = "running"
        partial["groups_completed"] = ["draft_q8_abba"]
        write_outputs(partial, oj, om)
        check(json.loads(oj.read_text(encoding="utf-8"))["status"] == "running", "incremental partial write readable")

        # allow_nan=False must reject NaN and Infinity and must not overwrite the previous valid JSON.
        prev_bytes = oj.read_bytes()
        nan_receipt = dict(partial)
        nan_receipt["bad_metric"] = float("nan")
        try:
            write_outputs(nan_receipt, oj, om)
            check(False, "allow_nan=False should reject NaN")
        except ValueError:
            check(True, "allow_nan=False raises ValueError on NaN")
        inf_receipt = dict(partial)
        inf_receipt["bad_metric"] = float("inf")
        try:
            write_outputs(inf_receipt, oj, om)
            check(False, "allow_nan=False should reject Infinity")
        except ValueError:
            check(True, "allow_nan=False raises ValueError on Infinity")
        check(oj.read_bytes() == prev_bytes, "failed strict serialization preserves last good output")

        # Receipt containing a vram_limited cell renders cleanly and still has zero literal personal paths.
        vl_receipt = json.loads(json.dumps(receipt_mock))
        vl_receipt["groups"]["fp16_ref"] = agg_fp_vl
        vl_receipt["decision_summary"] = build_decision_summary(vl_receipt)
        write_outputs(vl_receipt, oj, om)
        check("vram_limited" in om.read_text(encoding="utf-8"), "vram_limited rendered in Markdown")

    # 9. CLI defaults (pure parser inspection; zero side effects).
    ns = build_parser().parse_args([])
    check(ns.binary == "arcane/build/b70_engine" and ns.card == 0 and ns.gen == 64 and ns.repeats == 2
          and ns.groups == "all" and ns.log_dir == "/tmp/w682_live" and ns.timeout_s == 900.0
          and ns.fault_poll_s == 15.0 and ns.load_timeout_s == 180.0 and ns.ctx_131k == 147456,
          "CLI scalar defaults exact")
    check("Q5_K_XL.gguf" in ns.model and "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf" in ns.draft
          and Path(ns.model) == Path.home() / DEFAULT_MODEL_REL
          and Path(ns.draft) == Path.home() / DEFAULT_DRAFT_REL,
          "model/draft defaults resolve via Path.home() with Q5_K_XL")

    # 10. Pre-Wave-AC @@READY fallback parses [Muse] attention: K/V <layout>, from stderr and fails closed otherwise.
    old_ready = "@@READY arch=muse-glimmer ctx=32768 kv=q8_0 mode=speed vocab=202048 eos=200008 tp=1 slots=1 mtp=0 spec=none"
    rf_ok, re_ok = verify_ready_fields(
        old_ready, expected_kv="q8_0", expected_kv_layout=KV_LAYOUT_Q8_HYBRID,
        expected_ctx=32768, expected_spec="none", expected_mode="speed",
        stderr_text="[Muse] attention: K/V hybrid(39f16+13q8), FA2-128 prompt on (f16+q8)",
    )
    check(not re_ok and rf_ok.get("kv_layout") == KV_LAYOUT_Q8_HYBRID and rf_ok.get("kv_layout_source") == "stderr_banner",
          f"pre-Wave-AC stderr kv_layout fallback passes hybrid match: errs={re_ok}")
    rf_f16, re_f16 = verify_ready_fields(
        old_ready.replace("kv=q8_0", "kv=f16"), expected_kv="f16", expected_kv_layout="f16",
        expected_ctx=32768, expected_spec="none", expected_mode="speed",
        stderr_text="[Muse] attention: K/V f16, FA2-128 prompt on (f16)",
    )
    check(not re_f16 and rf_f16.get("kv_layout") == "f16",
          f"pre-Wave-AC stderr kv_layout fallback passes f16 match: errs={re_f16}")
    _, re_miss = verify_ready_fields(
        old_ready, expected_kv="q8_0", expected_kv_layout=KV_LAYOUT_Q8_HYBRID,
        expected_ctx=32768, expected_spec="none", expected_mode="speed",
        stderr_text="",
    )
    _, re_bad = verify_ready_fields(
        old_ready, expected_kv="q8_0", expected_kv_layout=KV_LAYOUT_Q8_HYBRID,
        expected_ctx=32768, expected_spec="none", expected_mode="speed",
        stderr_text="[Muse] attention: K/V q8_0, FA2-128 prompt on (q8)",
    )
    check(bool(re_miss) and bool(re_bad),
          f"pre-Wave-AC stderr kv_layout fails closed when missing/mismatched: miss={re_miss} bad={re_bad}")

    # 11. _prefill_timed / _generate_timed retry across 0.5s TimeoutError poll slices before deadline.
    class _SlowFakeClient:
        def __init__(self, seq: list[Any]) -> None:
            self._seq = list(seq)
            self.abort_check = None
            self.sent: list[str] = []

        def send(self, msg: str) -> None:
            self.sent.append(msg)

        def receive_line(self, _dl: float) -> tuple[bytes, int]:
            item = self._seq.pop(0)
            if isinstance(item, Exception):
                raise item
            return item, time.monotonic_ns()

    fc_p = _SlowFakeClient([TimeoutError("poll slice"), b"@@FED 4 1 12.5\n"])
    fed_ok = _prefill_timed(fc_p, [1, 2, 3, 4], 5.0)
    fc_g = _SlowFakeClient([TimeoutError("poll slice"), b"@@TOK 42\n", TimeoutError("poll slice"), b"@@DONE 1 8.0 reason=length\n"])
    gen_ok = _generate_timed(fc_g, 1, 5.0)
    check(bool(fed_ok.get("ok")) and fed_ok.get("n") == 4 and gen_ok.get("tokens") == [42] and gen_ok.get("done_n") == 1,
          f"_prefill_timed/_generate_timed retry across poll-slice TimeoutError: fed={fed_ok} gen={gen_ok}")

    # 12. Audit regression guards: AHEAD/T_WG labels, M1_FAST tiles, numeric P ordering, strict lossless parity.
    sp_w2y_m1 = compute_active_splits(kv="q8_0", M=1, pos=16383, slm_v2=0, m1_fast=0, wide=False)
    sp_w2y_m16 = compute_active_splits(kv="q8_0", M=16, pos=16383, slm_v2=0, m1_fast=1, wide=False)
    sp_m1f = compute_active_splits(kv="q8_0", M=1, pos=16383, slm_v2=1, m1_fast=1, wide=False)
    check(sp_w2y_m1["active_kernel"] == "EsimdGqa16SplitKQ8Slm<AHEAD=2,T_WG=1>"
          and sp_w2y_m16["active_kernel"] == "EsimdGqa16SplitKQ8Slm<AHEAD=2,T_WG=2>"
          and sp_m1f["tiles"] == 512,
          f"kernel labels and M1_FAST tiles exact: {sp_w2y_m1} {sp_w2y_m16} {sp_m1f}")
    num_agg = aggregate_group("draft_q8_abba", [
        {"cell_id": "c_P131072", "P": 131072, "ctx": 147456, "wide": False, "wide_tree_env": "0", "M": 16,
         "drafted": True, "spec": 15, "kv": "q8_0", "mode": "speed", "prof": False, "arm_label": "slm_v2_0",
         "slm_v2": 0, "m1_fast": 1, "sched_pos": 0, "status": "ok", "tokens_sha256": p0.sha_ids([1, 2]),
         "token_ids": [1, 2], "wall_ms_per_step": 50.0, "decode_tok_s": 100.0},
        {"cell_id": "c_P16384", "P": 16384, "ctx": 32768, "wide": False, "wide_tree_env": "0", "M": 16,
         "drafted": True, "spec": 15, "kv": "q8_0", "mode": "speed", "prof": False, "arm_label": "slm_v2_0",
         "slm_v2": 0, "m1_fast": 1, "sched_pos": 0, "status": "ok", "tokens_sha256": p0.sha_ids([1, 2]),
         "token_ids": [1, 2], "wall_ms_per_step": 50.0, "decode_tok_s": 100.0},
    ])
    check([c["P"] for c in num_agg["cells"]] == [16384, 131072],
          f"aggregate_group sorts cells numerically by P: {[c['P'] for c in num_agg['cells']]}")
    ll_vl = aggregate_group("lossless_fp16_sanity", [
        {"cell_id": "ll", "P": 16384, "ctx": 32768, "wide": False, "wide_tree_env": "0", "M": 1,
         "drafted": False, "spec": None, "kv": "f16", "mode": "lossless", "prof": False, "arm_label": "slm_v2_0",
         "slm_v2": 0, "m1_fast": 0, "sched_pos": 0, "status": "vram_limited", "tokens_sha256": "",
         "token_ids": []},
        {"cell_id": "ll", "P": 16384, "ctx": 32768, "wide": False, "wide_tree_env": "0", "M": 1,
         "drafted": False, "spec": None, "kv": "f16", "mode": "lossless", "prof": False, "arm_label": "slm_v2_1",
         "slm_v2": 1, "m1_fast": 0, "sched_pos": 1, "status": "ok", "tokens_sha256": p0.sha_ids([1, 2]),
         "token_ids": [1, 2]},
    ])
    check(not ll_vl["pass"] and ll_vl["cells"][0]["cross_arm_bit_identical"] is False,
          f"lossless_fp16_sanity fails closed on vram_limited: {ll_vl['errors']}")

    # 13. M1_FAST without SLM_V2, as gqa16_m1_fast_takes_step().
    for p_len, (_, r_s, f_s) in expected_m1.items():
        d = compute_active_splits("q8_0", 1, p_len, False, True, False)
        check(d["active_kernel"] == "EsimdGqa16M1S8Kernel" and d["active_splits"] == f_s
              and d == compute_active_splits("q8_0", 1, p_len, True, True, False), f"M1_FAST the same with SLM_V2 off and on P={p_len}")
    for off in ("slm_enabled", "slm_twg", "s8_v2"):
        for sv in (False, True):
            d = compute_active_splits("q8_0", 1, 131072, sv, True, False, **{off: False})
            check("M1S8" not in d["active_kernel"] and "Roles" not in d["active_kernel"], f"{off}=0 turns M1_FAST and Roles off, SLM_V2={sv}")
    for m_rows, wide in ((1, True), (4, False), (8, False), (16, False), (32, True)):
        check(compute_active_splits("q8_0", m_rows, 65536, True, True, wide)["active_kernel"] == "EsimdGqa16SplitKQ8Roles"
              and "Q8Slm<AHEAD=2" in compute_active_splits("q8_0", m_rows, 65536, False, True, wide)["active_kernel"],
              f"Roles needs SLM_V2, M1_FAST does not reach M={m_rows} wide={wide}")

    # 14. Post-fix groups: matrix, environment, banner, gates, outputs.
    check(parse_groups("postfix_lossless,postfix_m1") == ["postfix_m1", "postfix_lossless"]
          and not set(parse_groups("all")) & set(POSTFIX_GROUP_CHOICES), "postfix groups parse, and are not in 'all'")
    try:
        parse_groups("postfix_m1,nodraft_q8")
        check(False, "postfix and pre-fix groups must not mix")
    except ValueError:
        check(True, "postfix and pre-fix groups do not mix")

    pf = {g: plan_group_runs(g, mcfg) for g in POSTFIX_GROUP_CHOICES}
    m1 = pf["postfix_m1"]
    check([x.arm_label for x in m1] == ["default", "m1_fast_0", "m1_fast_0", "default"]
          and all(x.P == 131072 and x.ctx == 147456 and x.M == 1 and not x.drafted and x.kv_layout_expected == KV_LAYOUT_Q8_HYBRID
                  and x.env_overrides()["B70_MUSE_HYBRID_KV"] == "1" for x in m1),
          "postfix_m1 ABBA at 131072, hybrid(39f16+13q8) matching shipped speed default")
    check([x.m1_banner_expected for x in m1] == ["on", "off", "off", "on"], "postfix_m1 banner on by default, off after the rollback")
    dr = pf["postfix_drafted"]
    check(len(dr) == 16
          and {(x.P, x.spec, x.M, x.wide, x.wide_tree_env) for x in dr}
              == {(p, 15, m, w, wt) for p in (65536, 131072) for m, w, wt in ((16, False, "0"), (32, True, "1"))}
          and all(x.drafted and x.wide_adapt_env == "0" and x.kv_layout_expected == KV_LAYOUT_Q8_HYBRID and x.m1_banner_expected == "on" for x in dr)
          and [x.arm_label for x in dr[:4]] == ["default", "slm_v2_1", "slm_v2_1", "default"], "postfix_drafted 4 cells x ABBA")
    ll = pf["postfix_lossless"]
    check([x.arm_label for x in ll] == ["default", "slm_v2_1"]
          and all(x.mode == "lossless" and x.kv == "f16" and x.P == 65536 and x.m1_banner_expected == "off" for x in ll),
          "postfix_lossless FP16 pair at 65536")
    one_switch = {"default": {}, "m1_fast_0": {"B70_MUSE_GQA16_M1_FAST": "0"}, "slm_v2_1": {"B70_MUSE_GQA16_Q8_SLM_V2": "1"}}
    saved = {k: os.environ.get(k) for k in POSTFIX_UNSET_ENV}
    try:
        os.environ.update({k: "ambient" for k in POSTFIX_UNSET_ENV})
        for x in (*m1, *dr, *ll):
            env = build_muse_env(x.env_overrides())
            check({k: env[k] for k in POSTFIX_UNSET_ENV if k in env} == one_switch[x.arm_label],
                  f"{x.cell_id}/{x.arm_label} sets only its own switch, ambient values dropped")
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
    kernels = {(x.group, x.arm_label, x.M): _base_run_record(x, "t", {})["active_kernel"] for x in (*m1, *dr)}
    check(kernels == {
        ("postfix_m1", "default", 1): "EsimdGqa16M1S8Kernel",
        ("postfix_m1", "m1_fast_0", 1): "EsimdGqa16SplitKQ8Slm<AHEAD=2,T_WG=1>",
        ("postfix_drafted", "default", 16): "EsimdGqa16SplitKQ8Slm<AHEAD=2,T_WG=2>",
        ("postfix_drafted", "default", 32): "EsimdGqa16SplitKQ8Slm<AHEAD=2,T_WG=2>",
        ("postfix_drafted", "slm_v2_1", 16): "EsimdGqa16SplitKQ8Roles",
        ("postfix_drafted", "slm_v2_1", 32): "EsimdGqa16SplitKQ8Roles",
    }, f"postfix kernels per arm: {kernels}")

    banner_on = "[Muse] gqa16_m1_fast=on (B70_MUSE_GQA16_M1_FAST=1; one-row steps on Q8_0 or FP4 K/V)\n"
    check(verify_m1_fast_banner(banner_on, "on") == ("on", []) and verify_m1_fast_banner(banner_on, None) == ("on", [])
          and bool(verify_m1_fast_banner(banner_on, "off")[1]) and bool(verify_m1_fast_banner("", "on")[1])
          and verify_m1_fast_banner("", None) == (None, []), "gqa16_m1_fast banner match, mismatch and absence")

    def pf_runs(group: str, tokens_b: Sequence[int]) -> list[dict[str, Any]]:
        rows = []
        for x in pf[group]:
            a = x.arm_label == "default"
            rows.append(_synthetic_ok_run(x, 43.0 if a else 46.0, t0 if a else tokens_b))
            rows[-1]["m1_fast_banner"] = x.m1_banner_expected
        return rows

    check(not aggregate_group("postfix_lossless", pf_runs("postfix_lossless", t1))["pass"], "postfix_lossless token mismatch fails")
    half_ll = pf_runs("postfix_lossless", t0)
    half_ll[1]["status"] = "vram_limited"
    check(not aggregate_group("postfix_lossless", half_ll)["pass"], "postfix_lossless with one arm vram_limited fails")
    m1_diff = aggregate_group("postfix_m1", pf_runs("postfix_m1", t1))
    check(m1_diff["pass"] and m1_diff["cells"][0]["cross_arm_bit_identical"] is False,
          "postfix_m1 reports other tokens between two Speed kernels without failing")

    pf_receipt = dict(receipt_mock, groups_selected=list(POSTFIX_GROUP_CHOICES), groups_completed=list(POSTFIX_GROUP_CHOICES),
                      groups={g: aggregate_group(g, pf_runs(g, t0)) for g in POSTFIX_GROUP_CHOICES}, postfix_binary_banner="on")
    pf_receipt["decision_summary"] = build_decision_summary(pf_receipt)
    pv = pf_receipt["decision_summary"]["postfix_verification"]
    check(len(pv) == 6 and all(c["base_arm"] == "default" for c in pv if c["group"] != "postfix_m1") and pv[0]["base_arm"] == "m1_fast_0"
          and pv[0]["arms"]["default"]["wall_delta_pct_vs_base"] == round(-300.0 / 46.0, 4), f"postfix_verification summary: {pv[:1]}")
    check("postfix_verification" not in receipt_mock["decision_summary"], "pre-fix summary has no post-fix section")
    pf_md = render_md(pf_receipt)
    check("Post-fix Verification" in pf_md and all(f"`{g}`" in pf_md for g in POSTFIX_GROUP_CHOICES) and "draft_q8_abba" not in pf_md
          and "Post-fix Verification" not in md_raw, "post-fix and pre-fix reports are separate")

    def resolved(*argv: str) -> argparse.Namespace:
        a = build_parser().parse_args(argv)
        resolve_campaign_args(a)
        return a

    def refused(*argv: str) -> bool:
        try:
            resolved(*argv)
        except ValueError:
            return True
        return False

    with tempfile.TemporaryDirectory(prefix="muse682_postfix_") as td:
        oj, om = Path(td) / "pf.json", Path(td) / "pf.md"
        out_args = ("--out-json", str(oj), "--out-md", str(om))
        a = resolved("--postfix", *out_args)
        check(parse_groups(a.groups) == list(POSTFIX_GROUP_CHOICES) and a.log_dir == POSTFIX_LOG_DIR, "--postfix selects its three groups")
        check(parse_groups(resolved("--postfix", "--groups", "postfix_m1", *out_args).groups) == ["postfix_m1"], "--postfix with a subset")
        check(refused("--postfix", "--groups", "nodraft_q8"), "--postfix refuses pre-fix groups")
        a = resolved()
        check((a.out_json, a.out_md, a.log_dir) == (DEFAULT_OUT_JSON, DEFAULT_OUT_MD, DEFAULT_LOG_DIR), "pre-fix output defaults kept")
        pre_json, pre_md = str(REPO_ROOT / DEFAULT_OUT_JSON), str(REPO_ROOT / DEFAULT_OUT_MD)
        check(refused("--postfix", "--out-json", pre_json, "--out-md", str(om)) and refused("--postfix", "--out-json", str(oj), "--out-md", pre_md),
              "--postfix refuses the paths of the pre-fix receipt")
        write_outputs(pf_receipt, oj, om)
        check(not refused("--postfix", *out_args) and json.loads(oj.read_text(encoding="utf-8"))["groups"].keys() == set(POSTFIX_GROUP_CHOICES),
              "an earlier post-fix receipt may be replaced")
        ref = prefix_receipt_reference(oj)
        check(ref is not None and ref["sha256"] == hashlib.sha256(oj.read_bytes()).hexdigest()
              and prefix_receipt_reference(Path(td) / "none.json") is None, "prefix_receipt_reference hashes, None when absent")
        write_outputs(receipt_mock, oj, om)
        kept = oj.read_bytes()
        check(refused("--postfix", *out_args) and oj.read_bytes() == kept, "a copy of a pre-fix receipt is refused too")
        oj.write_text("not json", encoding="utf-8")
        check(refused("--postfix", *out_args), "an unreadable file is refused")

    if failures:
        for f in failures:
            print(f"FAIL: {f}", file=sys.stderr)
        print(f"SELF-TEST FAILED: {len(failures)}/{checks} checks failed", file=sys.stderr)
        return 1
    print(f"SELF-TEST PASS: {checks} CPU-only checks passed (0 GPU, 0 subprocess, 0 journalctl, 0 model files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
