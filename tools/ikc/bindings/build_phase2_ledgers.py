#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build Phase 2 Lossless and Opt-In step-time ledgers from baselines and receipts.

Reusable module and CLI. Zero GPU execution, zero extrapolation:
- Lossless (EXACT, full 16-bit KV) and Opt-In (BOUNDED/LOSSY) rows are strictly separate.
- Share formulas follow docs/ikc-consensus-plan.md section 3.1:
  S_contracted = T_G1 / T_total_dev (full device-span denominator, never minus fallback),
  S_g2_passed  = T_G2_nonfallback / T_G1 (null when T_G1 == 0 or no verified G2 evidence).
- All bucket credits fail closed: measured/lossless/contracted default to False,
  lossless must be explicitly present (boolean) on Opt-In checks, manifests and
  workload buckets must exist in the real manifest map, and the oracle identity and
  properties come ONLY from oracles_v0.json via the manifest's oracle_id or
  downstream_compute_oracle_bindings[bucket]["oracle_id"] (never bucket-supplied
  reference_binding / lossless / reference_arithmetic_bound overrides). Lossless
  requires EXACT arithmetic-oracle bounds (pack/unpack-only byte_bijection manifests
  never count), and G2 credit additionally requires status == 'stable' and a readable
  JSON receipt dict with non-empty verification/evidence keys on disk. Uncontracted
  or fallback buckets never count.

License note: tools/ikc/lint_core.py enforces Apache-2.0 on every tools/ikc/**/*.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

DEFAULT_BASELINES = "spec/ikc/baselines_phase0c_v0.json"
DEFAULT_PHASE2A = "results/ikc-phase2a-wave73a.json"
DEFAULT_CONSUMERS = "results/ikc-direct-consumers-phase2-v0.json"
DEFAULT_ROSTER = "spec/ikc/roster_12_families_v0.json"
DEFAULT_KERNEL_DIR = "arcane/include/kernels"
DEFAULT_OUTPUT = "results/ikc-ledgers-phase2-v1.json"

_RE_NUM = r"([0-9]+(?:\.[0-9]+)?)"
_BASELINE_SOURCE = "spec/ikc/baselines_phase0c_v0.json"
_PHASE2A_SOURCE = "results/ikc-phase2a-wave73a.json"
_ORACLES_REL = "arcane/include/kernels/registry/oracles_v0.json"
_DEFAULT_ROOT = Path(__file__).resolve().parents[3]
_ORACLE_MAP_CACHE: dict[str, dict] = {}

# Per-key boundary-delimited key=value / --key value matcher.
# Lookbehind blocks suffix matches inside identifiers such as draft_mode or draft_kv;
# value forbids leading '-' so adjacent switches (e.g. --think --mode balanced)
# are never swallowed as the previous switch's value.
_KV_TOKEN_CACHE: dict[str, re.Pattern] = {}

_RECEIPT_EVIDENCE_KEYS = frozenset({
    "verification", "evidence", "buckets", "results", "checks",
    "g2", "g2_passed", "verdict", "pairs", "ratios", "lcb95",
    "card4_gpu_verification",
})

_NON_RECEIPT_KEYS = frozenset({"manifest_version", "workload_buckets", "oracles", "layouts"})
_PASS_STATUS_RE = re.compile(r"^(?:pass\d*|passed|ok|verified)$", re.IGNORECASE)


def _value_has_failure(obj) -> bool:
    """Recursively reject manifest documents and failing/non-pass statuses, flags, or evidence."""
    if isinstance(obj, dict):
        if any(k in obj for k in _NON_RECEIPT_KEYS):
            return True
        for bkey in ("ok", "passed", "g2_passed"):
            if bkey in obj and obj[bkey] is not True:
                return True
        for skey in ("verdict", "status", "result", "outcome"):
            if skey in obj:
                v = obj[skey]
                if not isinstance(v, str) or not _PASS_STATUS_RE.match(v.strip()):
                    return True
        if "g2" in obj:
            g2 = obj["g2"]
            if g2 is True:
                pass
            elif isinstance(g2, str) and _PASS_STATUS_RE.match(g2.strip()):
                pass
            elif isinstance(g2, dict) and g2 and not _value_has_failure(g2):
                pass
            else:
                return True
        for k, v in obj.items():
            if k in _RECEIPT_EVIDENCE_KEYS:
                if v is False or v is None or v == 0:
                    return True
                if isinstance(v, str) and not _PASS_STATUS_RE.match(v.strip()):
                    return True
                if isinstance(v, dict) and (not v or _value_has_failure(v)):
                    return True
                if isinstance(v, list) and (
                    not v
                    or any(
                        item is False
                        or item is None
                        or (isinstance(item, str) and not _PASS_STATUS_RE.match(item.strip()))
                        or _value_has_failure(item)
                        for item in v
                    )
                ):
                    return True
            elif _value_has_failure(v):
                return True
        return False
    if isinstance(obj, list):
        return any(item is False or _value_has_failure(item) for item in obj)
    return False


def _token_values(text, key: str) -> set[str]:
    """Exact key=value / --key value values for `key` (never matches draft_<key> suffixes)."""
    if not isinstance(text, str) or not text:
        return set()
    rx = _KV_TOKEN_CACHE.get(key)
    if rx is None:
        rx = re.compile(
            r"(?<![A-Za-z0-9_-])(?:--?)?" + re.escape(key) +
            r"(?:\s*=\s*|\s+)(\"[^\"]*\"|'[^']*'|[^\s,\[\]\(\)\{\};=-][^\s,\[\]\(\)\{\};=]*)"
        )
        _KV_TOKEN_CACHE[key] = rx
    return {m.group(1).strip("\"'") for m in rx.finditer(text)}


def _load_oracle_map(root: Path | None = None) -> dict:
    """Load oracle_id -> oracle record from oracles_v0.json (cached per file path)."""
    candidates = []
    if root is not None:
        candidates.append(Path(root) / _ORACLES_REL)
    candidates.append(_DEFAULT_ROOT / _ORACLES_REL)
    for p in candidates:
        try:
            rp = str(p.resolve())
        except OSError:
            continue
        if rp in _ORACLE_MAP_CACHE and _ORACLE_MAP_CACHE[rp]:
            return _ORACLE_MAP_CACHE[rp]
        try:
            if not p.is_file():
                continue
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeDecodeError):
            continue
        omap = {
            o["oracle_id"]: o for o in data.get("oracles", [])
            if isinstance(o, dict) and isinstance(o.get("oracle_id"), str)
        }
        if omap:
            _ORACLE_MAP_CACHE[rp] = omap
            return omap
    return {}


def _resolve_registered_oracle(bucket: dict, manifest: dict, oracles_map: dict):
    """Resolve the registered oracle from manifest oracle_id or downstream bucket binding.

    Bucket-supplied reference_binding / oracle_id are intentionally NEVER consulted.
    """
    bname = (
        bucket.get("workload_bucket") or bucket.get("bucket_name") or bucket.get("bucket_id")
        or bucket.get("bucket") or bucket.get("name")
    )
    oid = None
    bindings = manifest.get("downstream_compute_oracle_bindings")
    if isinstance(bindings, dict) and isinstance(bname, str):
        binding = bindings.get(bname)
        if isinstance(binding, dict):
            oid = binding.get("oracle_id")
    if not oid:
        oid = manifest.get("oracle_id")
    if not isinstance(oid, str) or not oid:
        return None
    oracle = oracles_map.get(oid)
    return oracle if isinstance(oracle, dict) else None


def _num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _lossless_run_ok(run) -> bool:
    """Verify one Phase 2A run object itself (rc, mode=lossless, kv=f16)."""
    if not isinstance(run, dict):
        return False
    if type(run.get("rc")) is not int or run.get("rc") != 0:
        return False
    if "mode" in run and run["mode"] != "lossless":
        return False
    if "kv" in run and run["kv"] != "f16":
        return False
    dec_line = run.get("decode_line")
    if not isinstance(dec_line, str):
        return False
    # Exact boundary-delimited key=value tokens: draft_mode=lossless and draft_kv=f16
    # cannot satisfy mode=lossless / kv=f16, and conflicting mode/kv tokens reject.
    if _token_values(dec_line, "mode") != {"lossless"} or _token_values(dec_line, "kv") != {"f16"}:
        return False
    return True


def extract_graphprof_lossless(phase2a: dict, family: str, expected_tokens_sha: str | None = None) -> dict:
    """Extract diagnostic GraphProf Lossless decode/prefill spans for `family`.

    Returns {} unless a non-empty Phase 0c baseline expected_tokens_sha is supplied
    and baseline_prof0, cand_prof0 AND cand_prof1 each verify rc == 0, exact
    mode=lossless and kv=f16 tokens, and identical token SHA-256 across all three
    runs, the entry's expected_sha and the Phase 0c baseline expected_tokens_sha.
    """
    if not isinstance(expected_tokens_sha, str) or not expected_tokens_sha.strip():
        return {}
    fams = (phase2a.get("card4_gpu_verification") or {}).get("families") or {}
    if not isinstance(fams, dict):
        return {}
    entry = fams.get(family)
    if not isinstance(entry, dict):
        return {}
    base0 = entry.get("baseline_prof0")
    cand0 = entry.get("cand_prof0")
    cand1 = entry.get("cand_prof1")
    for run in (base0, cand0, cand1):
        if not _lossless_run_ok(run):
            return {}
    exp_sha = entry.get("expected_sha")
    if not isinstance(exp_sha, str) or not exp_sha:
        return {}
    if exp_sha != expected_tokens_sha:
        return {}
    if base0.get("tokens_sha256") != exp_sha or cand0.get("tokens_sha256") != exp_sha or cand1.get("tokens_sha256") != exp_sha:
        return {}
    raw_lines = entry.get("cand_prof1_key_lines")
    if not isinstance(raw_lines, list) or not all(isinstance(line, str) for line in raw_lines):
        return {}
    lines = raw_lines
    result = {"lossless_verified": True, "tokens_sha256": exp_sha, "decode_spans_ms_step": {}, "prefill_spans_ms_step": {}}
    for stage, key in ((f"{family}_decode]", "decode"), (f"{family}_prefill]", "prefill")):
        for line in lines:
            if stage in line and "gpu_span=" in line:
                m_span = re.search(r"gpu_span=" + _RE_NUM, line)
                m_busy = re.search(r"gpu_busy=" + _RE_NUM, line)
                m_sync = re.search(r"tp_sync=" + _RE_NUM, line)
                m_wall = re.search(r"wall=" + _RE_NUM, line)
                if m_span:
                    result[key] = {
                        "gpu_span_ms_step": float(m_span.group(1)),
                        "gpu_busy_ms_step": float(m_busy.group(1)) if m_busy else None,
                        "tp_sync_ms_step": float(m_sync.group(1)) if m_sync else None,
                        "wall_ms_step_diagnostic": float(m_wall.group(1)) if m_wall else None,
                    }
                break
    for stage_key, key in ((f"{family}_decode:spans]", "decode_spans_ms_step"), (f"{family}_prefill:spans]", "prefill_spans_ms_step")):
        for line in lines:
            if stage_key in line:
                tail = line.split("]", 1)[1].strip().split()
                if len(tail) >= 2 and tail[0] != "span_bucket":
                    try:
                        result[key][tail[0]] = float(tail[1])
                    except ValueError:
                        pass
    return result


def _mode_of(obj: dict, fallback=None):
    mode = obj.get("numerics_mode", obj.get("mode", fallback))
    return mode


def _numerics_ok(bucket: dict, ledger_kind: str, manifest: dict | None = None) -> bool:
    manifest = manifest or {}
    mode = bucket.get("numerics_mode", bucket.get("mode", _mode_of(manifest)))
    if ledger_kind == "lossless":
        # Fail closed: missing lossless defaults to False (never True).
        return mode == "EXACT" and bucket.get("lossless") is True
    if mode not in ("EXACT", "BOUNDED", "LOSSY"):
        return False
    # Opt-In buckets must declare lossless explicitly as a boolean; BOUNDED/LOSSY must be False.
    if "lossless" not in bucket or not isinstance(bucket.get("lossless"), bool):
        return False
    if mode in ("BOUNDED", "LOSSY") and bucket["lossless"] is not False:
        return False
    return True


def _workload_bucket_list(manifest: dict) -> list:
    wb = manifest.get("workload_buckets")
    return wb if isinstance(wb, list) else []


def _bucket_in_workload_buckets(bname, manifest: dict) -> bool:
    if not isinstance(bname, str) or not bname:
        return False
    for entry in _workload_bucket_list(manifest):
        if isinstance(entry, str) and entry == bname:
            return True
        if isinstance(entry, dict) and bname in (entry.get("bucket"), entry.get("name"), entry.get("id")):
            return True
    return False


def _bucket_manifest_name(bucket: dict):
    mname = bucket.get("manifest_name")
    if not isinstance(mname, str) or not mname:
        mname = bucket.get("manifest")
    if not isinstance(mname, str) or not mname:
        return None
    return mname


def _is_fallback_bucket(bucket: dict) -> bool:
    return (
        bucket.get("fallback") is True
        or bucket.get("native_fallback") is True
        or bucket.get("is_fallback") is True
    )


def _contracted_bucket_ok(
    bucket, manifest_map: dict, ledger_kind: str, root: Path | None = None, oracles_map: dict | None = None
) -> tuple[bool, dict]:
    """Return (ok, manifest) for G1 contracted credit (fail closed on every field)."""
    if not isinstance(bucket, dict):
        return False, {}
    if not _num(bucket.get("ms_step")) or bucket["ms_step"] < 0:
        return False, {}
    # Missing measured defaults to False (fail closed).
    if bucket.get("measured") is not True:
        return False, {}
    if _is_fallback_bucket(bucket):
        return False, {}

    mname = _bucket_manifest_name(bucket)
    if mname is None or mname not in manifest_map:
        return False, {}
    manifest = manifest_map[mname]
    if not isinstance(manifest, dict) or not manifest:
        return False, {}

    bname = (
        bucket.get("workload_bucket") or bucket.get("bucket_name") or bucket.get("bucket_id")
        or bucket.get("bucket") or bucket.get("name")
    )
    if not _bucket_in_workload_buckets(bname, manifest):
        return False, {}

    if not _numerics_ok(bucket, ledger_kind, manifest):
        return False, {}

    # Oracle identity and properties always come from oracles_v0.json via the manifest
    # (or its per-bucket downstream_compute_oracle_bindings oracle_id), never from
    # bucket-supplied reference_binding or lossless/bound overrides.
    if oracles_map is None:
        oracles_map = _load_oracle_map(root)
    oracle = _resolve_registered_oracle(bucket, manifest, oracles_map)
    if oracle is None:
        return False, {}
    if oracle.get("error_bound_status") == "declared_limit_unmeasured":
        return False, {}

    if ledger_kind == "lossless":
        # Lossless arithmetic oracle bound: EXACT arithmetic with reference bound and
        # lossless=True on the registered oracle. Pack/unpack-only byte_bijection
        # manifests/oracles never qualify.
        if bucket.get("called_lossless") is False or manifest.get("called_lossless") is False:
            return False, {}
        m_mode = manifest.get("numerics_mode", manifest.get("mode"))
        if m_mode is not None and m_mode != "EXACT":
            return False, {}
        if manifest.get("lossless") is not True or manifest.get("called_lossless") is False:
            return False, {}
        if manifest.get("oracle_kind") is not None and manifest.get("oracle_kind") != "arithmetic":
            return False, {}
        if manifest.get("reference_arithmetic_bound") is False:
            return False, {}
        if oracle.get("oracle_kind") != "arithmetic":
            return False, {}
        if oracle.get("reference_arithmetic_bound") is not True or oracle.get("lossless") is not True:
            return False, {}
        if oracle.get("mode") not in (None, "EXACT"):
            return False, {}
        if bucket.get("lossless") is not True:
            return False, {}
    return True, manifest


def _receipt_exists_on_disk(bucket: dict, root: Path) -> bool:
    """True only for a readable JSON dict receipt with non-empty verification/evidence keys."""
    receipt = bucket.get("receipt")
    if not isinstance(receipt, str) or not receipt.strip():
        return False
    p = Path(receipt)
    if not p.is_absolute():
        p = root / p
    try:
        if not p.is_file():
            return False
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return False
    if not isinstance(data, dict) or not data:
        return False
    if _value_has_failure(data):
        return False
    for key in _RECEIPT_EVIDENCE_KEYS:
        if key not in data:
            continue
        val = data[key]
        if isinstance(val, bool):
            if val is True:
                return True
        elif isinstance(val, (int, float)):
            if val > 0:
                return True
        elif isinstance(val, str):
            if _PASS_STATUS_RE.match(val.strip()):
                return True
        elif isinstance(val, dict):
            if val:
                return True
        elif isinstance(val, list):
            if (
                val
                and all(item is not None and item is not False for item in val)
                and all(_PASS_STATUS_RE.match(item.strip()) for item in val if isinstance(item, str))
            ):
                return True
    return False


def compute_shares(row: dict, ledger_kind: str, manifest_map: dict, root: Path | None = None) -> tuple:
    """Return (S_contracted, S_g2_passed) using exact consensus-plan formulas.

    S_contracted = T_G1 / T_total_dev (full T_total_dev denominator).
    S_g2_passed  = T_G2_nonfallback / T_G1, or None when T_G1 == 0 or no verified
    G2-passed evidence exists (never 0.0 when there is no G2 evidence).
    """
    if root is None:
        root = _DEFAULT_ROOT
    root = Path(root)
    if isinstance(manifest_map, list):
        manifest_map = {m["name"]: m for m in manifest_map if isinstance(m, dict) and isinstance(m.get("name"), str)}
    t_total = row.get("t_total_dev_ms_step")
    if not _num(t_total) or t_total <= 0:
        return None, None

    raw_buckets = row.get("g2_buckets")
    buckets = raw_buckets if isinstance(raw_buckets, list) else []
    oracles_map = _load_oracle_map(root)
    contracted_sum = 0.0
    g2_sum = 0.0
    g2_evidence = False
    for b in buckets:
        ok, manifest = _contracted_bucket_ok(b, manifest_map, ledger_kind, root=root, oracles_map=oracles_map)
        if not ok:
            continue
        # Missing contracted defaults to False (never counted in numerator or denominator).
        if b.get("contracted") is not True:
            continue
        ms = float(b["ms_step"])
        contracted_sum += ms
        if (
            b.get("g2_passed") is True
            and manifest.get("status") == "stable"
            and _receipt_exists_on_disk(b, root)
        ):
            g2_sum += ms
            g2_evidence = True

    s_contracted = round(contracted_sum / float(t_total), 6)
    s_g2 = round(g2_sum / contracted_sum, 6) if (g2_evidence and contracted_sum > 0) else None
    return s_contracted, s_g2


def _phase2_gap_reason(row: dict, ledger_kind: str, s_g2) -> str | None:
    reasons = []
    fam = row.get("family")
    t_total = row.get("t_total_dev_ms_step")
    t_missing = not _num(t_total) or t_total <= 0
    if t_missing:
        t_status = row.get("t_total_dev_status") or "unmeasured"
        if fam == "inkling2":
            reasons.append("inkling2 speculative decode/prefill/draft spans are mixed; split decode, prefill and draft t_total_dev_ms_step unmeasured (Wave-73D2; baseline status " + t_status + ")")
        elif fam == "deepseek41":
            reasons.append("deepseek41 RAM-safe device span missing (baseline status " + t_status + "); Wave-73D2 RAM-safe device span needed")
        elif fam in ("ltx25", "minimax_h3"):
            reasons.append(fam + " DiT denoiser and VAE decode device spans not separated from host stage timers; t_total_dev_ms_step missing (Wave-73D2 DiT+VAE device spans)")
        elif fam == "nemochonk":
            reasons.append("nemochonk requires host-RAM expert offload or host-RAM waiver (unavailable on 15 GiB host RAM; not run here); Wave-73D2 host-RAM waiver required")
        else:
            reasons.append("t_total_dev_ms_step missing (baseline status " + t_status + ")")
        if ledger_kind == "optin" and fam == "deepseek41":
            reasons.append("deepseek41 Opt-In device span also unmeasured (Wave-73D2)")
    if ledger_kind == "optin" and fam in ("dense", "mla_moe"):
        reasons.append(fam + " Opt-In arm GraphProf device spans unmeasured (Wave-73A GraphProf covered Lossless arm only; Wave-73D2 Opt-In GraphProf)")
    if ledger_kind == "optin" and fam in ("ltx25", "minimax_h3"):
        reasons.append(fam + " Opt-In VAE/DiT device spans also missing (Wave-73D2)")
    if s_g2 is None:
        if fam in ("dense", "mla_moe") and ledger_kind == "lossless" and not t_missing:
            reasons.append("GraphProf decode spans lack measured G2-passed header buckets and op-level G2 attribution (experimental G0 manifests excluded; Wave-73D2 op-level buckets)")
        else:
            reasons.append("S_g2_passed is null: contracted buckets lack measured G2 receipts from stable manifests (unverified/experimental manifests never counted)")
    return "; ".join(reasons) if reasons else None


def _build_row(base_row: dict, ledger_kind: str, phase2a: dict, manifest_map: dict, root: Path | None = None) -> dict:
    row = dict(base_row)
    fam = row["family"]
    row["ledger"] = ledger_kind
    source_receipt = _BASELINE_SOURCE
    if isinstance(row.get("pinned_receipt"), str) and row["pinned_receipt"]:
        source_receipt = row["pinned_receipt"]
    graphprof = {}
    if ledger_kind == "lossless" and fam in ("dense", "mla_moe"):
        expected_sha = row.get("tokens_sha256") if isinstance(row.get("tokens_sha256"), str) else None
        if expected_sha and expected_sha.strip():
            graphprof = extract_graphprof_lossless(phase2a, fam, expected_tokens_sha=expected_sha)
        if graphprof.get("decode"):
            dec = graphprof["decode"]
            row["t_total_dev_ms_step"] = dec["gpu_span_ms_step"]
            row["t_total_dev_status"] = "measured_wave73a_graphprof_decode_gpu_span"
            row["collective_waits_ms_step"] = dec["tp_sync_ms_step"]
            if _num(dec.get("gpu_busy_ms_step")):
                row["unattributed_gap_ms_step"] = round(dec["gpu_span_ms_step"] - dec["gpu_busy_ms_step"], 6)
            source_receipt = _PHASE2A_SOURCE

    s_contracted, s_g2 = compute_shares(row, ledger_kind, manifest_map, root=root)
    gap_reason = _phase2_gap_reason(row, ledger_kind, s_g2)
    raw_q = str(row.get("quality_class") or "")
    quality_label = raw_q.split(" (")[0].strip() or ("EXACT" if ledger_kind == "lossless" else "BOUNDED/LOSSY")
    out = {
        "family": fam,
        "family_index": row.get("family_index"),
        "modality": row.get("modality", "llm"),
        "topology": row.get("topology"),
        "ledger": ledger_kind,
        "quality_class": quality_label,
        "kv": row.get("kv"),
        "fp16_kv_verified": row.get("fp16_kv_verified"),
        "flags": row.get("flags"),
        "host": row.get("host"),
        "driver_version": row.get("driver_version"),
        "tokens_sha256": row.get("tokens_sha256"),
        "token_sha_match_across_fresh_runs": row.get("token_sha_match_across_fresh_runs"),
        "gpu_busy_ms_step": row.get("gpu_busy_ms_step"),
        "t_total_dev_ms_step": row.get("t_total_dev_ms_step"),
        "t_total_dev_status": row.get("t_total_dev_status"),
        "source_receipt": source_receipt,
        "baseline_wall_ms_per_step": row.get("ms_per_step"),
        "S_contracted": s_contracted,
        "S_g2_passed": s_g2,
        "S_g2_passed_note": (
            "Null: no verified G2-passed evidence for this ledger (requires contracted EXACT/ledger-matched measured buckets from stable manifests with valid JSON verification/evidence receipts on disk). Experimental G0 manifests and unverified buckets excluded."
            if s_g2 is None else
            "T(G2-passing non-fallback contracted kernels) / T(G1-passing contracted kernels); only measured stable-manifest buckets with on-disk receipts count."
        ),
        "unattributed_gap_ms_step": row.get("unattributed_gap_ms_step"),
        "collective_waits_ms_step": row.get("collective_waits_ms_step"),
        "h2d_staging_ms_step": row.get("h2d_staging_ms_step"),
        "native_fallback_share": row.get("native_fallback_share"),
        "native_fallback_ms_step": row.get("native_fallback_ms_step"),
        "phase2_gap_reason": gap_reason,
    }
    if graphprof:
        out["graphprof_lossless"] = graphprof
    return out


def build_phase2_gaps() -> list[dict]:
    """Exact remaining Wave-73D2 measurement items."""
    return [
        {
            "id": "inkling2_split_decode_prefill_draft",
            "families": ["inkling2"],
            "ledgers": ["lossless_ledger", "optin_ledger"],
            "remaining_wave_73d2_item": "Separate speculative decode, prefill and draft device spans to produce a clean per-stage t_total_dev_ms_step without mixed-step inflation.",
        },
        {
            "id": "deepseek41_ram_safe_device_span_and_optin",
            "families": ["deepseek41"],
            "ledgers": ["lossless_ledger", "optin_ledger"],
            "remaining_wave_73d2_item": "Capture a RAM-safe total device span (and collective wait / H2D staging attribution) for 6-way split plus a separate Opt-In device span.",
        },
        {
            "id": "ltx25_minimax_h3_dit_vae_spans",
            "families": ["ltx25", "minimax_h3"],
            "ledgers": ["lossless_ledger", "optin_ledger"],
            "remaining_wave_73d2_item": "Measure device-timestamp DiT denoiser step and VAE decode spans (separate from text encoder and host wall stage timers) for Lossless and Opt-In ledgers.",
        },
        {
            "id": "dense_mla_moe_optin_and_op_level_buckets",
            "families": ["dense", "mla_moe"],
            "ledgers": ["lossless_ledger", "optin_ledger"],
            "remaining_wave_73d2_item": "Measure Opt-In GraphProf spans (Wave-73A covered Lossless only) and attribute Lossless/Opt-In op-level GraphProf spans to measured G2-passed header buckets.",
        },
        {
            "id": "nemochonk_host_ram_waiver",
            "families": ["nemochonk"],
            "ledgers": ["lossless_ledger", "optin_ledger"],
            "remaining_wave_73d2_item": "Obtain owner host-RAM waiver (or run on the pinned 128 GiB host) and pin an Opt-In arm before recording local device spans and S_g2_passed.",
        },
    ]


def _validate_row_for_ledger(row: dict, ledger_kind: str) -> None:
    """Fail closed if a baseline row belongs to the other ledger/mode."""
    expected_tag = "lossless" if ledger_kind == "lossless" else "optin"
    row_ledger = row.get("ledger")
    if not isinstance(row_ledger, str) or row_ledger not in (expected_tag, expected_tag + "_ledger"):
        raise ValueError(f"row family {row.get('family')!r} has missing/invalid explicit ledger tag {row_ledger!r} for {ledger_kind}_ledger")
    if "mode" in row and row["mode"] != ledger_kind:
        raise ValueError(f"row family {row.get('family')!r} has mode {row['mode']!r} in {ledger_kind}_ledger")
    flags = str(row.get("flags") or "") + " " + str(row.get("raw_decode_tail") or "")
    if ledger_kind == "lossless":
        mode_vals = _token_values(flags, "mode")
        if any(v != "lossless" for v in mode_vals):
            raise ValueError(f"Opt-In mode tokens {sorted(mode_vals)!r} on row family {row.get('family')!r} cannot enter lossless_ledger")
        kv_vals = _token_values(flags, "kv")
        if kv_vals and not kv_vals.issubset({"f16", "fp16", "bf16"}):
            raise ValueError(f"Opt-In KV tokens {sorted(kv_vals)!r} on row family {row.get('family')!r} cannot enter lossless_ledger")
        q = str(row.get("quality_class", "EXACT")).split()[0] if row.get("quality_class") is not None else "EXACT"
        if q != "EXACT":
            raise ValueError(f"non-EXACT quality_class {q!r} cannot enter lossless_ledger")
        kv = row.get("kv")
        modality = row.get("modality", "llm")
        if kv not in ("f16", "fp16", "bf16") and not (kv is None and modality == "video"):
            raise ValueError(f"lossless ledger family {row.get('family')!r} has invalid KV {kv!r}")


def build_ledgers(
    baselines: dict,
    phase2a: dict,
    direct_consumers: dict,
    manifests: list[dict] | dict,
    roster_ids: list[str] | None = None,
    root: Path | None = None,
) -> dict:
    """Merge Phase 0C baselines, Wave-73A GraphProf spans, consumer scan and G0 manifests."""
    if isinstance(manifests, dict):
        manifest_map = {k: m for k, m in manifests.items() if isinstance(k, str) and isinstance(m, dict)}
    else:
        manifest_map = {m["name"]: m for m in manifests if isinstance(m, dict) and isinstance(m.get("name"), str)}
    manifest_list = list(manifest_map.values())
    l_by_fam: dict[str, dict] = {}
    for r in baselines.get("lossless_ledger", []):
        if not isinstance(r, dict) or not isinstance(r.get("family"), str) or not r["family"]:
            raise ValueError("invalid row in lossless_ledger")
        _validate_row_for_ledger(r, "lossless")
        if r["family"] in l_by_fam:
            raise ValueError(f"duplicate family {r['family']!r} in lossless_ledger")
        l_by_fam[r["family"]] = r
    o_by_fam: dict[str, dict] = {}
    for r in baselines.get("optin_ledger", []):
        if not isinstance(r, dict) or not isinstance(r.get("family"), str) or not r["family"]:
            raise ValueError("invalid row in optin_ledger")
        _validate_row_for_ledger(r, "optin")
        if r["family"] in o_by_fam:
            raise ValueError(f"duplicate family {r['family']!r} in optin_ledger")
        o_by_fam[r["family"]] = r
    if roster_ids is None:
        roster_ids = [r["family"] for r in baselines.get("lossless_ledger", [])]
    if not roster_ids:
        raise ValueError("empty family roster")

    lossless_rows = []
    optin_rows = []
    for fid in roster_ids:
        if fid not in l_by_fam or fid not in o_by_fam:
            raise ValueError(f"missing baseline row for family {fid}")
        l_row = _build_row(l_by_fam[fid], "lossless", phase2a, manifest_map, root=root)
        o_row = _build_row(o_by_fam[fid], "optin", phase2a, manifest_map, root=root)
        lossless_rows.append(l_row)
        optin_rows.append(o_row)

    summary = direct_consumers.get("summary") or {}
    stable_manifests = sum(1 for m in manifest_list if m.get("status") == "stable")
    return {
        "schema": "ikc-ledgers-phase2-v1",
        "wave": "Wave-73D1",
        "part": "73D1-B",
        "denominator_rules": {
            "t_total_dev": "Total device span per step in ms (full T_total_dev denominator); includes collective waits, H2D staging, native_fallback kernels and demoted model-local headers (never removed to inflate S_contracted).",
            "ledger_separation": "lossless_ledger is strictly EXACT (lossless: true) with full 16-bit KV; optin_ledger is tracked independently. Shares are never merged or laundered across ledgers.",
            "s_contracted": "S_contracted = T_G1 / T_total_dev: sum of measured non-fallback contracted bucket ms_step (backed by a real manifest and listed in its workload_buckets) divided by full t_total_dev_ms_step (NOT minus native_fallback).",
            "s_g2_passed": "S_g2_passed = T_G2_nonfallback / T_G1: measured non-fallback G2-passed contracted time (from stable manifests with valid JSON dict verification/evidence receipt files on disk) divided by T_G1 (contracted_sum). Null when T_G1 == 0 or when no verified G2 evidence exists (never 0.0 without G2 evidence).",
        },
        "inputs": {
            "baselines": _BASELINE_SOURCE,
            "phase2a_graphprof": _PHASE2A_SOURCE,
            "direct_consumers": DEFAULT_CONSUMERS,
        },
        "summary": {
            "lossless_rows": len(lossless_rows),
            "optin_rows": len(optin_rows),
            "total_rows": len(lossless_rows) + len(optin_rows),
            "lossless_measured_t_total": sum(1 for r in lossless_rows if r["t_total_dev_ms_step"] is not None),
            "optin_measured_t_total": sum(1 for r in optin_rows if r["t_total_dev_ms_step"] is not None),
            "s_contracted_non_null_rows": sum(1 for r in lossless_rows + optin_rows if r["S_contracted"] is not None),
            "s_g2_passed_non_null_rows": sum(1 for r in lossless_rows + optin_rows if r["S_g2_passed"] is not None),
            "g0_manifests_discovered": len(manifest_list),
            "g0_manifests_stable": stable_manifests,
            "g0_manifests_non_stable": len(manifest_list) - stable_manifests,
            "direct_g3_eligible_headers": summary.get("g3_eligible_headers"),
            "direct_g3_eligible_non_registry_headers": summary.get("non_registry_g3_eligible_headers"),
        },
        "lossless_ledger": lossless_rows,
        "optin_ledger": optin_rows,
        "phase2_gaps": build_phase2_gaps(),
    }


def discover_manifest_files(root: Path, kernel_dir: str = DEFAULT_KERNEL_DIR) -> list[dict]:
    manifests = []
    for mp in sorted((root / kernel_dir).rglob("*_g0_manifest.json")):
        data = json.loads(mp.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            manifests.append(data)
    return manifests


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    baselines = json.loads((root / DEFAULT_BASELINES).read_text(encoding="utf-8"))
    phase2a = json.loads((root / DEFAULT_PHASE2A).read_text(encoding="utf-8"))
    consumers = json.loads((root / DEFAULT_CONSUMERS).read_text(encoding="utf-8"))
    roster = json.loads((root / DEFAULT_ROSTER).read_text(encoding="utf-8"))
    roster_ids = [f["id"] for f in roster["families"]]
    manifests = discover_manifest_files(root)
    doc = build_ledgers(baselines, phase2a, consumers, manifests, roster_ids=roster_ids, root=root)
    out = args.out or (root / DEFAULT_OUTPUT)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "out": str(out), "summary": doc["summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
