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
import math
from pathlib import Path
import random
import re

DEFAULT_BASELINES = "spec/ikc/baselines_phase0c_v0.json"
DEFAULT_PHASE2A = "results/ikc-phase2a-wave73a.json"
DEFAULT_CONSUMERS = "results/ikc-direct-consumers-phase2-v0.json"
DEFAULT_ROSTER = "spec/ikc/roster_12_families_v0.json"
DEFAULT_KERNEL_DIR = "arcane/include/kernels"
DEFAULT_OUTPUT = "results/ikc-ledgers-phase2-v1.json"
DEFAULT_OUTPUT_V2 = "results/ikc-ledgers-phase2-v2.json"
LEDGER_V2_SCHEMA = "ikc-ledgers-phase2-v2"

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
_PROVENANCE_AND_P_SUBTREES = frozenset({
    "matched_comparison_provenance",
    "baseline_provenance",
    "preregistration",
    "zero_diff_isa",
    "abba",
})
_PASS_STATUS_RE = re.compile(r"^(?:pass\d*|passed|ok|verified)$", re.IGNORECASE)
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_GIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_COVERAGE_ROUNDING_TOL = 1e-6
_BUCKET_IDENTITY_KEYS = ("stage", "run_id", "launch_id", "span_id", "kernel", "kernel_name", "op_id", "layer", "receipt")

# One-sided 95% Student-t critical values t_{0.95, df} for df = 1..30 (exact 4-dp NIST table).
_STUDENT_T_95_ONE_SIDED = {
    1: 6.3138, 2: 2.9200, 3: 2.3534, 4: 2.1318, 5: 2.0150,
    6: 1.9432, 7: 1.8946, 8: 1.8595, 9: 1.8331, 10: 1.8125,
    11: 1.7959, 12: 1.7823, 13: 1.7709, 14: 1.7613, 15: 1.7531,
    16: 1.7459, 17: 1.7396, 18: 1.7341, 19: 1.7291, 20: 1.7247,
    21: 1.7207, 22: 1.7171, 23: 1.7139, 24: 1.7109, 25: 1.7081,
    26: 1.7056, 27: 1.7033, 28: 1.7011, 29: 1.6991, 30: 1.6973,
}


def _student_t_95(df: int) -> float:
    if df in _STUDENT_T_95_ONE_SIDED:
        return _STUDENT_T_95_ONE_SIDED[df]
    # Cornish-Fisher expansion for one-sided 95% Student-t (z = 1.6448536269514722) for df > 30.
    z = 1.6448536269514722
    return z + (z ** 3 + z) / (4.0 * df) + (5.0 * z ** 5 + 16.0 * z ** 3 + 3.0 * z) / (96.0 * df * df)


def _is_sha256(val) -> bool:
    return isinstance(val, str) and bool(_SHA256_RE.match(val))


def _valid_checkpoint_manifest(ckpt) -> bool:
    if not isinstance(ckpt, dict) or not ckpt:
        return False
    for name, entry in ckpt.items():
        if not isinstance(name, str) or not name.strip():
            return False
        if _is_sha256(entry):
            continue
        if isinstance(entry, dict) and _is_sha256(entry.get("sha256")):
            if any(v is None for v in entry.values()):
                return False
            for bk in ("bytes", "size_bytes"):
                if bk in entry and (type(entry[bk]) is not int or entry[bk] <= 0):
                    return False
            continue
        return False
    return True


def _valid_input_fingerprints(toks) -> bool:
    if not isinstance(toks, dict) or not toks:
        return False
    for key, val in toks.items():
        if not isinstance(key, str) or not key.strip():
            return False
        if _is_sha256(val):
            continue
        if isinstance(val, dict) and _is_sha256(val.get("sha256")):
            if any(v is None for v in val.values()):
                return False
            if "token_count" in val and (type(val["token_count"]) is not int or val["token_count"] <= 0):
                return False
            continue
        return False
    return True


def _valid_runner_identity(runner) -> bool:
    if not isinstance(runner, dict):
        return False
    if runner.get("tracked_in_repo") is not True:
        return False
    status = runner.get("status")
    if status is not None and (not isinstance(status, str) or status.startswith(("unavailable", "unqualified")) or status.strip().lower() in ("fail", "failed", "invalid")):
        return False
    path = runner.get("recorded_path") if "recorded_path" in runner else runner.get("path")
    if not isinstance(path, str) or not path.strip():
        return False
    norm_p = path.strip().replace("\\", "/")
    if norm_p.startswith("/") or ".." in norm_p.split("/"):
        return False
    if not _is_sha256(runner.get("sha256")):
        return False
    ver = runner.get("version")
    gcommit = runner.get("git_commit")
    has_ver = isinstance(ver, str) and bool(ver.strip())
    has_commit = isinstance(gcommit, str) and bool(_GIT_SHA_RE.match(gcommit.strip()))
    if not (has_ver or has_commit):
        return False
    if gcommit is not None and not has_commit:
        return False
    if ver is not None and not has_ver:
        return False
    return True


def _valid_run_config(rc) -> bool:
    if not isinstance(rc, dict):
        return False
    args = rc.get("args")
    env = rc.get("env")
    if not isinstance(args, list) or not all(isinstance(a, str) and bool(a) for a in args):
        return False
    if not isinstance(env, dict) or not all(
        isinstance(k, str) and bool(k.strip()) and isinstance(v, str)
        for k, v in env.items()
    ):
        return False
    return True


def _normalized_runner_cmp(runner: dict) -> dict:
    path = (runner.get("recorded_path") if "recorded_path" in runner else runner.get("path") or "").strip().replace("\\", "/")
    return {
        "tracked_in_repo": runner.get("tracked_in_repo"),
        "path": path,
        "sha256": str(runner.get("sha256") or "").lower(),
        "version": runner.get("version").strip() if isinstance(runner.get("version"), str) else None,
        "git_commit": runner.get("git_commit").strip().lower() if isinstance(runner.get("git_commit"), str) else None,
    }


def _normalized_digest_map(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, str):
            out[k] = v.lower()
        elif isinstance(v, dict):
            norm_v = dict(v)
            norm_v["sha256"] = str(norm_v["sha256"]).lower()
            out[k] = norm_v
    return out

FALLBACK_STATUSES = frozenset({
    "measured",
    "not_applicable_pre_migration",
    "unavailable_uninstrumented",
    "unavailable_missing_device_denominator",
    "unavailable_host_ram_waived",
})


def resolve_native_fallback(row: dict, t_total_dev_ms_step) -> dict:
    """Resolve explicit #741 fallback accounting status, ms_step, and share.

    Returns null share whenever the device denominator is missing/non-positive or
    fallback accounting is unavailable; preserves 0.0 for actually counted zero
    when a finite positive denominator exists.
    """
    status = row.get("native_fallback_status")
    ms_step = row.get("native_fallback_ms_step")
    share = row.get("native_fallback_share")
    has_pos_denom = _finite_pos(t_total_dev_ms_step)

    if status is not None:
        if not isinstance(status, str) or status not in FALLBACK_STATUSES:
            raise ValueError(f"invalid native_fallback_status {status!r}")
    else:
        if not has_pos_denom:
            status = (
                "unavailable_uninstrumented"
                if row.get("prof_instrumented") is False or row.get("t_total_dev_status") == "unavailable_uninstrumented"
                else "unavailable_missing_device_denominator"
            )
        elif _num(ms_step):
            status = "measured"
        else:
            status = "not_applicable_pre_migration"

    if status.startswith("unavailable_") or not has_pos_denom:
        return {"native_fallback_status": status, "native_fallback_ms_step": None, "native_fallback_share": None}

    if ms_step is None:
        if status == "not_applicable_pre_migration":
            return {"native_fallback_status": status, "native_fallback_ms_step": 0.0, "native_fallback_share": 0.0}
        return {"native_fallback_status": "unavailable_uninstrumented", "native_fallback_ms_step": None, "native_fallback_share": None}

    if not _num(ms_step) or ms_step < 0.0:
        raise ValueError(f"invalid native_fallback_ms_step {ms_step!r}")
    computed_share = float(ms_step) / float(t_total_dev_ms_step)
    if share is not None and (not _num(share) or share < 0.0):
        raise ValueError(f"invalid native_fallback_share {share!r}")
    return {
        "native_fallback_status": status,
        "native_fallback_ms_step": float(ms_step),
        "native_fallback_share": computed_share,
    }


def _manifest_ready(doc: dict) -> tuple[bool, list[str]]:
    """Check whether a baseline/candidate doc carries strict #741 matched-comparison identity.

    Rejects fabricated/non-SHA256 dicts (e.g. {"model": "x"}, {"tokens": None}),
    untracked or non-SHA256 runner strings, and missing/invalid run_config (args/env).
    """
    if not isinstance(doc, dict):
        return False, ["document_not_dict"]
    prov = doc.get("matched_comparison_provenance")
    if not isinstance(prov, dict):
        return False, ["missing_matched_comparison_provenance"]
    missing = []
    mc_status = prov.get("matched_comparison_status")
    if mc_status == "unqualified_for_matched_comparison" or (
        mc_status is not None and mc_status not in ("qualified_for_matched_comparison", "pinned")
    ):
        missing.append(f"matched_comparison_status={mc_status!r}")
    ckpt = prov.get("checkpoint_manifest")
    ckpt_status = prov.get("checkpoint_manifest_status")
    if (
        (isinstance(ckpt_status, str) and ckpt_status.startswith(("unavailable", "unqualified")))
        or not _valid_checkpoint_manifest(ckpt)
    ):
        missing.append("checkpoint_manifest")
    toks = prov.get("input_token_fingerprints")
    tok_status = prov.get("input_token_fingerprint_status")
    if (
        (isinstance(tok_status, str) and tok_status.startswith(("unavailable", "unqualified")))
        or not _valid_input_fingerprints(toks)
    ):
        missing.append("input_token_fingerprints")
    runner = prov.get("runner_identity")
    if not _valid_runner_identity(runner):
        missing.append("runner_identity")
    run_cfg = prov.get("run_config")
    if not _valid_run_config(run_cfg):
        missing.append("run_config")
    return len(missing) == 0, missing


def check_matched_comparison_manifest(baseline_doc: dict, candidate_doc: dict) -> dict:
    """Issue #741 gate: verify checkpoint, input-token, runner identity, and run_config match."""
    b_ok, b_missing = _manifest_ready(baseline_doc)
    c_ok, c_missing = _manifest_ready(candidate_doc)
    if not b_ok or not c_ok:
        return {
            "qualified": False,
            "status": "unqualified_for_matched_comparison",
            "baseline_missing": b_missing,
            "candidate_missing": c_missing,
            "mismatches": [],
        }
    b_prov = baseline_doc["matched_comparison_provenance"]
    c_prov = candidate_doc["matched_comparison_provenance"]
    mismatches = []
    if _normalized_digest_map(b_prov["checkpoint_manifest"]) != _normalized_digest_map(c_prov["checkpoint_manifest"]):
        mismatches.append("checkpoint_manifest")
    if _normalized_digest_map(b_prov["input_token_fingerprints"]) != _normalized_digest_map(c_prov["input_token_fingerprints"]):
        mismatches.append("input_token_fingerprints")
    if _normalized_runner_cmp(b_prov["runner_identity"]) != _normalized_runner_cmp(c_prov["runner_identity"]):
        mismatches.append("runner_identity")
    if b_prov["run_config"] != c_prov["run_config"]:
        mismatches.append("run_config")
    if mismatches:
        return {
            "qualified": False,
            "status": "unqualified_for_matched_comparison",
            "baseline_missing": [],
            "candidate_missing": [],
            "mismatches": mismatches,
        }
    return {
        "qualified": True,
        "status": "qualified_for_matched_comparison",
        "baseline_missing": [],
        "candidate_missing": [],
        "mismatches": [],
    }


def check_w71_copies_agree(root: Path | None = None) -> bool:
    """Issue #741 check: spec/ikc/baselines_phase0c_v0.json and results/ikc-phase0c-wave71.json must be byte-identical."""
    base = Path(root) if root is not None else _DEFAULT_ROOT
    p_spec = base / DEFAULT_BASELINES
    p_res = base / "results/ikc-phase0c-wave71.json"
    return p_spec.is_file() and p_res.is_file() and p_spec.read_bytes() == p_res.read_bytes()


def _valid_aa_pairs(aa_pairs) -> tuple[bool, list[float]]:
    """Validate >= 3 raw paired A/A device-event durations and check calibration sanity."""
    if not isinstance(aa_pairs, list) or len(aa_pairs) < 3:
        return False, []
    ratios: list[float] = []
    for pair in aa_pairs:
        if isinstance(pair, dict):
            a1, a2 = pair.get("a1_ms"), pair.get("a2_ms")
        elif isinstance(pair, (list, tuple)) and len(pair) == 2:
            a1, a2 = pair[0], pair[1]
        else:
            return False, []
        if not (_finite_pos(a1) and _finite_pos(a2)):
            return False, []
        ratios.append(float(a1) / float(a2))
    gmean = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    if not (0.95 <= gmean <= 1.05):
        return False, ratios
    return True, ratios


def _recompute_abba_bounds(block_ratios: list[float], seed: int) -> tuple[float, float, float]:
    """Independently compute geometric-mean speedup, one-sided 95% Student-t LCB, and bootstrap LCB."""
    n = len(block_ratios)
    logs = [math.log(r) for r in block_ratios]
    mean_log = sum(logs) / n
    var_log = sum((x - mean_log) ** 2 for x in logs) / (n - 1)
    sd_log = math.sqrt(var_log)
    t_crit = _student_t_95(n - 1)
    t_lcb = math.exp(mean_log - t_crit * sd_log / math.sqrt(n))

    rng = random.Random(seed)
    n_boot = 2000
    boot_means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += logs[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    idx = max(0, int(0.05 * n_boot) - 1)
    b_lcb = math.exp(boot_means[idx])
    return math.exp(mean_log), t_lcb, b_lcb


def _valid_launch_geometry(geom) -> bool:
    if not isinstance(geom, dict) or not geom:
        return False
    for req in ("global_range", "local_range", "sub_group_size", "grf_mode"):
        if req not in geom:
            return False
    for rk in ("global_range", "local_range"):
        v = geom[rk]
        if isinstance(v, list):
            if not v or not all(type(x) is int and x > 0 for x in v):
                return False
        elif type(v) is not int or v <= 0:
            return False
    if type(geom["sub_group_size"]) is not int or geom["sub_group_size"] <= 0:
        return False
    if not (isinstance(geom["grf_mode"], (str, int)) and not isinstance(geom["grf_mode"], bool)):
        return False
    if isinstance(geom["grf_mode"], str) and not geom["grf_mode"].strip():
        return False
    return True


def _valid_resource_record(res) -> bool:
    if not isinstance(res, dict):
        return False
    for req in ("spill_bytes", "private_bytes", "thread_buffer_bytes"):
        if req not in res or type(res[req]) is not int or res[req] < 0:
            return False
    return res["spill_bytes"] == 0


def validate_strict_p_qualification(receipt: dict, baseline_doc: dict | None = None) -> dict:
    """Issue #746 gate: distinguish E2E non-regression from strict per-bucket P/G2 qualification.

    - Preserves experimental and native_fallback labels separately (never promoted to pass).
    - Requires preregistration/pinned plan identity (plan_id + 64-hex plan_sha256) and strict
      #741 matched provenance (checkpoint/input/runner/run_config), cross-checked against
      baseline_doc or embedded baseline_provenance whenever present.
    - Rejects self-asserted zero-diff booleans and self-asserted block/LCB claims without
      tied raw measurements.
    - Path A (zero-diff ISA): requires verifiable baseline & candidate ISA SHA-256, launch
      geometry, launch args SHA-256, resource records (0 spill), event lists, recomputed
      equality on all five, PLUS >= 3 raw paired device-event A/A smoke measurements.
    - Path B (device-timestamp ABBA/BAAB): requires timing_domain == 'device_timestamp',
      >= 3 raw paired ABBA/BAAB device-event blocks, >= 3 raw paired A/A calibration pairs,
      and independently recomputes speedup + one-sided 95% Student-t & bootstrap LCBs,
      rejecting missing or contradictory claimed bounds.
    """
    if not isinstance(receipt, dict):
        return {"qualified": False, "strict_p_status": "unqualified", "reason": "receipt_not_dict"}
    if receipt.get("experimental") is True or receipt.get("status") == "experimental":
        return {"qualified": False, "strict_p_status": "experimental", "reason": "experimental_kept_separate"}
    if receipt.get("native_fallback") is True or receipt.get("status") == "native_fallback":
        return {"qualified": False, "strict_p_status": "native_fallback", "reason": "native_fallback_kept_separate"}

    # 1. Preregistration / pinned plan identity required for strict P/G2 promotion.
    prereg = receipt.get("preregistration")
    if (
        not isinstance(prereg, dict)
        or not isinstance(prereg.get("plan_id"), str)
        or not prereg["plan_id"].strip()
        or not _is_sha256(prereg.get("plan_sha256"))
    ):
        return {
            "qualified": False,
            "strict_p_status": "unqualified",
            "reason": "missing_or_invalid_preregistration_plan",
        }

    # 2. Strict #741 matched provenance check (and baseline comparison whenever baseline supplied).
    manifest_ok, manifest_missing = _manifest_ready(receipt)
    if not manifest_ok:
        return {
            "qualified": False,
            "strict_p_status": "unqualified",
            "reason": "missing_matched_manifest_identity: " + ", ".join(manifest_missing),
        }
    compare_base = baseline_doc
    if compare_base is None and "baseline_provenance" in receipt:
        compare_base = {"matched_comparison_provenance": receipt.get("baseline_provenance")}
    if compare_base is not None:
        cmp_res = check_matched_comparison_manifest(compare_base, receipt)
        if not cmp_res["qualified"]:
            detail = cmp_res["mismatches"] or cmp_res["baseline_missing"] or cmp_res["candidate_missing"]
            return {
                "qualified": False,
                "strict_p_status": "unqualified",
                "reason": "baseline_provenance_mismatch: " + ", ".join(detail),
            }

    # 3. Path A: Verified zero-diff ISA / launch / argument / resource / event evidence (§2.1).
    #    Self-asserted boolean flags alone are NEVER accepted!
    zd = receipt.get("zero_diff_isa")
    if isinstance(zd, dict):
        if not (_is_sha256(zd.get("baseline_isa_sha256")) and _is_sha256(zd.get("candidate_isa_sha256"))):
            return {"qualified": False, "strict_p_status": "unqualified", "reason": "missing_or_invalid_isa_sha256"}
        if zd["baseline_isa_sha256"].lower() != zd["candidate_isa_sha256"].lower():
            return {"qualified": False, "strict_p_status": "unqualified", "reason": "isa_sha256_mismatch"}

        if not (_valid_launch_geometry(zd.get("baseline_launch_geometry")) and _valid_launch_geometry(zd.get("candidate_launch_geometry"))):
            return {"qualified": False, "strict_p_status": "unqualified", "reason": "missing_or_invalid_launch_geometry"}
        if zd["baseline_launch_geometry"] != zd["candidate_launch_geometry"]:
            return {"qualified": False, "strict_p_status": "unqualified", "reason": "launch_geometry_mismatch"}

        if not (_is_sha256(zd.get("baseline_launch_args_sha256")) and _is_sha256(zd.get("candidate_launch_args_sha256"))):
            return {"qualified": False, "strict_p_status": "unqualified", "reason": "missing_or_invalid_launch_args_sha256"}
        if zd["baseline_launch_args_sha256"].lower() != zd["candidate_launch_args_sha256"].lower():
            return {"qualified": False, "strict_p_status": "unqualified", "reason": "launch_args_sha256_mismatch"}

        if not (_valid_resource_record(zd.get("baseline_resources")) and _valid_resource_record(zd.get("candidate_resources"))):
            return {"qualified": False, "strict_p_status": "unqualified", "reason": "missing_or_invalid_resource_records"}
        if zd["baseline_resources"] != zd["candidate_resources"]:
            return {"qualified": False, "strict_p_status": "unqualified", "reason": "resource_records_mismatch"}

        b_ev = zd.get("baseline_events")
        c_ev = zd.get("candidate_events")
        if not (isinstance(b_ev, list) and b_ev and isinstance(c_ev, list) and c_ev):
            return {"qualified": False, "strict_p_status": "unqualified", "reason": "missing_event_evidence"}
        if b_ev != c_ev:
            return {"qualified": False, "strict_p_status": "unqualified", "reason": "events_mismatch"}

        aa_ok, _ = _valid_aa_pairs(zd.get("aa_smoke_pairs"))
        if not aa_ok:
            return {"qualified": False, "strict_p_status": "unqualified", "reason": "missing_or_invalid_aa_smoke_pairs"}

        return {"qualified": True, "strict_p_status": "pass", "basis": "bound_zero_diff_isa"}

    # 4. Path B: Preregistered calibrated device-timestamp ABBA/BAAB with raw paired timings (§2.1).
    domain = receipt.get("timing_domain")
    if domain != "device_timestamp":
        return {
            "qualified": False,
            "strict_p_status": "unqualified",
            "reason": f"timing_domain={domain!r}_is_not_device_timestamp",
        }
    abba = receipt.get("abba")
    if not isinstance(abba, dict):
        return {"qualified": False, "strict_p_status": "unqualified", "reason": "missing_abba_evidence"}

    blocks = abba.get("blocks")
    if not isinstance(blocks, list) or len(blocks) < 3:
        return {"qualified": False, "strict_p_status": "unqualified", "reason": f"insufficient_raw_abba_blocks:{len(blocks) if isinstance(blocks, list) else None!r}"}
    if "n_blocks" in abba and (type(abba["n_blocks"]) is not int or abba["n_blocks"] != len(blocks)):
        return {"qualified": False, "strict_p_status": "unqualified", "reason": "contradictory_n_blocks"}

    block_ratios: list[float] = []
    for idx, blk in enumerate(blocks):
        if not isinstance(blk, dict):
            return {"qualified": False, "strict_p_status": "unqualified", "reason": f"invalid_block_{idx}"}
        order = blk.get("order")
        if order not in ("ABBA", "BAAB"):
            return {"qualified": False, "strict_p_status": "unqualified", "reason": f"invalid_block_order_{idx}:{order!r}"}
        a1, b1, b2, a2 = blk.get("a1_ms"), blk.get("b1_ms"), blk.get("b2_ms"), blk.get("a2_ms")
        if not (_finite_pos(a1) and _finite_pos(b1) and _finite_pos(b2) and _finite_pos(a2)):
            return {"qualified": False, "strict_p_status": "unqualified", "reason": f"non_positive_or_missing_device_timestamps_block_{idx}"}
        base_mean = 0.5 * (float(a1) + float(a2))
        cand_mean = 0.5 * (float(b1) + float(b2))
        block_ratios.append(base_mean / cand_mean)

    aa_ok, _ = _valid_aa_pairs(abba.get("aa_pairs"))
    if not aa_ok:
        return {"qualified": False, "strict_p_status": "unqualified", "reason": "missing_or_invalid_raw_aa_pairs"}

    threshold = abba.get("threshold", 0.99)
    if not _finite_pos(threshold) or float(threshold) < 0.99:
        return {"qualified": False, "strict_p_status": "unqualified", "reason": f"invalid_threshold:{threshold!r}"}

    seed = int(prereg["plan_sha256"][:8], 16)
    recomputed_speedup, recomputed_t_lcb, recomputed_b_lcb = _recompute_abba_bounds(block_ratios, seed=seed)

    # Reject claimed LCBs that contradict (inflate beyond tolerance) the independently recomputed bounds.
    if "student_t_lcb" in abba:
        if not _finite_pos(abba["student_t_lcb"]) or float(abba["student_t_lcb"]) > recomputed_t_lcb + 1e-3:
            return {"qualified": False, "strict_p_status": "unqualified", "reason": "contradictory_claimed_student_t_lcb"}
    if "bootstrap_lcb" in abba:
        if not _finite_pos(abba["bootstrap_lcb"]) or float(abba["bootstrap_lcb"]) > recomputed_b_lcb + 1e-3:
            return {"qualified": False, "strict_p_status": "unqualified", "reason": "contradictory_claimed_bootstrap_lcb"}

    if recomputed_t_lcb < float(threshold) or recomputed_b_lcb < float(threshold):
        return {
            "qualified": False,
            "strict_p_status": "inconclusive",
            "reason": "recomputed_lcb_below_threshold",
            "recomputed_speedup": round(recomputed_speedup, 6),
            "recomputed_t_lcb": round(recomputed_t_lcb, 6),
            "recomputed_bootstrap_lcb": round(recomputed_b_lcb, 6),
        }
    return {
        "qualified": True,
        "strict_p_status": "pass",
        "basis": "device_timestamp_abba",
        "recomputed_speedup": round(recomputed_speedup, 6),
        "recomputed_t_lcb": round(recomputed_t_lcb, 6),
        "recomputed_bootstrap_lcb": round(recomputed_b_lcb, 6),
    }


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
            if k in _PROVENANCE_AND_P_SUBTREES:
                # Validated by strict typed #741 / #746 schemas in validate_strict_p_qualification().
                continue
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
    if not (isinstance(value, (int, float)) and not isinstance(value, bool)):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, ValueError, TypeError):
        return False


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
    if not _finite_num(bucket.get("ms_step")) or bucket["ms_step"] < 0:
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


def _reject_nonfinite_constant(token: str):
    raise ValueError(f"non-standard JSON constant not allowed: {token!r}")


def _strict_json_loads(text: str):
    """Parse strict RFC 8259 JSON (rejecting NaN, Infinity, -Infinity)."""
    return json.loads(text, parse_constant=_reject_nonfinite_constant)


def _all_numbers_finite(obj) -> bool:
    """Iteratively reject NaN, +/-Infinity, and float-overflowing ints anywhere in parsed JSON."""
    stack = [obj]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, (bool, str)):
            continue
        if isinstance(cur, (int, float)):
            if not _finite_num(cur):
                return False
        elif isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
        else:
            return False
    return True


def _receipt_exists_on_disk(bucket: dict, root: Path, baseline_doc: dict | None = None) -> bool:
    """True only for a readable strict JSON dict receipt that passes both structural checks
    AND strict #741/#746 provenance + device-timestamp/zero-diff P qualification."""
    receipt = bucket.get("receipt")
    if not isinstance(receipt, str) or not receipt.strip():
        return False
    p = Path(receipt)
    if not p.is_absolute():
        p = root / p
    try:
        if not p.is_file():
            return False
        data = _strict_json_loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return False
    if not isinstance(data, dict) or not data:
        return False
    if not _all_numbers_finite(data):
        return False
    if _value_has_failure(data):
        return False
    has_evidence = False
    for key in _RECEIPT_EVIDENCE_KEYS:
        if key not in data:
            continue
        val = data[key]
        if isinstance(val, bool):
            if val is True:
                has_evidence = True
                break
        elif isinstance(val, (int, float)):
            if _finite_pos(val):
                has_evidence = True
                break
        elif isinstance(val, str):
            if _PASS_STATUS_RE.match(val.strip()):
                has_evidence = True
                break
        elif isinstance(val, dict):
            if val:
                has_evidence = True
                break
        elif isinstance(val, list):
            if (
                val
                and all(item is not None and item is not False for item in val)
                and all(_PASS_STATUS_RE.match(item.strip()) for item in val if isinstance(item, str))
            ):
                has_evidence = True
                break
    if not has_evidence:
        return False
    # Enforce #741 matched provenance + #746 strict P/G2 qualification at the promotion boundary.
    p_res = validate_strict_p_qualification(data, baseline_doc=baseline_doc)
    return p_res.get("qualified") is True


def _bucket_interval(bucket: dict) -> tuple[bool, tuple[float, float] | None]:
    """Return (valid, (start_ms, end_ms) | None) for optional measured device intervals."""
    pairs = (("start_ms", "end_ms"), ("t0_ms", "t1_ms"))
    for sk, ek in pairs:
        has_s = sk in bucket and bucket[sk] is not None
        has_e = ek in bucket and bucket[ek] is not None
        if not has_s and not has_e:
            continue
        if not (has_s and has_e):
            return False, None
        s, e = bucket[sk], bucket[ek]
        if not (_finite_num(s) and _finite_num(e)):
            return False, None
        sf, ef = float(s), float(e)
        if sf < 0.0 or ef < sf:
            return False, None
        return True, (sf, ef)
    return True, None


def _union_interval_ms(intervals: list[tuple[float, float]]) -> float:
    """Measure overlapping device intervals once via exact interval union."""
    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    total = 0.0
    cur_s, cur_e = ordered[0]
    for s, e in ordered[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def _bucket_attribution_key(
    bucket: dict, mname: str, bname: str, interval: tuple[float, float] | None
) -> tuple[bool, tuple | None]:
    """Attribution identity at stage/run/launch/bucket/receipt grain.

    Restricts optional identity fields to supported scalar/finite types (None, str,
    finite int/float excluding bool) so malformed JSON containers (e.g. run_id: [],
    receipt: {}) fail validation explicitly instead of raising TypeError.
    """
    if not isinstance(mname, str) or not isinstance(bname, str):
        return False, None
    extras: list = []
    for k in _BUCKET_IDENTITY_KEYS:
        v = bucket.get(k)
        if v is None:
            extras.append(None)
        elif isinstance(v, str):
            extras.append(("str", v))
        elif isinstance(v, bool):
            return False, None
        elif isinstance(v, (int, float)):
            if not _finite_num(v):
                return False, None
            extras.append(("num", float(v)))
        else:
            return False, None
    return True, (mname, bname, interval, tuple(extras))


def compute_shares(
    row: dict,
    ledger_kind: str,
    manifest_map: dict,
    root: Path | None = None,
    baseline_doc: dict | None = None,
) -> tuple:
    """Return (S_contracted, S_g2_passed) using exact consensus-plan formulas.

    S_contracted = T_G1 / T_total_dev (full T_total_dev denominator).
    S_g2_passed  = T_G2_nonfallback / T_G1, or None when T_G1 == 0 or no verified
    G2-passed evidence exists (never 0.0 when there is no G2 evidence).

    Fail-closed numeric/coverage invariants (#762):
    - Non-finite or invalid denominator or bucket ms_step rejects shares (None, None).
    - Demonstrably repeated attribution identities cannot be counted twice -> (None, None).
    - Overlapping device intervals with explicit [start_ms, end_ms] / [t0_ms, t1_ms] are
      unioned so overlap is attributed once.
    - Coverage exceeding T_total_dev beyond _COVERAGE_ROUNDING_TOL (e.g. 120% without
      interval union) is never clamped to 1.0 -> returns (None, None) as unavailable.
    """
    if root is None:
        root = _DEFAULT_ROOT
    root = Path(root)
    if isinstance(manifest_map, list):
        manifest_map = {m["name"]: m for m in manifest_map if isinstance(m, dict) and isinstance(m.get("name"), str)}
    t_total = row.get("t_total_dev_ms_step")
    if not _finite_pos(t_total):
        return None, None
    t_total_f = float(t_total)

    raw_buckets = row.get("g2_buckets")
    if raw_buckets is not None and not isinstance(raw_buckets, list):
        return None, None
    buckets = raw_buckets if isinstance(raw_buckets, list) else []
    oracles_map = _load_oracle_map(root)

    # Reject any poisoned (non-finite / negative / bool) bucket ms_step before accumulating.
    for b in buckets:
        if isinstance(b, dict) and "ms_step" in b and b["ms_step"] is not None:
            if not _finite_num(b["ms_step"]) or float(b["ms_step"]) < 0.0:
                return None, None

    contracted_sum = 0.0
    g2_sum = 0.0
    g2_evidence = False
    seen_keys: set[tuple] = set()
    contracted_intervals: list[tuple[float, float]] = []
    g2_intervals: list[tuple[float, float]] = []
    saw_with_interval = False
    saw_without_interval = False

    for b in buckets:
        ok, manifest = _contracted_bucket_ok(b, manifest_map, ledger_kind, root=root, oracles_map=oracles_map)
        if not ok:
            continue
        # Missing contracted defaults to False (never counted in numerator or denominator).
        if b.get("contracted") is not True:
            continue
        iv_ok, iv = _bucket_interval(b)
        if not iv_ok:
            return None, None
        mname = _bucket_manifest_name(b) or ""
        bname = str(
            b.get("workload_bucket") or b.get("bucket_name") or b.get("bucket_id")
            or b.get("bucket") or b.get("name") or ""
        )
        key_ok, attr_key = _bucket_attribution_key(b, mname, bname, iv)
        if not key_ok or attr_key is None or attr_key in seen_keys:
            return None, None
        seen_keys.add(attr_key)

        ms = float(b["ms_step"])
        if iv is not None:
            iv_dur = iv[1] - iv[0]
            if abs(iv_dur - ms) > max(1e-3, _COVERAGE_ROUNDING_TOL * max(1.0, iv_dur, ms)):
                return None, None
            saw_with_interval = True
            contracted_intervals.append(iv)
        else:
            saw_without_interval = True
        contracted_sum += ms
        if not math.isfinite(contracted_sum):
            return None, None
        if (
            b.get("g2_passed") is True
            and manifest.get("status") == "stable"
            and _receipt_exists_on_disk(b, root, baseline_doc=baseline_doc)
        ):
            g2_sum += ms
            if not math.isfinite(g2_sum):
                return None, None
            if iv is not None:
                g2_intervals.append(iv)
            g2_evidence = True

    if saw_with_interval and saw_without_interval:
        # Mixed timed/untimed buckets cannot prove disjointness even when sum <= 100%
        # (e.g. 40ms explicit interval + 40ms unattributed record can share the same 40ms).
        # Fail closed as unavailable until all attributed buckets carry explicit intervals (#762).
        return None, None
    elif saw_with_interval:
        contracted_cov = _union_interval_ms(contracted_intervals)
        g2_cov = _union_interval_ms(g2_intervals) if g2_evidence else 0.0
    else:
        contracted_cov = contracted_sum
        g2_cov = g2_sum

    if not (math.isfinite(contracted_cov) and math.isfinite(g2_cov)):
        return None, None
    if contracted_cov > t_total_f * (1.0 + _COVERAGE_ROUNDING_TOL):
        # Impossible (>100%) device-time coverage: never clamp 120% -> 100%; report unavailable.
        return None, None
    if g2_evidence and g2_cov > contracted_cov * (1.0 + _COVERAGE_ROUNDING_TOL):
        return None, None

    raw_sc = contracted_cov / t_total_f
    if not math.isfinite(raw_sc):
        return None, None
    s_contracted = round(1.0 if raw_sc > 1.0 else raw_sc, 6)
    if g2_evidence and contracted_cov > 0.0:
        raw_sg2 = g2_cov / contracted_cov
        if not math.isfinite(raw_sg2):
            return None, None
        s_g2 = round(1.0 if raw_sg2 > 1.0 else raw_sg2, 6)
    else:
        s_g2 = None
    return s_contracted, s_g2


def _phase2_gap_reason(row: dict, ledger_kind: str, s_g2, v2: bool = False) -> str | None:
    reasons = []
    fam = row.get("family")
    t_total = row.get("t_total_dev_ms_step")
    t_missing = not _num(t_total) or not math.isfinite(t_total) or t_total <= 0
    if fam == "nemochonk" and v2:
        reasons.append(
            "nemochonk waiver host_ram_unavailable_on_6card_lab preserved (15 GiB host RAM cannot hold host-RAM expert offload; "
            "pinned Wave-NC7 receipt results/nemochonk-1x-wave7.md on steve-b70s)"
        )
    elif t_missing:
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
    if ledger_kind == "optin" and fam in ("dense", "mla_moe") and not (v2 and not t_missing):
        reasons.append(fam + " Opt-In arm GraphProf device spans unmeasured (Wave-73A GraphProf covered Lossless arm only; Wave-73D2 Opt-In GraphProf)")
    if ledger_kind == "optin" and fam in ("ltx25", "minimax_h3") and not (v2 and not t_missing):
        reasons.append(fam + " Opt-In VAE/DiT device spans also missing (Wave-73D2)")
    if not t_missing and row.get("S_contracted") is None and row.get("g2_buckets"):
        reasons.append("S_contracted unavailable: bucket attribution failed finite/deduplication/coverage checks (#762)")
    if s_g2 is None:
        if fam in ("dense", "mla_moe") and ledger_kind == "lossless" and not t_missing:
            reasons.append("GraphProf decode spans lack measured G2-passed header buckets and op-level G2 attribution (experimental G0 manifests excluded; Wave-73D2 op-level buckets)")
        else:
            reasons.append("S_g2_passed is null: contracted buckets lack measured G2 receipts from stable manifests (unverified/experimental manifests never counted)")
    return "; ".join(reasons) if reasons else None


def _build_row(
    base_row: dict,
    ledger_kind: str,
    phase2a: dict,
    manifest_map: dict,
    root: Path | None = None,
    baseline_doc: dict | None = None,
) -> dict:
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

    # Wire #741 fallback accounting resolution directly at row build time.
    # Preserves historical rows verbatim when explicit status/metrics are already consistent,
    # and enforces null share whenever the device denominator is absent.
    fallback_resolved = resolve_native_fallback(row, row.get("t_total_dev_ms_step"))
    row["native_fallback_status"] = fallback_resolved["native_fallback_status"]
    row["native_fallback_ms_step"] = fallback_resolved["native_fallback_ms_step"]
    row["native_fallback_share"] = fallback_resolved["native_fallback_share"]

    # Wire #741 provenance + #746 strict P/G2 qualification directly at coverage promotion boundary.
    s_contracted, s_g2 = compute_shares(row, ledger_kind, manifest_map, root=root, baseline_doc=baseline_doc)
    row["S_contracted"] = s_contracted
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
        "native_fallback_status": row.get("native_fallback_status"),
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


def _is_rc0(v) -> bool:
    return type(v) is int and v == 0


def _finite_pos(v) -> bool:
    if not _num(v):
        return False
    try:
        return math.isfinite(v) and v > 0
    except (OverflowError, ValueError, TypeError):
        return False


def _finite_num(v) -> bool:
    if not _num(v):
        return False
    try:
        return math.isfinite(v)
    except (OverflowError, ValueError, TypeError):
        return False


def _norm_ledger_kind(val) -> str | None:
    if val in ("lossless", "lossless_ledger"):
        return "lossless"
    if val in ("optin", "optin_ledger"):
        return "optin"
    return None


def _quality_token(q) -> str | None:
    if not isinstance(q, str):
        return None
    parts = q.split()
    return parts[0] if parts else None


def _base_mode_tokens(base_row: dict) -> set[str]:
    return {m.strip().lower() for m in _token_values(str(base_row.get("flags") or ""), "mode") if m.strip()}


def _phase2d2_incomplete_bad(obj: dict) -> bool:
    if not isinstance(obj, dict) or "incomplete_steps" not in obj:
        return False
    v = obj["incomplete_steps"]
    return not (type(v) is int and v == 0)


def _has_bad_incomplete_steps(x) -> bool:
    """Iteratively find nonzero or non-int/bool/None incomplete_steps anywhere in nested dicts/lists."""
    stack = [x]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            if _phase2d2_incomplete_bad(cur):
                return True
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
    return False


def _breakdown_ok(b) -> bool:
    if b is None:
        return True
    if not isinstance(b, dict):
        return False
    stack = [b]
    while stack:
        x = stack.pop()
        if x is None or isinstance(x, (bool, str)):
            continue
        if isinstance(x, (int, float)):
            if not _finite_num(x):
                return False
        elif isinstance(x, dict):
            if "g2_buckets" in x or _phase2d2_incomplete_bad(x):
                return False
            stack.extend(x.values())
        elif isinstance(x, list):
            stack.extend(x)
        else:
            return False
    return True


def _video_switches_ok(entry: dict, runs: tuple, ledger_kind: str, base_row: dict) -> bool:
    """Per-run observed switches on BOTH prof0 and prof1 must match pinned arm (no top-level/flag fallback)."""
    fam = str(base_row.get("family") or "")
    flags_tokens = set(str(base_row.get("flags") or "").split())
    switches = entry.get("switches") if isinstance(entry.get("switches"), dict) else {}
    run_list = [r for r in runs if isinstance(r, dict)]
    if len(run_list) != 2:
        return False

    if fam == "ltx25":
        expected = False if ledger_kind == "lossless" else True
        base_flag = "--no-256grf" if expected is False else "--256grf"
        other_flag = "--256grf" if expected is False else "--no-256grf"
        if base_flag not in flags_tokens or other_flag in flags_tokens:
            return False
        # Top-level / switches fields are checked for contradiction only, never as a substitute.
        for src in (entry, switches):
            for key in ("use_l0_256grf_gemm", "use_256grf"):
                if key in src and (type(src[key]) is not bool or src[key] is not expected):
                    return False
        for run in run_list:
            found = False
            for key in ("use_l0_256grf_gemm", "use_256grf"):
                if key in run:
                    if type(run[key]) is not bool or run[key] is not expected:
                        return False
                    found = True
            if not found:
                return False
        return True

    if fam == "minimax_h3":
        has_bf16 = "--vae-bf16" in flags_tokens
        if ledger_kind == "lossless" and has_bf16:
            return False
        if ledger_kind == "optin" and not has_bf16:
            return False
        expected = has_bf16
        for src in (entry, switches):
            if "vae_bf16" in src and (type(src["vae_bf16"]) is not bool or src["vae_bf16"] is not expected):
                return False
        for run in run_list:
            if "vae_bf16" not in run or type(run["vae_bf16"]) is not bool or run["vae_bf16"] is not expected:
                return False
        return True

    return True


def _phase2d2_pick(entry: dict, runs: tuple, key: str):
    if key in entry:
        return entry[key]
    for run in runs:
        if isinstance(run, dict) and key in run:
            return run[key]
    return None


def _phase2d2_kv_ok(kv, ledger_kind: str, base_row: dict) -> bool:
    modality = base_row.get("modality", "llm")
    if modality == "video":
        return kv is None
    base_kv = base_row.get("kv")
    return isinstance(kv, str) and bool(kv.strip()) and isinstance(base_kv, str) and kv == base_kv


def _phase2d2_mode_ok(mode, ledger_kind: str, base_row: dict) -> bool:
    if not isinstance(mode, str) or not mode.strip():
        return False
    m = mode.strip().lower()
    if base_row.get("modality", "llm") == "video":
        fam = str(base_row.get("family") or "")
        if fam == "ltx25":
            return m in (("exact", "lossless") if ledger_kind == "lossless" else ("exact", "optin"))
        if fam == "minimax_h3":
            return m in (("exact", "lossless") if ledger_kind == "lossless" else ("lossy", "optin"))
    base_modes = _base_mode_tokens(base_row)
    if not base_modes:
        return False
    if ledger_kind == "lossless":
        return m == "lossless" and m in base_modes
    return m in base_modes


def validate_phase2d2_record(entry: dict, ledger_kind: str, base_row: dict) -> tuple[bool, str | None]:
    """Fail-closed validation of one Phase 2D2 measurement record for `ledger_kind` against its baseline row.

    Returns (True, None) only when every check passes; otherwise (False, reason). Never raises on bad field types.
    """
    try:
        if not isinstance(entry, dict):
            return False, "measurement entry is not a JSON object"
        if ledger_kind not in ("lossless", "optin"):
            return False, f"invalid ledger kind {ledger_kind!r}"
        if not isinstance(base_row, dict):
            return False, "missing target baseline row"
        if ledger_kind == "lossless" and _quality_token(base_row.get("quality_class")) != "EXACT":
            return False, "target lossless baseline row is not EXACT"

        modality = base_row.get("modality", "llm")
        fam = str(base_row.get("family") or "")
        if "family" in entry and entry["family"] != base_row.get("family"):
            return False, f"entry family {entry.get('family')!r} disagrees with target {base_row.get('family')!r}"
        if "ledger" in entry and _norm_ledger_kind(entry["ledger"]) != ledger_kind:
            return False, f"entry ledger {entry.get('ledger')!r} does not match {ledger_kind}"

        prof0 = entry.get("prof0")
        prof1 = entry.get("prof1")
        if not isinstance(prof0, dict) or not isinstance(prof1, dict):
            return False, "both prof0 and prof1 run objects are required"
        runs = (prof1, prof0)
        for name, run in (("prof0", prof0), ("prof1", prof1)):
            if not _is_rc0(run.get("rc")):
                return False, f"{name} rc={run.get('rc')!r} != 0"
            for fk in ("journal_new_faults", "new_gpu_faults", "journal_new_errors"):
                if not _is_rc0(run.get(fk)):
                    return False, f"{name} {fk}={run.get(fk)!r} missing/non-int/bool/nonzero"
            if run.get("journal_available") is not True:
                return False, f"{name} journal_available is not True"
            if run.get("aborted_fast_fail"):
                return False, f"{name} aborted_fast_fail is set"
            if _phase2d2_incomplete_bad(run):
                return False, f"{name} has nonzero/invalid incomplete_steps"
        if not _is_rc0(prof0.get("prof_lines")) and ("prof_lines" in prof0):
            return False, f"prof0 prof_lines={prof0.get('prof_lines')!r} != 0"
        if isinstance(prof0.get("prof_parsed"), dict) and prof0["prof_parsed"]:
            return False, "prof0 contains B70_PROF profiler lines (B70_PROF=0 contamination)"
        if "rc" in entry and not _is_rc0(entry["rc"]):
            return False, f"record rc={entry.get('rc')!r} != 0"
        if _phase2d2_incomplete_bad(entry) or _has_bad_incomplete_steps(entry):
            return False, "record has nonzero/invalid incomplete_steps (nested checked)"

        # Per-run observed mode required on BOTH prof0 and prof1 (never top-level/expected fallback).
        for name, run in (("prof1", prof1), ("prof0", prof0)):
            if "mode" not in run or not _phase2d2_mode_ok(run.get("mode"), ledger_kind, base_row):
                return False, f"{name} observed mode {run.get('mode')!r} missing or does not match target {ledger_kind} ledger"
        mode = prof1.get("mode")
        if prof0["mode"].strip().lower() != str(mode).strip().lower():
            return False, f"prof0 mode {prof0['mode']!r} disagrees with prof1 mode {prof1.get('mode')!r}"
        for name, run in (("entry", entry), ("prof1", prof1), ("prof0", prof0)):
            if name == "entry" and "mode" not in run:
                continue
            if "mode" in run and not _phase2d2_mode_ok(run["mode"], ledger_kind, base_row):
                return False, f"{name} mode={run['mode']!r} does not match target {ledger_kind} ledger"
            if isinstance(run.get("mode"), str) and run["mode"].strip().lower() != str(mode).strip().lower():
                return False, f"{name} mode={run['mode']!r} disagrees with observed run mode {mode!r}"
            for nkey in ("numerics_mode",):
                if nkey in run and run[nkey] is not None:
                    nm = run[nkey]
                    if not isinstance(nm, str) or not nm.strip():
                        return False, f"{name} {nkey}={nm!r} invalid"
                    ml = nm.strip().lower()
                    ok_nm = (ml in ("lossless", "exact")) if ledger_kind == "lossless" else (ml == str(mode).strip().lower() or ml in _base_mode_tokens(base_row))
                    if not ok_nm:
                        return False, f"{name} {nkey}={nm!r} does not match {ledger_kind} mode {mode!r}"

        pinned_qtok = _quality_token(base_row.get("quality_class")) or ("EXACT" if ledger_kind == "lossless" else None)
        for name, obj in (("entry", entry), ("prof1", prof1), ("prof0", prof0)):
            if "quality_class" in obj:
                qt = _quality_token(obj["quality_class"])
                if qt is None or (pinned_qtok is not None and qt != pinned_qtok):
                    return False, f"{name} quality_class {obj['quality_class']!r} does not match pinned {pinned_qtok!r}"

        # Per-run observed kv required on BOTH prof0 and prof1 for LLMs (never top-level fallback).
        kv = prof1.get("kv")
        for name, run in (("prof1", prof1), ("prof0", prof0)):
            if modality == "video":
                if "kv" in run and run["kv"] is not None:
                    return False, f"{name} video kv must be None, got {run['kv']!r}"
            elif not _phase2d2_kv_ok(run.get("kv"), ledger_kind, base_row):
                return False, f"{name} kv {run.get('kv')!r} does not match pinned LLM kv {base_row.get('kv')!r}"
        if "kv" in entry:
            if modality == "video":
                if entry["kv"] is not None:
                    return False, f"entry video kv must be None, got {entry['kv']!r}"
            elif not _phase2d2_kv_ok(entry["kv"], ledger_kind, base_row):
                return False, f"entry kv {entry['kv']!r} does not match pinned LLM kv {base_row.get('kv')!r}"

        if ledger_kind == "lossless" and modality != "video":
            exp_sha = base_row.get("tokens_sha256")
            if not isinstance(exp_sha, str) or not exp_sha.strip():
                return False, "lossless LLM baseline tokens_sha256 missing"
            top_sha = entry.get("tokens_sha256")
            if not isinstance(top_sha, str) or not top_sha or top_sha != exp_sha:
                return False, "top-level tokens_sha256 missing or does not match Phase 0c baseline"
            for name, run in (("prof0", prof0), ("prof1", prof1)):
                sha = run.get("tokens_sha256")
                if not isinstance(sha, str) or not sha or sha != exp_sha:
                    return False, f"{name} tokens_sha256 does not match Phase 0c baseline"

        # Every supplied t_total_dev_ms_step is validated; denominator NEVER falls back to prof0.
        for name, obj in (("entry", entry), ("prof1", prof1), ("prof0", prof0)):
            if "t_total_dev_ms_step" in obj and not _finite_pos(obj["t_total_dev_ms_step"]):
                return False, f"{name} t_total_dev_ms_step {obj['t_total_dev_ms_step']!r} is not finite positive"
        t_total = entry["t_total_dev_ms_step"] if "t_total_dev_ms_step" in entry else prof1.get("t_total_dev_ms_step")
        if not _finite_pos(t_total):
            return False, f"t_total_dev_ms_step {t_total!r} missing/invalid on entry and prof1 (prof0 never used)"

        b = entry.get("dev_prof_breakdown")
        if not _breakdown_ok(b):
            return False, "dev_prof_breakdown contains invalid/nonfinite numbers or g2_buckets"
        if _phase2d2_incomplete_bad(b or {}):
            return False, "dev_prof_breakdown has nonzero/invalid incomplete_steps"

        if modality == "video":
            if not _video_switches_ok(entry, runs, ledger_kind, base_row):
                return False, f"video switches do not match pinned {fam} {ledger_kind} arm"
            if not isinstance(b, dict) or not _finite_pos(b.get("video_vae_ms")) or not _finite_pos(b.get("dit_dev_ms_step")):
                return False, "video measurement requires finite positive DiT and Video VAE device spans"
            for dk in ("dit_dev_ms_total", "audio_vae_ms"):
                if dk in b and b[dk] is not None and not _finite_pos(b[dk]):
                    return False, f"video breakdown {dk}={b[dk]!r} invalid/nonpositive"
            for subkey in ("video_vae_stages_ms", "op_buckets_ms_step"):
                sub = b.get(subkey)
                if sub is not None:
                    if not isinstance(sub, dict):
                        return False, f"video breakdown {subkey} is not a dict"
                    for sk, sv in sub.items():
                        if sv is not None and not _finite_pos(sv):
                            return False, f"video breakdown {subkey}.{sk}={sv!r} not finite positive"
            oh0 = prof0.get("output_hashes")
            oh1 = prof1.get("output_hashes")
            for name, run in (("prof1", prof1), ("prof0", prof0)):
                if run.get("receipt_ok") is not True:
                    return False, f"{name} receipt ok is not True"
                oh = run.get("output_hashes")
                if not isinstance(oh, dict) or not oh or not all(isinstance(v, str) and bool(v.strip()) for v in oh.values()):
                    return False, f"{name} output_hashes missing/empty/invalid"
            if oh0 != oh1:
                return False, "prof0 and prof1 output_hashes do not match"
        return True, None
    except (TypeError, ValueError, KeyError, IndexError, OverflowError) as exc:
        return False, f"validation exception {type(exc).__name__}: {exc}"


def _iter_phase2d2_records(data: dict) -> list[tuple[str, str | None, dict]]:
    """Normalize supported Phase 2D2 JSON layouts into (family, ledger_kind_or_None, entry) tuples.

    `ledger_kind` is None when no valid exact ledger identity exists (never guessed by trying both ledgers).
    """
    out: list[tuple[str, str | None, dict]] = []
    if not isinstance(data, dict):
        return out

    def resolve_lkind(slot_lkind: str | None, entry: dict) -> str | None:
        lk = slot_lkind if slot_lkind in ("lossless", "optin") else None
        if "ledger" in entry:
            norm = _norm_ledger_kind(entry["ledger"])
            if norm is None or (lk is not None and norm != lk):
                return None
            lk = norm
        if "family" in entry and not isinstance(entry["family"], str):
            return None
        return lk

    def collect_fam_map(fmap: dict) -> None:
        for fam, fval in fmap.items():
            if not isinstance(fam, str) or not isinstance(fval, dict):
                continue
            matched_arm = False
            for akey, lkind in (("lossless", "lossless"), ("lossless_ledger", "lossless"), ("optin", "optin"), ("optin_ledger", "optin")):
                if isinstance(fval.get(akey), dict):
                    entry = fval[akey]
                    out.append((fam, resolve_lkind(lkind, entry), entry))
                    matched_arm = True
            if not matched_arm and any(k in fval for k in ("t_total_dev_ms_step", "prof1", "prof0", "ledger")):
                out.append((fam, resolve_lkind(None, fval), fval))

    fams = data.get("families")
    if isinstance(fams, dict):
        collect_fam_map(fams)
    reserved = {
        "schema", "wave", "part", "started_at", "finished_at", "updated_at", "config", "summary",
        "family_preflights", "preflight", "families", "measurements", "skipped", "failures",
    }
    for fam, fval in data.items():
        if isinstance(fam, str) and fam not in reserved and isinstance(fval, dict):
            if any(isinstance(fval.get(k), dict) for k in ("lossless", "lossless_ledger", "optin", "optin_ledger")):
                collect_fam_map({fam: fval})
    meas = data.get("measurements")
    if isinstance(meas, list):
        for rec in meas:
            if isinstance(rec, dict) and isinstance(rec.get("family"), str):
                out.append((rec["family"], resolve_lkind(None, rec), rec))
    for key, lkind in (("lossless", "lossless"), ("lossless_ledger", "lossless"), ("optin", "optin"), ("optin_ledger", "optin")):
        section = data.get(key)
        if isinstance(section, dict):
            for fam, entry in section.items():
                if isinstance(fam, str) and isinstance(entry, dict):
                    out.append((fam, resolve_lkind(lkind, entry), entry))
        elif isinstance(section, list):
            for entry in section:
                if isinstance(entry, dict) and isinstance(entry.get("family"), str):
                    out.append((entry["family"], resolve_lkind(lkind, entry), entry))
    return out


def _load_phase2d2(phase2d2, default_source: str | None = None) -> tuple[dict, str]:
    """Return (data, source_label). Missing/unreadable/unparseable explicit path fails closed with ValueError."""
    if isinstance(phase2d2, (str, Path)):
        p = Path(phase2d2)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"cannot read --phase2d2 JSON {p}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"--phase2d2 JSON {p} is not a JSON object")
        return data, (default_source or str(p))
    if not isinstance(phase2d2, dict):
        raise ValueError("--phase2d2 must be a JSON object or path to one")
    src = phase2d2.get("source_receipt") if isinstance(phase2d2.get("source_receipt"), str) else None
    return phase2d2, (default_source or src or "phase2d2-inline")


def _apply_phase2d2_to_row(row: dict, ledger_kind: str, entry: dict, source_label: str, manifest_map: dict, root: Path | None,
                           base_row: dict | None = None, baseline_doc: dict | None = None) -> None:
    prof1 = entry.get("prof1") if isinstance(entry.get("prof1"), dict) else {}
    t_val = entry["t_total_dev_ms_step"] if "t_total_dev_ms_step" in entry else prof1.get("t_total_dev_ms_step")
    row["t_total_dev_ms_step"] = float(t_val)
    status = entry.get("t_total_dev_status")
    row["t_total_dev_status"] = status if isinstance(status, str) and status.strip() else "measured_phase2d2_device_timestamps"
    row["source_receipt"] = entry.get("source_receipt") if isinstance(entry.get("source_receipt"), str) and entry["source_receipt"] else source_label

    # Clear stale Wave-73A accounting before applying only fresh values from THIS phase2d2 record.
    row.pop("graphprof_lossless", None)
    for k in ("gpu_busy_ms_step", "unattributed_gap_ms_step", "collective_waits_ms_step", "h2d_staging_ms_step"):
        row[k] = None

    is_deepseek = row.get("family") == "deepseek41"
    breakdown = entry.get("dev_prof_breakdown")
    if isinstance(breakdown, dict):
        clean_bd = {k: v for k, v in breakdown.items() if k != "g2_buckets"}
        row["dev_prof_breakdown"] = clean_bd
        if not is_deepseek:
            for sk in ("collective_waits_ms_step", "h2d_staging_ms_step"):
                v = clean_bd.get(sk)
                if _finite_num(v):
                    row[sk] = v
    for k in ("collective_waits_ms_step", "h2d_staging_ms_step", "gpu_busy_ms_step", "unattributed_gap_ms_step"):
        if is_deepseek and k in ("collective_waits_ms_step", "h2d_staging_ms_step"):
            continue
        v = entry.get(k)
        if _finite_num(v):
            row[k] = v
    if is_deepseek:
        # DeepSeek host H2D staging / collective waits stay ONLY in dev_prof_breakdown diagnostics;
        # the ledger columns must never receive supplied or misattributed host values.
        row["collective_waits_ms_step"] = None
        row["h2d_staging_ms_step"] = None
    shares_input = dict(row)
    if isinstance(base_row, dict) and "g2_buckets" in base_row:
        shares_input["g2_buckets"] = base_row["g2_buckets"]
    s_c, s_g2 = compute_shares(shares_input, ledger_kind, manifest_map, root=root, baseline_doc=baseline_doc)
    row["S_contracted"] = s_c
    row["S_g2_passed"] = s_g2 if s_g2 is not None else None
    row["S_g2_passed_note"] = (
        "Null: no verified G2-passed evidence for this ledger (requires contracted EXACT/ledger-matched measured buckets from stable manifests with valid JSON verification/evidence receipts on disk). Experimental G0 manifests and unverified buckets excluded."
        if row["S_g2_passed"] is None else
        "T(G2-passing non-fallback contracted kernels) / T(G1-passing contracted kernels); only measured stable-manifest buckets with on-disk receipts count."
    )
    row["phase2_gap_reason"] = _phase2_gap_reason(row, ledger_kind, row["S_g2_passed"], v2=True)
    row["phase2d2_status"] = "merged"


def _run_safety_error(label: str, run) -> str | None:
    if not isinstance(run, dict):
        return f"{label} run record missing/not a JSON object"
    for fk in ("new_gpu_faults", "journal_new_faults", "journal_new_errors"):
        v = run.get(fk)
        if type(v) is not int or v != 0:
            return f"{label} {fk}={v!r} missing/non-int/bool/nonzero (strict integer 0 required)"
    if run.get("journal_available") is not True:
        return f"{label} journal_available={run.get('journal_available')!r} is not True"
    return None


def _iter_all_campaign_run_records(data: dict):
    """Yield (label, run_record) for every prof0/prof1/runs/flat-run record across ALL campaign records."""
    for fam, lkind, entry in _iter_phase2d2_records(data):
        label = f"record[{fam!r},{lkind!r}]"
        for rk in ("prof0", "prof1"):
            if rk in entry:
                yield f"{label}.{rk}", entry[rk]
        runs = entry.get("runs")
        if isinstance(runs, list):
            for i, r in enumerate(runs):
                yield f"{label}.runs[{i}]", r
        elif isinstance(runs, dict):
            for k, r in runs.items():
                yield f"{label}.runs[{k!r}]", r
        if "prof0" not in entry and "prof1" not in entry and ("rc" in entry or "new_gpu_faults" in entry):
            yield label, entry
        elif any(k in entry for k in ("new_gpu_faults", "journal_new_faults", "journal_new_errors")):
            yield label + ".self", entry
    cruns = data.get("runs")
    if isinstance(cruns, list):
        for i, r in enumerate(cruns):
            yield f"campaign.runs[{i}]", r
    elif isinstance(cruns, dict):
        for k, r in cruns.items():
            yield f"campaign.runs[{k!r}]", r


def _phase2d2_campaign_error(data: dict) -> str | None:
    """Whole-campaign fail-closed safety gate checked BEFORE any record merge is attempted."""
    if data.get("aborted") is not False:
        return f"campaign aborted={data.get('aborted')!r} (must be explicitly false)"
    if data.get("ok") is not True:
        return f"campaign ok={data.get('ok')!r} (must be True)"
    if data.get("journal_available") is not True:
        return f"campaign journal_available={data.get('journal_available')!r} is not True"
    for key in ("TOTAL_NEW_GPU_FAULTS", "TOTAL_NEW_JOURNAL_ERRORS"):
        v = data.get(key)
        if type(v) is not int or v != 0:
            return f"campaign {key}={v!r} missing/unknown/nonzero (strict integer 0 required)"
    for lk, uk in (("total_new_gpu_faults", "TOTAL_NEW_GPU_FAULTS"), ("total_new_journal_errors", "TOTAL_NEW_JOURNAL_ERRORS")):
        if lk in data and (type(data[lk]) is not int or data[lk] != data[uk]):
            return f"campaign {lk}={data.get(lk)!r} disagrees with {uk}"
    for label, run in _iter_all_campaign_run_records(data):
        rerr = _run_safety_error(label, run)
        if rerr is not None:
            return rerr
    return None


def _preserve_nemochonk_waiver(row_maps: dict) -> None:
    for kind, rows in row_maps.items():
        r = rows.get("nemochonk")
        if r is not None:
            r["status"] = "host_ram_unavailable_on_6card_lab"
            r["waiver"] = "host_ram_unavailable_on_6card_lab"
            r["pinned_receipt"] = "results/nemochonk-1x-wave7.md"
            r["source_receipt"] = "results/nemochonk-1x-wave7.md"
            r["t_total_dev_ms_step"] = None
            r["S_contracted"] = None
            r["S_g2_passed"] = None
            r["phase2_gap_reason"] = _phase2_gap_reason(r, kind, None, v2=True)


def _apply_phase2d2(doc: dict, phase2d2, manifest_map: dict, root: Path | None, source_label: str | None = None,
                    base_maps: dict | None = None, baseline_doc: dict | None = None) -> dict:
    data, src = _load_phase2d2(phase2d2, source_label)
    l_rows = {r["family"]: r for r in doc["lossless_ledger"]}
    o_rows = {r["family"]: r for r in doc["optin_ledger"]}
    row_maps = {"lossless": l_rows, "optin": o_rows}

    doc["schema"] = LEDGER_V2_SCHEMA
    doc["wave"] = "Wave-73D2"
    doc["part"] = "73D2"
    doc["inputs"]["phase2d2"] = src
    doc["phase2d2_campaign_rejected"] = False
    doc["phase2d2_merged_records"] = 0

    camp_err = _phase2d2_campaign_error(data)
    if camp_err is not None:
        reason = "rejected: campaign " + camp_err
        for rows in row_maps.values():
            for r in rows.values():
                if r["family"] != "nemochonk":
                    r["phase2d2_status"] = reason
                    r["phase2_gap_reason"] = _phase2_gap_reason(r, r["ledger"], r.get("S_g2_passed"), v2=True)
        _preserve_nemochonk_waiver(row_maps)
        doc["phase2d2_campaign_rejected"] = True
        doc["phase2d2_status"] = reason
        doc["phase2_gaps"] = build_phase2_gaps()
        return doc

    groups: dict[tuple[str, str], list[tuple[str | None, dict]]] = {}
    for fam, lkind, entry in _iter_phase2d2_records(data):
        if fam == "nemochonk":
            continue
        if lkind in ("lossless", "optin"):
            groups.setdefault((fam, lkind), []).append((lkind, entry))
        else:
            for kind in ("lossless", "optin"):
                groups.setdefault((fam, kind), []).append((None, entry))

    merged_count = 0
    unknown_families: set[str] = set()
    for (fam, kind), items in sorted(groups.items()):
        row = row_maps[kind].get(fam)
        if row is None:
            unknown_families.add(fam)
            continue
        if len(items) > 1:
            ok, reason = False, f"duplicate (family={fam!r}, ledger={kind!r}) records ({len(items)})"
        elif any(il is None for il, _ in items):
            ok, reason = False, "missing, unknown or contradictory ledger identification"
        else:
            brow = base_maps[kind].get(fam) if isinstance(base_maps, dict) and isinstance(base_maps.get(kind), dict) else None
            ok, reason = validate_phase2d2_record(items[0][1], kind, brow or row)
        if ok:
            brow = base_maps[kind].get(fam) if isinstance(base_maps, dict) and isinstance(base_maps.get(kind), dict) else None
            _apply_phase2d2_to_row(row, kind, items[0][1], src, manifest_map, root, base_row=brow, baseline_doc=baseline_doc)
            merged_count += 1
        else:
            row["phase2d2_status"] = "rejected: " + str(reason)
            row["phase2_gap_reason"] = _phase2_gap_reason(row, kind, row.get("S_g2_passed"), v2=True)

    _preserve_nemochonk_waiver(row_maps)
    doc["phase2d2_merged_records"] = merged_count
    doc["phase2d2_status"] = "merged" if merged_count else "no_records_merged"
    if unknown_families:
        doc["phase2d2_unknown_families"] = sorted(unknown_families)
    doc["summary"]["lossless_measured_t_total"] = sum(1 for r in doc["lossless_ledger"] if r["t_total_dev_ms_step"] is not None)
    doc["summary"]["optin_measured_t_total"] = sum(1 for r in doc["optin_ledger"] if r["t_total_dev_ms_step"] is not None)
    all_rows = doc["lossless_ledger"] + doc["optin_ledger"]
    doc["summary"]["s_contracted_non_null_rows"] = sum(1 for r in all_rows if r["S_contracted"] is not None)
    doc["summary"]["s_g2_passed_non_null_rows"] = sum(1 for r in all_rows if r["S_g2_passed"] is not None)

    # Dynamic phase2_gaps: clear resolved t_total_dev span items, keep remaining spans, S_g2_passed and nemochonk explicit.
    dyn_gaps: list[dict] = []
    for item in build_phase2_gaps():
        gid = item["id"]
        if gid == "nemochonk_host_ram_waiver":
            dyn_gaps.append(item)
        elif gid in ("inkling2_split_decode_prefill_draft", "deepseek41_ram_safe_device_span_and_optin", "ltx25_minimax_h3_dit_vae_spans"):
            rem_ledgers = []
            for led in item["ledgers"]:
                lkind = _norm_ledger_kind(led)
                rows = row_maps[lkind]
                def span_open(fam: str, r: dict) -> bool:
                    if not _finite_pos(r.get("t_total_dev_ms_step")) or r.get("phase2d2_status") != "merged":
                        return True
                    if fam in ("ltx25", "minimax_h3"):
                        b = r.get("dev_prof_breakdown")
                        if not isinstance(b, dict) or not _finite_pos(b.get("video_vae_ms")):
                            return True
                    return False
                if any(span_open(f, rows[f]) for f in item["families"] if f in rows):
                    rem_ledgers.append(led)
            if rem_ledgers:
                item["ledgers"] = rem_ledgers
                dyn_gaps.append(item)
        elif gid == "dense_mla_moe_optin_and_op_level_buckets":
            rem_t_ledgers = []
            for led in item["ledgers"]:
                lkind = _norm_ledger_kind(led)
                rows = row_maps[lkind]
                if any(not _finite_pos(rows[f].get("t_total_dev_ms_step")) for f in ("dense", "mla_moe") if f in rows):
                    rem_t_ledgers.append(led)
            item["t_total_dev_remaining_ledgers"] = rem_t_ledgers
            item["remaining_wave_73d2_item"] = (
                "Op-level G2 attribution to measured G2-passed stable-manifest header buckets remains for S_g2_passed; "
                + (("t_total_dev spans still missing on " + ", ".join(rem_t_ledgers) + ".") if rem_t_ledgers else "t_total_dev spans are now measured on both ledgers.")
            )
            dyn_gaps.append(item)
    s_g2_missing = [
        f"{r['family']}:{r['ledger']}" for r in all_rows
        if r["family"] != "nemochonk" and r.get("S_g2_passed") is None
    ]
    if s_g2_missing:
        dyn_gaps.append({
            "id": "s_g2_passed_verified_g2_receipts",
            "families": sorted({s.split(":", 1)[0] for s in s_g2_missing}),
            "rows": s_g2_missing,
            "remaining_wave_73d2_item": "S_g2_passed remains null until contracted buckets have verified G2 receipts from stable manifests on disk.",
        })
    doc["phase2_gaps"] = dyn_gaps
    return doc


def _validate_row_for_ledger(row: dict, ledger_kind: str) -> None:
    """Fail closed if a baseline row belongs to the other ledger/mode."""
    expected_tag = "lossless" if ledger_kind == "lossless" else "optin"
    row_ledger = row.get("ledger")
    if not isinstance(row_ledger, str) or row_ledger not in (expected_tag, expected_tag + "_ledger"):
        raise ValueError(f"row family {row.get('family')!r} has missing/invalid explicit ledger tag {row_ledger!r} for {ledger_kind}_ledger")
    if "mode" in row and row["mode"] != ledger_kind:
        raise ValueError(f"row family {row.get('family')!r} has mode {row['mode']!r} in {ledger_kind}_ledger")
    if "quality_class" in row and (not isinstance(row.get("quality_class"), str) or not row["quality_class"].split()):
        raise ValueError(f"blank/invalid quality_class {row.get('quality_class')!r} on family {row.get('family')!r}")
    if "t_total_dev_ms_step" in row and row["t_total_dev_ms_step"] is not None:
        if not _finite_pos(row["t_total_dev_ms_step"]):
            raise ValueError(
                f"row family {row.get('family')!r} has non-finite or invalid "
                f"t_total_dev_ms_step {row['t_total_dev_ms_step']!r} (use null for unmeasured)"
            )
    for num_key in (
        "gpu_busy_ms_step", "unattributed_gap_ms_step", "collective_waits_ms_step",
        "h2d_staging_ms_step", "native_fallback_ms_step", "native_fallback_share",
    ):
        if num_key in row and row[num_key] is not None and not _finite_num(row[num_key]):
            raise ValueError(
                f"row family {row.get('family')!r} has non-finite {num_key}={row[num_key]!r}"
            )
    if "native_fallback_status" in row and row["native_fallback_status"] is not None:
        nf_stat = row["native_fallback_status"]
        if not isinstance(nf_stat, str) or nf_stat not in FALLBACK_STATUSES:
            raise ValueError(
                f"row family {row.get('family')!r} has invalid native_fallback_status {nf_stat!r}"
            )
        if nf_stat.startswith("unavailable_") and (
            row.get("native_fallback_share") is not None or row.get("native_fallback_ms_step") is not None
        ):
            raise ValueError(
                f"row family {row.get('family')!r} has non-null fallback metric under {nf_stat!r}"
            )
        if nf_stat == "measured" and row.get("native_fallback_share") is not None and not _finite_pos(row.get("t_total_dev_ms_step")):
            raise ValueError(
                f"row family {row.get('family')!r} cannot report measured native_fallback_share without finite positive t_total_dev_ms_step"
            )
    flags = str(row.get("flags") or "") + " " + str(row.get("raw_decode_tail") or "")
    if ledger_kind == "lossless":
        mode_vals = _token_values(flags, "mode")
        if any(v != "lossless" for v in mode_vals):
            raise ValueError(f"Opt-In mode tokens {sorted(mode_vals)!r} on row family {row.get('family')!r} cannot enter lossless_ledger")
        kv_vals = _token_values(flags, "kv")
        if kv_vals and not kv_vals.issubset({"f16", "fp16", "bf16"}):
            raise ValueError(f"Opt-In KV tokens {sorted(kv_vals)!r} on row family {row.get('family')!r} cannot enter lossless_ledger")
        q_parts = str(row.get("quality_class", "EXACT")).split() if row.get("quality_class") is not None else ["EXACT"]
        q = q_parts[0] if q_parts else ""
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
    phase2d2: dict | str | Path | None = None,
    schema: str | None = None,
    phase2d2_source: str | None = None,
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
    baseline_prov_doc = baselines if isinstance(baselines, dict) and "matched_comparison_provenance" in baselines else None
    for fid in roster_ids:
        if fid not in l_by_fam or fid not in o_by_fam:
            raise ValueError(f"missing baseline row for family {fid}")
        l_row = _build_row(l_by_fam[fid], "lossless", phase2a, manifest_map, root=root, baseline_doc=baseline_prov_doc)
        o_row = _build_row(o_by_fam[fid], "optin", phase2a, manifest_map, root=root, baseline_doc=baseline_prov_doc)
        lossless_rows.append(l_row)
        optin_rows.append(o_row)

    summary = direct_consumers.get("summary") or {}
    stable_manifests = sum(1 for m in manifest_list if m.get("status") == "stable")
    doc = {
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
    if phase2d2 is not None:
        if schema is not None and schema != LEDGER_V2_SCHEMA:
            raise ValueError(f"--phase2d2 requires schema {LEDGER_V2_SCHEMA!r}, got {schema!r}")
        doc = _apply_phase2d2(doc, phase2d2, manifest_map, root, source_label=phase2d2_source,
                              base_maps={"lossless": l_by_fam, "optin": o_by_fam},
                              baseline_doc=baseline_prov_doc)
        doc["schema"] = LEDGER_V2_SCHEMA
    elif schema is not None:
        if schema != "ikc-ledgers-phase2-v1":
            raise ValueError(f"--schema {schema!r} requires --phase2d2; refusing to mislabel v1 output")
        doc["schema"] = "ikc-ledgers-phase2-v1"
    return doc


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
    parser.add_argument("--phase2d2", type=Path, default=None,
                        help="Wave-73D2 live capture JSON to merge (fail-closed) into phase2 ledgers")
    parser.add_argument("--schema", default=None,
                        help="output schema id (default: ikc-ledgers-phase2-v1, or ikc-ledgers-phase2-v2 with --phase2d2)")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.phase2d2 is not None and args.schema is not None and args.schema != LEDGER_V2_SCHEMA:
        print(json.dumps({"ok": False, "error": f"--phase2d2 requires --schema {LEDGER_V2_SCHEMA}"}))
        return 2
    if args.phase2d2 is None and args.schema is not None and args.schema != "ikc-ledgers-phase2-v1":
        print(json.dumps({"ok": False, "error": f"--schema {args.schema} without --phase2d2 is forbidden (v1 ledger cannot be labeled {args.schema})"}))
        return 2
    out = args.out or (root / (DEFAULT_OUTPUT_V2 if args.phase2d2 is not None else DEFAULT_OUTPUT))
    if args.phase2d2 is not None and out.resolve() == (root / DEFAULT_OUTPUT).resolve():
        print(json.dumps({"ok": False, "error": f"refusing to overwrite frozen v1 ledger {out}"}))
        return 2

    baselines = json.loads((root / DEFAULT_BASELINES).read_text(encoding="utf-8"))
    phase2a = json.loads((root / DEFAULT_PHASE2A).read_text(encoding="utf-8"))
    consumers = json.loads((root / DEFAULT_CONSUMERS).read_text(encoding="utf-8"))
    roster = json.loads((root / DEFAULT_ROSTER).read_text(encoding="utf-8"))
    roster_ids = [f["id"] for f in roster["families"]]
    manifests = discover_manifest_files(root)
    p2d2_source = None
    if args.phase2d2 is not None:
        try:
            p2d2_source = str(args.phase2d2.resolve().relative_to(root))
        except (OSError, ValueError):
            p2d2_source = str(args.phase2d2)
    schema_arg = LEDGER_V2_SCHEMA if args.phase2d2 is not None and args.schema is None else args.schema
    doc = build_ledgers(
        baselines, phase2a, consumers, manifests, roster_ids=roster_ids, root=root,
        phase2d2=args.phase2d2, schema=schema_arg, phase2d2_source=p2d2_source,
    )
    if doc.get("phase2d2_campaign_rejected"):
        print(json.dumps({"ok": False, "error": doc.get("phase2d2_status"), "out": None}, indent=2))
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"ok": True, "out": str(out), "summary": doc["summary"]}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
