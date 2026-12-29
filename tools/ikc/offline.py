# SPDX-License-Identifier: Apache-2.0
"""Offline artifact and receipt commands."""
from argparse import Namespace
import hashlib
import json
import random
import re
import struct

from .cli import profile
from .common import gate, number, read_json
from .timing import cmd_abba_ci, _time


def _backend(name, method):
    if not name:
        raise ValueError("select an installed profile")
    try:
        module = profile(name)
    except ModuleNotFoundError:
        return None
    return module if hasattr(module, method) else None


@gate
def scan(args):
    """Inspect an artifact or build log without executing it."""
    backend = _backend(args.profile, "probe")
    if not backend:
        return 5, dict(status="unsupported", profile_id=args.profile)
    blob = args.artifact.read_bytes()
    code, row = backend.probe(blob, args.exit_code)
    row.update(profile_id=args.profile, sha256=hashlib.sha256(blob).hexdigest())
    if args.sarif:
        findings = [] if not code else [dict(
            ruleId="resource-audit", level="warning" if code == 5 else "error",
            message=dict(text=row.get("error") or row["status"]),
            locations=[dict(physicalLocation=dict(artifactLocation=dict(uri=args.artifact.resolve().as_uri())))])]
        sarif = dict(version="2.1.0", runs=[dict(tool=dict(driver=dict(name="IKC")), results=findings)])
        args.sarif.write_text(json.dumps(sarif, ensure_ascii=False, indent=2) + "\n")
    return code, row


def _demo(backend):
    # Interleave two planes, invert them and compare every original byte.
    raw = random.Random(17).randbytes(4096)
    packed = bytearray(raw[::2] + raw[1::2])

    def matches():
        return bytes(b for pair in zip(packed[:2048], packed[2048:]) for b in pair) == raw

    clean = matches()
    packed[21] ^= 1
    # The binary64 product is exact for these binary32 operands. Rounding the
    # product before cancellation loses the low bit retained by a fused op.
    def f32(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    a, b = 1 + 2**-13, 1 - 2**-13
    fused, separate = f32(a*b - 1), f32(f32(a*b) - 1)
    try:
        _time(float("nan"))
        invalid = False
    except ValueError:
        invalid = True
    caught = dict(corrupted_packing=clean and not matches(), fma_drift=fused != separate,
                  spill=backend.demo_spill(), invalid_timing=invalid)
    ok = all(caught.values())
    return int(not ok), dict(ok=ok, status="pass" if ok else "fail", caught=caught)


@gate
def check(args):
    """Run the offline demonstration or validate static contracts."""
    backend = _backend(args.profile, "demo_spill" if args.demo else "cmd_g0_validate")
    if not backend:
        return 5, dict(status="unsupported", profile_id=args.profile)
    if args.demo:
        return _demo(backend)
    return backend.cmd_g0_validate(Namespace(manifest=args.static, layouts=args.layouts,
                                             oracles=args.oracles, all=False, conformance=True))


def _digest(data):
    """Hash the inline JSON object encoded as compact, sorted UTF-8."""
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


@gate
def verify(args):
    """Recompute a timing receipt from its pinned plan and raw paired observations."""
    doc = read_json(args.receipt)
    if not isinstance(doc, dict):
        raise ValueError("invalid receipt")
    for key in ("plan", "evidence"):
        if not isinstance(doc.get(key), dict) or _digest(doc[key]) != doc.get(key + "_sha256"):
            raise ValueError(f"missing or mismatched {key} digest")
    if args.plan_sha256 is not None and doc["plan_sha256"] != args.plan_sha256:
        raise ValueError("receipt does not match the independently pinned plan")
    plan, evidence = doc["plan"], doc["evidence"]
    for key in ("host_id", "driver_version", "compiler_version", "oracle_id", "profile_id",
                "baseline_artifact_sha256", "timing_domain"):
        if not isinstance(plan.get(key), str) or not plan[key].strip() or evidence.get(key) != plan[key]:
            raise ValueError(f"missing or changed {key}")
    if plan["timing_domain"] != "device_timestamp":
        raise ValueError("require device timestamps")
    if not re.fullmatch(r"[a-fA-F0-9]{64}", plan["baseline_artifact_sha256"]):
        raise ValueError("invalid baseline artifact digest")
    for key in ("native", "candidate", "buckets", "block_order"):
        if not isinstance(evidence.get(key), list):
            raise ValueError(f"missing inline {key}")
    if not isinstance(plan.get("aa_samples"), (list, dict)):
        raise ValueError("missing inline calibration")
    if "max_n_pairs" in plan:
        cap = number(plan["max_n_pairs"], "max_n_pairs", integer=True, positive=True)
        if len(evidence["native"]) > cap:
            raise ValueError("exceeded preregistered pair count")
    result = Namespace(native=evidence["native"], candidate=evidence["candidate"],
                       buckets=evidence["buckets"], expected_buckets=plan.get("expected_buckets"),
                       block_order=evidence["block_order"], order_seed=plan.get("order_seed"),
                       aa_samples=plan["aa_samples"], alpha=.05, threshold=.99,
                       bootstrap_seed=20261227, bootstrap_iters=2000)
    return cmd_abba_ci(result)


@gate
def report(args):
    """Render a bucket summary as JSON or Markdown."""
    doc = read_json(args.receipt)
    if not isinstance(doc, dict):
        raise ValueError("invalid receipt")
    if "plan" in doc or args.plan_sha256 is not None:
        code, doc = verify(args)
        if "error" in doc:
            return code, doc
    rows = doc.get("buckets")
    if not isinstance(rows, dict) or not rows:
        raise ValueError("missing bucket results")
    lines = ["| Bucket | Status | Student LCB95 | Bootstrap LCB95 |", "|---|---|---:|---:|"]
    for name, row in rows.items():
        if not isinstance(row, dict) or row.get("status") not in (
                "pass", "fail", "unsupported", "skipped", "inconclusive", "native_fallback"):
            raise ValueError(f"invalid bucket {name}")
        lines.append(f"| {name} | {row['status']} | {row.get('student_t_lcb', '—')} | "
                     f"{row.get('bootstrap_lcb', '—')} |")
    return 0, "\n".join(lines) if args.md else dict(buckets=rows)
