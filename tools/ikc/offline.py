# SPDX-License-Identifier: Apache-2.0
"""Offline artifact and receipt commands."""
from argparse import Namespace
import hashlib
import json
from pathlib import Path
import random
import re
import struct
import sys

from .cli import profile
from .common import gate, number, read_json
from .timing import cmd_abba_ci, _calibration, _time


def _backend(name, method):
    if not name:
        raise ValueError("select an installed profile")
    try:
        module = profile(name)
    except ModuleNotFoundError:
        return None
    return module if hasattr(module, method) else None


def _build_sarif_findings(code, row, sarif_uri):
    status = row.get("status")
    level = None
    if status == "warn" or code == 5:
        level = "warning"
    elif code == 1 or status == "fail":
        level = "error"
    if level is None:
        return []
    findings = []
    # Emit line-accurate SARIF entries for log diagnostics with spill or scratch findings.
    for hit in row.get("diagnostics") or []:
        if not isinstance(hit, dict):
            continue
        kind = hit.get("kind", "spill")
        h_bytes = hit.get("bytes") or 0
        h_scratch = hit.get("scratch_bytes") or 0
        if kind == "spill" and h_bytes > 0:
            hit_level = "error"
            msg = f"register spill ({h_bytes} bytes): {hit.get('text', '')}".strip()
        elif kind == "scratch" and h_scratch > 0:
            hit_level = "warning"
            msg = f"scratch memory usage ({h_scratch} bytes): {hit.get('text', '')}".strip()
        else:
            continue
        phys = dict(artifactLocation=dict(uri=sarif_uri))
        if isinstance(hit.get("line"), int) and hit["line"] > 0:
            phys["region"] = dict(startLine=hit["line"])
        findings.append(dict(
            ruleId="resource-audit",
            level=hit_level,
            message=dict(text=msg),
            locations=[dict(physicalLocation=phys)],
        ))
    if findings:
        return findings
    return [dict(
        ruleId="resource-audit",
        level=level,
        message=dict(text=row.get("error") or str(status or "finding")),
        locations=[dict(physicalLocation=dict(artifactLocation=dict(uri=sarif_uri)))],
    )]


@gate
def scan(args):
    """Inspect an artifact or raw compiler build log without executing it."""
    backend = _backend(args.profile, "probe")
    if not backend:
        return 5, dict(status="unsupported", profile_id=args.profile)
    artifact = getattr(args, "artifact", None)
    log_file = getattr(args, "log_file", None)
    if artifact is not None and log_file is not None:
        raise ValueError("provide either a positional artifact or --log, not both")
    if artifact is None and log_file is None:
        raise ValueError("provide a positional artifact or --log FILE_OR_DASH")
    if log_file is not None:
        if log_file == "-":
            blob = sys.stdin.buffer.read()
            sarif_uri = "stdin"
        else:
            log_path = Path(log_file)
            blob = log_path.read_bytes()
            sarif_uri = log_path.resolve().as_uri()
    else:
        blob = artifact.read_bytes()
        sarif_uri = artifact.resolve().as_uri()
    exit_code = getattr(args, "exit_code", None)
    if log_file is not None and hasattr(backend, "probe_log"):
        code, row = backend.probe_log(blob, exit_code)
    else:
        code, row = backend.probe(blob, exit_code)
    row.update(profile_id=args.profile, sha256=hashlib.sha256(blob).hexdigest())
    sarif_path = getattr(args, "sarif", None)
    if sarif_path:
        findings = _build_sarif_findings(code, row, sarif_uri)
        sarif = dict(version="2.1.0", runs=[dict(tool=dict(driver=dict(name="IKC")), results=findings)])
        sarif_path.write_text(json.dumps(sarif, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8", newline="\n")
    return code, row


_SPILL_FIELDS = ("spill_bytes", "spill_fill_bytes", "spill_registers", "spill_count")
_WARN_FIELDS = ("scratch_bytes", "private_bytes", "stack_frame_bytes", "thread_buffer")
_ROW_LISTS = ("variants", "kernels", "pipelines")
_SCAN_STATUSES = ("pass", "warn", "fail", "unsupported")
_BUCKET_STATUSES = ("pass", "fail", "unsupported", "skipped", "inconclusive", "native_fallback")


def _metric_num(value):
    if isinstance(value, dict):
        value = value.get("value")
    if value is None:
        return 0
    if isinstance(value, bool):
        return int(value)
    if not isinstance(value, (int, float)):
        raise ValueError(f"invalid numeric metric value: {value!r}")
    return value if value > 0 else 0


def _scan_items(row):
    seq = next((row[k] for k in _ROW_LISTS if isinstance(row.get(k), list)), [])
    items = []
    for index, item in enumerate(seq):
        if not isinstance(item, dict):
            raise ValueError(f"invalid kernel entry at index {index}")
        label = str(item.get("name") or (f"pipeline[{item['index']}]" if "index" in item else f"kernel[{index}]"))
        items.append((label, item))
    seen = {}
    out = []
    for label, item in items:
        occ = seen.get(label, 0) + 1
        seen[label] = occ
        # Tuple key prevents duplicate label "k" occurrence #2 from colliding with literal name "k#2".
        out.append(((label, occ), label, item))
    if not out and (any(m in row for m in _SPILL_FIELDS + _WARN_FIELDS)):
        out.append((("artifact", 1), str(row.get("profile_id") or "artifact"), row))
    return out


def _count(value):
    """A reported count: an integer or the length of a list of offenders."""
    if isinstance(value, list):
        return len(value)
    return value if type(value) is int else None


def format_scan(code, row, artifact):
    """Render a concise human summary plus per-offender lines for `ikc scan`."""
    profile_id = row.get("profile_id", "")
    if code == 5:
        reason = row.get("error") or row.get("reason") or "unsupported"
        return f"UNSUPPORTED [{profile_id}] {reason}"
    label = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}.get(
        row.get("status"), "FAIL" if code else "PASS")
    # Show why a build or a scan failed, not only that it did.
    tail = f"({artifact})" + (f" error: {row['error']}" if row.get("error") else "")
    items = _scan_items(row)
    if not any(isinstance(row.get(k), list) for k in _ROW_LISTS):
        # Without per-kernel rows the report itself is an offender only if it carries a measured value.
        items = [i for i in items if any(_metric_num(row.get(m)) for m in _SPILL_FIELDS + _WARN_FIELDS)]
    spillers, warners = [], []
    for _, name, item in items:
        spills = {m: _metric_num(item.get(m)) for m in _SPILL_FIELDS}
        warns = {m: _metric_num(item.get(m)) for m in _WARN_FIELDS}
        spilling = any(spills.values()) or item.get("status") == "fail"
        if spilling:
            spillers.append((name, item, spills))
        elif item.get("status") == "warn" or any(warns.values()):
            warners.append((name, item, spills))
    if not items and isinstance(row.get("diagnostics"), list):
        # A build log has diagnostics, not kernels. One line can hold several of them.
        by_line = {}
        for hit in row["diagnostics"]:
            if hit.get("bytes"):
                by_line.setdefault(hit["line"], []).append(hit["bytes"])
        n_spills = _count(row.get("spills"))
        if n_spills is None:
            n_spills = sum(map(len, by_line.values()))
        head = (f"{label} [{profile_id}] diagnostics={len(row['diagnostics'])} spills={n_spills} "
                f"scratch_warn={_count(row.get('scratch_warnings')) or 0} {tail}")
        return "\n".join([head] + [f"  line {lineno}: diagnostics={len(sizes)} spill_bytes={sum(sizes)}"
                                   for lineno, sizes in sorted(by_line.items())])
    n_kernels = row.get("kernel_count", row.get("pipeline_count",
                       sum(1 for _ in items) if items else 0))
    # A failure without any spill evidence, such as a compiler error, is not a spill.
    reported = (_count(row.get(k)) for k in ("spills", "spill_kernels", "violating_kernels", "violations"))
    n_spills = next((n for n in reported if n is not None),
                    sum(any(spills.values()) for _, _, spills in spillers))
    n_warns = _count(row.get("scratch_warnings"))
    if n_warns is None:
        n_warns = len(warners)
    cov_suffix = ""
    if isinstance(row.get("spill_bytes"), dict) and row["spill_bytes"].get("status") == "unsupported":
        cov_suffix = " spill_coverage=unsupported"
    lines = [f"{label} [{profile_id}] kernels={n_kernels} spills={n_spills} "
             f"scratch_warn={n_warns}{cov_suffix} {tail}"]
    for name, item, spills in spillers + warners:
        parts = [f"{field}={value}" for field, value in spills.items() if value]
        if not parts:
            for key, val in item.items():
                if key.endswith("_spill_count") and type(val) is int and val > 0:
                    parts.append(f"{key}={val}")
        if "simd_size" in item and not item["simd_size"]:
            parts.append(f"simd_size={'missing' if item['simd_size'] is None else item['simd_size']}")
        for field in ("scratch_bytes", "private_bytes", "stack_frame_bytes"):
            if field in item and _metric_num(item.get(field)):
                parts.append(f"{field}={_metric_num(item.get(field))}")
        if item.get("thread_buffer"):
            tb = item["thread_buffer"]
            parts.append(f"thread_buffer={tb.get('value') if isinstance(tb, dict) else tb}")
        lines.append(f"  {name}: " + ", ".join(parts or [str(row.get("status", "fail"))]))
    return "\n".join(lines)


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


def _verify_runner_cmd(args):
    from . import layouts, oracles

    if args.plan_sha256 is not None:
        raise ValueError("--plan-sha256 cannot be used with --cmd")
    if args.timeout <= 0:
        raise ValueError("--timeout must be positive")

    layout_results = []
    for layout_id in layouts.ALIASES:
        l_args = Namespace(
            layout=layout_id,
            list=False,
            cmd_external=args.cmd_external,
            type=None,
            raw=None,
            packed=None,
            rows=None,
            cols=None,
            json=True,
        )
        l_code, l_report = layouts.cmd_check_layout(l_args)
        checks = l_report.get("checks") or []
        passed = sum(1 for c in checks if c.get("ok"))
        layout_results.append(dict(
            layout_id=layout_id,
            ok=l_code == 0 and bool(l_report.get("ok")),
            status="pass" if (l_code == 0 and l_report.get("ok")) else "fail",
            passed_checks=passed,
            total_checks=len(checks),
            report=l_report,
        ))

    oracle_results = []
    for oracle_id in oracles.ORACLES:
        o_args = Namespace(
            oracle_pos=oracle_id,
            oracle_flag=None,
            list=False,
            cmd_external=args.cmd_external,
            timeout=args.timeout,
            json=True,
        )
        o_code, o_report = oracles.cmd_check_oracle(o_args)
        checks = o_report.get("checks") or []
        passed = sum(1 for c in checks if c.get("ok"))
        max_abs = max(
            (c["metrics"]["max_abs"] for c in checks if isinstance(c.get("metrics"), dict)),
            default=None,
        )
        max_rel_l2 = max(
            (c["metrics"]["rel_l2"] for c in checks if isinstance(c.get("metrics"), dict)),
            default=None,
        )
        max_ulp = max(
            (c["metrics"]["max_ulp"] for c in checks if isinstance(c.get("metrics"), dict)),
            default=None,
        )
        oracle_results.append(dict(
            oracle_id=oracle_id,
            contract_class=o_report.get("contract_class"),
            ok=o_code == 0 and bool(o_report.get("ok")),
            status="pass" if (o_code == 0 and o_report.get("ok")) else "fail",
            passed_cases=passed,
            total_cases=len(checks),
            max_abs=max_abs,
            rel_l2=max_rel_l2,
            max_ulp=max_ulp,
            invariance=o_report.get("invariance"),
            report=o_report,
        ))

    layouts_passed = sum(1 for r in layout_results if r["ok"])
    oracles_passed = sum(1 for r in oracle_results if r["ok"])
    total = len(layout_results) + len(oracle_results)
    passed = layouts_passed + oracles_passed
    ok = passed == total
    return int(not ok), dict(
        ok=ok,
        status="pass" if ok else "fail",
        mode="runner",
        command=args.cmd_external,
        summary=dict(
            total=total,
            passed=passed,
            failed=total - passed,
            layouts_passed=layouts_passed,
            layouts_total=len(layout_results),
            oracles_passed=oracles_passed,
            oracles_total=len(oracle_results),
        ),
        layouts=layout_results,
        oracles=oracle_results,
    )


def format_verify_cmd(code, report):
    """Render a crisp pass/fail summary table for `ikc verify --cmd`."""
    if not isinstance(report, dict) or "summary" not in report:
        return f"FAIL {report.get('error', report) if isinstance(report, dict) else report}"
    s = report["summary"]
    label = "PASS" if code == 0 and report.get("ok") else "FAIL"
    lines = [
        f"{label} [ikc verify] {s['passed']}/{s['total']} gates passed "
        f"({s['layouts_passed']}/{s['layouts_total']} layouts, "
        f"{s['oracles_passed']}/{s['oracles_total']} oracles)",
        f"{'GATE':<8} {'ID':<32} {'STATUS':<6} DETAIL",
        f"{'-' * 8} {'-' * 32} {'-' * 6} {'-' * 32}",
    ]
    for item in report.get("layouts") or []:
        st = "PASS" if item["ok"] else "FAIL"
        detail = f"{item['passed_checks']}/{item['total_checks']} vectors"
        if not item["ok"] and isinstance(item.get("report"), dict):
            err = item["report"].get("error")
            if err:
                detail += f" ({err})"
        lines.append(f"{'layout':<8} {item['layout_id']:<32} {st:<6} {detail}")
    for item in report.get("oracles") or []:
        st = "PASS" if item["ok"] else "FAIL"
        parts = [f"{item['passed_cases']}/{item['total_cases']} cases"]
        if item.get("contract_class") == "EXACT" and item.get("max_ulp") is not None:
            parts.append(f"max_ulp={item['max_ulp']}")
        elif item.get("max_abs") is not None and item.get("rel_l2") is not None:
            parts.append(f"max_abs={item['max_abs']:.2e} rel_l2={item['rel_l2']:.2e}")
        inv = item.get("invariance")
        if isinstance(inv, dict):
            parts.append(f"inv={inv['max_abs']:.2e}")
        lines.append(f"{'oracle':<8} {item['oracle_id']:<32} {st:<6} {' '.join(parts)}")
    return "\n".join(lines)


@gate
def verify(args):
    """Recompute a timing receipt or run all layout and numerical oracle gates via --cmd."""
    has_receipt = getattr(args, "receipt", None) is not None
    has_cmd = getattr(args, "cmd_external", None) is not None
    if has_receipt and has_cmd:
        raise ValueError("provide either a positional receipt or --cmd, not both")
    if not has_receipt and not has_cmd:
        raise ValueError("provide a positional receipt JSON or --cmd CMD")
    if has_cmd:
        return _verify_runner_cmd(args)

    doc = read_json(args.receipt)
    if not isinstance(doc, dict):
        raise ValueError("invalid receipt")
    for key in ("plan", "evidence"):
        payload = doc.get(key)
        if key == "plan" and isinstance(payload, dict) and payload.get("plan_sha256") == doc.get("plan_sha256"):
            payload = {k: v for k, v in payload.items() if k != "plan_sha256"}
        if not isinstance(payload, dict) or _digest(payload) != doc.get(key + "_sha256"):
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
    if plan.get("schema", "ikc.plan.v1") != "ikc.plan.v1":
        raise ValueError("unsupported plan schema")
    if not re.fullmatch(r"[a-fA-F0-9]{64}", plan["baseline_artifact_sha256"]):
        raise ValueError("invalid baseline artifact digest")
    for key in ("native", "candidate", "buckets", "block_order"):
        if not isinstance(evidence.get(key), list):
            raise ValueError(f"missing inline {key}")
    if "block_order" not in plan:
        raise ValueError("missing preregistered block_order in plan")
    for key in ("block_order", "buckets"):
        if key in plan and evidence[key] != plan[key]:
            raise ValueError(f"{key} differs from the preregistered plan")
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
        if not isinstance(row, dict) or row.get("status") not in _BUCKET_STATUSES:
            raise ValueError(f"invalid bucket {name}")
        lines.append(f"| {name} | {row['status']} | {row.get('student_t_lcb', '—')} | "
                     f"{row.get('bootstrap_lcb', '—')} |")
    return 0, "\n".join(lines) if args.md else dict(buckets=rows)


def _plan_payload(doc):
    if not isinstance(doc, dict):
        raise ValueError("plan must be a JSON object")
    if isinstance(doc.get("plan"), dict) and "plan_sha256" in doc:
        return doc["plan"], doc["plan_sha256"]
    if "plan_sha256" in doc:
        claimed = doc["plan_sha256"]
        payload = {k: v for k, v in doc.items() if k != "plan_sha256"}
        return payload, claimed
    raise ValueError("missing plan_sha256")


def _validate_plan_doc(doc):
    payload, claimed = _plan_payload(doc)
    if payload.get("schema", "ikc.plan.v1") != "ikc.plan.v1":
        raise ValueError("unsupported plan schema")
    for key in ("host_id", "driver_version", "compiler_version", "oracle_id", "profile_id"):
        if not isinstance(payload.get(key), str) or not payload[key].strip():
            raise ValueError(f"missing or empty {key}")
    digest = payload.get("baseline_artifact_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", digest):
        raise ValueError("invalid baseline_artifact_sha256")
    if payload.get("timing_domain") != "device_timestamp":
        raise ValueError("require device_timestamp timing domain")
    expected = payload.get("expected_buckets")
    if (not isinstance(expected, list) or not expected
            or not all(isinstance(b, str) and b.strip() for b in expected)
            or len(set(expected)) != len(expected)):
        raise ValueError("invalid expected_buckets")
    seed = payload.get("order_seed")
    if type(seed) is not int:
        raise ValueError("order_seed must be an integer")
    order = payload.get("block_order")
    if not isinstance(order, list) or not order or not all(x in ("ABBA", "BAAB") for x in order):
        raise ValueError("invalid block_order")
    rng = random.Random(seed)
    if order != [rng.choice(("ABBA", "BAAB")) for _ in order] or len(set(order)) < 2:
        raise ValueError("block_order does not match order_seed randomization")
    labels = payload.get("buckets", [expected[i % len(expected)] for i in range(len(order))])
    if not isinstance(labels, list) or not labels or not all(isinstance(b, str) and b.strip() for b in labels):
        raise ValueError("buckets must be a non-empty list of non-empty strings")
    if (len(labels) != len(order)
            or set(labels) != set(expected)):
        raise ValueError("buckets labels do not cover expected_buckets per block")
    for b in expected:
        if labels.count(b) < 3:
            raise ValueError(f"bucket {b!r} requires at least 3 blocks in plan")
    aa = payload.get("aa_samples")
    if isinstance(aa, list):
        if len(expected) > 1:
            raise ValueError("multi-bucket plans require per-bucket aa_samples dict")
        aa = {b: aa for b in expected}
    if not isinstance(aa, dict) or set(aa) != set(expected):
        raise ValueError("aa_samples must provide calibration for every bucket")
    for b in expected:
        try:
            _calibration(aa[b], .99)  # the check that verify applies to the same samples
        except ValueError as exc:
            raise ValueError(f"aa_samples[{b}]: {exc}") from exc
    if "max_n_pairs" in payload:
        cap = number(payload["max_n_pairs"], "max_n_pairs", integer=True, positive=True)
        if cap < max(6, 2 * len(order)):
            raise ValueError(f"max_n_pairs must be at least {max(6, 2 * len(order))}")
    actual = _digest(payload)
    if actual != claimed:
        raise ValueError(f"plan_sha256 mismatch: expected {actual}, got {claimed}")
    return payload, actual


@gate
def cmd_plan(args):
    """Generate or validate a preregistered ikc.plan.v1 plan."""
    if args.validate is not None:
        payload, digest = _validate_plan_doc(read_json(args.validate))
        return 0, dict(ok=True, status="pass", plan_sha256=digest, plan=payload)
    defaults = dict(host_id="offline-host", driver_version="offline-driver",
                    compiler_version="offline-compiler", oracle_id="offline-oracle",
                    profile_id="offline-profile")
    for key, fallback in defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, fallback)
        if not isinstance(getattr(args, key), str) or not getattr(args, key).strip():
            raise ValueError(f"invalid --{key.replace('_', '-')}")
    if args.buckets is None:
        args.buckets = "default"
    if args.aa_samples is None:
        args.aa_samples = [0.999, 1.0, 1.001]
    if args.baseline_artifact is not None and args.baseline_sha256 is not None:
        raise ValueError("provide at most one of --baseline-artifact or --baseline-sha256")
    if args.baseline_artifact is not None:
        baseline_sha = hashlib.sha256(args.baseline_artifact.read_bytes()).hexdigest()
    elif args.baseline_sha256 is None:
        baseline_sha = "0" * 64
    else:
        baseline_sha = args.baseline_sha256.lower()
        if not re.fullmatch(r"[a-fA-F0-9]{64}", args.baseline_sha256):
            raise ValueError("invalid --baseline-sha256")
    text = str(args.buckets).strip()
    if text.startswith("["):
        expected = json.loads(text)
    else:
        expected = [b.strip() for b in text.split(",") if b.strip()]
    if (not isinstance(expected, list) or not expected or not all(isinstance(b, str) and b for b in expected)
            or len(set(expected)) != len(expected)):
        raise ValueError("--buckets must name unique non-empty buckets")

    aa_spec = str(args.aa_samples).strip()
    aa_path = Path(aa_spec)
    if isinstance(args.aa_samples, list):
        aa_data = args.aa_samples
    elif not aa_spec.startswith(("[", "{")) and aa_path.is_file():
        aa_data = read_json(aa_path)
    else:
        try:
            aa_data = json.loads(aa_spec)
        except json.JSONDecodeError:
            aa_data = [float(x) for x in aa_spec.split(",") if x.strip()]
    aa_map = aa_data if isinstance(aa_data, dict) else {b: aa_data for b in expected}

    seed = args.order_seed if args.order_seed is not None else 20261227
    if type(seed) is not int:
        raise ValueError("--order-seed must be an integer")
    n_blocks = max(4, 4 * len(expected))
    if args.max_n_pairs is not None:
        cap = number(args.max_n_pairs, "max_n_pairs", integer=True, positive=True)
        if cap < 6 * len(expected):
            raise ValueError("--max-n-pairs is too small for 3 randomized blocks per bucket")
        n_blocks = min(n_blocks, max(3, cap // (2 * len(expected)) * len(expected)))
    rng = random.Random(seed)
    order = [rng.choice(("ABBA", "BAAB")) for _ in range(n_blocks)]
    while len(set(order)) < 2 and (args.max_n_pairs is None or 2 * (len(order) + 1) <= args.max_n_pairs):
        order.append(rng.choice(("ABBA", "BAAB")))
    if len(set(order)) < 2:
        raise ValueError("order_seed produced no randomized orientation variety")
    labels = [expected[i % len(expected)] for i in range(len(order))]
    payload = dict(
        schema="ikc.plan.v1",
        host_id=args.host_id,
        driver_version=args.driver_version,
        compiler_version=args.compiler_version,
        oracle_id=args.oracle_id,
        profile_id=args.profile_id,
        baseline_artifact_sha256=baseline_sha,
        timing_domain="device_timestamp",
        expected_buckets=expected,
        buckets=labels,
        block_order=order,
        order_seed=seed,
        aa_samples=aa_map,
    )
    if args.max_n_pairs is not None:
        payload["max_n_pairs"] = int(args.max_n_pairs)
    doc = dict(payload, plan_sha256=_digest(payload))
    _validate_plan_doc(doc)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                            encoding="utf-8", newline="\n")
    return 0, doc


def _is_receipt(doc):
    return isinstance(doc, dict) and ("plan" in doc or "evidence" in doc
                                     or isinstance(doc.get("buckets"), dict))


def _receipt_buckets(doc, path):
    if isinstance(doc, dict) and "plan" in doc:
        code, row = verify(Namespace(receipt=path, plan_sha256=None))
        if "buckets" not in row:
            raise ValueError(f"receipt verification failed: {row.get('error') or row}")
        return row
    rows = doc.get("buckets") if isinstance(doc, dict) else None
    if not isinstance(rows, dict) or not rows:
        raise ValueError("missing bucket results")
    for name, row in rows.items():
        if not isinstance(row, dict) or row.get("status") not in _BUCKET_STATUSES:
            raise ValueError(f"invalid bucket {name}")
    return doc


def _check_scan_report(doc, path):
    """Refuse anything that is not `scan --json` output. Two unknown inputs must never compare as equal."""
    known = ("profile_id", "diagnostics", *_ROW_LISTS, *_SPILL_FIELDS)
    if (not isinstance(doc, dict) or doc.get("status") not in _SCAN_STATUSES or not any(k in doc for k in known)
            or any(k in doc and not isinstance(doc[k], list) for k in ("diagnostics", *_ROW_LISTS))):
        raise ValueError(f"{path} is not a scan report or a timing receipt")


def _diagnostic_spills(doc):
    """Count, total size, and max size of the spills in build-log diagnostics."""
    if any(isinstance(doc.get(k), list) and doc[k] for k in _ROW_LISTS):
        return dict(spill_hits=0, spill_bytes=0, max_spill_bytes=0)
    sizes = []
    for hit in doc.get("diagnostics", []):
        if not isinstance(hit, dict):
            raise ValueError("invalid diagnostic")
        sizes.append(number(hit.get("bytes"), "diagnostic bytes", integer=True))
    return dict(spill_hits=sum(size > 0 for size in sizes), spill_bytes=sum(sizes),
                max_spill_bytes=max(sizes, default=0))


def _fmt_val(v):
    return "—" if v is None else (f"{v:.6g}" if isinstance(v, float) else str(v))


def _has_alt_spill_metric(obj):
    for field in ("spill_fill_bytes", "spill_registers", "spill_count"):
        val = obj.get(field)
        if isinstance(val, dict):
            val = val.get("value")
        if type(val) in (int, float):
            return True
    return False


def _spill_coverage_unknown(doc):
    """True when a scan report explicitly marks spill_bytes unsupported with no alternate spill counter."""
    sb = doc.get("spill_bytes")
    if isinstance(sb, dict):
        if (sb.get("status") == "unsupported" or (sb.get("value") is None and sb.get("status") != "fail")):
            if not _has_alt_spill_metric(doc):
                return True
    elif "spill_bytes" in doc and sb is None and not _has_alt_spill_metric(doc):
        return True
    for _, _, item in _scan_items(doc):
        if "spill_bytes" in item and item.get("spill_bytes") is None and not _has_alt_spill_metric(item):
            if not _has_alt_spill_metric(doc):
                return True
    return False


@gate
def cmd_compare(args):
    """Compare two scan reports or two timing receipts/plan-bound runs."""
    b_doc = read_json(args.baseline)
    c_doc = read_json(args.candidate)
    b_rec, c_rec = _is_receipt(b_doc), _is_receipt(c_doc)
    if b_rec != c_rec:
        raise ValueError("cannot mix scan report and timing receipt inputs")
    if b_rec:
        b_prof = (b_doc.get("plan") or {}).get("profile_id") if isinstance(b_doc.get("plan"), dict) else b_doc.get("profile_id")
        c_prof = (c_doc.get("plan") or {}).get("profile_id") if isinstance(c_doc.get("plan"), dict) else c_doc.get("profile_id")
        if (b_prof is not None or c_prof is not None) and b_prof != c_prof:
            raise ValueError("profile_id mismatch")
        b_sum = _receipt_buckets(b_doc, args.baseline)
        c_sum = _receipt_buckets(c_doc, args.candidate)
        b_rows, c_rows = b_sum["buckets"], c_sum["buckets"]
        names = list(b_rows) + [k for k in c_rows if k not in b_rows]
        buckets, regressed = {}, []
        for name in names:
            b = b_rows.get(name)
            c = c_rows.get(name)
            b_status = b.get("status") if isinstance(b, dict) else "missing"
            c_status = c.get("status") if isinstance(c, dict) else "missing"
            is_reg = b_status == "pass" and c_status != "pass"
            if is_reg:
                regressed.append(name)
            entry = {"baseline_status": b_status, "candidate_status": c_status,
                     "regressed": is_reg}
            for field in ("student_t_lcb", "bootstrap_lcb", "geom_mean_ratio"):
                bv = b.get(field) if isinstance(b, dict) else None
                cv = c.get(field) if isinstance(c, dict) else None
                entry["baseline_" + field] = bv
                entry["candidate_" + field] = cv
            buckets[name] = entry
        status = "fail" if regressed else "pass"
        result = dict(kind="receipt", ok=not regressed, status=status,
                      regressed_buckets=regressed, buckets=buckets)
        if args.json:
            return (1 if regressed else 0), result
        if args.md:
            lines = ["| Bucket | Baseline Status | Candidate Status | Student LCB (base/cand) | "
                      "Bootstrap LCB (base/cand) | Geom Mean (base/cand) |",
                      "|---|---|---|---|---|---|"]
            for name, r in buckets.items():
                lines.append(
                    f"| {name} | {r['baseline_status']} | {r['candidate_status']} | "
                    f"{_fmt_val(r['baseline_student_t_lcb'])} / {_fmt_val(r['candidate_student_t_lcb'])} | "
                    f"{_fmt_val(r['baseline_bootstrap_lcb'])} / {_fmt_val(r['candidate_bootstrap_lcb'])} | "
                    f"{_fmt_val(r['baseline_geom_mean_ratio'])} / {_fmt_val(r['candidate_geom_mean_ratio'])} |")
            return (1 if regressed else 0), "\n".join(lines)
        suffix = f" regressed_names={','.join(regressed)}" if regressed else ""
        return (1 if regressed else 0), (
            f"COMPARE {status.upper()} kind=receipt buckets={len(buckets)} regressed={len(regressed)}{suffix}")

    _check_scan_report(b_doc, args.baseline)
    _check_scan_report(c_doc, args.candidate)
    if ("profile_id" in b_doc or "profile_id" in c_doc) and b_doc.get("profile_id") != c_doc.get("profile_id"):
        raise ValueError("profile_id mismatch")
    b_items = {k: (label, item) for k, label, item in _scan_items(b_doc)}
    c_items = {k: (label, item) for k, label, item in _scan_items(c_doc)}
    spill_changes, warn_changes = [], []
    for key, (label, c_item) in c_items.items():
        b_entry = b_items.get(key)
        b_item = b_entry[1] if b_entry else {}
        c_sp = {m: _metric_num(c_item.get(m)) for m in _SPILL_FIELDS}
        b_sp = {m: _metric_num(b_item.get(m)) for m in _SPILL_FIELDS}
        inc = {m: dict(baseline=b_sp[m], candidate=c_sp[m])
               for m in _SPILL_FIELDS if c_sp[m] > b_sp[m]}
        for key in sorted({k for k in c_item if k.endswith("_spill_count")}):
            cv, bv = _metric_num(c_item.get(key)), _metric_num(b_item.get(key))
            if cv > bv:
                inc[key] = dict(baseline=bv, candidate=cv)
        if inc:
            spill_changes.append(dict(kernel=label, changes=inc))
            continue
        c_warn = {m: _metric_num(c_item.get(m)) for m in _WARN_FIELDS}
        b_warn = {m: _metric_num(b_item.get(m)) for m in _WARN_FIELDS}
        c_warns = any(c_warn.values()) and not any(c_sp.values())
        b_warned = any(b_warn.values()) or b_item.get("status") in ("warn", "fail")
        if c_warns and not b_warned:
            warn_changes.append(dict(kernel=label, metrics={m: v for m, v in c_warn.items() if v}))
    b_diag, c_diag = _diagnostic_spills(b_doc), _diagnostic_spills(c_doc)
    inc = {m: dict(baseline=b_diag[m], candidate=c_diag[m]) for m in c_diag if c_diag[m] > b_diag[m]}
    if inc:
        spill_changes.append(dict(kernel="diagnostics", changes=inc))
    # Catch failures without per-kernel rows (e.g. local-memory or compiler errors) and lost telemetry.
    b_status, c_status = b_doc["status"], c_doc["status"]
    if not spill_changes and ((c_status == "fail" and b_status != "fail")
                              or (c_status == "unsupported" and b_status in ("pass", "warn"))):
        spill_changes.append(dict(kernel="artifact", changes={"status": {
            "baseline": b_status, "candidate": c_status}}))
    if (not warn_changes and type(c_doc.get("scratch_warnings")) is int
            and type(b_doc.get("scratch_warnings")) is int
            and c_doc["scratch_warnings"] > b_doc["scratch_warnings"]):
        warn_changes.append(dict(kernel="artifact", metrics={"scratch_warnings": c_doc["scratch_warnings"]}))

    unknown_coverage = (not spill_changes) and (_spill_coverage_unknown(b_doc) or _spill_coverage_unknown(c_doc))
    if unknown_coverage:
        code = 5
        status = "unsupported"
    else:
        code = 1 if spill_changes else 0
        status = "fail" if code else ("warn" if warn_changes else "pass")
    result = dict(kind="scan", ok=code == 0, status=status,
                  profile_id=c_doc.get("profile_id"),
                  baseline_status=b_doc.get("status"), candidate_status=c_doc.get("status"),
                  baseline_spills=b_doc.get("spills"), candidate_spills=c_doc.get("spills"),
                  new_spills=spill_changes, new_scratch_warnings=warn_changes)
    if unknown_coverage:
        result["error"] = "spill coverage is unsupported on baseline or candidate; unknown cannot pass against known zero"
    if args.json:
        return code, result
    if args.md:
        lines = ["| Metric | Baseline | Candidate |", "|---|---|---|",
                 f"| Status | {result['baseline_status']} | {result['candidate_status']} |",
                 f"| Spills | {_fmt_val(result['baseline_spills'])} | {_fmt_val(result['candidate_spills'])} |",
                 f"| New spill offenders | 0 | {len(spill_changes)} |",
                 f"| New scratch-only warnings | 0 | {len(warn_changes)} |"]
        if unknown_coverage:
            lines.append("| Spill coverage | unsupported | unsupported |")
        return code, "\n".join(lines)
    text = (f"COMPARE {status.upper()} kind=scan baseline={result['baseline_status']} "
            f"candidate={result['candidate_status']} new_spills={len(spill_changes)} "
            f"new_scratch_warnings={len(warn_changes)}")
    if unknown_coverage:
        text += f" error={result['error']}"
    extra = [f"  spill {w['kernel']}" for w in spill_changes] + [
        f"  scratch {w['kernel']}" for w in warn_changes]
    return code, "\n".join([text] + extra)
