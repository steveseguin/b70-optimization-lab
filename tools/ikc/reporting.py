# SPDX-License-Identifier: Apache-2.0
"""SARIF 2.1.0 and badge (Shields.io endpoint JSON / SVG) emitters for IKC CLI commands."""
import json
from pathlib import Path, PureWindowsPath
from xml.sax.saxutils import escape

IKC_VERSION = "2.0.0"
SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"

_RULES = {
    "resource-audit": dict(
        id="resource-audit",
        name="ResourceAudit",
        shortDescription=dict(text="Artifact or build-log register spill and scratch memory audit"),
        defaultConfiguration=dict(level="error"),
    ),
    "ikc/check-demo": dict(
        id="ikc/check-demo",
        name="CheckDemo",
        shortDescription=dict(text="Offline conformance self-check demonstration"),
        defaultConfiguration=dict(level="error"),
    ),
    "ikc/static-contract": dict(
        id="ikc/static-contract",
        name="StaticContract",
        shortDescription=dict(text="Static layout and oracle contract validation"),
        defaultConfiguration=dict(level="error"),
    ),
    "ikc/layout-conformance": dict(
        id="ikc/layout-conformance",
        name="LayoutConformance",
        shortDescription=dict(text="Packed weight layout bijection conformance"),
        defaultConfiguration=dict(level="error"),
    ),
    "ikc/oracle-conformance": dict(
        id="ikc/oracle-conformance",
        name="OracleConformance",
        shortDescription=dict(text="Numerical oracle parity conformance"),
        defaultConfiguration=dict(level="error"),
    ),
    "ikc/timing-receipt": dict(
        id="ikc/timing-receipt",
        name="TimingReceipt",
        shortDescription=dict(text="Timing receipt cryptographic and statistical verification"),
        defaultConfiguration=dict(level="error"),
    ),
    "ikc/compare-regression": dict(
        id="ikc/compare-regression",
        name="CompareRegression",
        shortDescription=dict(text="Baseline versus candidate regression comparison"),
        defaultConfiguration=dict(level="error"),
    ),
}

_SVG_COLORS = {
    "brightgreen": "#4c1",
    "yellow": "#dfb317",
    "red": "#e05d44",
}


def _location(uri, line=None):
    phys = dict(artifactLocation=dict(uri=uri))
    if isinstance(line, int) and line > 0:
        phys["region"] = dict(startLine=line)
    return [dict(physicalLocation=phys)]


def _finding(rule_id, level, text, uri, line=None):
    return dict(
        ruleId=rule_id,
        level=level,
        message=dict(text=str(text)),
        locations=_location(uri, line),
    )


def _path_uri(raw_path, fallback):
    if raw_path is None:
        return fallback
    raw_str = str(raw_path)
    if raw_str == "-":
        return "stdin"
    if "\\" in raw_str and not Path(raw_str).exists():
        return PureWindowsPath(raw_str).as_posix()
    try:
        return Path(raw_path).resolve().as_uri()
    except OSError:
        return PureWindowsPath(raw_str).as_posix() if "\\" in raw_str else raw_str


def default_source_uri(args):
    cmd = getattr(args, "cmd", None) or "ikc"
    if cmd == "scan":
        if getattr(args, "artifact", None) is not None:
            return _path_uri(args.artifact, "ikc://scan")
        return _path_uri(getattr(args, "log_file", None), "ikc://scan")
    if cmd == "check":
        if getattr(args, "demo", False):
            return "ikc://check/demo"
        return _path_uri(getattr(args, "static", None), "ikc://check/static")
    if cmd == "verify":
        if getattr(args, "cmd_external", None) is not None:
            return "ikc://verify/cmd"
        return _path_uri(getattr(args, "receipt", None), "ikc://verify")
    if cmd == "compare":
        return _path_uri(getattr(args, "candidate", None), "ikc://compare")
    if cmd == "check-layout":
        return _path_uri(getattr(args, "packed", None), f"ikc://check-layout/{getattr(args, 'layout', '') or 'all'}")
    if cmd == "check-oracle":
        oid = getattr(args, "oracle_flag", None) or getattr(args, "oracle_pos", None) or "all"
        return f"ikc://check-oracle/{oid}"
    return f"ikc://{cmd}"


def _scan_findings(code, row, uri):
    status = row.get("status")
    level = None
    if status == "warn" or code == 5:
        level = "warning"
    elif code == 1 or status == "fail":
        level = "error"
    if level is None:
        return []
    findings = []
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
        findings.append(_finding("resource-audit", hit_level, msg, uri, hit.get("line")))
    if findings:
        return findings
    return [_finding("resource-audit", level, row.get("error") or str(status or "finding"), uri)]


def _check_findings(code, row, uri, args):
    rule_id = "ikc/check-demo" if getattr(args, "demo", False) else "ikc/static-contract"
    if code == 5 or row.get("status") == "unsupported":
        return [rule_id], [_finding(rule_id, "warning", row.get("error") or "unsupported profile", uri)]
    if code == 0 and row.get("ok", row.get("status") == "pass"):
        return [rule_id], []
    findings = []
    if getattr(args, "demo", False) and isinstance(row.get("caught"), dict):
        for name, ok in row["caught"].items():
            if not ok:
                findings.append(_finding(rule_id, "error", f"demo check failed: {name}", uri))
    for err in row.get("errors") or []:
        findings.append(_finding(rule_id, "error", err, uri))
    if not findings:
        findings.append(_finding(rule_id, "error", row.get("error") or "check failed", uri))
    return [rule_id], findings


def _layout_findings(report, uri):
    rule_id = "ikc/layout-conformance"
    findings = []
    if not isinstance(report, dict):
        return [_finding(rule_id, "error", "layout check failed", uri)]
    lid = report.get("layout_id") or "layout"
    for item in report.get("checks") or []:
        if not item.get("ok"):
            errs = "; ".join(item.get("errors") or ["failed"])
            label = f"{lid} {item.get('type', '')} {item.get('rows', '')}x{item.get('cols', '')}".strip()
            findings.append(_finding(rule_id, "error", f"{label}: {errs}", uri))
    if not findings and not report.get("ok"):
        findings.append(_finding(rule_id, "error", report.get("error") or f"{lid} failed", uri))
    return findings


def _oracle_findings(report, uri):
    rule_id = "ikc/oracle-conformance"
    findings = []
    if not isinstance(report, dict):
        return [_finding(rule_id, "error", "oracle check failed", uri)]
    oid = report.get("oracle_id") or "oracle"
    for item in report.get("checks") or []:
        if not item.get("ok"):
            errs = "; ".join(item.get("errors") or ["failed"])
            findings.append(_finding(rule_id, "error", f"{oid} {item.get('case', '')}: {errs}", uri))
    for err in report.get("errors") or []:
        findings.append(_finding(rule_id, "error", f"{oid}: {err}", uri))
    if not findings and not report.get("ok"):
        findings.append(_finding(rule_id, "error", report.get("error") or f"{oid} failed", uri))
    return findings


def _verify_findings(code, row, uri):
    if row.get("mode") == "runner":
        rule_ids = ["ikc/layout-conformance", "ikc/oracle-conformance"]
        findings = []
        for item in row.get("layouts") or []:
            if not item.get("ok"):
                findings.extend(_layout_findings(item.get("report") or item, uri))
        for item in row.get("oracles") or []:
            if not item.get("ok"):
                findings.extend(_oracle_findings(item.get("report") or item, uri))
        if not findings and code != 0:
            findings.append(_finding("ikc/oracle-conformance", "error", row.get("error") or "verify failed", uri))
        return rule_ids, findings
    rule_id = "ikc/timing-receipt"
    if code == 0 and row.get("ok", True):
        return [rule_id], []
    level = "warning" if code == 5 or row.get("status") == "unsupported" else "error"
    msgs = row.get("errors") or ([row["error"]] if row.get("error") else [str(row.get("status") or "verify failed")])
    return [rule_id], [_finding(rule_id, level, msg, uri) for msg in msgs]


def _compare_findings(code, row, uri):
    rule_id = "ikc/compare-regression"
    findings = []
    for item in row.get("new_spills") or []:
        findings.append(_finding(rule_id, "error", f"regression in {item.get('kernel', 'artifact')}: {item.get('changes')}", uri))
    for bucket in row.get("regressed_buckets") or []:
        findings.append(_finding(rule_id, "error", f"regressed bucket: {bucket}", uri))
    for item in row.get("new_scratch_warnings") or []:
        findings.append(_finding(rule_id, "warning", f"new scratch warning in {item.get('kernel', 'artifact')}", uri))
    if code == 5 or row.get("status") == "unsupported":
        findings.append(_finding(rule_id, "warning", row.get("error") or "unsupported comparison coverage", uri))
    elif row.get("status") == "warn" and not findings:
        findings.append(_finding(rule_id, "warning", row.get("error") or "comparison warning", uri))
    elif code != 0 and not findings:
        findings.append(_finding(rule_id, "error", row.get("error") or "comparison failed", uri))
    return [rule_id], findings


def _coerce_row(code, result):
    if isinstance(result, dict):
        return result
    text = str(result)
    if text.startswith("COMPARE WARN "):
        return dict(status="warn", ok=True, error=text)
    if text.startswith("COMPARE UNSUPPORTED ") or code == 5:
        return dict(status="unsupported", ok=False, error=text)
    return dict(status="fail" if code else "pass", ok=(code == 0), error=text)


def build_sarif(cmd, code, result, source_uri=None, args=None):
    """Build a SARIF 2.1.0 document for an IKC command result."""
    uri = source_uri or (default_source_uri(args) if args is not None else f"ikc://{cmd}")
    row = _coerce_row(code, result)
    if cmd == "scan":
        rule_ids = ["resource-audit"]
        findings = _scan_findings(code, row, uri)
    elif cmd == "check":
        rule_ids, findings = _check_findings(code, row, uri, args)
    elif cmd == "verify":
        rule_ids, findings = _verify_findings(code, row, uri)
    elif cmd == "check-layout":
        rule_ids = ["ikc/layout-conformance"]
        findings = [] if (code == 0 and row.get("ok")) else _layout_findings(row, uri)
    elif cmd == "check-oracle":
        rule_ids = ["ikc/oracle-conformance"]
        findings = [] if (code == 0 and row.get("ok")) else _oracle_findings(row, uri)
    elif cmd == "compare":
        rule_ids, findings = _compare_findings(code, row, uri)
    else:
        rule_id = "resource-audit"
        rule_ids = [rule_id]
        if code == 0 and row.get("status") != "warn":
            findings = []
        else:
            level = "warning" if (code == 5 or row.get("status") in ("warn", "unsupported")) else "error"
            findings = [_finding(rule_id, level, row.get("error") or str(row.get("status") or "finding"), uri)]

    ordered_rules = []
    seen = set()
    for rid in rule_ids + [f["ruleId"] for f in findings]:
        if rid in _RULES and rid not in seen:
            ordered_rules.append(_RULES[rid])
            seen.add(rid)
    return {
        "$schema": SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "IKC",
                        "version": IKC_VERSION,
                        "rules": ordered_rules,
                    }
                },
                "results": findings,
            }
        ],
    }


def _badge_status(cmd, code, result):
    row = _coerce_row(code, result)
    status = row.get("status")
    if status == "warn":
        warn_n = row.get("scratch_warnings")
        msg = f"warn ({warn_n} scratch)" if isinstance(warn_n, int) and warn_n > 0 else "warn"
        return msg, "yellow"
    if code == 5 or status == "unsupported":
        return "unsupported", "yellow"
    if cmd == "verify" and row.get("mode") == "runner" and isinstance(row.get("summary"), dict):
        s = row["summary"]
        tag = "pass" if (code == 0 and row.get("ok")) else "fail"
        return f"{s['passed']}/{s['total']} {tag}", "brightgreen" if tag == "pass" else "red"
    if cmd in ("check-layout", "check-oracle") and isinstance(row.get("checks"), list):
        checks = row["checks"]
        passed = sum(1 for c in checks if c.get("ok"))
        tag = "pass" if (code == 0 and row.get("ok")) else "fail"
        return f"{passed}/{len(checks)} {tag}", "brightgreen" if tag == "pass" else "red"
    if cmd == "scan" and code != 0:
        spills = row.get("spills")
        if isinstance(spills, list):
            spills = len(spills)
        msg = f"fail ({spills} spills)" if isinstance(spills, int) and spills > 0 else "fail"
        return msg, "red"
    if code == 0 and row.get("ok", True):
        return "pass", "brightgreen"
    return "fail", "red"


def render_badge_svg(label, message, color):
    fill = _SVG_COLORS.get(color, "#9f9f9f")
    label_esc = escape(label)
    msg_esc = escape(message)
    lw = max(36, 10 + 7 * len(label))
    mw = max(44, 10 + 7 * len(message))
    tw = lw + mw
    lx = lw / 2.0
    mx = lw + mw / 2.0
    aria = escape(f"{label}: {message}")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{tw}" height="20" role="img" aria-label="{aria}">\n'
        f'  <title>{aria}</title>\n'
        f'  <linearGradient id="s" x2="0" y2="100%">\n'
        f'    <stop offset="0" stop-color="#bbb" stop-opacity=".1"/>\n'
        f'    <stop offset="1" stop-opacity=".1"/>\n'
        f'  </linearGradient>\n'
        f'  <clipPath id="r"><rect width="{tw}" height="20" rx="3" fill="#fff"/></clipPath>\n'
        f'  <g clip-path="url(#r)">\n'
        f'    <rect width="{lw}" height="20" fill="#555"/>\n'
        f'    <rect x="{lw}" width="{mw}" height="20" fill="{fill}"/>\n'
        f'    <rect width="{tw}" height="20" fill="url(#s)"/>\n'
        f'  </g>\n'
        f'  <g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" '
        f'text-rendering="geometricPrecision" font-size="11">\n'
        f'    <text x="{lx:.1f}" y="14">{label_esc}</text>\n'
        f'    <text x="{mx:.1f}" y="14">{msg_esc}</text>\n'
        f'  </g>\n'
        f'</svg>\n'
    )


def build_badge(cmd, code, result, badge_format="json", label="IKC"):
    message, color = _badge_status(cmd, code, result)
    if badge_format == "svg":
        return render_badge_svg(label, message, color)
    return dict(schemaVersion=1, label=label, message=message, color=color)


def resolve_badge_format(target, explicit=None):
    if explicit in ("json", "svg"):
        return explicit
    if target is not None and str(target) != "-" and str(target).lower().endswith(".svg"):
        return "svg"
    return "json"


def _write_text(target, text):
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def format_sarif(cmd, code, result, source_uri=None, args=None):
    doc = build_sarif(cmd, code, result, source_uri=source_uri, args=args)
    return json.dumps(doc, ensure_ascii=False, indent=2) + "\n"


def write_sarif(target, cmd, code, result, source_uri=None, args=None):
    _write_text(target, format_sarif(cmd, code, result, source_uri=source_uri, args=args))


def format_badge(cmd, code, result, badge_format="json"):
    payload = build_badge(cmd, code, result, badge_format=badge_format)
    if isinstance(payload, str):
        return payload
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def write_badge(target, cmd, code, result, badge_format=None):
    fmt = resolve_badge_format(target, badge_format)
    _write_text(target, format_badge(cmd, code, result, badge_format=fmt))
