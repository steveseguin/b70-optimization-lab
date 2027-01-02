#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""k13_kl_gate.py — FP64-Accumulated f32 Logit KL Divergence Gate (Backlog K13).

Compares raw little-endian float32 logit buffers [n_tokens, vocab_size] against
a reference buffer using numerically stable IEEE 754 binary64 (FP64) compensated
accumulation (`math.fsum`):
  - KL(f32_ref || cand) = sum_i p_i * (log_p_i - log_q_i)
  - Greedy top-1 agreement & exact `ndiff` token-id mismatch count (lowest-index tie-break)
  - Perplexity delta |delta_PPL| and relative delta_PPL (%)
  - Max absolute logit error and RMSE

Profiles:
  - `k13` (default): mean KL <= 0.015, exact greedy parity (ndiff == 0, top1 == 1.0)
  - `gate3` (cross-vendor Gate 3): mean KL <= 2.0e-3, min top1 >= 0.985,
    |delta_PPL%| <= 0.5%, exact ndiff == 0 (override --max-ndiff to allow small flips)

Fails closed (non-zero exit + SARIF v2.1.0) on NaN/Inf, shape mismatch, truncated
file, non-finite softmax, KL/PPL threshold breaches, or greedy parity drift.

Pure Python 3.12 standard library; zero third-party or GPU dependencies.
"""

from __future__ import annotations

import argparse
from array import array
import json
import math
from pathlib import Path
import sys
from dataclasses import dataclass
from typing import Any

SARIF_SCHEMA_URL = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"
TOOL_NAME = "k13_kl_gate"
TOOL_VERSION = "1.0.0"

DEFAULT_K13_MAX_KL = 0.015
DEFAULT_GATE3_MAX_KL = 2.0e-3
DEFAULT_GATE3_MIN_TOP1 = 0.985
DEFAULT_GATE3_MAX_REL_PPL_PCT = 0.5
PROB_SUM_TOL = 1e-9
NEG_KL_ANOMALY_TOL = -1e-12

RULES: dict[str, dict[str, str]] = {
    "KLG001": {
        "name": "KlDivergenceThresholdExceeded",
        "shortDescription": "FP64-accumulated KL(f32_ref || cand) exceeds the configured threshold.",
        "helpUri": "https://github.com/steveseguin/b70-optimization-lab/blob/main/BACKLOG_2027.md",
        "defaultLevel": "error",
    },
    "KLG002": {
        "name": "NonFiniteOrCorruptLogits",
        "shortDescription": "NaN, Inf, non-finite softmax/normalization, negative KL anomaly, or overflowing PPL detected.",
        "helpUri": "https://github.com/steveseguin/b70-optimization-lab/blob/main/BACKLOG_2027.md",
        "defaultLevel": "error",
    },
    "KLG003": {
        "name": "BufferShapeOrTruncationError",
        "shortDescription": "Missing file, empty buffer, non-float32-aligned truncation, shape mismatch, or invalid target tokens.",
        "helpUri": "https://github.com/steveseguin/b70-optimization-lab/blob/main/BACKLOG_2027.md",
        "defaultLevel": "error",
    },
    "KLG004": {
        "name": "GreedyParityMismatch",
        "shortDescription": "Greedy argmax mismatch count (ndiff) or top-1 agreement violates gate policy.",
        "helpUri": "https://github.com/steveseguin/b70-optimization-lab/blob/main/BACKLOG_2027.md",
        "defaultLevel": "error",
    },
    "KLG005": {
        "name": "PerplexityDeltaExceeded",
        "shortDescription": "|delta_PPL| or relative delta_PPL (%) exceeds configured threshold.",
        "helpUri": "https://github.com/steveseguin/b70-optimization-lab/blob/main/BACKLOG_2027.md",
        "defaultLevel": "error",
    },
}


@dataclass(frozen=True)
class Finding:
    rule_id: str
    message: str
    file_path: Path
    line: int = 1
    level: str = "error"


def normalize_uri(path: Path, repo_root: Path | None) -> str:
    resolved = path.resolve()
    if repo_root is not None:
        try:
            return resolved.relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            pass
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.name


def load_target_tokens(path: Path, expected_n_tokens: int, vocab_size: int) -> tuple[list[int] | None, list[Finding]]:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        return None, [Finding("KLG003", f"Unable to read target tokens file {path.name}: {exc}", path, 1)]
    if not raw:
        return None, [Finding("KLG003", f"Target tokens file {path.name} is empty.", path, 1)]

    tokens: list[int] = []
    if raw.startswith("["):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            return None, [Finding("KLG003", f"Invalid JSON in target tokens file {path.name}: {exc}", path, 1)]
        if not isinstance(parsed, list):
            return None, [Finding("KLG003", "JSON target tokens must be an array of integers.", path, 1)]
        for i, item in enumerate(parsed):
            if isinstance(item, bool) or not isinstance(item, int):
                return None, [Finding("KLG003", f"target_tokens[{i}] must be an integer (got {item!r}).", path, 1)]
            tokens.append(item)
    else:
        for tok_str in raw.replace(",", " ").split():
            if tok_str.startswith("+"):
                tok_str = tok_str[1:]
            if not tok_str.isdigit():
                return None, [Finding("KLG003", f"Invalid token ID {tok_str!r} in {path.name}.", path, 1)]
            tokens.append(int(tok_str))

    if len(tokens) != expected_n_tokens:
        return None, [
            Finding(
                "KLG003",
                f"target_tokens length {len(tokens)} does not match logit n_tokens {expected_n_tokens}.",
                path,
                1,
            )
        ]
    for i, tid in enumerate(tokens):
        if tid < 0 or tid >= vocab_size:
            return None, [
                Finding(
                    "KLG003",
                    f"target_tokens[{i}]={tid} out of bounds for vocab_size={vocab_size}.",
                    path,
                    1,
                )
            ]
    return tokens, []


def _stable_log_softmax_fp64(logits: list[float], label: str, token_idx: int, src_path: Path) -> tuple[list[float], list[float], int, Finding | None]:
    max_val = logits[0]
    argmax_idx = 0
    for idx, val in enumerate(logits):
        if not math.isfinite(val):
            return [], [], -1, Finding(
                "KLG002",
                f"Non-finite {label} logit at token={token_idx}, vocab={idx}: {val!r}.",
                src_path,
                1,
            )
        if val > max_val:
            max_val = val
            argmax_idx = idx

    exp_shifted: list[float] = []
    for idx, val in enumerate(logits):
        diff = val - max_val
        if not math.isfinite(diff):
            return [], [], -1, Finding(
                "KLG002",
                f"Non-finite shifted {label} logit at token={token_idx}, vocab={idx}.",
                src_path,
                1,
            )
        e = math.exp(diff)
        if not math.isfinite(e):
            return [], [], -1, Finding(
                "KLG002",
                f"Non-finite exp() in {label} softmax at token={token_idx}, vocab={idx}.",
                src_path,
                1,
            )
        exp_shifted.append(e)

    z = math.fsum(exp_shifted)
    if not math.isfinite(z) or z <= 0.0:
        return [], [], -1, Finding(
            "KLG002",
            f"Non-finite or non-positive softmax denominator in {label} at token={token_idx}: Z={z!r}.",
            src_path,
            1,
        )

    log_z = max_val + math.log(z)
    if not math.isfinite(log_z):
        return [], [], -1, Finding(
            "KLG002",
            f"Non-finite log-sum-exp in {label} at token={token_idx}: log_z={log_z!r}.",
            src_path,
            1,
        )

    log_probs: list[float] = []
    probs: list[float] = []
    for val in logits:
        lp = val - log_z
        if not math.isfinite(lp):
            return [], [], -1, Finding(
                "KLG002",
                f"Non-finite log-prob in {label} at token={token_idx}: {lp!r}.",
                src_path,
                1,
            )
        p = math.exp(lp)
        if not math.isfinite(p) or p < 0.0:
            return [], [], -1, Finding(
                "KLG002",
                f"Non-finite prob in {label} at token={token_idx}: {p!r}.",
                src_path,
                1,
            )
        log_probs.append(lp)
        probs.append(p)

    prob_sum = math.fsum(probs)
    if not math.isfinite(prob_sum) or abs(prob_sum - 1.0) > PROB_SUM_TOL:
        return [], [], -1, Finding(
            "KLG002",
            f"Softmax probability sum failed normalization in {label} at token={token_idx}: sum={prob_sum:.15g}.",
            src_path,
            1,
        )
    return log_probs, probs, argmax_idx, None


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sorted_vals[lo]
    frac = rank - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _read_f32_row(fh: Any, vocab_size: int) -> list[float]:
    arr = array("f")
    arr.fromfile(fh, vocab_size)
    if sys.byteorder != "little":
        arr.byteswap()
    return [float(x) for x in arr]


def evaluate_kl_buffers(
    ref_path: Path,
    cand_path: Path,
    *,
    vocab_size: int,
    expected_n_tokens: int | None,
    target_tokens_path: Path | None,
    max_kl: float,
    max_token_kl: float | None,
    max_ndiff: int,
    min_top1: float,
    max_delta_ppl: float | None,
    max_rel_delta_ppl_pct: float | None,
    profile: str,
) -> tuple[dict[str, Any], list[Finding]]:
    findings: list[Finding] = []
    report: dict[str, Any] = {
        "tool": TOOL_NAME,
        "version": TOOL_VERSION,
        "profile": profile,
        "passed": False,
        "vocab_size": vocab_size,
        "thresholds": {
            "max_kl": max_kl,
            "max_token_kl": max_token_kl,
            "max_ndiff": max_ndiff,
            "min_top1": min_top1,
            "max_delta_ppl": max_delta_ppl,
            "max_rel_delta_ppl_pct": max_rel_delta_ppl_pct,
        },
    }

    if vocab_size <= 0:
        findings.append(Finding("KLG003", f"vocab_size must be > 0 (got {vocab_size}).", ref_path, 1))
        return report, findings

    for label, p in (("ref", ref_path), ("cand", cand_path)):
        if not p.exists() or not p.is_file():
            findings.append(Finding("KLG003", f"{label} buffer file does not exist or is not a regular file: {p}.", p, 1))
    if findings:
        return report, findings

    ref_size = ref_path.stat().st_size
    cand_size = cand_path.stat().st_size
    row_bytes = vocab_size * 4

    for label, p, sz in (("ref", ref_path, ref_size), ("cand", cand_path, cand_size)):
        if sz == 0:
            findings.append(Finding("KLG003", f"{label} buffer is empty (0 bytes).", p, 1))
        elif sz % 4 != 0:
            findings.append(
                Finding("KLG003", f"{label} buffer size ({sz} B) is truncated (not a multiple of 4 bytes/float32).", p, 1)
            )
        elif sz % row_bytes != 0:
            findings.append(
                Finding(
                    "KLG003",
                    f"{label} buffer size ({sz} B) is not an exact multiple of vocab_size*4 ({row_bytes} B).",
                    p,
                    1,
                )
            )

    if ref_size != cand_size:
        findings.append(
            Finding(
                "KLG003",
                f"Buffer byte-size mismatch: ref={ref_size} B != cand={cand_size} B.",
                cand_path,
                1,
            )
        )
    if findings:
        return report, findings

    n_tokens = ref_size // row_bytes
    if expected_n_tokens is not None and n_tokens != expected_n_tokens:
        findings.append(
            Finding(
                "KLG003",
                f"Token count mismatch: buffer contains {n_tokens} tokens, expected --n-tokens={expected_n_tokens}.",
                ref_path,
                1,
            )
        )
        return report, findings

    target_tokens: list[int] | None = None
    ppl_mode = "ref_argmax_tokens"
    if target_tokens_path is not None:
        target_tokens, t_findings = load_target_tokens(target_tokens_path, n_tokens, vocab_size)
        if t_findings:
            findings.extend(t_findings)
            return report, findings
        ppl_mode = "target_tokens"

    kl_values: list[float] = []
    ref_nlls: list[float] = []
    cand_nlls: list[float] = []
    sq_errors: list[float] = []
    max_abs_diff = 0.0
    top1_agree = 0
    first_mismatch: dict[str, int] | None = None
    max_kl_token_idx = 0
    max_kl_val = -1.0

    with ref_path.open("rb") as f_ref, cand_path.open("rb") as f_cand:
        for t in range(n_tokens):
            try:
                p_logits = _read_f32_row(f_ref, vocab_size)
                q_logits = _read_f32_row(f_cand, vocab_size)
            except EOFError:
                findings.append(
                    Finding("KLG003", f"Unexpected EOF while reading float32 row {t}/{n_tokens}.", cand_path, 1)
                )
                return report, findings

            log_p, probs_p, argmax_p, err_p = _stable_log_softmax_fp64(p_logits, "ref", t, ref_path)
            if err_p is not None:
                findings.append(err_p)
                return report, findings

            log_q, _probs_q, argmax_q, err_q = _stable_log_softmax_fp64(q_logits, "cand", t, cand_path)
            if err_q is not None:
                findings.append(err_q)
                return report, findings

            # Row KL(p || q) = sum_{p_i > 0} p_i * (log_p_i - log_q_i) in compensated FP64
            kl_terms: list[float] = []
            row_sq_terms: list[float] = []
            for v in range(vocab_size):
                diff = abs(p_logits[v] - q_logits[v])
                if diff > max_abs_diff:
                    max_abs_diff = diff
                row_sq_terms.append(diff * diff)
                pv = probs_p[v]
                if pv > 0.0:
                    term = pv * (log_p[v] - log_q[v])
                    if not math.isfinite(term):
                        findings.append(
                            Finding(
                                "KLG002",
                                f"Non-finite KL term at token={t}, vocab={v}: {term!r}.",
                                cand_path,
                                1,
                            )
                        )
                        return report, findings
                    kl_terms.append(term)

            kl_t = math.fsum(kl_terms)
            if not math.isfinite(kl_t):
                findings.append(
                    Finding("KLG002", f"Non-finite row KL divergence at token={t}: {kl_t!r}.", cand_path, 1)
                )
                return report, findings
            if kl_t < NEG_KL_ANOMALY_TOL:
                findings.append(
                    Finding(
                        "KLG002",
                        f"Negative KL divergence anomaly at token={t}: KL={kl_t:.12g} < {NEG_KL_ANOMALY_TOL}.",
                        cand_path,
                        1,
                    )
                )
                return report, findings
            if kl_t < 0.0:
                kl_t = 0.0

            kl_values.append(kl_t)
            if kl_t > max_kl_val:
                max_kl_val = kl_t
                max_kl_token_idx = t

            sq_errors.append(math.fsum(row_sq_terms))

            if argmax_p == argmax_q:
                top1_agree += 1
            elif first_mismatch is None:
                first_mismatch = {"token_index": t, "ref_id": argmax_p, "cand_id": argmax_q}

            eval_tid = target_tokens[t] if target_tokens is not None else argmax_p
            ref_nlls.append(-log_p[eval_tid])
            cand_nlls.append(-log_q[eval_tid])

    mean_kl = math.fsum(kl_values) / n_tokens
    sorted_kl = sorted(kl_values)
    p95_kl = _percentile(sorted_kl, 95.0)
    ndiff = n_tokens - top1_agree
    top1_agreement = top1_agree / n_tokens
    rmse = math.sqrt(math.fsum(sq_errors) / (n_tokens * vocab_size))

    mean_ref_nll = math.fsum(ref_nlls) / n_tokens
    mean_cand_nll = math.fsum(cand_nlls) / n_tokens
    try:
        ppl_ref = math.exp(mean_ref_nll)
        ppl_cand = math.exp(mean_cand_nll)
    except OverflowError:
        findings.append(
            Finding(
                "KLG002",
                f"Perplexity overflowed FP64 (mean_ref_nll={mean_ref_nll:.6g}, mean_cand_nll={mean_cand_nll:.6g}).",
                cand_path,
                1,
            )
        )
        return report, findings

    if not (math.isfinite(ppl_ref) and math.isfinite(ppl_cand) and ppl_ref > 0.0):
        findings.append(
            Finding("KLG002", f"Non-finite perplexity (ppl_ref={ppl_ref!r}, ppl_cand={ppl_cand!r}).", cand_path, 1)
        )
        return report, findings

    abs_delta_ppl = abs(ppl_cand - ppl_ref)
    rel_delta_ppl_pct = 100.0 * (ppl_cand - ppl_ref) / ppl_ref

    report.update(
        {
            "n_tokens": n_tokens,
            "kl_mean": mean_kl,
            "kl_max": max_kl_val,
            "kl_max_token_index": max_kl_token_idx,
            "kl_p95": p95_kl,
            "top1_agree_count": top1_agree,
            "top1_agreement": top1_agreement,
            "ndiff": ndiff,
            "first_mismatch": first_mismatch,
            "ppl_mode": ppl_mode,
            "ppl_ref": ppl_ref,
            "ppl_cand": ppl_cand,
            "abs_delta_ppl": abs_delta_ppl,
            "rel_delta_ppl_pct": rel_delta_ppl_pct,
            "max_abs_logit_diff": max_abs_diff,
            "rmse_logit_diff": rmse,
        }
    )

    if mean_kl > max_kl:
        findings.append(
            Finding(
                "KLG001",
                f"mean KL(f32_ref || cand)={mean_kl:.6g} > threshold={max_kl:.6g} (max_kl={max_kl_val:.6g} at token={max_kl_token_idx}).",
                cand_path,
                1,
            )
        )
    if max_token_kl is not None and max_kl_val > max_token_kl:
        findings.append(
            Finding(
                "KLG001",
                f"max per-token KL={max_kl_val:.6g} at token={max_kl_token_idx} > --max-token-kl={max_token_kl:.6g}.",
                cand_path,
                1,
            )
        )
    if ndiff > max_ndiff:
        mismatch_str = (
            f" (first mismatch at token={first_mismatch['token_index']}: ref={first_mismatch['ref_id']} != cand={first_mismatch['cand_id']})"
            if first_mismatch is not None
            else ""
        )
        findings.append(
            Finding(
                "KLG004",
                f"Greedy parity failed: ndiff={ndiff} > max_ndiff={max_ndiff}, top1={top1_agreement:.4%}{mismatch_str}.",
                cand_path,
                1,
            )
        )
    if top1_agreement < min_top1:
        findings.append(
            Finding(
                "KLG004",
                f"Top-1 agreement {top1_agreement:.4%} < min_top1={min_top1:.4%} (ndiff={ndiff}/{n_tokens}).",
                cand_path,
                1,
            )
        )
    if max_delta_ppl is not None and abs_delta_ppl > max_delta_ppl:
        findings.append(
            Finding(
                "KLG005",
                f"|delta_PPL|={abs_delta_ppl:.6g} > max_delta_ppl={max_delta_ppl:.6g} (ref={ppl_ref:.6g}, cand={ppl_cand:.6g}).",
                cand_path,
                1,
            )
        )
    if max_rel_delta_ppl_pct is not None and abs(rel_delta_ppl_pct) > max_rel_delta_ppl_pct:
        findings.append(
            Finding(
                "KLG005",
                f"|delta_PPL%|={abs(rel_delta_ppl_pct):.4f}% > max_rel_delta_ppl_pct={max_rel_delta_ppl_pct:.4f}% "
                f"(ref={ppl_ref:.6g}, cand={ppl_cand:.6g}).",
                cand_path,
                1,
            )
        )

    report["passed"] = len(findings) == 0
    return report, findings


def build_sarif(findings: list[Finding], repo_root: Path | None) -> dict[str, Any]:
    rules_list = [
        {
            "id": rule_id,
            "name": meta["name"],
            "shortDescription": {"text": meta["shortDescription"]},
            "helpUri": meta["helpUri"],
            "defaultConfiguration": {"level": meta["defaultLevel"]},
        }
        for rule_id, meta in RULES.items()
    ]
    results = [
        {
            "ruleId": f.rule_id,
            "level": f.level,
            "message": {"text": f.message},
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": {"uri": normalize_uri(f.file_path, repo_root)},
                        "region": {"startLine": max(1, f.line)},
                    }
                }
            ],
        }
        for f in findings
    ]
    return {
        "$schema": SARIF_SCHEMA_URL,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": TOOL_NAME,
                        "version": TOOL_VERSION,
                        "informationUri": "https://github.com/steveseguin/b70-optimization-lab",
                        "rules": rules_list,
                    }
                },
                "results": results,
            }
        ],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="K13 FP64-accumulated KL(f32_ref || cand), top-1, |delta_PPL|, and ndiff=0 gate."
    )
    parser.add_argument("--ref", type=Path, required=True, help="Reference binary LE float32 logit buffer.")
    parser.add_argument("--cand", type=Path, required=True, help="Candidate binary LE float32 logit buffer.")
    parser.add_argument("--vocab-size", type=int, required=True, help="Vocabulary size (floats per token row).")
    parser.add_argument("--n-tokens", type=int, default=None, help="Optional expected token count for strict shape check.")
    parser.add_argument(
        "--target-tokens",
        type=Path,
        default=None,
        help="Optional JSON array or whitespace-separated list of target token IDs for true PPL calculation.",
    )
    parser.add_argument(
        "--profile",
        choices=("k13", "gate3"),
        default="k13",
        help="Threshold preset: 'k13' (KL<=0.015, ndiff=0) or 'gate3' (KL<=2.0e-3, top1>=98.5%%, |dPPL|<=0.5%%, ndiff=0).",
    )
    parser.add_argument("--max-kl", type=float, default=None, help="Override max allowed mean KL(f32_ref || cand).")
    parser.add_argument("--max-token-kl", type=float, default=None, help="Optional hard ceiling on single-token max KL.")
    parser.add_argument("--max-ndiff", type=int, default=None, help="Override max allowed greedy argmax mismatches (default: 0).")
    parser.add_argument("--min-top1", type=float, default=None, help="Override min top-1 agreement in [0, 1].")
    parser.add_argument("--max-delta-ppl", type=float, default=None, help="Optional max allowed absolute |delta_PPL|.")
    parser.add_argument("--max-rel-delta-ppl-pct", type=float, default=None, help="Optional max allowed |delta_PPL| percentage.")
    parser.add_argument("--sarif", type=Path, default=None, help="Write SARIF v2.1.0 output to this path.")
    parser.add_argument("--report-json", type=Path, default=None, help="Write detailed JSON report to this path.")
    parser.add_argument("--repo-root", type=Path, default=None, help="Optional root path for relative SARIF URIs.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.profile == "gate3":
        max_kl = DEFAULT_GATE3_MAX_KL if args.max_kl is None else args.max_kl
        max_rel_ppl = DEFAULT_GATE3_MAX_REL_PPL_PCT if args.max_rel_delta_ppl_pct is None else args.max_rel_delta_ppl_pct
        max_ndiff = 0 if args.max_ndiff is None else args.max_ndiff
        min_top1 = (1.0 if max_ndiff == 0 else DEFAULT_GATE3_MIN_TOP1) if args.min_top1 is None else args.min_top1
    else:
        max_kl = DEFAULT_K13_MAX_KL if args.max_kl is None else args.max_kl
        max_rel_ppl = args.max_rel_delta_ppl_pct
        max_ndiff = 0 if args.max_ndiff is None else args.max_ndiff
        min_top1 = (1.0 if max_ndiff == 0 else 0.0) if args.min_top1 is None else args.min_top1

    if not math.isfinite(max_kl) or max_kl < 0.0:
        print(f"[ERROR] --max-kl must be finite and >= 0 (got {max_kl!r}).", file=sys.stderr)
        return 2
    if args.max_token_kl is not None and (not math.isfinite(args.max_token_kl) or args.max_token_kl < 0.0):
        print(f"[ERROR] --max-token-kl must be finite and >= 0 (got {args.max_token_kl!r}).", file=sys.stderr)
        return 2
    if max_ndiff < 0:
        print(f"[ERROR] --max-ndiff must be >= 0 (got {max_ndiff!r}).", file=sys.stderr)
        return 2
    if not math.isfinite(min_top1) or not (0.0 <= min_top1 <= 1.0):
        print(f"[ERROR] --min-top1 must be in [0, 1] (got {min_top1!r}).", file=sys.stderr)
        return 2
    if args.max_delta_ppl is not None and (not math.isfinite(args.max_delta_ppl) or args.max_delta_ppl < 0.0):
        print(f"[ERROR] --max-delta-ppl must be finite and >= 0.", file=sys.stderr)
        return 2
    if max_rel_ppl is not None and (not math.isfinite(max_rel_ppl) or max_rel_ppl < 0.0):
        print(f"[ERROR] --max-rel-delta-ppl-pct must be finite and >= 0.", file=sys.stderr)
        return 2
    if args.n_tokens is not None and args.n_tokens <= 0:
        print(f"[ERROR] --n-tokens must be > 0.", file=sys.stderr)
        return 2

    report, findings = evaluate_kl_buffers(
        args.ref,
        args.cand,
        vocab_size=args.vocab_size,
        expected_n_tokens=args.n_tokens,
        target_tokens_path=args.target_tokens,
        max_kl=max_kl,
        max_token_kl=args.max_token_kl,
        max_ndiff=max_ndiff,
        min_top1=min_top1,
        max_delta_ppl=args.max_delta_ppl,
        max_rel_delta_ppl_pct=max_rel_ppl,
        profile=args.profile,
    )

    if args.sarif is not None:
        args.sarif.parent.mkdir(parents=True, exist_ok=True)
        args.sarif.write_text(json.dumps(build_sarif(findings, args.repo_root), indent=2) + "\n", encoding="utf-8")

    if args.report_json is not None:
        report["findings"] = [
            {
                "ruleId": f.rule_id,
                "level": f.level,
                "file": normalize_uri(f.file_path, args.repo_root),
                "line": f.line,
                "message": f.message,
            }
            for f in findings
        ]
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if findings:
        for f in findings:
            print(f"[FAIL] {f.rule_id} {f.file_path}:{f.line} - {f.message}", file=sys.stderr)
        return 1

    print(
        f"[OK] {TOOL_NAME} passed [{args.profile}]: n_tokens={report['n_tokens']} vocab={report['vocab_size']} "
        f"mean_kl={report['kl_mean']:.6g} max_kl={report['kl_max']:.6g} "
        f"top1={report['top1_agreement']:.4%} ndiff={report['ndiff']} "
        f"|dPPL|={report['abs_delta_ppl']:.6g} ({report['rel_delta_ppl_pct']:+.4f}%) [{report['ppl_mode']}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
