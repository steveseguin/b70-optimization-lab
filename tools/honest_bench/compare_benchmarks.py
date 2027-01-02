#!/usr/bin/env python3
"""Standalone apples-to-apples benchmark comparator & scorecard generator.

Pure Python 3.12 stdlib CLI. Enforces strict 9-tuple bucket keys:
  (model, quant, hardware, ctx_bucket, temp_mode, drafter_class,
   precision_mode, kv_dtype, scope)

Zero-spin rules:
- External competitor claims are ALWAYS labeled [REPORTED / UNVERIFIED].
- Untested SKUs (e.g., B580, Pro B50, Pro B60, Pro B65 Super) stay strictly N/A.
- Simulated --vram-cap runs are rejected from native hardware buckets.
- Contradictory metadata (e.g., lossless + int4 KV, T=0 + temperature=1.0,
  vit_only + fresh E2E, cached/adaptive + fresh full-detail) is rejected.
- HTML output is accessible light-mode, self-contained, zero-CDN, zero-<script>,
  and escapes all dynamic strings with html.escape(..., quote=True).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import html
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Sequence


BUCKET_KEY_FIELDS: tuple[str, ...] = (
    "model",
    "quant",
    "hardware",
    "ctx_bucket",
    "temp_mode",
    "drafter_class",
    "precision_mode",
    "kv_dtype",
    "scope",
)

ALLOWED_SILICON_KINDS = frozenset({"native", "vram_cap_sim", "unspec"})
ALLOWED_TEMP_MODES = frozenset({"T=0", "T>0", "T_unspec", "n/a"})
ALLOWED_PRECISION_MODES = frozenset(
    {"lossless", "balanced", "speed", "bit_exact_fixed", "unspec"}
)
ALLOWED_STATUSES = frozenset({"verified_live", "reported_unverified"})
ALLOWED_PROVENANCE = frozenset(
    {
        "arcane_verified_silicon",
        "vendor_author",
        "independent_3p",
        "community_reddit",
        "passive_signal",
        "secondary_press",
    }
)
LOSSY_KV_DTYPES = frozenset(
    {"q8_0", "int8", "k8v4", "int4", "fp4", "int4_kvqsa"}
)
ALLOWED_KV_DTYPES = frozenset(
    {"fp16", "bf16", "q8_0", "int8", "k8v4", "int4", "fp4", "int4_kvqsa", "n/a", "unspec"}
)
ALLOWED_DRAFTER_CLASSES = frozenset(
    {
        "plain",
        "mtp",
        "wide_mtp",
        "dflash2",
        "dflash7",
        "dblaze",
        "dflare",
        "dfly2",
        "dspark",
        "selfspec_lora",
        "unspec",
        "n/a",
    }
)
UNSPEC_SENTINELS = frozenset({"unspec", "T_unspec"})

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_.\-]*$")

DEFAULT_TRACKED_SKUS: tuple[dict[str, str], ...] = (
    {
        "hardware": "1x_b70_linux_native",
        "label": "Intel Arc Pro B70 (32 GB, Linux)",
        "die": "bmg_g31",
        "pci_id": "0xE223",
    },
    {
        "hardware": "1x_b70_win11_native",
        "label": "Intel Arc Pro B70 (32 GB, Win11 Native)",
        "die": "bmg_g31",
        "pci_id": "0xE223",
    },
    {
        "hardware": "1x_b70_plus_rx9060xt_win11_native",
        "label": "Intel Arc Pro B70 + AMD RX 9060 XT (Win11 Hybrid)",
        "die": "bmg_g31+gfx1200",
        "pci_id": "0xE223+RDNA4",
    },
    {
        "hardware": "2x_b70_linux_native",
        "label": "2x Intel Arc Pro B70 (64 GB, Linux)",
        "die": "bmg_g31",
        "pci_id": "0xE223",
    },
    {
        "hardware": "4x_b70_linux_native",
        "label": "4x Intel Arc Pro B70 (128 GB, Linux)",
        "die": "bmg_g31",
        "pci_id": "0xE223",
    },
    {
        "hardware": "6x_b70_linux_native",
        "label": "6x Intel Arc Pro B70 (192 GB, Linux)",
        "die": "bmg_g31",
        "pci_id": "0xE223",
    },
    {
        "hardware": "1x_b580_linux_native",
        "label": "Intel Arc B580 (12 GB, Linux)",
        "die": "bmg_g21",
        "pci_id": "0xE20B",
    },
    {
        "hardware": "1x_b50_linux_native",
        "label": "Intel Arc Pro B50 (16 GB, Linux)",
        "die": "bmg_g21",
        "pci_id": "0xE212",
    },
    {
        "hardware": "1x_b60_linux_native",
        "label": "Intel Arc Pro B60 (24 GB, Linux)",
        "die": "bmg_g21",
        "pci_id": "0xE211",
    },
    {
        "hardware": "1x_b65_super_linux_native",
        "label": "Intel Arc Pro B65 Super (32 GB, Linux)",
        "die": "bmg_g31",
        "pci_id": "0xE222? [UNVERIFIED]",
    },
    {
        "hardware": "1x_b65_linux_native",
        "label": "Intel Arc Pro B65 (32 GB, Linux)",
        "die": "bmg_g31",
        "pci_id": "0xE222",
    },
)

REPORTED_TAG = "[REPORTED / UNVERIFIED]"
VERIFIED_TAG = "[VERIFIED LIVE]"


class ReceiptValidationError(ValueError):
    """Raised when a benchmark receipt violates schema or honesty invariants."""


@dataclass(frozen=True)
class Receipt:
    id: str
    engine: str
    engine_version: str
    status: str
    provenance: str
    model: str
    model_display: str
    quant: str
    hardware: str
    silicon_kind: str
    ctx_bucket: str
    temp_mode: str
    drafter_class: str
    precision_mode: str
    kv_dtype: str
    scope: str
    workload: str
    metric_name: str
    metric_value: float
    metric_unit: str
    metric_range: tuple[float, float] | None = None
    display_decimals: int | None = None
    lower_is_better: bool = False
    temperature: float | None = None
    vram_cap_gib: float | None = None
    is_simulated: bool = False
    vit_only: bool = False
    cached_or_adaptive: bool = False
    ndiff_zero: bool | None = None
    bare_headline: bool = False
    commit_sha: str = ""
    node: str = ""
    receipt_source: str = ""
    verification: str = ""
    notes: str = ""
    secondary_metrics: tuple[tuple[str, str], ...] = ()
    extra_tags: tuple[str, ...] = ()

    def bucket_key(self) -> tuple[str, ...]:
        return tuple(getattr(self, f) for f in BUCKET_KEY_FIELDS)

    def bucket_dict(self) -> dict[str, str]:
        return {f: getattr(self, f) for f in BUCKET_KEY_FIELDS}

    def is_external(self) -> bool:
        return self.engine.lower() != "arcane" or self.status != "verified_live"

    def is_verified_arcane(self) -> bool:
        return self.engine.lower() == "arcane" and self.status == "verified_live"

    def is_simulated_cap(self) -> bool:
        return self.silicon_kind == "vram_cap_sim" or self.is_simulated

    def status_badge(self) -> str:
        if self.is_verified_arcane():
            return VERIFIED_TAG
        return REPORTED_TAG

    def unspec_fields(self) -> tuple[str, ...]:
        return tuple(
            f for f in BUCKET_KEY_FIELDS if getattr(self, f) in UNSPEC_SENTINELS
        )

    def display_metric(self) -> str:
        d = self.display_decimals
        if self.metric_range is not None:
            lo, hi = self.metric_range
            if lo < self.metric_value < hi:
                return (
                    f"{_fmt_num(self.metric_value, d)} {self.metric_unit} "
                    f"({_fmt_num(lo, d)}–{_fmt_num(hi, d)})"
                )
            return f"{_fmt_num(lo, d)}–{_fmt_num(hi, d)} {self.metric_unit}"
        return f"{_fmt_num(self.metric_value, d)} {self.metric_unit}"


@dataclass(frozen=True)
class MismatchDetail:
    field: str
    value_a: str
    value_b: str
    reason: str


@dataclass(frozen=True)
class ComparisonResult:
    comparable: bool
    id_a: str
    id_b: str
    bucket_key_a: tuple[str, ...]
    bucket_key_b: tuple[str, ...]
    mismatches: tuple[MismatchDetail, ...] = field(default_factory=tuple)


def _fmt_num(val: float, decimals: int | None = None) -> str:
    if decimals is not None:
        return f"{val:.{decimals}f}"
    if val == int(val) and abs(val) < 1e12:
        return str(int(val))
    s = f"{val:.2f}".rstrip("0").rstrip(".")
    return s if s else "0"


def _require_nonempty_str(raw: dict[str, Any], key: str, ctx: str) -> str:
    if key not in raw:
        raise ReceiptValidationError(f"{ctx}: missing required field '{key}'")
    val = raw[key]
    if not isinstance(val, str) or not val.strip():
        raise ReceiptValidationError(
            f"{ctx}: field '{key}' must be a non-empty string"
        )
    return val.strip()


def _optional_str(raw: dict[str, Any], key: str, ctx: str) -> str:
    if key not in raw or raw[key] is None:
        return ""
    val = raw[key]
    if not isinstance(val, str):
        raise ReceiptValidationError(f"{ctx}: field '{key}' must be a string")
    return val.strip()


def _optional_bool(raw: dict[str, Any], key: str, ctx: str, default: bool = False) -> bool:
    if key not in raw or raw[key] is None:
        return default
    val = raw[key]
    if not isinstance(val, bool):
        raise ReceiptValidationError(f"{ctx}: field '{key}' must be a boolean")
    return val


def _optional_tristate_bool(raw: dict[str, Any], key: str, ctx: str) -> bool | None:
    if key not in raw or raw[key] is None:
        return None
    val = raw[key]
    if not isinstance(val, bool):
        raise ReceiptValidationError(
            f"{ctx}: field '{key}' must be a boolean or null"
        )
    return val


def _require_finite_nonneg(val: Any, key: str, ctx: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ReceiptValidationError(
            f"{ctx}: field '{key}' must be a finite number"
        )
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise ReceiptValidationError(
            f"{ctx}: field '{key}' must be finite and >= 0 (got {val!r})"
        )
    return fval


def _optional_finite_nonneg(raw: dict[str, Any], key: str, ctx: str) -> float | None:
    if key not in raw or raw[key] is None:
        return None
    return _require_finite_nonneg(raw[key], key, ctx)


def _normalize_slug(val: str, key: str, ctx: str) -> str:
    norm = val.strip().lower()
    if not SLUG_RE.match(norm):
        raise ReceiptValidationError(
            f"{ctx}: field '{key}' value {val!r} is not a valid canonical slug"
        )
    return norm


def validate_and_parse_receipt(
    raw: Any, *, source_file: str = "<memory>", index: int = 0
) -> Receipt:
    ctx = f"{source_file}[{index}]"
    if not isinstance(raw, dict):
        raise ReceiptValidationError(f"{ctx}: receipt entry must be a JSON object")

    rid = _require_nonempty_str(raw, "id", ctx)
    ctx = f"{source_file}[{index}:{rid}]"

    engine = _require_nonempty_str(raw, "engine", ctx).lower()
    engine_version = _require_nonempty_str(raw, "engine_version", ctx)
    status = _require_nonempty_str(raw, "status", ctx)
    if status not in ALLOWED_STATUSES:
        raise ReceiptValidationError(
            f"{ctx}: invalid status {status!r}; allowed: {sorted(ALLOWED_STATUSES)}"
        )

    provenance = _require_nonempty_str(raw, "provenance", ctx)
    if provenance not in ALLOWED_PROVENANCE:
        raise ReceiptValidationError(
            f"{ctx}: invalid provenance {provenance!r}; allowed: {sorted(ALLOWED_PROVENANCE)}"
        )

    if engine != "arcane" and status == "verified_live":
        raise ReceiptValidationError(
            f"{ctx}: external engine {engine!r} cannot claim status 'verified_live'; "
            f"external claims must use 'reported_unverified'"
        )
    if engine != "arcane" and provenance == "arcane_verified_silicon":
        raise ReceiptValidationError(
            f"{ctx}: external engine {engine!r} cannot use provenance 'arcane_verified_silicon'"
        )

    # Strict 9-tuple bucket fields
    model = _normalize_slug(_require_nonempty_str(raw, "model", ctx), "model", ctx)
    model_display = _optional_str(raw, "model_display", ctx) or model
    quant = _require_nonempty_str(raw, "quant", ctx)
    hardware = _normalize_slug(
        _require_nonempty_str(raw, "hardware", ctx), "hardware", ctx
    )
    ctx_bucket = _normalize_slug(
        _require_nonempty_str(raw, "ctx_bucket", ctx), "ctx_bucket", ctx
    )
    temp_mode = _require_nonempty_str(raw, "temp_mode", ctx)
    if temp_mode not in ALLOWED_TEMP_MODES:
        raise ReceiptValidationError(
            f"{ctx}: invalid temp_mode {temp_mode!r}; allowed: {sorted(ALLOWED_TEMP_MODES)}"
        )
    drafter_class = _require_nonempty_str(raw, "drafter_class", ctx).lower()
    if drafter_class not in ALLOWED_DRAFTER_CLASSES:
        raise ReceiptValidationError(
            f"{ctx}: invalid drafter_class {drafter_class!r}; allowed: {sorted(ALLOWED_DRAFTER_CLASSES)}"
        )
    precision_mode = _require_nonempty_str(raw, "precision_mode", ctx).lower()
    if precision_mode not in ALLOWED_PRECISION_MODES:
        raise ReceiptValidationError(
            f"{ctx}: invalid precision_mode {precision_mode!r}; allowed: {sorted(ALLOWED_PRECISION_MODES)}"
        )
    kv_dtype = _require_nonempty_str(raw, "kv_dtype", ctx).lower()
    if kv_dtype not in ALLOWED_KV_DTYPES:
        raise ReceiptValidationError(
            f"{ctx}: invalid kv_dtype {kv_dtype!r}; allowed: {sorted(ALLOWED_KV_DTYPES)}"
        )
    scope = _normalize_slug(_require_nonempty_str(raw, "scope", ctx), "scope", ctx)

    silicon_kind = _require_nonempty_str(raw, "silicon_kind", ctx).lower()
    if silicon_kind not in ALLOWED_SILICON_KINDS:
        raise ReceiptValidationError(
            f"{ctx}: invalid silicon_kind {silicon_kind!r}; allowed: {sorted(ALLOWED_SILICON_KINDS)}"
        )

    temperature = _optional_finite_nonneg(raw, "temperature", ctx)
    vram_cap_gib = _optional_finite_nonneg(raw, "vram_cap_gib", ctx)
    is_simulated = _optional_bool(raw, "is_simulated", ctx, default=False)
    vit_only = _optional_bool(raw, "vit_only", ctx, default=False)
    cached_or_adaptive = _optional_bool(raw, "cached_or_adaptive", ctx, default=False)
    ndiff_zero = _optional_tristate_bool(raw, "ndiff_zero", ctx)
    bare_headline = _optional_bool(raw, "bare_headline", ctx, default=False)

    # Anti-spoofing & contradiction checks
    hw_has_cap_sim = "cap_sim" in hardware or "vram-cap" in hardware or "vram_cap" in hardware
    if vram_cap_gib is not None or is_simulated:
        if silicon_kind != "vram_cap_sim":
            raise ReceiptValidationError(
                f"{ctx}: simulated/--vram-cap run cannot claim silicon_kind={silicon_kind!r}; "
                f"must be 'vram_cap_sim'"
            )
        if not hw_has_cap_sim:
            raise ReceiptValidationError(
                f"{ctx}: simulated/--vram-cap hardware slug {hardware!r} must include 'cap_sim'"
            )
    if silicon_kind == "vram_cap_sim" and not hw_has_cap_sim:
        raise ReceiptValidationError(
            f"{ctx}: silicon_kind='vram_cap_sim' requires 'cap_sim' in hardware slug {hardware!r}"
        )
    if silicon_kind == "native" and hw_has_cap_sim:
        raise ReceiptValidationError(
            f"{ctx}: hardware slug {hardware!r} indicates cap simulation, cannot claim silicon_kind='native'"
        )

    if temperature is not None:
        if temperature == 0.0 and temp_mode != "T=0":
            raise ReceiptValidationError(
                f"{ctx}: temperature=0 contradicts temp_mode={temp_mode!r}; must be 'T=0'"
            )
        if temperature > 0.0 and temp_mode != "T>0":
            raise ReceiptValidationError(
                f"{ctx}: temperature={temperature} contradicts temp_mode={temp_mode!r}; must be 'T>0'"
            )

    if vit_only and ("e2e" in scope or "fresh" in scope or "vit_only" not in scope):
        raise ReceiptValidationError(
            f"{ctx}: vit_only=true contradicts scope={scope!r}; must use a 'vit_only' scope without 'e2e'/'fresh'"
        )
    if "vit_only" in scope and ("e2e" in scope or "fresh" in scope):
        raise ReceiptValidationError(
            f"{ctx}: scope={scope!r} illegally mixes 'vit_only' with 'e2e'/'fresh'"
        )

    if cached_or_adaptive and (
        "fresh" in scope or ("cached" not in scope and "adaptive" not in scope)
    ):
        raise ReceiptValidationError(
            f"{ctx}: cached_or_adaptive=true contradicts scope={scope!r}; must include 'cached'/'adaptive' and exclude 'fresh'"
        )
    if "fresh" in scope and ("cached" in scope or "adaptive" in scope):
        raise ReceiptValidationError(
            f"{ctx}: scope={scope!r} illegally mixes 'fresh' with 'cached'/'adaptive'"
        )

    if precision_mode == "lossless":
        if kv_dtype in LOSSY_KV_DTYPES:
            raise ReceiptValidationError(
                f"{ctx}: precision_mode='lossless' contradicts lossy kv_dtype={kv_dtype!r}"
            )
        if ndiff_zero is False:
            raise ReceiptValidationError(
                f"{ctx}: precision_mode='lossless' contradicts ndiff_zero=false"
            )

    commit_sha = _optional_str(raw, "commit_sha", ctx)
    node = _optional_str(raw, "node", ctx)
    receipt_source = _optional_str(raw, "receipt_source", ctx)
    if status == "verified_live":
        if bare_headline:
            raise ReceiptValidationError(
                f"{ctx}: bare_headline=true cannot be marked 'verified_live'"
            )
        if not (commit_sha or receipt_source):
            raise ReceiptValidationError(
                f"{ctx}: 'verified_live' receipt requires 'commit_sha' or 'receipt_source'"
            )

    workload = _require_nonempty_str(raw, "workload", ctx)
    metric_name = _require_nonempty_str(raw, "metric_name", ctx)
    metric_value = _require_finite_nonneg(raw.get("metric_value"), "metric_value", ctx)
    metric_unit = _require_nonempty_str(raw, "metric_unit", ctx)
    lower_is_better = _optional_bool(raw, "lower_is_better", ctx, default=False)

    metric_range: tuple[float, float] | None = None
    if raw.get("metric_range") is not None:
        mr = raw["metric_range"]
        if not isinstance(mr, list) or len(mr) != 2:
            raise ReceiptValidationError(
                f"{ctx}: 'metric_range' must be a 2-element [lo, hi] array"
            )
        lo = _require_finite_nonneg(mr[0], "metric_range[0]", ctx)
        hi = _require_finite_nonneg(mr[1], "metric_range[1]", ctx)
        if lo > hi:
            raise ReceiptValidationError(
                f"{ctx}: metric_range lo ({lo}) > hi ({hi})"
            )
        if not (lo <= metric_value <= hi):
            raise ReceiptValidationError(
                f"{ctx}: metric_value ({metric_value}) must fall within metric_range [{lo}, {hi}]"
            )
        metric_range = (lo, hi)

    display_decimals: int | None = None
    if raw.get("display_decimals") is not None:
        dd = raw["display_decimals"]
        if isinstance(dd, bool) or not isinstance(dd, int) or not (0 <= dd <= 4):
            raise ReceiptValidationError(
                f"{ctx}: 'display_decimals' must be an integer between 0 and 4"
            )
        display_decimals = dd

    verification = _optional_str(raw, "verification", ctx)
    notes = _optional_str(raw, "notes", ctx)

    sec_items: list[tuple[str, str]] = []
    if raw.get("secondary_metrics") is not None:
        sm = raw["secondary_metrics"]
        if not isinstance(sm, dict):
            raise ReceiptValidationError(
                f"{ctx}: 'secondary_metrics' must be an object"
            )
        for k in sorted(sm.keys()):
            sec_items.append((str(k), str(sm[k])))

    extra_tags: list[str] = []
    if raw.get("extra_tags") is not None:
        et = raw["extra_tags"]
        if not isinstance(et, list) or not all(isinstance(t, str) for t in et):
            raise ReceiptValidationError(
                f"{ctx}: 'extra_tags' must be a list of strings"
            )
        extra_tags = [t.strip() for t in et if t.strip()]

    return Receipt(
        id=rid,
        engine=engine,
        engine_version=engine_version,
        status=status,
        provenance=provenance,
        model=model,
        model_display=model_display,
        quant=quant,
        hardware=hardware,
        silicon_kind=silicon_kind,
        ctx_bucket=ctx_bucket,
        temp_mode=temp_mode,
        drafter_class=drafter_class,
        precision_mode=precision_mode,
        kv_dtype=kv_dtype,
        scope=scope,
        workload=workload,
        metric_name=metric_name,
        metric_value=metric_value,
        metric_unit=metric_unit,
        metric_range=metric_range,
        display_decimals=display_decimals,
        lower_is_better=lower_is_better,
        temperature=temperature,
        vram_cap_gib=vram_cap_gib,
        is_simulated=is_simulated,
        vit_only=vit_only,
        cached_or_adaptive=cached_or_adaptive,
        ndiff_zero=ndiff_zero,
        bare_headline=bare_headline,
        commit_sha=commit_sha,
        node=node,
        receipt_source=receipt_source,
        verification=verification,
        notes=notes,
        secondary_metrics=tuple(sec_items),
        extra_tags=tuple(extra_tags),
    )


def _explain_mismatch(field_name: str, val_a: str, val_b: str, a: Receipt, b: Receipt) -> str:
    if field_name == "temp_mode":
        if {val_a, val_b} == {"T=0", "T>0"}:
            return "T=0 (greedy) vs T>0 (sampled)"
        return f"temperature mode mismatch ({val_a} vs {val_b})"
    if field_name == "scope":
        if ("vit_only" in val_a) != ("vit_only" in val_b):
            return "ViT-only vs full E2E"
        if (
            ("cached" in val_a or "adaptive" in val_a)
            != ("cached" in val_b or "adaptive" in val_b)
        ):
            return "cached/adaptive vs fresh full-detail"
        return f"measurement scope mismatch ({val_a} vs {val_b})"
    if field_name == "hardware":
        if a.is_simulated_cap() != b.is_simulated_cap():
            return "simulated --vram-cap vs native silicon"
        a_win = "win11" in val_a
        b_win = "win11" in val_b
        a_lin = "linux" in val_a
        b_lin = "linux" in val_b
        if (a_win and b_lin) or (a_lin and b_win):
            return "cross-OS mismatch (Linux vs Win11)"
        return f"hardware/topology mismatch ({val_a} vs {val_b})"
    if field_name == "precision_mode":
        return f"quality/precision tier mismatch ({val_a} vs {val_b})"
    if field_name == "kv_dtype":
        return f"KV cache dtype mismatch ({val_a} vs {val_b})"
    if field_name == "drafter_class":
        return f"drafter class mismatch ({val_a} vs {val_b})"
    if field_name == "quant":
        return f"quant/weight repack mismatch ({val_a} vs {val_b})"
    if field_name == "ctx_bucket":
        return f"context bucket mismatch ({val_a} vs {val_b})"
    return f"model mismatch ({val_a} vs {val_b})"


def compare_receipts(
    a: Receipt, b: Receipt, *, strict_no_unspec: bool = True
) -> ComparisonResult:
    """Return strict apples-to-apples comparability between two receipts."""
    mismatches: list[MismatchDetail] = []

    if a.bare_headline or b.bare_headline:
        mismatches.append(
            MismatchDetail(
                field="bare_headline",
                value_a=str(a.bare_headline),
                value_b=str(b.bare_headline),
                reason="bare/unanchored headline missing receipt context",
            )
        )

    for f in BUCKET_KEY_FIELDS:
        va = getattr(a, f)
        vb = getattr(b, f)
        if va != vb:
            mismatches.append(
                MismatchDetail(
                    field=f,
                    value_a=va,
                    value_b=vb,
                    reason=_explain_mismatch(f, va, vb, a, b),
                )
            )
        elif strict_no_unspec and va in UNSPEC_SENTINELS:
            mismatches.append(
                MismatchDetail(
                    field=f,
                    value_a=va,
                    value_b=vb,
                    reason=f"unspecified '{f}' ({va}) prevents verified apples-to-apples match",
                )
            )

    if a.silicon_kind != b.silicon_kind:
        mismatches.append(
            MismatchDetail(
                field="silicon_kind",
                value_a=a.silicon_kind,
                value_b=b.silicon_kind,
                reason="simulated --vram-cap vs native silicon"
                if "vram_cap_sim" in {a.silicon_kind, b.silicon_kind}
                else f"silicon kind mismatch ({a.silicon_kind} vs {b.silicon_kind})",
            )
        )

    if a.metric_name != b.metric_name or a.metric_unit != b.metric_unit:
        mismatches.append(
            MismatchDetail(
                field="metric",
                value_a=f"{a.metric_name} ({a.metric_unit})",
                value_b=f"{b.metric_name} ({b.metric_unit})",
                reason="incompatible metric name or unit",
            )
        )

    return ComparisonResult(
        comparable=(len(mismatches) == 0),
        id_a=a.id,
        id_b=b.id,
        bucket_key_a=a.bucket_key(),
        bucket_key_b=b.bucket_key(),
        mismatches=tuple(mismatches),
    )


def load_receipts(
    paths: Sequence[Path],
) -> tuple[list[Receipt], list[dict[str, str]], dict[str, Any]]:
    receipts: list[Receipt] = []
    seen_ids: dict[str, str] = {}
    tracked_skus: list[dict[str, str]] | None = None
    meta: dict[str, Any] = {}

    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ReceiptValidationError(f"{path}: failed to load JSON: {exc}") from exc

        if isinstance(payload, dict):
            if "receipts" not in payload or not isinstance(payload["receipts"], list):
                raise ReceiptValidationError(
                    f"{path}: top-level object must contain a 'receipts' array"
                )
            entries = payload["receipts"]
            if not meta and isinstance(payload.get("meta"), dict):
                meta = dict(payload["meta"])
            if tracked_skus is None and isinstance(payload.get("tracked_skus"), list):
                parsed_skus: list[dict[str, str]] = []
                for idx, sku in enumerate(payload["tracked_skus"]):
                    if not isinstance(sku, dict):
                        raise ReceiptValidationError(
                            f"{path}: tracked_skus[{idx}] must be an object"
                        )
                    parsed_skus.append(
                        {
                            "hardware": _normalize_slug(
                                _require_nonempty_str(
                                    sku, "hardware", f"{path}:tracked_skus[{idx}]"
                                ),
                                "hardware",
                                f"{path}:tracked_skus[{idx}]",
                            ),
                            "label": _require_nonempty_str(
                                sku, "label", f"{path}:tracked_skus[{idx}]"
                            ),
                            "die": _optional_str(
                                sku, "die", f"{path}:tracked_skus[{idx}]"
                            ),
                            "pci_id": _optional_str(
                                sku, "pci_id", f"{path}:tracked_skus[{idx}]"
                            ),
                        }
                    )
                tracked_skus = parsed_skus
        elif isinstance(payload, list):
            entries = payload
        else:
            raise ReceiptValidationError(
                f"{path}: JSON root must be an object with 'receipts' or an array"
            )

        for idx, raw in enumerate(entries):
            r = validate_and_parse_receipt(raw, source_file=str(path), index=idx)
            if r.id in seen_ids:
                raise ReceiptValidationError(
                    f"{path}[{idx}:{r.id}]: duplicate receipt id (already seen in {seen_ids[r.id]})"
                )
            seen_ids[r.id] = str(path)
            receipts.append(r)

    if tracked_skus is None:
        tracked_skus = [dict(item) for item in DEFAULT_TRACKED_SKUS]
    return receipts, tracked_skus, meta


def group_by_bucket(receipts: Sequence[Receipt]) -> dict[tuple[str, ...], list[Receipt]]:
    grouped: dict[tuple[str, ...], list[Receipt]] = defaultdict(list)
    for r in receipts:
        grouped[r.bucket_key()].append(r)

    ordered: dict[tuple[str, ...], list[Receipt]] = {}
    for key in sorted(grouped.keys()):
        ordered[key] = sorted(
            grouped[key],
            key=lambda r: (
                0 if r.is_verified_arcane() else 1,
                r.engine,
                r.workload,
                r.id,
            ),
        )
    return ordered


def find_separated_model_pairs(receipts: Sequence[Receipt]) -> list[dict[str, Any]]:
    """Summarize receipts sharing a model that were separated into distinct buckets."""
    by_model: dict[str, list[Receipt]] = defaultdict(list)
    for r in receipts:
        if not r.bare_headline:
            by_model[r.model].append(r)

    separations: list[dict[str, Any]] = []
    for model in sorted(by_model.keys()):
        items = sorted(by_model[model], key=lambda r: r.id)
        if len(items) < 2:
            continue
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                if a.bucket_key() == b.bucket_key():
                    continue
                # Highlight same-hardware conflicts, scope conflicts (ViT-only vs E2E,
                # cached/adaptive vs fresh), and native-vs-cap_sim traps cleanly.
                same_hw_conflict = a.hardware == b.hardware
                cross_engine = a.engine != b.engine
                sim_conflict = a.is_simulated_cap() != b.is_simulated_cap()
                temp_conflict = {a.temp_mode, b.temp_mode} == {"T=0", "T>0"}
                scope_conflict = (
                    ("vit_only" in a.scope) != ("vit_only" in b.scope)
                    or (
                        ("cached" in a.scope or "adaptive" in a.scope)
                        != ("cached" in b.scope or "adaptive" in b.scope)
                    )
                )
                sim_relevant = sim_conflict and (
                    a.engine == b.engine
                    or "b580" in a.hardware
                    or "b580" in b.hardware
                    or "b60" in a.hardware
                    or "b60" in b.hardware
                )
                if not (
                    (cross_engine and same_hw_conflict)
                    or sim_relevant
                    or scope_conflict
                    or (same_hw_conflict and temp_conflict)
                ):
                    continue
                cmp_res = compare_receipts(a, b, strict_no_unspec=False)
                dedup_reasons = list(dict.fromkeys(m.reason for m in cmp_res.mismatches))
                dedup_fields = list(dict.fromkeys(m.field for m in cmp_res.mismatches))
                separations.append(
                    {
                        "model": model,
                        "model_display": a.model_display,
                        "id_a": a.id,
                        "label_a": f"{a.engine} ({a.display_metric()})",
                        "id_b": b.id,
                        "label_b": f"{b.engine} ({b.display_metric()})",
                        "reasons": dedup_reasons,
                        "fields": dedup_fields,
                    }
                )
    return separations


def build_sku_coverage(
    receipts: Sequence[Receipt], tracked_skus: Sequence[dict[str, str]]
) -> list[dict[str, Any]]:
    """Build native SKU coverage table preserving strict N/A for untested SKUs."""
    rows: list[dict[str, Any]] = []
    for sku in tracked_skus:
        hw = sku["hardware"]
        arcane_hits = sorted(
            [
                r
                for r in receipts
                if r.hardware == hw
                and r.is_verified_arcane()
                and not r.is_simulated_cap()
                and not r.bare_headline
            ],
            key=lambda r: (r.model, r.id),
        )
        ext_hits = sorted(
            [
                r
                for r in receipts
                if r.hardware == hw
                and r.is_external()
                and not r.is_simulated_cap()
                and not r.bare_headline
            ],
            key=lambda r: (r.engine, r.model, r.id),
        )
        rows.append(
            {
                "hardware": hw,
                "label": sku["label"],
                "die": sku.get("die", ""),
                "pci_id": sku.get("pci_id", ""),
                "arcane_status": "VERIFIED" if arcane_hits else "N/A",
                "arcane_summary": "; ".join(
                    f"{r.model_display} ({r.quant}): {r.display_metric()}"
                    for r in arcane_hits
                )
                if arcane_hits
                else "N/A",
                "external_summary": "; ".join(
                    f"{r.engine} {r.model_display} ({r.quant}, {r.temp_mode}/{r.drafter_class}): "
                    f"{r.display_metric()} {REPORTED_TAG}"
                    for r in ext_hits
                )
                if ext_hits
                else "N/A",
            }
        )
    return rows


def sanitize_md_text(value: object) -> str:
    """Make untrusted text safe outside Markdown tables (no pipe escaping)."""
    text = str(value).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    text = text.replace("<", "&lt;")
    return " ".join(text.split())


def sanitize_md_cell(value: object) -> str:
    """Make untrusted text safe inside Markdown table cells without mangling T>0."""
    return sanitize_md_text(value).replace("|", "\\|")


def esc_html(value: object) -> str:
    return html.escape(str(value), quote=True)


def _format_bucket_title(bucket: dict[str, str]) -> str:
    return (
        f"{bucket['model']} | {bucket['quant']} | {bucket['hardware']} | "
        f"{bucket['ctx_bucket']} | {bucket['temp_mode']} | {bucket['drafter_class']} | "
        f"{bucket['precision_mode']} | {bucket['kv_dtype']} | {bucket['scope']}"
    )


def _provenance_label(prov: str) -> str:
    mapping = {
        "arcane_verified_silicon": "Arcane verified silicon",
        "vendor_author": "vendor/author self-reported",
        "independent_3p": "independent 3rd-party",
        "community_reddit": "community report",
        "passive_signal": "passive ecosystem signal",
        "secondary_press": "secondary press",
    }
    return mapping.get(prov, prov)


def render_markdown(
    receipts: Sequence[Receipt],
    tracked_skus: Sequence[dict[str, str]],
    meta: dict[str, Any] | None = None,
    title: str = "Honest Apples-to-Apples Benchmark Scorecard",
) -> str:
    meta = meta or {}
    native_or_non_bare = [
        r for r in receipts if not r.is_simulated_cap() and not r.bare_headline
    ]
    cap_sim_receipts = sorted(
        [r for r in receipts if r.is_simulated_cap()], key=lambda r: (r.hardware, r.id)
    )
    bare_receipts = sorted(
        [r for r in receipts if r.bare_headline], key=lambda r: r.id
    )
    buckets = group_by_bucket(native_or_non_bare)
    coverage = build_sku_coverage(receipts, tracked_skus)
    separations = find_separated_model_pairs(receipts)

    lines: list[str] = []
    lines.append(f"# {sanitize_md_text(title)}")
    lines.append("")
    if meta.get("snapshot_date"):
        lines.append(f"**Snapshot Date:** {sanitize_md_text(meta['snapshot_date'])}  ")
    if meta.get("basis"):
        lines.append(f"**Grounding Basis:** {sanitize_md_text(meta['basis'])}  ")
    lines.append(
        "**Strict Bucket Key:** `(model, quant, hardware, ctx_bucket, temp_mode, "
        "drafter_class, precision_mode, kv_dtype, scope)`"
    )
    lines.append("")
    lines.append(
        f"- Verified Arcane live receipts: **{sum(1 for r in receipts if r.is_verified_arcane())}**"
    )
    lines.append(
        f"- External `{REPORTED_TAG}` receipts: **{sum(1 for r in receipts if r.is_external())}**"
    )
    lines.append(f"- Isolated non-simulated buckets: **{len(buckets)}**")
    lines.append(f"- Simulated `--vram-cap` receipts (excluded from native SKUs): **{len(cap_sim_receipts)}**")
    lines.append(f"- Quarantined bare/unanchored headlines: **{len(bare_receipts)}**")
    lines.append("")

    # 1. Native SKU Coverage Matrix (strict N/A preservation)
    lines.append("## 1. Native SKU Coverage Matrix (Strict `N/A` Preservation)")
    lines.append("")
    lines.append(
        "*Zero-fabrication rule: untested native SKUs remain strictly **`N/A`** — "
        "never backfilled from `B70`, other OSes, or `--vram-cap` simulations.*"
    )
    lines.append("")
    lines.append("| SKU | Hardware Key | Die / PCI ID | Arcane Native | External Claims |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")
    for row in coverage:
        lines.append(
            "| "
            + " | ".join(
                [
                    sanitize_md_cell(row["label"]),
                    f"`{sanitize_md_cell(row['hardware'])}`",
                    sanitize_md_cell(f"{row['die']} ({row['pci_id']})".strip()),
                    f"**`N/A`**" if row["arcane_summary"] == "N/A" else sanitize_md_cell(row["arcane_summary"]),
                    "`N/A`" if row["external_summary"] == "N/A" else sanitize_md_cell(row["external_summary"]),
                ]
            )
            + " |"
        )
    lines.append("")

    # 2. Strict Isolated Bucket Scorecards
    lines.append("## 2. Strict Bucket Scorecards (Zero Apples-to-Oranges Mixing)")
    lines.append("")
    if not buckets:
        lines.append("_No non-simulated anchored receipts loaded._")
        lines.append("")
    for idx, (key, items) in enumerate(buckets.items(), start=1):
        bdict = dict(zip(BUCKET_KEY_FIELDS, key))
        unspec = [f for f in BUCKET_KEY_FIELDS if bdict[f] in UNSPEC_SENTINELS]
        has_arcane = any(r.is_verified_arcane() for r in items)
        has_ext = any(r.is_external() for r in items)
        heading_tag = "MATCHED BUCKET" if (has_arcane and has_ext and not unspec) else "ISOLATED BUCKET"
        lines.append(f"### Bucket {idx} ({heading_tag}): `{sanitize_md_text(bdict['model'])}` — `{sanitize_md_text(bdict['quant'])}` on `{sanitize_md_text(bdict['hardware'])}`")
        lines.append("")
        lines.append(f"- **Key:** `{sanitize_md_text(_format_bucket_title(bdict))}`")
        if unspec:
            lines.append(
                f"- **Warning — Unspecified Axes:** `{', '.join(unspec)}` "
                "(do not claim strict cross-engine parity until filled)"
            )
        lines.append("")
        lines.append(
            "| Engine | Version | Status | Provenance | Workload | Metric | Verification / Caveats |"
        )
        lines.append("| :--- | :--- | :--- | :--- | :--- | ---: | :--- |")
        for r in items:
            caveats_parts = []
            if r.commit_sha:
                caveats_parts.append(f"sha:{r.commit_sha}")
            if r.node:
                caveats_parts.append(f"node:{r.node}")
            if r.verification:
                caveats_parts.append(r.verification)
            if r.secondary_metrics:
                caveats_parts.append(
                    ", ".join(f"{k}={v}" for k, v in r.secondary_metrics)
                )
            if r.notes:
                caveats_parts.append(r.notes)
            caveats = " · ".join(caveats_parts) if caveats_parts else "—"
            lines.append(
                "| "
                + " | ".join(
                    [
                        sanitize_md_cell(r.engine),
                        sanitize_md_cell(r.engine_version),
                        f"`{sanitize_md_cell(r.status_badge())}`",
                        sanitize_md_cell(_provenance_label(r.provenance)),
                        sanitize_md_cell(r.workload),
                        f"**{sanitize_md_cell(r.display_metric())}**",
                        sanitize_md_cell(caveats),
                    ]
                )
                + " |"
            )
        lines.append("")

    # 3. Simulated --vram-cap Receipts
    lines.append("## 3. Simulated `--vram-cap` Receipts (Excluded from Native SKU Rows)")
    lines.append("")
    if not cap_sim_receipts:
        lines.append("_None loaded._")
    else:
        lines.append("| ID | Engine | Status | Model / Quant | Cap-Sim Hardware | Cap (GiB) | T / Draft / Mode | Metric | Notes |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | ---: | :--- | ---: | :--- |")
        for r in cap_sim_receipts:
            cap_str = f"{_fmt_num(r.vram_cap_gib)}" if r.vram_cap_gib is not None else "unspec"
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{sanitize_md_cell(r.id)}`",
                        sanitize_md_cell(r.engine),
                        f"`{sanitize_md_cell(r.status_badge())}`",
                        sanitize_md_cell(f"{r.model_display} ({r.quant})"),
                        f"`{sanitize_md_cell(r.hardware)}`",
                        sanitize_md_cell(cap_str),
                        sanitize_md_cell(f"{r.temp_mode} / {r.drafter_class} / {r.precision_mode}"),
                        sanitize_md_cell(r.display_metric()),
                        sanitize_md_cell(r.notes or "CAP SIM only"),
                    ]
                )
                + " |"
            )
    lines.append("")

    # 4. Quarantined Bare Headlines
    if bare_receipts:
        lines.append("## 4. Quarantined Bare / Unanchored Headlines (Excluded from Comparisons)")
        lines.append("")
        lines.append("| ID | Engine | Status | Model | Metric | Notes |")
        lines.append("| :--- | :--- | :--- | :--- | ---: | :--- |")
        for r in bare_receipts:
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{sanitize_md_cell(r.id)}`",
                        sanitize_md_cell(r.engine),
                        f"`{sanitize_md_cell(r.status_badge())}`",
                        sanitize_md_cell(r.model_display),
                        sanitize_md_cell(r.display_metric()),
                        sanitize_md_cell(r.notes or "Missing receipt metadata"),
                    ]
                )
                + " |"
            )
        lines.append("")

    # 5. Apples-to-Oranges Separation Audit
    sec_num = 5 if bare_receipts else 4
    lines.append(f"## {sec_num}. Apples-to-Oranges Separation Audit")
    lines.append("")
    if not separations:
        lines.append("_No conflicting same-model receipt pairs detected._")
    else:
        lines.append(
            "*Pairs below share the same model but were **refused direct merging** due to "
            "incompatible measurement axes:*"
        )
        lines.append("")
        lines.append("| Model | Receipt A | Receipt B | Why Separated |")
        lines.append("| :--- | :--- | :--- | :--- |")
        for sep in separations:
            lines.append(
                "| "
                + " | ".join(
                    [
                        sanitize_md_cell(sep["model_display"]),
                        sanitize_md_cell(f"{sep['id_a']} — {sep['label_a']}"),
                        sanitize_md_cell(f"{sep['id_b']} — {sep['label_b']}"),
                        sanitize_md_cell("; ".join(sep["reasons"])),
                    ]
                )
                + " |"
            )
    lines.append("")
    return "\n".join(lines)


_LIGHT_MODE_CSS = """\
:root {
  color-scheme: light;
  --bg: #f8fafc;
  --surface: #ffffff;
  --surface-alt: #f1f5f9;
  --ink: #0f172a;
  --ink-muted: #334155;
  --border: #cbd5e1;
  --accent: #1d4ed8;
  --ok-bg: #dcfce7;
  --ok-ink: #14532d;
  --ok-border: #86efac;
  --warn-bg: #fef3c7;
  --warn-ink: #78350f;
  --warn-border: #fcd34d;
  --na-bg: #e2e8f0;
  --na-ink: #1e293b;
  --na-border: #94a3b8;
  --sim-bg: #fee2e2;
  --sim-ink: #7f1d1d;
  --sim-border: #fca5a5;
}
*, *::before, *::after { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  line-height: 1.5;
}
.skip-link {
  position: absolute;
  left: -9999px;
  top: 0;
  background: var(--accent);
  color: #ffffff;
  padding: 0.5rem 0.9rem;
  z-index: 100;
}
.skip-link:focus { left: 0.5rem; top: 0.5rem; }
header, main, footer {
  max-width: 1200px;
  margin: 0 auto;
  padding: 1rem 1.25rem;
}
header {
  border-bottom: 2px solid var(--border);
  background: var(--surface);
}
h1 { margin: 0 0 0.4rem; font-size: 1.6rem; color: var(--ink); }
h2 { margin: 2rem 0 0.6rem; font-size: 1.25rem; border-bottom: 1px solid var(--border); padding-bottom: 0.3rem; }
h3 { margin: 1.2rem 0 0.35rem; font-size: 1.02rem; color: var(--ink); }
p, li { color: var(--ink-muted); margin: 0.3rem 0; }
.meta-line { font-size: 0.92rem; color: var(--ink-muted); }
.stats-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 0.75rem;
  margin: 1rem 0 0;
  padding: 0;
  list-style: none;
}
.stat-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 0.75rem 0.9rem;
}
.stat-label { display: block; font-size: 0.8rem; color: var(--ink-muted); }
.stat-value { display: block; font-size: 1.35rem; font-weight: 700; color: var(--ink); font-variant-numeric: tabular-nums; }
.table-wrap {
  overflow-x: auto;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  margin: 0.6rem 0 1.2rem;
}
.table-wrap:focus {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.88rem;
}
caption {
  text-align: left;
  padding: 0.55rem 0.75rem;
  font-weight: 600;
  background: var(--surface-alt);
  color: var(--ink);
  border-bottom: 1px solid var(--border);
}
th, td {
  padding: 0.5rem 0.65rem;
  border-bottom: 1px solid var(--border);
  text-align: left;
  vertical-align: top;
}
thead th {
  background: var(--surface-alt);
  color: var(--ink);
  font-weight: 700;
  white-space: nowrap;
}
tbody tr:nth-child(even) { background: #f8fafc; }
tbody tr:last-child th, tbody tr:last-child td { border-bottom: 0; }
.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; font-weight: 600; }
.badge {
  display: inline-block;
  padding: 0.12rem 0.45rem;
  border-radius: 4px;
  font-size: 0.75rem;
  font-weight: 700;
  border: 1px solid transparent;
  white-space: nowrap;
}
.badge-verified { background: var(--ok-bg); color: var(--ok-ink); border-color: var(--ok-border); }
.badge-reported { background: var(--warn-bg); color: var(--warn-ink); border-color: var(--warn-border); }
.badge-na { background: var(--na-bg); color: var(--na-ink); border-color: var(--na-border); }
.badge-sim { background: var(--sim-bg); color: var(--sim-ink); border-color: var(--sim-border); }
.bucket-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.8rem 1rem 0.4rem;
  margin: 0.9rem 0;
}
.bucket-key {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.8rem;
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 0.3rem 0.5rem;
  display: inline-block;
  word-break: break-word;
}
.warn-note {
  background: var(--warn-bg);
  color: var(--warn-ink);
  border-left: 4px solid #b45309;
  padding: 0.4rem 0.65rem;
  margin: 0.5rem 0;
  font-size: 0.86rem;
}
code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.82rem;
  background: var(--surface-alt);
  padding: 0.06rem 0.25rem;
  border-radius: 3px;
}
footer {
  border-top: 1px solid var(--border);
  font-size: 0.82rem;
  color: var(--ink-muted);
  margin-top: 2rem;
}
@media print {
  body { background: #ffffff; }
  .skip-link { display: none; }
  .bucket-card { break-inside: avoid; }
}
"""


def render_html(
    receipts: Sequence[Receipt],
    tracked_skus: Sequence[dict[str, str]],
    meta: dict[str, Any] | None = None,
    title: str = "Honest Apples-to-Apples Benchmark Scorecard",
) -> str:
    meta = meta or {}
    native_or_non_bare = [
        r for r in receipts if not r.is_simulated_cap() and not r.bare_headline
    ]
    cap_sim_receipts = sorted(
        [r for r in receipts if r.is_simulated_cap()], key=lambda r: (r.hardware, r.id)
    )
    bare_receipts = sorted(
        [r for r in receipts if r.bare_headline], key=lambda r: r.id
    )
    buckets = group_by_bucket(native_or_non_bare)
    coverage = build_sku_coverage(receipts, tracked_skus)
    separations = find_separated_model_pairs(receipts)

    verified_count = sum(1 for r in receipts if r.is_verified_arcane())
    external_count = sum(1 for r in receipts if r.is_external())
    na_sku_count = sum(1 for row in coverage if row["arcane_summary"] == "N/A")

    parts: list[str] = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{esc_html(title)}</title>",
        f"<style>{_LIGHT_MODE_CSS}</style>",
        "</head>",
        "<body>",
        '<a class="skip-link" href="#main-content">Skip to scorecard content</a>',
        "<header>",
        f"<h1>{esc_html(title)}</h1>",
    ]
    if meta.get("snapshot_date"):
        parts.append(
            f'<p class="meta-line"><strong>Snapshot Date:</strong> {esc_html(meta["snapshot_date"])}</p>'
        )
    if meta.get("basis"):
        parts.append(
            f'<p class="meta-line"><strong>Grounding Basis:</strong> {esc_html(meta["basis"])}</p>'
        )
    parts.append(
        '<p class="meta-line"><strong>Strict Bucket Key:</strong> '
        "<code>(model, quant, hardware, ctx_bucket, temp_mode, drafter_class, precision_mode, kv_dtype, scope)</code>"
        "</p>"
    )
    parts.extend(
        [
            '<ul class="stats-grid" aria-label="Scorecard summary counts">',
            f'<li class="stat-card"><span class="stat-label">Verified Arcane live</span><span class="stat-value">{verified_count}</span></li>',
            f'<li class="stat-card"><span class="stat-label">External {esc_html(REPORTED_TAG)}</span><span class="stat-value">{external_count}</span></li>',
            f'<li class="stat-card"><span class="stat-label">Isolated buckets</span><span class="stat-value">{len(buckets)}</span></li>',
            f'<li class="stat-card"><span class="stat-label">Untested Arcane SKUs (N/A)</span><span class="stat-value">{na_sku_count}</span></li>',
            f'<li class="stat-card"><span class="stat-label">Cap-sim excluded</span><span class="stat-value">{len(cap_sim_receipts)}</span></li>',
            "</ul>",
            "</header>",
            '<main id="main-content">',
        ]
    )

    # Section 1: Native SKU Coverage Matrix
    parts.extend(
        [
            '<section aria-labelledby="sec-sku-coverage">',
            '<h2 id="sec-sku-coverage">1. Native SKU Coverage Matrix (Strict N/A Preservation)</h2>',
            "<p>Untested native SKUs remain strictly <strong>N/A</strong>. "
            "Values are never backfilled across dies, OSes, or <code>--vram-cap</code> simulations.</p>",
            '<div class="table-wrap" role="region" aria-label="Native SKU coverage matrix" tabindex="0">',
            "<table>",
            "<caption>Native hardware SKU coverage for Arcane and external engines</caption>",
            "<thead><tr>",
            '<th scope="col">SKU</th>',
            '<th scope="col">Hardware Key</th>',
            '<th scope="col">Die / PCI ID</th>',
            '<th scope="col">Arcane Native</th>',
            '<th scope="col">External Claims</th>',
            "</tr></thead><tbody>",
        ]
    )
    for row in coverage:
        arcane_cell = (
            '<span class="badge badge-na">N/A</span>'
            if row["arcane_summary"] == "N/A"
            else f'<span class="badge badge-verified">{esc_html(VERIFIED_TAG)}</span> {esc_html(row["arcane_summary"])}'
        )
        ext_cell = (
            '<span class="badge badge-na">N/A</span>'
            if row["external_summary"] == "N/A"
            else f'<span class="badge badge-reported">{esc_html(REPORTED_TAG)}</span> {esc_html(row["external_summary"])}'
        )
        die_pci = f"{row['die']} ({row['pci_id']})".strip()
        parts.append(
            "<tr>"
            f'<th scope="row">{esc_html(row["label"])}</th>'
            f'<td><code>{esc_html(row["hardware"])}</code></td>'
            f"<td>{esc_html(die_pci)}</td>"
            f"<td>{arcane_cell}</td>"
            f"<td>{ext_cell}</td>"
            "</tr>"
        )
    parts.append("</tbody></table></div></section>")

    # Section 2: Strict Bucket Scorecards
    parts.extend(
        [
            '<section aria-labelledby="sec-buckets">',
            '<h2 id="sec-buckets">2. Strict Bucket Scorecards</h2>',
            "<p>Only receipts sharing the exact 9-tuple bucket key appear together.</p>",
        ]
    )
    if not buckets:
        parts.append("<p>No non-simulated anchored receipts loaded.</p>")
    for idx, (key, items) in enumerate(buckets.items(), start=1):
        bdict = dict(zip(BUCKET_KEY_FIELDS, key))
        unspec = [f for f in BUCKET_KEY_FIELDS if bdict[f] in UNSPEC_SENTINELS]
        has_arcane = any(r.is_verified_arcane() for r in items)
        has_ext = any(r.is_external() for r in items)
        tag = "MATCHED BUCKET" if (has_arcane and has_ext and not unspec) else "ISOLATED BUCKET"
        parts.append('<article class="bucket-card">')
        parts.append(
            f'<h3>Bucket {idx} ({esc_html(tag)}): {esc_html(bdict["model"])} '
            f'— {esc_html(bdict["quant"])} on {esc_html(bdict["hardware"])}</h3>'
        )
        parts.append(
            f'<p class="bucket-key">{esc_html(_format_bucket_title(bdict))}</p>'
        )
        if unspec:
            parts.append(
                f'<p class="warn-note"><strong>Unspecified axes:</strong> '
                f"{esc_html(', '.join(unspec))} — do not claim strict cross-engine parity until populated.</p>"
            )
        caption = (
            f"Bucket {idx}: {bdict['model']} {bdict['quant']} on {bdict['hardware']} "
            f"({bdict['temp_mode']}, {bdict['drafter_class']}, {bdict['precision_mode']}, {bdict['kv_dtype']})"
        )
        parts.extend(
            [
                f'<div class="table-wrap" role="region" aria-label="{esc_html(caption)}" tabindex="0">',
                "<table>",
                f"<caption>{esc_html(caption)}</caption>",
                "<thead><tr>",
                '<th scope="col">Engine</th>',
                '<th scope="col">Version</th>',
                '<th scope="col">Status</th>',
                '<th scope="col">Provenance</th>',
                '<th scope="col">Workload</th>',
                '<th scope="col" class="num">Metric</th>',
                '<th scope="col">Verification / Caveats</th>',
                "</tr></thead><tbody>",
            ]
        )
        for r in items:
            badge_cls = "badge-verified" if r.is_verified_arcane() else "badge-reported"
            caveats_parts = []
            if r.commit_sha:
                caveats_parts.append(f"sha:{r.commit_sha}")
            if r.node:
                caveats_parts.append(f"node:{r.node}")
            if r.verification:
                caveats_parts.append(r.verification)
            if r.secondary_metrics:
                caveats_parts.append(
                    ", ".join(f"{k}={v}" for k, v in r.secondary_metrics)
                )
            if r.notes:
                caveats_parts.append(r.notes)
            caveats = " · ".join(caveats_parts) if caveats_parts else "—"
            parts.append(
                "<tr>"
                f'<th scope="row">{esc_html(r.engine)}</th>'
                f"<td>{esc_html(r.engine_version)}</td>"
                f'<td><span class="badge {badge_cls}">{esc_html(r.status_badge())}</span></td>'
                f"<td>{esc_html(_provenance_label(r.provenance))}</td>"
                f"<td>{esc_html(r.workload)}</td>"
                f'<td class="num">{esc_html(r.display_metric())}</td>'
                f"<td>{esc_html(caveats)}</td>"
                "</tr>"
            )
        parts.append("</tbody></table></div></article>")
    parts.append("</section>")

    # Section 3: Simulated --vram-cap Receipts
    parts.extend(
        [
            '<section aria-labelledby="sec-capsim">',
            '<h2 id="sec-capsim">3. Simulated <code>--vram-cap</code> Receipts (Excluded from Native SKUs)</h2>',
        ]
    )
    if not cap_sim_receipts:
        parts.append("<p>None loaded.</p>")
    else:
        parts.extend(
            [
                '<div class="table-wrap" role="region" aria-label="Simulated vram-cap receipts" tabindex="0">',
                "<table>",
                "<caption>VRAM-capped simulation runs kept separate from native silicon</caption>",
                "<thead><tr>",
                '<th scope="col">ID</th>',
                '<th scope="col">Engine</th>',
                '<th scope="col">Status</th>',
                '<th scope="col">Model / Quant</th>',
                '<th scope="col">Cap-Sim Hardware</th>',
                '<th scope="col" class="num">Cap (GiB)</th>',
                '<th scope="col">T / Draft / Mode</th>',
                '<th scope="col" class="num">Metric</th>',
                '<th scope="col">Notes</th>',
                "</tr></thead><tbody>",
            ]
        )
        for r in cap_sim_receipts:
            cap_str = f"{_fmt_num(r.vram_cap_gib)}" if r.vram_cap_gib is not None else "unspec"
            parts.append(
                "<tr>"
                f'<th scope="row"><code>{esc_html(r.id)}</code></th>'
                f"<td>{esc_html(r.engine)}</td>"
                f'<td><span class="badge badge-sim">CAP SIM</span> <span class="badge badge-reported">{esc_html(r.status_badge())}</span></td>'
                f'<td>{esc_html(f"{r.model_display} ({r.quant})")}</td>'
                f'<td><code>{esc_html(r.hardware)}</code></td>'
                f'<td class="num">{esc_html(cap_str)}</td>'
                f'<td>{esc_html(f"{r.temp_mode} / {r.drafter_class} / {r.precision_mode}")}</td>'
                f'<td class="num">{esc_html(r.display_metric())}</td>'
                f'<td>{esc_html(r.notes or "CAP SIM only")}</td>'
                "</tr>"
            )
        parts.append("</tbody></table></div>")
    parts.append("</section>")

    # Section 4: Quarantined Bare Headlines (optional)
    sec_num = 4
    if bare_receipts:
        parts.extend(
            [
                '<section aria-labelledby="sec-bare">',
                f'<h2 id="sec-bare">{sec_num}. Quarantined Bare / Unanchored Headlines</h2>',
                '<div class="table-wrap" role="region" aria-label="Quarantined bare headlines" tabindex="0">',
                "<table>",
                "<caption>Headlines missing receipt context excluded from comparisons</caption>",
                "<thead><tr>",
                '<th scope="col">ID</th>',
                '<th scope="col">Engine</th>',
                '<th scope="col">Status</th>',
                '<th scope="col">Model</th>',
                '<th scope="col" class="num">Metric</th>',
                '<th scope="col">Notes</th>',
                "</tr></thead><tbody>",
            ]
        )
        for r in bare_receipts:
            parts.append(
                "<tr>"
                f'<th scope="row"><code>{esc_html(r.id)}</code></th>'
                f"<td>{esc_html(r.engine)}</td>"
                f'<td><span class="badge badge-reported">{esc_html(r.status_badge())}</span></td>'
                f"<td>{esc_html(r.model_display)}</td>"
                f'<td class="num">{esc_html(r.display_metric())}</td>'
                f'<td>{esc_html(r.notes or "Missing receipt metadata")}</td>'
                "</tr>"
            )
        parts.append("</tbody></table></div></section>")
        sec_num += 1

    # Section 5 (or 4): Apples-to-Oranges Separation Audit
    parts.extend(
        [
            '<section aria-labelledby="sec-separations">',
            f'<h2 id="sec-separations">{sec_num}. Apples-to-Oranges Separation Audit</h2>',
        ]
    )
    if not separations:
        parts.append("<p>No conflicting same-model receipt pairs detected.</p>")
    else:
        parts.extend(
            [
                "<p>Pairs below share a model name but were <strong>refused direct merging</strong> "
                "because one or more strict comparison axes differ.</p>",
                '<div class="table-wrap" role="region" aria-label="Apples-to-oranges separation audit" tabindex="0">',
                "<table>",
                "<caption>Same-model receipt pairs separated across incompatible buckets</caption>",
                "<thead><tr>",
                '<th scope="col">Model</th>',
                '<th scope="col">Receipt A</th>',
                '<th scope="col">Receipt B</th>',
                '<th scope="col">Why Separated</th>',
                "</tr></thead><tbody>",
            ]
        )
        for sep in separations:
            sep_a = f"{sep['id_a']} — {sep['label_a']}"
            sep_b = f"{sep['id_b']} — {sep['label_b']}"
            parts.append(
                "<tr>"
                f'<th scope="row">{esc_html(sep["model_display"])}</th>'
                f"<td>{esc_html(sep_a)}</td>"
                f"<td>{esc_html(sep_b)}</td>"
                f'<td>{esc_html("; ".join(sep["reasons"]))}</td>'
                "</tr>"
            )
        parts.append("</tbody></table></div>")
    parts.extend(
        [
            "</section>",
            "</main>",
            "<footer>",
            "<p>Generated deterministically by <code>compare_benchmarks.py</code> "
            "(pure Python 3.12 stdlib, zero external assets, zero scripts). "
            "External claims are untrusted reported data unless independently verified.</p>",
            "</footer>",
            "</body>",
            "</html>",
            "",
        ]
    )
    return "\n".join(parts)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Strict apples-to-apples benchmark comparator & scorecard generator."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        action="append",
        required=True,
        help="Input JSON receipt file (may be repeated to combine Arcane + competitor files).",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        help="Output path for Markdown scorecard.",
    )
    parser.add_argument(
        "--out-html",
        type=Path,
        help="Output path for self-contained accessible light-mode HTML scorecard.",
    )
    parser.add_argument(
        "--check-pair",
        nargs=2,
        metavar=("ID_A", "ID_B"),
        help="Check strict apples-to-apples comparability between two receipt IDs (exit 0=OK, 2=incompatible).",
    )
    parser.add_argument(
        "--json-summary",
        type=Path,
        help="Optional deterministic JSON summary output path.",
    )
    parser.add_argument(
        "--title",
        default="Honest Apples-to-Apples Benchmark Scorecard",
        help="Title for generated Markdown/HTML scorecards.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        receipts, tracked_skus, meta = load_receipts(args.input)
    except ReceiptValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.check_pair:
        id_a, id_b = args.check_pair
        by_id = {r.id: r for r in receipts}
        missing = [rid for rid in (id_a, id_b) if rid not in by_id]
        if missing:
            print(f"ERROR: unknown receipt id(s): {', '.join(missing)}", file=sys.stderr)
            return 1
        res = compare_receipts(by_id[id_a], by_id[id_b], strict_no_unspec=True)
        if res.comparable:
            print(f"COMPARABLE: {id_a} and {id_b} share identical strict 9-tuple bucket.")
            return 0
        print(f"REJECTED (apples-to-oranges): {id_a} vs {id_b}", file=sys.stderr)
        for m in res.mismatches:
            print(f"  - {m.field}: {m.reason}", file=sys.stderr)
        return 2

    if not args.out_md and not args.out_html and not args.json_summary:
        # Default to stdout Markdown if no output path specified
        print(render_markdown(receipts, tracked_skus, meta, title=args.title), end="")
        return 0

    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(
            render_markdown(receipts, tracked_skus, meta, title=args.title),
            encoding="utf-8",
        )
    if args.out_html:
        args.out_html.parent.mkdir(parents=True, exist_ok=True)
        args.out_html.write_text(
            render_html(receipts, tracked_skus, meta, title=args.title),
            encoding="utf-8",
        )
    if args.json_summary:
        buckets = group_by_bucket(
            [r for r in receipts if not r.is_simulated_cap() and not r.bare_headline]
        )
        summary = {
            "bucket_key_fields": list(BUCKET_KEY_FIELDS),
            "receipt_count": len(receipts),
            "verified_arcane_count": sum(1 for r in receipts if r.is_verified_arcane()),
            "reported_unverified_count": sum(1 for r in receipts if r.is_external()),
            "bucket_count": len(buckets),
            "cap_sim_count": sum(1 for r in receipts if r.is_simulated_cap()),
            "bare_quarantined_count": sum(1 for r in receipts if r.bare_headline),
            "sku_coverage": build_sku_coverage(receipts, tracked_skus),
            "separations": find_separated_model_pairs(receipts),
        }
        args.json_summary.parent.mkdir(parents=True, exist_ok=True)
        args.json_summary.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
