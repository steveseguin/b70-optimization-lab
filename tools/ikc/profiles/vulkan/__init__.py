# SPDX-License-Identifier: Apache-2.0
"""Vulkan profile: driver pipeline-executable statistics probe (pure stdlib).

Mesa ANV on BMG G31 exposes VK_KHR_pipeline_executable_properties with 'Spill Count'
and 'Fill Count' statistics (UINT64 instruction counts), not spill byte counts.
Therefore:
- spill_bytes stays {value: null, status: unsupported} for count-only receipts;
- a spill count never lands in spill_bytes (it lives in spill_count and fails when > 0);
- raw SPIR-V or spirv-val output has no driver spill telemetry and returns 5/unsupported;
- partial receipts missing spill telemetry on any pipeline never false-pass;
- a nonzero 'Scratch Memory Size' without spills warns and exits 0.
"""
import json
import re

SPIRV_LE = b"\x03\x02\x23\x07"
SPIRV_BE = b"\x07\x23\x02\x03"

_BYTE_KEYS = frozenset({"spillbytes"})
_COUNT_KEYS = frozenset({"spillcount"})
_SCRATCH_KEYS = frozenset({"scratchmemorysize", "scratchmemusageinbytes"})
_TELEMETRY_KEYS = _BYTE_KEYS | _COUNT_KEYS | _SCRATCH_KEYS


def _unsupported(reason=None):
    row = {
        "status": "unsupported",
        "spill_bytes": {"value": None, "status": "unsupported"},
        "spill_count": {"value": None, "status": "unsupported"},
    }
    if reason:
        row["error"] = reason
    return 5, row


def _norm_name(name):
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def _strict_object_pairs_hook(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate JSON key: {k}")
        obj[k] = v
    return obj


def _reject_constant(token):
    raise ValueError(f"non-finite JSON constant: {token}")


def _metric_value(value, fmt=None):
    """Validate an exact non-negative integer metric value (no bools/floats/ambiguous dicts)."""
    if fmt is not None:
        # VkPipelineExecutableStatisticFormatKHR: 0=BOOL32, 1=INT64, 2=UINT64, 3=FLOAT64
        if type(fmt) is not int or fmt not in (1, 2):
            raise ValueError("non-integer statistic format")
    if isinstance(value, dict):
        keys = [k for k in ("u64", "i64") if k in value]
        if len(keys) != 1 or len(value) != 1:
            raise ValueError("ambiguous or unexpected metric value object")
        value = value[keys[0]]
    if type(value) is not int or value < 0 or value >= (1 << 64):
        raise ValueError("non-integer or negative metric value")
    return value


def _parse_stats(stats):
    """Return (spill_bytes, spill_count, scratch_bytes, stat_count). Absent metrics are None."""
    if stats is None:
        raise ValueError("missing stats")
    entries = []
    if isinstance(stats, dict):
        for k, v in stats.items():
            if not isinstance(k, str):
                raise ValueError("non-string stat name")
            entries.append((k, v, None))
    elif isinstance(stats, list):
        for item in stats:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                raise ValueError("malformed stat entry")
            if "value" not in item:
                raise ValueError("stat entry without value")
            entries.append((item["name"], item["value"], item.get("format")))
    else:
        raise ValueError("stats must be a dict or list")

    sb = None
    sc = None
    scratch = None
    for name, raw_val, fmt in entries:
        norm = _norm_name(name)
        if norm in _BYTE_KEYS:
            if sb is not None:
                raise ValueError("duplicate spill bytes metric")
            sb = _metric_value(raw_val, fmt)
        elif norm in _COUNT_KEYS:
            if sc is not None:
                raise ValueError("duplicate spill count metric")
            sc = _metric_value(raw_val, fmt)
        elif norm in _SCRATCH_KEYS:
            if scratch is not None:
                raise ValueError("duplicate scratch memory metric")
            scratch = _metric_value(raw_val, fmt)
    return sb, sc, scratch, len(entries)


def _has_flat_telemetry(obj):
    return any(isinstance(k, str) and _norm_name(k) in _TELEMETRY_KEYS for k in obj)


def _stats_of(obj):
    if not isinstance(obj, dict) or "stats" not in obj:
        raise ValueError("pipeline/executable entry missing stats")
    if "executables" in obj or "pipelines" in obj:
        raise ValueError("nested executables/pipelines next to stats")
    if _has_flat_telemetry(obj):
        raise ValueError("telemetry next to stats")
    return _parse_stats(obj["stats"])


def _extract_groups(doc):
    if not isinstance(doc, dict):
        raise ValueError("receipt must be a JSON object")

    has_pipes = "pipelines" in doc
    has_exes = "executables" in doc
    has_stats = "stats" in doc
    has_flat = _has_flat_telemetry(doc)
    if sum((has_pipes, has_exes, has_stats, has_flat)) > 1:
        raise ValueError("conflicting sibling telemetry sections")

    raw_groups = None
    if has_pipes:
        pipes = doc["pipelines"]
        if not isinstance(pipes, list) or not pipes:
            raise ValueError("empty or malformed pipelines list")
        raw_groups = []
        for p in pipes:
            if not isinstance(p, dict):
                raise ValueError("pipeline entry is not an object")
            if "pipelines" in p:
                raise ValueError("nested pipelines inside pipeline entry")
            if "executables" in p and "stats" in p:
                raise ValueError("pipeline has both executables and stats")
            if "executables" in p:
                if _has_flat_telemetry(p):
                    raise ValueError("telemetry next to executables")
                exes = p["executables"]
                if not isinstance(exes, list) or not exes:
                    raise ValueError("pipeline has no executables")
                for exe in exes:
                    raw_groups.append(_stats_of(exe))
            else:
                raw_groups.append(_stats_of(p))
    elif has_exes:
        exes = doc["executables"]
        if not isinstance(exes, list) or not exes:
            raise ValueError("empty or malformed executables list")
        raw_groups = [_stats_of(exe) for exe in exes]
    elif has_stats:
        raw_groups = [_parse_stats(doc["stats"])]
    elif has_flat:
        raw_groups = [_parse_stats(doc)]
    else:
        return None

    for sb, sc, _, nstats in raw_groups:
        # Never pass a pipeline whose spill telemetry is missing, even if other stats exist.
        if sb is None and sc is None:
            raise ValueError("pipeline/executable lacks spill telemetry")
        if nstats == 0:
            raise ValueError("empty stats list")
    return raw_groups


def probe(blob, exit_code=None):
    """Inspect a Vulkan driver-statistics JSON receipt or raw SPIR-V. Never runs tools."""
    if isinstance(exit_code, bool) or (exit_code is not None and type(exit_code) is not int):
        return _unsupported("exit_code must be None or an integer")
    if exit_code is not None and exit_code != 0:
        return 1, {
            "status": "fail",
            "spill_bytes": {"value": None, "status": "unsupported"},
            "spill_count": {"value": None, "status": "unsupported"},
            "spills": 0,
            "scratch_warnings": 0,
            "error": f"non-zero exit_code={exit_code}",
        }
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        return _unsupported("blob must be bytes")
    data = bytes(blob)
    if data[:4] in (SPIRV_LE, SPIRV_BE):
        return _unsupported("raw SPIR-V has no driver-JIT statistics; spirv-val is not a spill probe")
    if not data or b"\x00" in data:
        return _unsupported("not a JSON statistics receipt")

    try:
        doc = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_strict_object_pairs_hook,
            parse_constant=_reject_constant,
        )
        groups = _extract_groups(doc)
        if groups is None:
            return _unsupported("no Vulkan pipeline statistics in JSON receipt")
    except ValueError as exc:
        if "lacks spill telemetry" in str(exc):
            return _unsupported("driver Vulkan statistics lack spill telemetry")
        return _unsupported("malformed Vulkan statistics receipt")
    except Exception:
        return _unsupported("malformed Vulkan statistics receipt")

    def metric(values, positive_status):
        if any(v is None for v in values):
            return {"value": None, "status": "unsupported"}
        total = sum(values)
        return {"value": total, "status": positive_status if total else "pass"}

    pipe_rows = []
    violating = warnings = 0
    for i, (sb, sc, scratch, _) in enumerate(groups):
        spilling = bool(sb or sc)
        violating += spilling
        warnings += bool(scratch) and not spilling
        pipe_rows.append({
            "index": i,
            "spill_bytes": metric([sb], "fail"),
            "spill_count": metric([sc], "fail"),
            "scratch_bytes": metric([scratch], "warn"),
        })

    scratches = [g[2] for g in groups]
    # Mixed coverage: warn when any pipeline reports nonzero scratch, but keep total null rather than fabricating 0.
    if any(scratches):
        scratch_metric = ({"value": sum(scratches), "status": "warn"}
                          if all(s is not None for s in scratches)
                          else {"value": None, "status": "warn"})
    else:
        scratch_metric = metric(scratches, "warn")
    return int(violating > 0), {
        "status": "fail" if violating else ("warn" if warnings else "pass"),
        "spill_bytes": metric([g[0] for g in groups], "fail"),
        "spill_count": metric([g[1] for g in groups], "fail"),
        "scratch_bytes": scratch_metric,
        "private_bytes": {"value": None, "status": "unsupported"},
        "pipeline_count": len(groups),
        "spills": violating,
        "scratch_warnings": warnings,
        "violating_pipelines": violating,
        "pipelines": pipe_rows,
        "exit_code": exit_code,
    }
