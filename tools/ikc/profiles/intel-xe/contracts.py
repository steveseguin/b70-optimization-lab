# SPDX-License-Identifier: Apache-2.0
"""Bridge the v0 layout and oracle registries to offline contract checks."""
from ...common import gate, number, read_json

MODES = ("EXACT", "BOUNDED", "LOSSY")
STATUSES = ("draft", "experimental", "stable", "deprecated")
LABELS = ("lossless", "called_lossless")
NUMERIC_FIELDS = (*LABELS, "oracle_id", "reference_arithmetic_bound", "mode", "numerics_mode", "oracle_kind")
UNMEASURED = "declared_limit_unmeasured"
BOUNDS = ("rel_l2_bound", "max_abs_bound", "error_bound", "rel_l2", "max_abs")
BYTES = ("temp_device_scratch_bytes", "temp_host_scratch_bytes", "device_temp_bytes",
         "host_temp_bytes", "extra_resident_bytes", "extra_resident_vram_bytes", "block_elems",
         "block_bytes", "alignment_bytes")
INTEGERS = frozenset((*BYTES, "kernel_count_g2_tu", "kernel_count_core_gpu_tu", "grf_count",
                      "slm_size", "simd_size", "launch_count", "barrier_count", "event_count"))


def _string(value):
    return isinstance(value, str) and bool(value.strip())


def _entries(doc, kind):
    field = kind + "_id"
    if not isinstance(doc, dict):
        raise ValueError(f"invalid {kind} registry")
    if kind + "s" in doc:
        items = doc[kind + "s"]
    elif kind == "layout" and field in doc:
        items = [doc]
    else:
        items = doc
    if isinstance(items, dict):
        entries = []
        for key, entry in items.items():
            if not isinstance(entry, dict) or entry.get(field, key) != key:
                raise ValueError(f"invalid {kind} mapping for {key}")
            entries.append({field: key, **entry})
        items = entries
    if not isinstance(items, list) or not items:
        raise ValueError(f"empty or invalid {kind} registry")
    result = {}
    for entry in items:
        key = entry.get(field) if isinstance(entry, dict) else None
        if not _string(key) or key in result:
            raise ValueError(f"missing or duplicate {field}: {key}")
        if entry.get("status", "draft") not in STATUSES:
            raise ValueError(f"unknown status on {key}")
        if kind == "oracle":
            errors = []
            _numerics(entry, {}, False, errors, registry=True)
            for attr in entry.keys() & set(BOUNDS):
                number(entry[attr], attr)
            if errors:
                raise ValueError(f"invalid {key}: {', '.join(errors)}")
        result[key] = entry
    return result


def _registry(path, kind, explicit):
    if explicit:
        return _entries(read_json(explicit), kind)
    for parent in path.resolve().parents:
        for root in (parent, parent / "registry"):
            candidate = root / f"{kind}s_v0.json"
            if candidate.is_file():
                return _entries(read_json(candidate), kind)
    return {}


def _walk(value, path="$"):
    yield path, value
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _walk(v, f"{path}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _walk(v, f"{path}[{i}]")


def _waived(obj):
    if "task_gate_policy" not in obj:
        return False
    return obj.get("task_gate_policy") is not None


def _lossy_gate(obj, oracle, errors, *, binding, registry):
    """Check the declaration at G0. Evidence that the gate passed belongs to replay."""
    if "task_gate_policy" in obj and obj["task_gate_policy"] != "waived_with_rationale":
        errors.append("invalid task_gate_policy (expected 'waived_with_rationale')")
    status = obj.get("status", "draft")
    if status == "stable":
        if not _string(obj.get("task_gate_id")):
            errors.append("stable LOSSY requires an explicit task_gate_id")
        if _waived(obj):
            errors.append("stable LOSSY cannot waive task_gate_policy")
        if not registry and (
            _waived(oracle)
            or oracle.get("status") != "stable"
            or not _string(oracle.get("task_gate_id"))
            or oracle.get("mode", oracle.get("numerics_mode")) != "LOSSY"
        ):
            errors.append("stable LOSSY cannot use a waived, non-stable, or ungated oracle")
    elif status in ("draft", "experimental"):
        fields = {"task_gate_id", "task_gate_policy"}
        source = oracle if binding and fields.isdisjoint(obj) else obj
        # Legacy v0 oracle stubs and their bare references can both omit status.
        if ((registry or binding) and "status" not in obj and "status" not in oracle
                and fields.isdisjoint(source)):
            return
        if not _string(source.get("task_gate_id")) and source.get("task_gate_policy") != "waived_with_rationale":
            errors.append(f"{status} LOSSY requires task_gate_id or task_gate_policy=waived_with_rationale")


def _numerics(obj, oracle, top, errors, *, registry=False):
    registered_mode = oracle.get("mode", oracle.get("numerics_mode"))
    mode = obj.get("numerics_mode", obj.get("mode", registered_mode))
    if (registered_mode and mode != registered_mode) or obj.get("mode", mode) != mode:
        errors.append("mode does not match registered oracle")
    if mode not in MODES and (top or "mode" in obj or "numerics_mode" in obj):
        errors.append("invalid numerics_mode")
    kind = obj.get("oracle_kind", oracle.get("oracle_kind", "arithmetic"))
    if "oracle_kind" in oracle and oracle["oracle_kind"] != kind:
        errors.append("oracle_kind mismatch")
    if kind not in ("byte_bijection", "arithmetic"):
        errors.append("invalid oracle_kind")
    ref = obj.get("reference_arithmetic_bound", oracle.get("reference_arithmetic_bound"))
    if "reference_arithmetic_bound" in obj and type(ref) is not bool:
        errors.append("reference_arithmetic_bound must be boolean")
    if kind == "arithmetic" and oracle.get("reference_arithmetic_bound", ref) is not ref:
        errors.append("reference_arithmetic_bound mismatch")
    labels = [obj[k] for k in LABELS if k in obj]
    # Only inherit explicit labels from a matching registered declaration.
    if (not top and not labels and registered_mode in MODES and mode == registered_mode
            and "reference_arithmetic_bound" not in obj and "oracle_kind" not in obj):
        labels = [oracle[k] for k in LABELS if k in oracle]
    if any(type(v) is not bool for v in labels) or (len(labels) == 2 and labels[0] is not labels[1]):
        errors.append("lossless and called_lossless must be consistent booleans")
    if True in labels and (mode != "EXACT" or kind != "arithmetic" or ref is not True):
        errors.append("lossless/called_lossless requires EXACT reference-bound arithmetic")
    if mode == "EXACT":
        if kind == "arithmetic" and ref is not True and not (ref is False and False in labels):
            errors.append("reference_arithmetic_bound must be true or explicitly false with lossless=false")
        if top and kind == "arithmetic":
            for k in ("nan_policy", "fma_policy"):
                if not _string(obj.get(k)):
                    errors.append(f"missing {k}")
    elif mode in ("BOUNDED", "LOSSY") and False not in labels:
        errors.append(f"{mode} requires lossless or called_lossless=false")
    if mode == "LOSSY":
        _lossy_gate(obj, oracle, errors, binding=not top and registered_mode == mode, registry=registry)


def _validate(data, layouts, oracles, conformance):
    if not isinstance(data, dict):
        raise ValueError("expected manifest object")
    errors = []
    mode = data.get("numerics_mode")
    fields = ["name", "oracle_id", "tail_policy", "input_domain"]
    if mode == "BOUNDED":
        fields.append("task_gate_id")
        for key in ("rel_l2", "max_abs"):
            if key not in data and key + "_bound" not in data:
                errors.append(f"missing {key}_bound")
    if mode == "LOSSY":
        fields.append("act_dtype")
        if "error_bound" not in data:
            errors.append("missing error_bound")
    for key in fields:
        if not _string(data.get(key)):
            errors.append(f"missing or empty {key}")
    if mode not in MODES:
        errors.append("missing or invalid numerics_mode")
    buckets = data.get("workload_buckets")
    if not isinstance(buckets, list) or not buckets or not all(map(_string, buckets)) or len(set(buckets)) != len(buckets):
        errors.append("invalid workload_buckets")
    for legacy, canonical in zip(BYTES[:2], BYTES[2:4]):
        if legacy not in data and canonical not in data:
            errors.append(f"missing {legacy}")
    for path, obj in _walk(data):
        if obj == UNMEASURED:
            errors.append(f"{path}: {UNMEASURED}")
        if not isinstance(obj, dict):
            continue
        local = []
        oracle = {}
        for field, registry in (("oracle_id", oracles), ("layout_id", layouts)):
            if field in obj:
                key = obj[field]
                if not _string(key) or key not in registry:
                    local.append(f"unresolved {field} {key!r}")
                elif field == "oracle_id":
                    oracle = registry[key]
        if obj.get("status", "draft") not in STATUSES:
            local.append("invalid status")
        for key in sorted(obj.keys() & (INTEGERS | set(BOUNDS))):
            try:
                number(obj[key], key, integer=key in INTEGERS)
            except ValueError as exc:
                local.append(str(exc))
        if (conformance or oracle.get("status") == "stable") and any(
                value == UNMEASURED for _, value in _walk(oracle)):
            local.append("unmeasured registered oracle")
        if obj is data or any(k in obj for k in NUMERIC_FIELDS):
            _numerics(obj, oracle, obj is data, local)
        errors.extend(f"{path}: {message}" for message in local)
    return errors


def validate(path, layouts=None, oracles=None, conformance=False):
    try:
        errors = _validate(read_json(path), _registry(path, "layout", layouts),
                           _registry(path, "oracle", oracles), conformance)
    except (ValueError, OSError, OverflowError, RecursionError) as exc:
        errors = [str(exc)]
    return dict(ok=not errors, manifest=str(path), errors=errors)


@gate
def cmd_g0_validate(args):
    path = args.manifest
    if not path and not args.all:
        raise ValueError("provide a manifest, directory or --all")
    path = path or args.default_root
    if path.is_dir() or args.all:
        root = path.parent if path.is_file() else path
        files = sorted(root.rglob("*_g0_manifest.json"))
        if not files:
            raise ValueError(f"no G0 manifests under {root}")
        rows = [validate(p, args.layouts, args.oracles, args.conformance) for p in files]
        ok = all(row["ok"] for row in rows)
        return int(not ok), dict(ok=ok, manifests=rows)
    row = validate(path, args.layouts, args.oracles, args.conformance)
    return int(not row["ok"]), row
