# SPDX-License-Identifier: Apache-2.0
"""Bridge the v0 layout and oracle registries to offline contract checks."""
from decimal import Decimal

from ...common import gate, number, read_json

MODES = ("EXACT", "BOUNDED", "LOSSY")
STATUSES = ("draft", "experimental", "stable", "deprecated")
LABELS = ("lossless", "called_lossless")
NUMERIC_FIELDS = (*LABELS, "oracle_id", "reference_arithmetic_bound", "mode", "numerics_mode", "oracle_kind")
UNMEASURED = "declared_limit_unmeasured"
BOUNDS = ("rel_l2_bound", "max_abs_bound", "error_bound", "rel_l2", "max_abs")
BOUND_GROUPS = (("rel_l2", "rel_l2_bound"), ("max_abs", "max_abs_bound"), ("error_bound",))
BYTES = ("temp_device_scratch_bytes", "temp_host_scratch_bytes", "device_temp_bytes",
         "host_temp_bytes", "extra_resident_bytes", "extra_resident_vram_bytes", "block_elems",
         "block_bytes", "alignment_bytes")
INTEGERS = frozenset((*BYTES, "kernel_count_g2_tu", "kernel_count_core_gpu_tu", "grf_count",
                      "slm_size", "simd_size", "launch_count", "barrier_count", "event_count"))


def _string(value):
    return isinstance(value, str) and bool(value.strip())


def _stable_oracle(entry, errors):
    """A stable oracle must pin everything a manifest could otherwise declare for itself."""
    mode = entry.get("mode", entry.get("numerics_mode"))
    if mode not in MODES:
        errors.append("stable oracle requires explicit mode")
        return
    if mode in ("BOUNDED", "LOSSY"):
        for group in BOUND_GROUPS[:2] if mode == "BOUNDED" else BOUND_GROUPS[2:]:
            if entry.keys().isdisjoint(group):
                errors.append(f"stable {mode} oracle requires {group[-1]}")
        # _lossy_gate already reports a missing LOSSY task gate.
        if mode == "BOUNDED" and not _string(entry.get("task_gate_id")):
            errors.append("stable BOUNDED oracle requires task_gate_id")
    elif mode == "EXACT" and entry.get("oracle_kind", "arithmetic") == "arithmetic":
        if type(entry.get("reference_arithmetic_bound")) is not bool:
            errors.append("stable EXACT arithmetic oracle requires explicit reference_arithmetic_bound")
        if entry.keys().isdisjoint(LABELS):
            errors.append("stable EXACT arithmetic oracle requires explicit lossless or called_lossless")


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
        canonical = entry.get("canonical_id")
        if canonical is not None and not _string(canonical):
            raise ValueError(f"invalid canonical_id on {key}")
        if canonical not in (None, key) and canonical in result:
            raise ValueError(f"duplicate {kind} canonical_id: {canonical}")
        if kind == "oracle":
            errors = []
            _numerics(entry, {}, False, errors, registry=True)
            for attr in entry.keys() & set(BOUNDS):
                number(entry[attr], attr)
            for group in BOUND_GROUPS:
                values = [entry[k] for k in group if k in entry]
                if values and not _same_number(values[0], values[-1]):
                    errors.append(" and ".join(group) + " disagree")
            if entry.get("status") == "stable":
                _stable_oracle(entry, errors)
            if errors:
                raise ValueError(f"invalid {key}: {', '.join(errors)}")
        result[key] = entry
        if canonical not in (None, key):
            result[canonical] = entry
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


def _lossy_gate(obj, oracle, errors, *, binding, registry, effective_stable=False):
    """Check the declaration at G0. Evidence that the gate passed belongs to replay."""
    if "task_gate_policy" in obj and obj["task_gate_policy"] != "waived_with_rationale":
        errors.append("invalid task_gate_policy (expected 'waived_with_rationale')")
    status = "stable" if effective_stable else obj.get("status", "draft")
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


def _numerics(obj, oracle, top, errors, *, registry=False, effective_stable=False):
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
    oracle_labels = [oracle[k] for k in LABELS if k in oracle]
    labels = [obj[k] for k in LABELS if k in obj]
    # Only inherit explicit labels from a matching registered declaration.
    if (not top and not labels and registered_mode in MODES and mode == registered_mode
            and "reference_arithmetic_bound" not in obj and "oracle_kind" not in obj):
        labels = list(oracle_labels)
    if any(type(v) is not bool for v in labels) or (len(labels) == 2 and labels[0] is not labels[1]):
        errors.append("lossless and called_lossless must be consistent booleans")
    elif oracle_labels and labels and any(v is not oracle_labels[0] for v in labels):
        errors.append("lossless/called_lossless does not match registered oracle")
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
        _lossy_gate(obj, oracle, errors, binding=not top and registered_mode == mode,
                    registry=registry, effective_stable=effective_stable)


def _same_number(a, b):
    """Compare JSON numbers exactly. Binary64 would merge integers such as 10**18 and 10**18 + 1."""
    if any(type(v) not in (int, float) for v in (a, b)):
        return False
    return Decimal(str(a)) == Decimal(str(b))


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

    def visit(path, obj, stable, inherited):
        """Check obj. stable: an enclosing object is stable. inherited: its resolved registry entries."""
        if obj == UNMEASURED:
            errors.append(f"{path}: {UNMEASURED}")
        if isinstance(obj, list):
            for i, item in enumerate(obj):
                visit(f"{path}[{i}]", item, stable, inherited)
        if not isinstance(obj, dict):
            return
        local = []
        status = obj.get("status")
        # A binding inside a stable object is stable too, unless it openly declares itself unfinished.
        effective_stable = status == "stable" or (stable and status not in ("draft", "experimental"))
        resolved = dict(inherited)
        for field, table in (("oracle_id", oracles), ("layout_id", layouts)):
            if field in obj:
                key = obj[field]
                resolved[field] = table.get(key) if _string(key) else None
                if resolved[field] is None:
                    local.append(f"unresolved {field} {key!r}")
            entry = resolved.get(field)
            if entry is not None:
                entry_status = entry.get("status", "draft")
                if entry_status == "deprecated" and (status == "stable" or stable or status in ("draft", "experimental")):
                    local.append(f"cannot reference deprecated {field[:-3]}")
                elif entry_status != "stable" and (status == "stable" or (field in obj and effective_stable)
                                                     or (status is None and effective_stable)):
                    local.append(f"stable entry cannot reference non-stable {field[:-3]}")
        oracle_resolved = "oracle_id" in obj and resolved["oracle_id"] is not None
        oracle = resolved["oracle_id"] if oracle_resolved else (resolved.get("oracle_id") or {})
        if obj.get("status", "draft") not in STATUSES:
            local.append("invalid status")
        for key in sorted(obj.keys() & (INTEGERS | set(BOUNDS))):
            try:
                number(obj[key], key, integer=key in INTEGERS)
            except ValueError as exc:
                local.append(str(exc))
        for alias, bound in BOUND_GROUPS[:2]:
            if alias in obj and bound in obj and not _same_number(obj[alias], obj[bound]):
                local.append(f"{alias} and {bound} disagree")
        if oracle and (oracle_resolved or not obj.keys().isdisjoint(BOUNDS)):
            modes = {d.get(k) for d in (obj, oracle) for k in ("mode", "numerics_mode") if _string(d.get(k))}
            pinned = oracle.get("status") == "stable" and not modes.isdisjoint(("BOUNDED", "LOSSY"))
            for group in BOUND_GROUPS:
                oracle_vals = [oracle[k] for k in group if k in oracle]
                obj_vals = [obj[k] for k in group if k in obj]
                if oracle_vals and obj_vals and not all(
                        _same_number(v, oracle_vals[0]) for v in obj_vals + oracle_vals[1:]):
                    local.append(f"bound {group[0]} does not match oracle bound")
                if pinned and obj_vals and not oracle_vals:
                    local.append(f"bound {group[0]} is not pinned on the stable oracle")
        if "task_gate_id" in obj and (oracle_resolved or "oracle_id" not in obj):
            # Without its own oracle_id, an object answers to the nearest enclosing oracle.
            gate_oracle = resolved.get("oracle_id") or {}
            if not _string(obj["task_gate_id"]):
                local.append("task_gate_id must be a non-empty string")
            elif gate_oracle.get("task_gate_id") is not None:
                if type(obj["task_gate_id"]) is not type(gate_oracle["task_gate_id"]) or obj["task_gate_id"] != gate_oracle["task_gate_id"]:
                    local.append("task_gate_id does not match registered oracle task_gate_id")
            elif (conformance or effective_stable
                  or gate_oracle.get("error_bound_status") != UNMEASURED):
                local.append("unregistered or fake task_gate_id")
        if (conformance or oracle.get("status") == "stable") and oracle_resolved and any(
                value == UNMEASURED for _, value in _walk(oracle)):
            local.append("unmeasured registered oracle")
        if obj is data or any(k in obj for k in NUMERIC_FIELDS):
            _numerics(obj, oracle if (oracle_resolved or "oracle_id" not in obj) else {},
                      obj is data, local, effective_stable=effective_stable)
        errors.extend(f"{path}: {message}" for message in local)
        for key, value in obj.items():
            visit(f"{path}.{key}", value, stable or status == "stable", resolved)

    visit("$", data, False, {})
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
