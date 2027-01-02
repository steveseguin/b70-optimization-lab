#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""Pure-Python stdlib JSON Schema Draft 2020-12 validator for schemas/*.schema.json.

Usage:
    python3 -B tools/validate_schemas.py
    python3 -B tools/validate_schemas.py --schema schemas/fit-v1.schema.json --input payload.json

Zero third-party dependencies. Validates:
1. Structural Draft 2020-12 well-formedness of every schemas/*.schema.json.
2. Real generated payloads from b70_cli.hardware/doctor/catalog,
   tools/gguf_security_preflight.py, and all existing
   docs/release-notes/arcane-v2.*-universal-release-receipts.json files.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
import struct
import sys
from pathlib import Path
from typing import Any

DRAFT_2020_12 = "https://json-schema.org/draft/2020-12/schema"
VALID_JSON_TYPES = frozenset({"object", "array", "string", "integer", "number", "boolean", "null"})
KNOWN_KEYWORDS = frozenset({
    "$schema",
    "$id",
    "$defs",
    "$ref",
    "title",
    "description",
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "enum",
    "const",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "uniqueItems",
    "minProperties",
    "pattern",
    "oneOf",
    "anyOf",
    "allOf",
})

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMAS_DIR = REPO_ROOT / "schemas"
EXPECTED_SCHEMAS = (
    "doctor-v2.schema.json",
    "fit-v1.schema.json",
    "catalog-v2.schema.json",
    "release-receipts-v1.schema.json",
    "gguf-preflight-v1.schema.json",
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def _json_equal(a: Any, b: Any) -> bool:
    """JSON value equality without Python's bool == int conflation."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if _is_number(a) and _is_number(b):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return a == b


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return _is_int(value)
    if expected == "number":
        return _is_number(value)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    return False


def _resolve_local_ref(ref: str, root_schema: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    if ref == "#":
        return root_schema, None
    if not ref.startswith("#/"):
        return None, f"unsupported non-local $ref {ref!r}"
    cur: Any = root_schema
    for raw_part in ref[2:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None, f"unresolved $ref {ref!r}"
    if not isinstance(cur, dict):
        return None, f"$ref {ref!r} does not target a schema object"
    return cur, None


def validate_schema_document(
    schema: Any,
    *,
    is_root: bool = True,
    root_schema: dict[str, Any] | None = None,
    path: str = "$",
) -> list[str]:
    """Validate Draft 2020-12 structural well-formedness of a schema document."""
    errors: list[str] = []
    if not isinstance(schema, dict):
        return [f"{path}: schema must be a JSON object"]
    root = schema if root_schema is None else root_schema

    if is_root:
        if schema.get("$schema") != DRAFT_2020_12:
            errors.append(f"{path}.$schema: expected {DRAFT_2020_12!r}, got {schema.get('$schema')!r}")
        schema_id = schema.get("$id")
        if not isinstance(schema_id, str) or not schema_id.strip():
            errors.append(f"{path}.$id: must be a non-empty string URI")

    for key in schema:
        if key not in KNOWN_KEYWORDS:
            errors.append(f"{path}: unsupported/unknown schema keyword {key!r}")

    if "$defs" in schema:
        defs = schema["$defs"]
        if not isinstance(defs, dict):
            errors.append(f"{path}.$defs: must be an object")
        else:
            for dname, dschema in defs.items():
                if not isinstance(dname, str) or not dname:
                    errors.append(f"{path}.$defs: definition key must be a non-empty string")
                    continue
                errors.extend(
                    validate_schema_document(dschema, is_root=False, root_schema=root, path=f"{path}.$defs.{dname}")
                )

    if "$ref" in schema:
        ref = schema["$ref"]
        if not isinstance(ref, str) or not ref:
            errors.append(f"{path}.$ref: must be a non-empty string")
        else:
            _, ref_err = _resolve_local_ref(ref, root)
            if ref_err:
                errors.append(f"{path}.$ref: {ref_err}")

    if "type" in schema:
        stype = schema["type"]
        if isinstance(stype, str):
            if stype not in VALID_JSON_TYPES:
                errors.append(f"{path}.type: invalid JSON type {stype!r}")
        elif isinstance(stype, list):
            if not stype:
                errors.append(f"{path}.type: array must be non-empty")
            seen: set[str] = set()
            for item in stype:
                if not isinstance(item, str) or item not in VALID_JSON_TYPES:
                    errors.append(f"{path}.type: invalid JSON type {item!r}")
                elif item in seen:
                    errors.append(f"{path}.type: duplicate JSON type {item!r}")
                else:
                    seen.add(item)
        else:
            errors.append(f"{path}.type: must be a string or array of strings")

    if "properties" in schema:
        props = schema["properties"]
        if not isinstance(props, dict):
            errors.append(f"{path}.properties: must be an object")
        else:
            for pname, pschema in props.items():
                errors.extend(
                    validate_schema_document(
                        pschema, is_root=False, root_schema=root, path=f"{path}.properties.{pname}"
                    )
                )

    if "required" in schema:
        req = schema["required"]
        if not isinstance(req, list) or any(not isinstance(r, str) or not r for r in req):
            errors.append(f"{path}.required: must be an array of non-empty strings")
        elif len(set(req)) != len(req):
            errors.append(f"{path}.required: contains duplicate property names")

    if "additionalProperties" in schema:
        ap = schema["additionalProperties"]
        if not isinstance(ap, bool):
            errors.extend(
                validate_schema_document(
                    ap, is_root=False, root_schema=root, path=f"{path}.additionalProperties"
                )
            )

    if "items" in schema:
        errors.extend(
            validate_schema_document(schema["items"], is_root=False, root_schema=root, path=f"{path}.items")
        )

    if "enum" in schema:
        enum_vals = schema["enum"]
        if not isinstance(enum_vals, list) or not enum_vals:
            errors.append(f"{path}.enum: must be a non-empty array")

    for bound_lo, bound_hi in (("minimum", "maximum"), ("exclusiveMinimum", "exclusiveMaximum")):
        if bound_lo in schema and not _is_number(schema[bound_lo]):
            errors.append(f"{path}.{bound_lo}: must be a finite number")
        if bound_hi in schema and not _is_number(schema[bound_hi]):
            errors.append(f"{path}.{bound_hi}: must be a finite number")
        if (
            bound_lo in schema
            and bound_hi in schema
            and _is_number(schema[bound_lo])
            and _is_number(schema[bound_hi])
            and schema[bound_lo] > schema[bound_hi]
        ):
            errors.append(f"{path}: {bound_lo} ({schema[bound_lo]}) exceeds {bound_hi} ({schema[bound_hi]})")

    for lo_key, hi_key in (
        ("minLength", "maxLength"),
        ("minItems", "maxItems"),
    ):
        if lo_key in schema and (not _is_int(schema[lo_key]) or schema[lo_key] < 0):
            errors.append(f"{path}.{lo_key}: must be a non-negative integer")
        if hi_key in schema and (not _is_int(schema[hi_key]) or schema[hi_key] < 0):
            errors.append(f"{path}.{hi_key}: must be a non-negative integer")
        if (
            lo_key in schema
            and hi_key in schema
            and _is_int(schema[lo_key])
            and _is_int(schema[hi_key])
            and schema[lo_key] > schema[hi_key]
        ):
            errors.append(f"{path}: {lo_key} ({schema[lo_key]}) exceeds {hi_key} ({schema[hi_key]})")

    if "minProperties" in schema and (not _is_int(schema["minProperties"]) or schema["minProperties"] < 0):
        errors.append(f"{path}.minProperties: must be a non-negative integer")

    if "uniqueItems" in schema and not isinstance(schema["uniqueItems"], bool):
        errors.append(f"{path}.uniqueItems: must be a boolean")

    if "pattern" in schema:
        pat = schema["pattern"]
        if not isinstance(pat, str):
            errors.append(f"{path}.pattern: must be a string")
        else:
            try:
                re.compile(pat)
            except re.error as exc:
                errors.append(f"{path}.pattern: invalid regex {pat!r}: {exc}")

    for comb in ("oneOf", "anyOf", "allOf"):
        if comb in schema:
            branches = schema[comb]
            if not isinstance(branches, list) or not branches:
                errors.append(f"{path}.{comb}: must be a non-empty array")
            else:
                for idx, branch in enumerate(branches):
                    errors.extend(
                        validate_schema_document(
                            branch, is_root=False, root_schema=root, path=f"{path}.{comb}[{idx}]"
                        )
                    )

    for str_key in ("title", "description"):
        if str_key in schema and not isinstance(schema[str_key], str):
            errors.append(f"{path}.{str_key}: must be a string")

    return errors


def validate_instance(
    instance: Any,
    schema: dict[str, Any],
    root_schema: dict[str, Any] | None = None,
    path: str = "$",
    _depth: int = 0,
) -> list[str]:
    """Validate a JSON instance against a Draft 2020-12 schema subset."""
    if _depth > 64:
        return [f"{path}: maximum schema recursion depth exceeded"]
    root = schema if root_schema is None else root_schema
    errors: list[str] = []

    if "$ref" in schema:
        target, ref_err = _resolve_local_ref(schema["$ref"], root)
        if ref_err or target is None:
            errors.append(f"{path}: {ref_err}")
        else:
            errors.extend(validate_instance(instance, target, root, path, _depth + 1))

    if "type" in schema:
        expected = schema["type"]
        allowed = [expected] if isinstance(expected, str) else list(expected)
        if not any(_matches_type(instance, t) for t in allowed):
            actual = type(instance).__name__
            errors.append(f"{path}: expected type {'|'.join(allowed)}, got {actual} ({instance!r})")
            return errors

    if "const" in schema and not _json_equal(instance, schema["const"]):
        errors.append(f"{path}: expected const {schema['const']!r}, got {instance!r}")

    if "enum" in schema and not any(_json_equal(instance, candidate) for candidate in schema["enum"]):
        errors.append(f"{path}: value {instance!r} is not in enum {schema['enum']!r}")

    if _is_number(instance):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: {instance} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and instance >= schema["exclusiveMaximum"]:
            errors.append(f"{path}: {instance} >= exclusiveMaximum {schema['exclusiveMaximum']}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: string length {len(instance)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errors.append(f"{path}: string length {len(instance)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and re.search(schema["pattern"], instance) is None:
            errors.append(f"{path}: string {instance!r} does not match pattern {schema['pattern']!r}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: array length {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: array length {len(instance)} > maxItems {schema['maxItems']}")
        if schema.get("uniqueItems"):
            for i in range(len(instance)):
                for j in range(i + 1, len(instance)):
                    if _json_equal(instance[i], instance[j]):
                        errors.append(f"{path}: array items at [{i}] and [{j}] are not unique")
                        break
        if "items" in schema:
            item_schema = schema["items"]
            for idx, elem in enumerate(instance):
                errors.extend(validate_instance(elem, item_schema, root, f"{path}[{idx}]", _depth + 1))

    if isinstance(instance, dict):
        if "minProperties" in schema and len(instance) < schema["minProperties"]:
            errors.append(f"{path}: object has {len(instance)} properties < minProperties {schema['minProperties']}")
        if "required" in schema:
            for req_key in schema["required"]:
                if req_key not in instance:
                    errors.append(f"{path}: missing required property {req_key!r}")
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        for key, prop_schema in props.items():
            if key in instance:
                errors.extend(validate_instance(instance[key], prop_schema, root, f"{path}.{key}", _depth + 1))
        if "additionalProperties" in schema:
            ap = schema["additionalProperties"]
            for key, val in instance.items():
                if key in props:
                    continue
                if ap is False:
                    errors.append(f"{path}: disallowed additional property {key!r}")
                elif isinstance(ap, dict):
                    errors.extend(validate_instance(val, ap, root, f"{path}.{key}", _depth + 1))

    if "allOf" in schema:
        for idx, branch in enumerate(schema["allOf"]):
            errors.extend(validate_instance(instance, branch, root, f"{path}.allOf[{idx}]", _depth + 1))

    if "anyOf" in schema:
        if not any(not validate_instance(instance, branch, root, path, _depth + 1) for branch in schema["anyOf"]):
            errors.append(f"{path}: value did not match any branch in anyOf")

    if "oneOf" in schema:
        matched = sum(
            1 for branch in schema["oneOf"] if not validate_instance(instance, branch, root, path, _depth + 1)
        )
        if matched != 1:
            errors.append(f"{path}: expected exactly 1 oneOf branch match, got {matched}")

    return errors


def load_schemas(schemas_dir: Path = SCHEMAS_DIR) -> dict[str, dict[str, Any]]:
    schemas: dict[str, dict[str, Any]] = {}
    for path in sorted(schemas_dir.glob("*.schema.json")):
        schemas[path.name] = json.loads(path.read_text(encoding="utf-8"))
    return schemas


def build_synthetic_clean_gguf() -> bytes:
    """Minimal valid GGUF v3 header + clean template for preflight schema verification."""
    def _pstr(text: str) -> bytes:
        raw = text.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 0, 2)
    buf += _pstr("general.architecture") + struct.pack("<I", 8) + _pstr("llama")
    buf += _pstr("tokenizer.chat_template") + struct.pack("<I", 8) + _pstr(
        "{% for m in messages %}{{ m.content }}{% endfor %}"
    )
    return bytes(buf)


def collect_repo_payloads(repo_root: Path = REPO_ROOT) -> list[tuple[str, str, Any]]:
    """Generate real repo payloads paired with their target schema filenames."""
    cli_dir = str(repo_root / "cli")
    tools_dir = str(repo_root / "tools")
    for p in (cli_dir, tools_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    from b70_cli.catalog import built_in_catalog, entry_to_dict
    from b70_cli.doctor import evaluate_hardware_fit
    from b70_cli.hardware import report_to_dict, run_doctor
    import gguf_security_preflight as preflight

    payloads: list[tuple[str, str, Any]] = []

    doctor_report = report_to_dict(run_doctor(repo_root))
    payloads.append(("doctor-v2.schema.json", "b70_cli.hardware.report_to_dict(run_doctor())", doctor_report))

    fit_ok = evaluate_hardware_fit(
        model="gemma-4-26b-a4b",
        slots=4,
        ctx=8192,
        kv="q8_0",
        mode="balanced",
        gpu_vram_mb=32768,
        commit_status={"commit_limit_mb": 98304, "commit_avail_mb": 65536, "phys_total_mb": 65536, "source": "schema-check"},
    )
    payloads.append(("fit-v1.schema.json", "b70_cli.doctor.evaluate_hardware_fit()", fit_ok))

    catalog_entries = [entry_to_dict(e) for e in built_in_catalog()]
    payloads.append(("catalog-v2.schema.json", f"built_in_catalog() ({len(catalog_entries)} entries)", catalog_entries))
    if catalog_entries:
        payloads.append(("catalog-v2.schema.json", f"entry_to_dict({catalog_entries[0]['id']})", catalog_entries[0]))

    clean_report = preflight.scan_gguf_bytes(build_synthetic_clean_gguf(), name="synthetic-clean.gguf").to_dict()
    payloads.append(("gguf-preflight-v1.schema.json", "gguf_security_preflight clean GGUF", clean_report))

    bad_report = preflight.scan_gguf_bytes(b"NOPE" + b"\x00" * 20, name="synthetic-bad.gguf").to_dict()
    payloads.append(("gguf-preflight-v1.schema.json", "gguf_security_preflight bad-magic GGUF", bad_report))

    receipt_paths = sorted(glob.glob(str(repo_root / "docs" / "release-notes" / "arcane-v2.*-universal-release-receipts.json")))
    for rp in receipt_paths:
        rel = Path(rp).relative_to(repo_root).as_posix()
        payloads.append(("release-receipts-v1.schema.json", rel, json.loads(Path(rp).read_text(encoding="utf-8"))))

    return payloads


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schemas-dir", type=Path, default=SCHEMAS_DIR)
    parser.add_argument("--schema", type=Path, help="Validate a single --input JSON file against this schema")
    parser.add_argument("--input", type=Path, help="JSON payload file to validate with --schema")
    args = parser.parse_args(argv)

    if bool(args.schema) != bool(args.input):
        parser.error("--schema and --input must be specified together")

    if args.schema and args.input:
        schema_doc = json.loads(args.schema.read_text(encoding="utf-8"))
        schema_errs = validate_schema_document(schema_doc, path=args.schema.name)
        if schema_errs:
            for err in schema_errs:
                print(f"SCHEMA ERROR: {err}", file=sys.stderr)
            return 1
        instance = json.loads(args.input.read_text(encoding="utf-8"))
        inst_errs = validate_instance(instance, schema_doc, schema_doc, path="$")
        if inst_errs:
            for err in inst_errs:
                print(f"VALIDATION ERROR: {err}", file=sys.stderr)
            return 1
        print(f"OK: {args.input} matches {args.schema}")
        return 0

    schemas = load_schemas(args.schemas_dir)
    missing = [name for name in EXPECTED_SCHEMAS if name not in schemas]
    all_errors: list[str] = []
    for name in missing:
        all_errors.append(f"missing expected schema: schemas/{name}")

    for name, doc in schemas.items():
        errs = validate_schema_document(doc, path=name)
        for err in errs:
            all_errors.append(f"schema {err}")

    if all_errors:
        for err in all_errors:
            print(f"ERROR: {err}", file=sys.stderr)
        print(f"Schema validation FAILED ({len(all_errors)} errors)")
        return 1

    payloads = collect_repo_payloads(REPO_ROOT)
    for schema_name, label, payload in payloads:
        schema_doc = schemas[schema_name]
        errs = validate_instance(payload, schema_doc, schema_doc, path="$")
        if errs:
            for err in errs:
                all_errors.append(f"{label} vs {schema_name}: {err}")

    if all_errors:
        for err in all_errors:
            print(f"ERROR: {err}", file=sys.stderr)
        print(f"Schema validation FAILED ({len(all_errors)} errors)")
        return 1

    print(
        f"Schema validation PASS: {len(schemas)} Draft 2020-12 schemas, "
        f"{len(payloads)} real repo payloads validated (0 errors)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
