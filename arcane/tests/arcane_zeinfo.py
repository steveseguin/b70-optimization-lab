#!/usr/bin/env python3
"""Compatibility API for offline Intel GPU AOT metadata scans and strict G2 receipts."""
from importlib import import_module
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
_profile = "ikc.profiles.intel-xe"
_ze = import_module(_profile + ".zeinfo")
_strict = import_module(_profile + ".strict")
sections, kernels, scan = _ze.sections, _ze.kernels, _ze.scan
added_spills, scan_inventory = _ze.added_spills, _ze.scan_inventory
_inventory_kernels, _scan_inventory_blob = _ze._inventory_kernels, _ze._scan_inventory_blob
_clean_scalar, _image_fields = _ze._clean_scalar, _ze._image_fields
_OCLLOC_BAD_RE = _strict._OCLLOC_BAD_RE
_manifest_entries, strict_g2_receipt = _strict._manifest_entries, _strict.strict_g2_receipt

if __name__ == "__main__":
    try:
        raise SystemExit(_strict.main())
    except (ValueError, OSError, OverflowError, RecursionError) as exc:
        print(json.dumps({"status": "fail", "error": str(exc)}))
        raise SystemExit(1)
