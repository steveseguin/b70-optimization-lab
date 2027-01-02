#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""IKC v2 numerics, FTZ, FP8/FP4 tag & Xe2 launch gate (XE2001-XE2006 + NUM001-NUM006).

Derived from the MIT-0 IKC v2 `ikc_numerics_gate.py` reference kit; packaged under
Apache-2.0 inside `tools/ikc/profiles/intel-xe/` so `tools/ikc/` core remains
vendor-neutral and standalone `ikc.pyz audit-pack` runs with zero external deps.

When `tools/audit_xe2_pack.py` is available (via `--audit-xe2-pack`,
`AUDIT_XE2_PACK_PATH`, or repo-relative `tools/audit_xe2_pack.py` when run from
source), `.ze_info`/`.json`/`.spv` checks delegate directly to it and map its
`xe2/*` findings onto `XE2001`-`XE2006` (retaining `sourceRuleId` in SARIF).
External `ci_hygiene_bundle`-style `audit_xe2_pack.py` modules are also supported.
When `ikc.pyz` runs standalone with no adjacent `audit_xe2_pack.py`, built-in
stdlib-only `XE2001`-`XE2006` checks keep `audit-pack` self-contained.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import struct
import sys
from types import ModuleType
from typing import Any

TOOL_NAME = "ikc_numerics_gate"
TOOL_VERSION = "2.0.0"
SARIF_SCHEMA_URL = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"
SPEC_HELP_URI = "docs/xmx_ftz_tf32_numerics_spec.md"

SPIRV_MAGIC = 0x07230203
OP_CAPABILITY = 17
CAPABILITY_FLOAT64 = 10
OP_TYPE_FLOAT = 22

XE2_RULES: dict[str, dict[str, str]] = {
    "XE2001": {
        "name": "Xe2Grf256Simd16WorkGroupExceeded",
        "shortDescription": "grf_count=256 with simd_size=16 requires wg_size <= 512 (avoids 0x78000013).",
        "helpUri": SPEC_HELP_URI,
    },
    "XE2002": {
        "name": "Xe2Grf128Simd16WorkGroupExceeded",
        "shortDescription": "grf_count=128 with simd_size=16 requires wg_size <= 1024.",
        "helpUri": SPEC_HELP_URI,
    },
    "XE2003": {
        "name": "Xe2SpillScratchOrPrivateMemory",
        "shortDescription": "Register spill, scratch, or private memory must be 0 bytes.",
        "helpUri": SPEC_HELP_URI,
    },
    "XE2004": {
        "name": "Xe2SpirvFloat64Forbidden",
        "shortDescription": "SPIR-V must not use OpCapability Float64 or OpTypeFloat 64.",
        "helpUri": SPEC_HELP_URI,
    },
    "XE2005": {
        "name": "Xe2SensitiveKernelFtzForbidden",
        "shortDescription": "FTZ-sensitive kernel must not enable -cl-denorms-are-zero / DenormFlushToZero.",
        "helpUri": SPEC_HELP_URI,
    },
    "XE2006": {
        "name": "Xe2ArtifactIntegrityOrParseError",
        "shortDescription": "Invalid GRF count, corrupt SPIR-V, parse failure, or manifest digest mismatch.",
        "helpUri": SPEC_HELP_URI,
    },
}

NUM_RULES: dict[str, dict[str, str]] = {
    "NUM001": {
        "name": "ForbiddenFtzOrFastMathFlag",
        "shortDescription": "Injected FTZ or fast-math flag violates IKC v2 subnormal/parity rules.",
        "helpUri": SPEC_HELP_URI,
    },
    "NUM002": {
        "name": "Grf256WorkGroupExceeded",
        "shortDescription": "grf_count=256 (or large-register-file) with wg_size > 512 risks 0x78000013 crash.",
        "helpUri": SPEC_HELP_URI,
    },
    "NUM003": {
        "name": "AmbiguousOrMissingFp8Fp4Tag",
        "shortDescription": "Generic or missing FP8/FP4 dialect tag (must name E4M3FN/E4M3FNUZ/E5M2/MXFP4/NVFP4).",
        "helpUri": SPEC_HELP_URI,
    },
    "NUM004": {
        "name": "Fp8OrFp4DialectMismatch",
        "shortDescription": "Fail-closed mismatch between FP8/FP4 dialects, scale/block metadata, or backend.",
        "helpUri": SPEC_HELP_URI,
    },
    "NUM005": {
        "name": "Tf32Low13NanOrUnsafePrecisionPolicy",
        "shortDescription": "TF32-RZ cannot preserve low-13-bit NaN payloads; sensitive ops need FP32/FP64 accum.",
        "helpUri": SPEC_HELP_URI,
    },
    "NUM006": {
        "name": "NumericsGateIntegrityError",
        "shortDescription": "Malformed JSON, unreadable input, missing audit_xe2_pack.py, or empty scan target.",
        "helpUri": SPEC_HELP_URI,
    },
}

CORE_FTZ_SENSITIVE_RE = re.compile(
    r"(rms_?norm|layer_?norm|softmax|gdn|e2m1|e4m3|fp8_?unpack|subnorm)",
    re.IGNORECASE,
)
EXTRA_FTZ_SENSITIVE_RE = re.compile(
    r"(sampler|gumbel|swar|mxfp4|nvfp4|fp8|e2m1|e4m3|ple|rms_?norm|layer_?norm|softmax|gdn|subnorm)",
    re.IGNORECASE,
)

UNCONDITIONAL_BAD_FLAG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("-cl-fast-relaxed-math", re.compile(r"(?<![A-Za-z0-9_=-])-cl-fast-relaxed-math(?![A-Za-z0-9_=-])")),
    ("-cl-unsafe-math-optimizations", re.compile(r"(?<![A-Za-z0-9_=-])-cl-unsafe-math-optimizations(?![A-Za-z0-9_=-])")),
    ("-ffast-math", re.compile(r"(?<![A-Za-z0-9_=-])-ffast-math(?![A-Za-z0-9_=-])")),
    ("-Ofast", re.compile(r"(?<![A-Za-z0-9_=-])-Ofast(?![A-Za-z0-9_=-])")),
    ("--use_fast_math / -use_fast_math", re.compile(r"(?<![A-Za-z0-9_=-])--?use_fast_math(?![A-Za-z0-9_=-])")),
    ("-ftz=true / --ftz=true", re.compile(r"(?<![A-Za-z0-9_=-])--?ftz(?:=|\s+)true(?![A-Za-z0-9_=-])", re.IGNORECASE)),
    (
        "-fdenormal-fp-math=preserve-sign/positive-zero",
        re.compile(r"(?<![A-Za-z0-9_=-])-fdenormal-fp-math(?:-f32)?=(?:preserve-sign|positive-zero)(?![A-Za-z0-9_=-])"),
    ),
    (
        "#pragma OPENCL/STDC FP_CONTRACT ON",
        re.compile(r"#\s*pragma\s+(?:OPENCL|STDC)\s+FP_CONTRACT\s+ON\b"),
    ),
    (
        "Metal fastMathEnabled / mathMode=.fast",
        re.compile(r"\bfastMathEnabled\s*=\s*(?:YES|true)\b|\bmathMode\s*=\s*\.fast\b|\bMTLMathModeFast\b"),
    ),
)

DENORMS_ZERO_RE = re.compile(
    r"(?<![A-Za-z0-9_=-])-cl-denorms-are-zero(?![A-Za-z0-9_=-])|DenormFlushToZero",
)

DTYPE_TAG_ALIASES: dict[str, str] = {
    "fp32": "f32",
    "f32": "f32",
    "fp16": "f16",
    "f16": "f16",
    "bf16": "bf16",
    "tf32": "tf32",
    "fp8_e4m3fn": "fp8_e4m3fn",
    "e4m3fn": "fp8_e4m3fn",
    "ocp_e4m3fn": "fp8_e4m3fn",
    "float8_e4m3fn": "fp8_e4m3fn",
    "fp8_e4m3fnuz": "fp8_e4m3fnuz",
    "e4m3fnuz": "fp8_e4m3fnuz",
    "float8_e4m3fnuz": "fp8_e4m3fnuz",
    "fp8_e5m2": "fp8_e5m2",
    "e5m2": "fp8_e5m2",
    "float8_e5m2": "fp8_e5m2",
    "ue8m0": "ue8m0",
    "e8m0": "ue8m0",
    "mxfp4": "mxfp4",
    "ocp_mxfp4": "mxfp4",
    "nvfp4": "nvfp4",
}

AMBIGUOUS_DTYPE_TAGS = {
    "fp8",
    "float8",
    "e4m3",
    "mxfp8",
    "ocp_mxfp8",
    "fp4",
    "float4",
    "e2m1",
}

DTYPE_FIELD_KEYS = (
    "dtype",
    "weightDtypeTag",
    "weight_dtype",
    "activation_dtype",
    "src_dtype",
    "dst_dtype",
    "kernel_dtype",
    "expected_dtype",
    "expectedWeightDtypeTag",
    "producer_dtype",
    "consumer_dtype",
    "tensor_dtype",
    "quant",
    "format",
)

DTYPE_PAIR_CHECKS: tuple[tuple[str, str], ...] = (
    ("weight_dtype", "kernel_dtype"),
    ("weight_dtype", "expected_dtype"),
    ("src_dtype", "dst_dtype"),
    ("producer_dtype", "consumer_dtype"),
    ("tensor_dtype", "expected_dtype"),
    ("dtype", "expected_dtype"),
    ("dtype", "kernel_dtype"),
    ("weightDtypeTag", "expectedWeightDtypeTag"),
    ("weightDtypeTag", "kernel_dtype"),
)

FP8_FP4_NAME_HINT_RE = re.compile(r"(fp8|e4m3|e5m2|mxfp8|fp4|e2m1|mxfp4|nvfp4)", re.IGNORECASE)
OCP_ONLY_BACKENDS = {"bmg_g21", "bmg_g31", "xe2", "gfx1200", "rdna4", "sm_120", "sm_75", "metal"}
FNUZ_BACKENDS = {"cdna3", "gfx942"}

FLAG_LIST_KEYS = (
    "compile_options",
    "build_flags",
    "flags",
    "cflags",
    "cxxflags",
    "nvcc_flags",
    "hipcc_flags",
    "metal_flags",
)

SOURCE_EXTS = {".h", ".hpp", ".c", ".cpp", ".cc", ".cl", ".cu", ".hip", ".metal", ".msl", ".sycl"}
BUILD_EXTS = {".cmake", ".mk", ".ninja", ".sh", ".ps1"}
BUILD_NAMES = {"cmakelists.txt", "makefile", "makefile.ikc", "build.ninja"}

BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
C_GRF256_RE = re.compile(r"grf_size\s*<\s*256\s*>|grf_count\s*==\s*256|-ze-opt-large-register-file")
C_REQD_WG_RE = re.compile(r"reqd_work_group_size\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)")
C_WG_ATTR_RE = re.compile(r"\bwg_size\s*(?:=|:)\s*(\d+)\b")
SPV_TEXT_CAP_F64_RE = re.compile(r"\bOpCapability\s+Float64\b")
SPV_TEXT_TYPE_F64_RE = re.compile(r"\bOpTypeFloat\s+(?:%\S+\s+)?64\b")


@dataclass(frozen=True)
class GateFinding:
    rule_id: str
    message: str
    file_path: Path
    line: int = 1
    level: str = "error"
    source_rule_id: str | None = None


def _normalize_uri(path: Path, repo_root: Path | None = None) -> str:
    if repo_root is not None:
        try:
            return path.resolve().relative_to(repo_root.resolve()).as_posix()
        except (ValueError, OSError):
            pass
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except (ValueError, OSError):
        return str(path).replace("\\", "/")


def _default_is_core_ftz_sensitive(name: str, module_name: str = "", meta: dict[str, Any] | None = None) -> bool:
    if isinstance(meta, dict) and meta.get("ftz_sensitive") is True:
        return True
    return bool(CORE_FTZ_SENSITIVE_RE.search(f"{name} {module_name}"))


def _repo_audit_candidates() -> list[Path]:
    candidates: list[Path] = []
    here = Path(__file__).resolve()
    # Skip relative filesystem discovery when executing from inside a .pyz zip bundle.
    if here.exists():
        candidates.append(here.parent / "audit_xe2_pack.py")
        if len(here.parents) >= 4:
            candidates.append(here.parents[3] / "audit_xe2_pack.py")
    return candidates


def _load_audit_module(explicit_path: Path | None = None) -> tuple[ModuleType | None, str]:
    """Load `audit_xe2_pack.py` if explicitly specified or available beside source.

    Returns `(module, mode)` where `mode` is one of:
      - `"bundle"`: external `ci_hygiene_bundle`-style API (`audit_zeinfo_json`, `Finding`, ...)
      - `"repo"`:   this repository's `tools/audit_xe2_pack.py` API (`audit_paths`, `audit_spv_bytes`, ...)
      - `"builtin"`: standalone stdlib fallback (used inside `ikc.pyz` when no file is present)
    """
    candidates: list[Path] = []
    must_exist = False
    if explicit_path is not None:
        candidates.append(explicit_path)
        must_exist = True
    env_path = os.environ.get("AUDIT_XE2_PACK_PATH")
    if env_path:
        candidates.append(Path(env_path))
        must_exist = True
    candidates.extend(_repo_audit_candidates())

    chosen: Path | None = None
    for cand in candidates:
        if cand.is_file():
            chosen = cand.resolve()
            break

    if chosen is None:
        if must_exist:
            searched = ", ".join(str(c) for c in candidates)
            raise FileNotFoundError(
                f"Unable to locate audit_xe2_pack.py (searched: {searched}). "
                "Pass --audit-xe2-pack <path> or set AUDIT_XE2_PACK_PATH."
            )
        return None, "builtin"

    spec = importlib.util.spec_from_file_location("audit_xe2_pack_ext", chosen)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create import spec for {chosen}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    if hasattr(mod, "audit_zeinfo_json") and hasattr(mod, "audit_spirv_file") and hasattr(mod, "Finding"):
        return mod, "bundle"
    if hasattr(mod, "audit_spv_bytes") and hasattr(mod, "audit_kernel_record"):
        return mod, "repo"
    raise RuntimeError(f"Unrecognized audit_xe2_pack.py API in {chosen}")


def _line_of(text: str, needle: str) -> int:
    if not text or not needle:
        return 1
    for idx, line in enumerate(text.splitlines(), start=1):
        if needle in line:
            return idx
    return 1


def _strip_c_comments_preserve_lines(text: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    no_block = BLOCK_COMMENT_RE.sub(_repl, text)
    out_lines: list[str] = []
    for line in no_block.splitlines():
        if re.match(r"^\s*#\s*pragma\b", line):
            out_lines.append(line)
            continue
        out_lines.append(line.split("//", 1)[0])
    return "\n".join(out_lines)


def _strip_hash_comments_preserve_lines(text: str) -> str:
    out_lines: list[str] = []
    for line in text.splitlines():
        lstripped = line.lstrip()
        if lstripped.startswith("#") and not re.match(r"^#\s*pragma\b", lstripped):
            out_lines.append("")
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def _scan_flags_text(
    text: str,
    file_path: Path,
    line_no: int,
    *,
    forbid_denorms_zero: bool,
    context: str,
) -> list[GateFinding]:
    findings: list[GateFinding] = []
    for label, pattern in UNCONDITIONAL_BAD_FLAG_PATTERNS:
        if pattern.search(text):
            findings.append(
                GateFinding(
                    "NUM001",
                    f"{context}: forbidden fast-math/FTZ flag ({label}) detected.",
                    file_path,
                    line_no,
                )
            )
    if forbid_denorms_zero and DENORMS_ZERO_RE.search(text):
        findings.append(
            GateFinding(
                "NUM001",
                f"{context}: forbidden -cl-denorms-are-zero / DenormFlushToZero detected.",
                file_path,
                line_no,
            )
        )
    return findings


def _normalize_flag_tokens(raw_val: Any) -> list[str] | None:
    if isinstance(raw_val, list) and all(isinstance(x, str) for x in raw_val):
        return raw_val
    if isinstance(raw_val, str):
        return raw_val.split()
    return None


def _is_core_sensitive(name: str, module_name: str, meta: dict[str, Any], audit_mod: ModuleType | None, mode: str) -> bool:
    if mode == "bundle" and audit_mod is not None and hasattr(audit_mod, "is_ftz_sensitive"):
        return bool(audit_mod.is_ftz_sensitive(name, module_name, meta))
    return _default_is_core_ftz_sensitive(name, module_name, meta)


def _is_sensitive_name(name: str, module_name: str, meta: dict[str, Any], audit_mod: ModuleType | None, mode: str) -> bool:
    if _is_core_sensitive(name, module_name, meta, audit_mod, mode):
        return True
    return bool(EXTRA_FTZ_SENSITIVE_RE.search(name))


def _canonical_dtype(raw: str) -> str | None:
    return DTYPE_TAG_ALIASES.get(raw.strip().lower())


def _check_dtype_value(field: str, raw: Any, obj_label: str, file_path: Path, line_no: int) -> tuple[str | None, list[GateFinding]]:
    if raw is None:
        return None, [GateFinding("NUM003", f"{obj_label}: '{field}' is null; explicit dialect tag required.", file_path, line_no)]
    if not isinstance(raw, str):
        return None, [
            GateFinding("NUM003", f"{obj_label}: '{field}' must be a string dialect tag, got {type(raw).__name__}.", file_path, line_no)
        ]
    val = raw.strip().lower()
    if not val:
        return None, [GateFinding("NUM003", f"{obj_label}: '{field}' is empty; explicit dialect tag required.", file_path, line_no)]
    if val in AMBIGUOUS_DTYPE_TAGS:
        return None, [
            GateFinding(
                "NUM003",
                f"{obj_label}: ambiguous '{field}={raw}' forbidden; specify fp8_e4m3fn, fp8_e4m3fnuz, fp8_e5m2, mxfp4, or nvfp4.",
                file_path,
                line_no,
            )
        ]
    canon = _canonical_dtype(val)
    if canon is None and (val.startswith("fp8") or val.startswith("fp4") or "e4m3" in val or "e2m1" in val):
        return None, [GateFinding("NUM003", f"{obj_label}: unrecognized FP8/FP4 dialect '{field}={raw}'.", file_path, line_no)]
    return canon, []


# ---------------------------------------------------------------------------
# Built-in / repo-adapted XE2001-XE2006 checks
# ---------------------------------------------------------------------------

def _map_repo_xe2_finding(raw_f: dict[str, Any], file_path: Path, simd_by_name: dict[str, Any]) -> GateFinding:
    src_rule = str(raw_f.get("rule_id") or "xe2/parse-error")
    kernel = str(raw_f.get("kernel") or "")
    msg = str(raw_f.get("message") or src_rule)
    line = raw_f.get("line") if isinstance(raw_f.get("line"), int) and raw_f["line"] > 0 else 1
    level = "warning" if raw_f.get("level") == "warning" else "error"
    if src_rule == "xe2/grf256-wg-limit":
        simd_val = simd_by_name.get(kernel)
        mapped = "XE2001" if simd_val == 16 else "NUM002"
    elif src_rule in ("xe2/spill-mem", "xe2/scratch-mem", "xe2/private-mem"):
        mapped = "XE2003"
    elif src_rule == "xe2/spv-float64":
        mapped = "XE2004"
    else:
        mapped = "XE2006"
    return GateFinding(mapped, msg, file_path, line, level=level, source_rule_id=src_rule)


def _builtin_audit_spv_bytes(data: bytes, file_path: Path) -> list[GateFinding]:
    if len(data) < 20 or len(data) % 4 != 0:
        return [GateFinding("XE2006", f"SPIR-V binary invalid length ({len(data)} bytes).", file_path, 1)]
    magic_le = struct.unpack_from("<I", data, 0)[0]
    magic_be = struct.unpack_from(">I", data, 0)[0]
    if magic_le == SPIRV_MAGIC:
        endian = "<"
    elif magic_be == SPIRV_MAGIC:
        endian = ">"
    else:
        return [GateFinding("XE2006", f"Invalid SPIR-V magic number in {file_path.name}.", file_path, 1)]
    nwords = len(data) // 4
    words = struct.unpack(f"{endian}{nwords}I", data)
    findings: list[GateFinding] = []
    idx = 5
    while idx < nwords:
        head = words[idx]
        wlen = (head >> 16) & 0xFFFF
        opcode = head & 0xFFFF
        if wlen == 0 or idx + wlen > nwords:
            findings.append(GateFinding("XE2006", f"Truncated/invalid SPIR-V instruction at word {idx}.", file_path, 1))
            break
        if opcode == OP_CAPABILITY and wlen >= 2 and words[idx + 1] == CAPABILITY_FLOAT64:
            findings.append(GateFinding("XE2004", f"Forbidden OpCapability Float64 at word {idx}.", file_path, 1))
        elif opcode == OP_TYPE_FLOAT and wlen >= 3 and words[idx + 2] == 64:
            findings.append(GateFinding("XE2004", f"Forbidden OpTypeFloat 64-bit at word {idx}.", file_path, 1))
        idx += wlen
    return findings


def _audit_spirv_text(path: Path) -> list[GateFinding]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [GateFinding("XE2006", f"Unable to read SPIR-V disassembly {path.name}: {exc}", path, 1)]
    findings: list[GateFinding] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        code = raw.split(";", 1)[0]
        if SPV_TEXT_CAP_F64_RE.search(code):
            findings.append(GateFinding("XE2004", f"{path.name}: forbidden OpCapability Float64.", path, lineno))
        if SPV_TEXT_TYPE_F64_RE.search(code):
            findings.append(GateFinding("XE2004", f"{path.name}: forbidden OpTypeFloat 64.", path, lineno))
    return findings


def _audit_spirv_any(path: Path, audit_mod: ModuleType | None, mode: str, *, ban_float64: bool) -> list[GateFinding]:
    if not ban_float64:
        return []
    if path.suffix.lower() != ".spv":
        if mode == "bundle" and audit_mod is not None:
            return [_wrap_bundle_finding(f) for f in audit_mod.audit_spirv_file(path, ban_float64=ban_float64)]
        return _audit_spirv_text(path)
    if mode == "bundle" and audit_mod is not None:
        return [_wrap_bundle_finding(f) for f in audit_mod.audit_spirv_file(path, ban_float64=ban_float64)]
    if mode == "repo" and audit_mod is not None:
        return [_map_repo_xe2_finding(f, path, {}) for f in audit_mod.audit_spv_file(path)]
    try:
        data = path.read_bytes()
    except OSError as exc:
        return [GateFinding("XE2006", f"Unable to read SPIR-V binary {path.name}: {exc}", path, 1)]
    return _builtin_audit_spv_bytes(data, path)


def _wrap_bundle_finding(f: Any) -> GateFinding:
    return GateFinding(str(f.rule_id), str(f.message), Path(f.file_path), max(1, int(f.line)))


def _audit_zeinfo_builtin_or_repo(
    zf: Path,
    *,
    audit_mod: ModuleType | None,
    mode: str,
    enforce_zero_spill: bool,
    require_ftz_default: bool,
) -> tuple[list[GateFinding], int]:
    try:
        raw_text = zf.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [GateFinding("XE2006", f"Unable to read {zf.name}: {exc}", zf, 1)], 0
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return [GateFinding("XE2006", f"Invalid JSON in {zf.name}: {exc.msg}", zf, max(1, exc.lineno))], 0
    if not isinstance(data, dict):
        return [GateFinding("XE2006", f"Top-level JSON in {zf.name} must be an object.", zf, 1)], 0

    kernels = data.get("kernels")
    if not isinstance(kernels, list):
        return [GateFinding("XE2006", f"{zf.name}: 'kernels' must be a list.", zf, 1)], 0

    module_name = str(data.get("module") or zf.stem)
    module_opts = _normalize_flag_tokens(data.get("compile_options")) or []
    module_policy = data.get("ftz_policy")
    findings: list[GateFinding] = []
    simd_by_name: dict[str, Any] = {}

    for idx, k in enumerate(kernels):
        if not isinstance(k, dict):
            findings.append(GateFinding("XE2006", f"{zf.name}: kernels[{idx}] must be an object.", zf, 1))
            continue
        kname = str(k.get("name") or f"kernel[{idx}]")
        line_no = _line_of(raw_text, f'"{kname}"')
        simd_val = k.get("simd_size")
        simd_by_name[kname] = simd_val
        grf_val = k.get("grf_count")
        wg_val = k.get("wg_size")

        if mode == "repo" and audit_mod is not None:
            raw_list = audit_mod.audit_kernel_record(k, uri=str(zf), default_name=kname)
            for rf in raw_list:
                rid = str(rf.get("rule_id") or "")
                if not enforce_zero_spill and rid in ("xe2/spill-mem", "xe2/scratch-mem", "xe2/private-mem"):
                    continue
                findings.append(_map_repo_xe2_finding(rf, zf, simd_by_name))
        else:
            if isinstance(grf_val, int) and not isinstance(grf_val, bool):
                if grf_val <= 0 or grf_val > 256:
                    findings.append(GateFinding("XE2006", f"{zf.name}:{kname}: invalid grf_count={grf_val} (expected 1..256).", zf, line_no))
                elif grf_val == 256 and simd_val == 16 and isinstance(wg_val, int) and not isinstance(wg_val, bool) and wg_val > 512:
                    findings.append(GateFinding("XE2001", f"{zf.name}:{kname}: grf_count=256, simd_size=16, wg_size={wg_val} > 512.", zf, line_no))
            if enforce_zero_spill:
                for key in ("spill_mem_used", "spill_mem_size", "spill_size", "spill_bytes", "scratch_size", "private_mem_size"):
                    val = k.get(key)
                    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                        findings.append(GateFinding("XE2003", f"{zf.name}:{kname}: non-zero {key}={val}.", zf, line_no))
                ptmb = k.get("per_thread_memory_buffers")
                if isinstance(ptmb, list):
                    for buf in ptmb:
                        if isinstance(buf, dict) and str(buf.get("type") or "").strip().lower() in ("scratch", "private"):
                            sz = buf.get("size")
                            if isinstance(sz, int) and not isinstance(sz, bool) and sz > 0:
                                findings.append(GateFinding("XE2003", f"{zf.name}:{kname}: non-zero {buf.get('type')} buffer size={sz}.", zf, line_no))

        # XE2002: grf_count == 128 && simd_size == 16 && wg_size > 1024.
        if (
            isinstance(grf_val, int) and not isinstance(grf_val, bool) and grf_val == 128
            and simd_val == 16
            and isinstance(wg_val, int) and not isinstance(wg_val, bool) and wg_val > 1024
        ):
            findings.append(GateFinding("XE2002", f"{zf.name}:{kname}: grf_count=128, simd_size=16, wg_size={wg_val} > 1024.", zf, line_no))

        # XE2005: FTZ-sensitive kernel with -cl-denorms-are-zero / DenormFlushToZero.
        kopts = _normalize_flag_tokens(k.get("compile_options"))
        eff_opts = kopts if kopts is not None else module_opts
        policy = k.get("ftz_policy", module_policy)
        is_core_sens = _default_is_core_ftz_sensitive(kname, module_name, k)
        has_daz = any(opt == "-cl-denorms-are-zero" or "DenormFlushToZero" in opt for opt in eff_opts)
        if has_daz and (policy == "forbid" or (policy is None and is_core_sens)):
            findings.append(
                GateFinding(
                    "XE2005",
                    f"{zf.name}:{kname}: FTZ-sensitive kernel must not enable -cl-denorms-are-zero / DenormFlushToZero.",
                    zf,
                    _line_of(raw_text, "compile_options") if "compile_options" in raw_text else line_no,
                )
            )
        if require_ftz_default and policy is None and not is_core_sens and not has_daz:
            findings.append(
                GateFinding(
                    "XE2005",
                    f"{zf.name}:{kname}: --require-ftz active but -cl-denorms-are-zero missing.",
                    zf,
                    line_no,
                )
            )

    return findings, len(kernels)


def _audit_manifest_builtin(mf: Path, base_dir: Path) -> tuple[list[GateFinding], int]:
    try:
        raw_text = mf.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [GateFinding("XE2006", f"Unable to read manifest {mf.name}: {exc}", mf, 1)], 0
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return [GateFinding("XE2006", f"Invalid JSON in manifest {mf.name}: {exc.msg}", mf, max(1, exc.lineno))], 0
    if not isinstance(data, dict):
        return [GateFinding("XE2006", f"Manifest {mf.name} top-level JSON must be an object.", mf, 1)], 0
    files = data.get("files")
    if not isinstance(files, list):
        return [], 0
    findings: list[GateFinding] = []
    count = 0
    for idx, entry in enumerate(files):
        if not isinstance(entry, dict):
            continue
        rel = entry.get("path")
        expected = entry.get("sha256")
        if not isinstance(rel, str) or not rel:
            findings.append(GateFinding("XE2006", f"{mf.name}: files[{idx}] missing path.", mf, 1))
            continue
        target = (base_dir / rel).resolve()
        try:
            target.relative_to(base_dir.resolve())
        except ValueError:
            findings.append(GateFinding("XE2006", f"{mf.name}: path escapes base_dir: {rel}", mf, 1))
            continue
        count += 1
        if not target.is_file():
            findings.append(GateFinding("XE2006", f"{mf.name}: missing referenced file '{rel}'.", mf, 1))
            continue
        if isinstance(expected, str) and expected:
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            if actual.lower() != expected.lower():
                findings.append(
                    GateFinding("XE2006", f"{mf.name}: SHA-256 mismatch for '{rel}' (expected {expected}, got {actual}).", mf, 1)
                )
    return findings, count


# ---------------------------------------------------------------------------
# NUM001-NUM006 checks
# ---------------------------------------------------------------------------

def _audit_object_numerics(
    obj: dict[str, Any],
    *,
    obj_label: str,
    file_path: Path,
    raw_text: str,
    device_hint: str | None,
    module_opts: list[str],
    module_ftz_policy: Any,
    module_name: str,
    audit_mod: ModuleType | None,
    mode: str,
    forbid_all_denorms_zero: bool,
    xe2_audit_ran_on_file: bool,
) -> list[GateFinding]:
    findings: list[GateFinding] = []
    line_no = _line_of(raw_text, f'"{obj.get("name", "")}"') if obj.get("name") else 1

    # --- 1. Build / compile flags (NUM001) ---
    merged_flags = list(module_opts)
    for fkey in FLAG_LIST_KEYS:
        if fkey in obj and obj[fkey] is not None:
            toks = _normalize_flag_tokens(obj[fkey])
            if toks is None:
                findings.append(
                    GateFinding("NUM006", f"{obj_label}: '{fkey}' must be a string or string list.", file_path, _line_of(raw_text, f'"{fkey}"'))
                )
            elif fkey == "compile_options":
                merged_flags = toks
            else:
                merged_flags.extend(toks)

    joined_flags = " ".join(merged_flags)
    policy = obj.get("ftz_policy", module_ftz_policy)
    name_for_sens = str(obj.get("name", obj.get("module", file_path.stem)))
    core_sensitive = _is_core_sensitive(name_for_sens, module_name, obj, audit_mod, mode)
    sensitive = core_sensitive or bool(EXTRA_FTZ_SENSITIVE_RE.search(name_for_sens))

    allow_explicit_ftz = (not forbid_all_denorms_zero) and (policy == "require") and (not sensitive)
    denorms_forbidden = not allow_explicit_ftz
    already_caught_xe2005 = (
        xe2_audit_ran_on_file
        and (not forbid_all_denorms_zero)
        and core_sensitive
        and (policy == "forbid" or policy is None)
        and any(opt == "-cl-denorms-are-zero" or "DenormFlushToZero" in opt for opt in merged_flags)
        and all(k not in obj for k in FLAG_LIST_KEYS if k != "compile_options")
    )
    findings.extend(
        _scan_flags_text(
            joined_flags,
            file_path,
            _line_of(raw_text, "compile_options") if "compile_options" in raw_text else line_no,
            forbid_denorms_zero=denorms_forbidden and (not already_caught_xe2005),
            context=obj_label,
        )
    )

    # --- 2. Extended grf==256 && wg_size>512 check (NUM002) ---
    grf_val = obj.get("grf_count")
    if grf_val is None and "-ze-opt-large-register-file" in merged_flags:
        grf_val = 256
    simd_val = obj.get("simd_size")
    wg_val = obj.get("wg_size")
    if isinstance(grf_val, int) and not isinstance(grf_val, bool) and isinstance(wg_val, int) and not isinstance(wg_val, bool):
        is_already_caught = xe2_audit_ran_on_file and (simd_val == 16 or mode == "repo")
        if grf_val == 256 and wg_val > 512 and not is_already_caught:
            if simd_val in (None, 0, 16, 32):
                findings.append(
                    GateFinding(
                        "NUM002",
                        f"{obj_label}: grf_count=256 (simd_size={simd_val!r}) with wg_size={wg_val} > 512 risks 0x78000013 crash.",
                        file_path,
                        _line_of(raw_text, '"wg_size"') if '"wg_size"' in raw_text else line_no,
                    )
                )

    # --- 3. Explicit FP8 / FP4 tags (NUM003) ---
    parsed_tags: dict[str, str] = {}
    has_any_dtype_key = False
    for key in DTYPE_FIELD_KEYS:
        if key in obj:
            has_any_dtype_key = True
            canon, errs = _check_dtype_value(key, obj[key], obj_label, file_path, _line_of(raw_text, f'"{key}"'))
            findings.extend(errs)
            if canon is not None:
                parsed_tags[key] = canon

    if "scale_dtype" in obj:
        canon_s, errs = _check_dtype_value("scale_dtype", obj["scale_dtype"], obj_label, file_path, _line_of(raw_text, '"scale_dtype"'))
        findings.extend(errs)
        if canon_s is not None:
            parsed_tags["scale_dtype"] = canon_s

    if "fp8_fmt" in obj and obj["fp8_fmt"] in (0, None, ""):
        findings.append(GateFinding("NUM003", f"{obj_label}: 'fp8_fmt' is unset/0; specify E4M3FN, E4M3FNUZ, or E5M2.", file_path, _line_of(raw_text, '"fp8_fmt"')))
    if "mx_fmt" in obj and obj["mx_fmt"] in (0, None, ""):
        findings.append(GateFinding("NUM003", f"{obj_label}: 'mx_fmt' is unset/0; specify MXFP4_GS32_E8M0 or NVFP4_GS16_E4M3.", file_path, _line_of(raw_text, '"mx_fmt"')))

    if not has_any_dtype_key and "fp8_fmt" not in obj and "mx_fmt" not in obj:
        hint_text = " ".join(str(obj.get(k, "")) for k in ("name", "op", "module"))
        if FP8_FP4_NAME_HINT_RE.search(hint_text) and ("block_size" in obj or "scale_dtype" in obj or "tensors" not in obj):
            if "name" in obj or "op" in obj:
                findings.append(
                    GateFinding(
                        "NUM003",
                        f"{obj_label}: name/op references FP8/FP4 ({hint_text.strip()}) without an explicit dialect tag.",
                        file_path,
                        line_no,
                    )
                )

    # --- 4. Fail-closed dialect / scale / block / backend mismatches (NUM004) ---
    for left_k, right_k in DTYPE_PAIR_CHECKS:
        if left_k in parsed_tags and right_k in parsed_tags and parsed_tags[left_k] != parsed_tags[right_k]:
            findings.append(
                GateFinding(
                    "NUM004",
                    f"{obj_label}: dialect mismatch {left_k}='{parsed_tags[left_k]}' != {right_k}='{parsed_tags[right_k]}'.",
                    file_path,
                    _line_of(raw_text, f'"{right_k}"'),
                )
            )

    primary_dt = (
        parsed_tags.get("dtype")
        or parsed_tags.get("weightDtypeTag")
        or parsed_tags.get("weight_dtype")
        or parsed_tags.get("tensor_dtype")
    )
    if primary_dt == "mxfp4":
        if "scale_dtype" in parsed_tags and parsed_tags["scale_dtype"] != "ue8m0":
            findings.append(GateFinding("NUM004", f"{obj_label}: mxfp4 requires scale_dtype='ue8m0', got '{parsed_tags['scale_dtype']}'.", file_path, _line_of(raw_text, '"scale_dtype"')))
        if "block_size" in obj and obj["block_size"] != 32:
            findings.append(GateFinding("NUM004", f"{obj_label}: mxfp4 requires block_size=32, got {obj['block_size']!r}.", file_path, _line_of(raw_text, '"block_size"')))
        if obj.get("has_global_scale") is True:
            findings.append(GateFinding("NUM004", f"{obj_label}: mxfp4 must not set has_global_scale=true.", file_path, _line_of(raw_text, '"has_global_scale"')))
    elif primary_dt == "nvfp4":
        if "scale_dtype" in parsed_tags and parsed_tags["scale_dtype"] != "fp8_e4m3fn":
            findings.append(GateFinding("NUM004", f"{obj_label}: nvfp4 requires scale_dtype='fp8_e4m3fn', got '{parsed_tags['scale_dtype']}'.", file_path, _line_of(raw_text, '"scale_dtype"')))
        if "block_size" in obj and obj["block_size"] != 16:
            findings.append(GateFinding("NUM004", f"{obj_label}: nvfp4 requires block_size=16, got {obj['block_size']!r}.", file_path, _line_of(raw_text, '"block_size"')))
        if obj.get("has_global_scale") is False:
            findings.append(GateFinding("NUM004", f"{obj_label}: nvfp4 requires has_global_scale=true.", file_path, _line_of(raw_text, '"has_global_scale"')))

    backend = str(obj.get("device") or obj.get("backend") or obj.get("target") or device_hint or "").strip().lower()
    allow_emulation = bool(obj.get("allow_emulation", False))
    if backend and not allow_emulation:
        for dt_val in set(parsed_tags.values()):
            if backend in OCP_ONLY_BACKENDS and dt_val == "fp8_e4m3fnuz":
                findings.append(GateFinding("NUM004", f"{obj_label}: backend '{backend}' cannot accept CDNA3 dialect 'fp8_e4m3fnuz' without emulation.", file_path, line_no))
            elif backend in FNUZ_BACKENDS and dt_val in {"fp8_e4m3fn", "nvfp4"}:
                findings.append(GateFinding("NUM004", f"{obj_label}: backend '{backend}' cannot accept '{dt_val}' (CDNA3 uses fp8_e4m3fnuz).", file_path, line_no))

    # --- 5. TF32 low-13-bit NaN & sensitive accumulator precision (NUM005) ---
    if any(v == "tf32" for v in parsed_tags.values()):
        if obj.get("require_nan_preservation") is True or obj.get("preserve_nan_payload") is True:
            findings.append(GateFinding("NUM005", f"{obj_label}: TF32-RZ truncates low 13 bits and mutates low-13-bit NaN payloads into +/-Inf.", file_path, line_no))
    accum_dt = str(obj.get("accum_dtype") or obj.get("state_dtype") or "").strip().lower()
    if sensitive and accum_dt in {"fp16", "f16", "half", "bf16"}:
        findings.append(GateFinding("NUM005", f"{obj_label}: FTZ-sensitive op uses unsafe accum/state dtype '{accum_dt}' (must be fp32/fp64).", file_path, _line_of(raw_text, accum_dt)))

    return findings


def audit_json_numerics(
    json_path: Path,
    *,
    audit_mod: ModuleType | None,
    mode: str,
    forbid_all_denorms_zero: bool,
    xe2_audit_ran_on_file: bool,
) -> list[GateFinding]:
    try:
        raw_text = json_path.read_text(encoding="utf-8")
    except OSError as exc:
        return [GateFinding("NUM006", f"Unable to read {json_path.name}: {exc}", json_path, 1)]
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        if xe2_audit_ran_on_file or json_path.name.lower() == "manifest.json":
            return []
        return [GateFinding("NUM006", f"Invalid JSON in {json_path.name}: {exc.msg}", json_path, max(1, exc.lineno))]

    if not isinstance(data, dict):
        return [GateFinding("NUM006", f"Top-level JSON in {json_path.name} must be an object.", json_path, 1)]

    findings: list[GateFinding] = []
    device_hint = data.get("device") or data.get("backend") or data.get("target")
    device_str = str(device_hint) if isinstance(device_hint, str) else None
    module_name = str(data.get("module") or json_path.stem)
    module_opts: list[str] = []
    for fkey in FLAG_LIST_KEYS:
        toks = _normalize_flag_tokens(data.get(fkey))
        if toks is not None:
            module_opts.extend(toks)
    module_ftz_policy = data.get("ftz_policy")

    findings.extend(
        _audit_object_numerics(
            data,
            obj_label=json_path.name,
            file_path=json_path,
            raw_text=raw_text,
            device_hint=device_str,
            module_opts=module_opts,
            module_ftz_policy=module_ftz_policy,
            module_name=module_name,
            audit_mod=audit_mod,
            mode=mode,
            forbid_all_denorms_zero=forbid_all_denorms_zero,
            xe2_audit_ran_on_file=xe2_audit_ran_on_file,
        )
    )

    for section in ("kernels", "tensors", "models", "activeModels", "layers", "entries"):
        items = data.get(section)
        if not isinstance(items, list):
            continue
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            item_name = item.get("name") or item.get("id") or f"{section}[{idx}]"
            findings.extend(
                _audit_object_numerics(
                    item,
                    obj_label=f"{json_path.name}:{item_name}",
                    file_path=json_path,
                    raw_text=raw_text,
                    device_hint=device_str,
                    module_opts=module_opts,
                    module_ftz_policy=module_ftz_policy,
                    module_name=module_name,
                    audit_mod=audit_mod,
                    mode=mode,
                    forbid_all_denorms_zero=forbid_all_denorms_zero,
                    xe2_audit_ran_on_file=xe2_audit_ran_on_file,
                )
            )
    return findings


def audit_source_or_build_file(path: Path) -> list[GateFinding]:
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [GateFinding("NUM006", f"Unable to read {path.name}: {exc}", path, 1)]

    is_build = path.name.lower() in BUILD_NAMES or path.suffix.lower() in BUILD_EXTS
    clean_text = _strip_hash_comments_preserve_lines(raw_text) if is_build else _strip_c_comments_preserve_lines(raw_text)

    findings: list[GateFinding] = []
    for lineno, line in enumerate(clean_text.splitlines(), start=1):
        findings.extend(_scan_flags_text(line, path, lineno, forbid_denorms_zero=True, context=path.name))

    if not is_build and C_GRF256_RE.search(clean_text):
        for match in C_REQD_WG_RE.finditer(clean_text):
            x, y, z = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
            if x * y * z > 512:
                lineno = clean_text.count("\n", 0, match.start()) + 1
                findings.append(
                    GateFinding("NUM002", f"{path.name}: grf_size<256>/large-register-file with reqd_work_group_size({x},{y},{z})={x * y * z} > 512.", path, lineno)
                )
        for match in C_WG_ATTR_RE.finditer(clean_text):
            wg = int(match.group(1))
            if wg > 512:
                lineno = clean_text.count("\n", 0, match.start()) + 1
                findings.append(
                    GateFinding("NUM002", f"{path.name}: grf_size<256>/large-register-file with wg_size={wg} > 512.", path, lineno)
                )
    return findings


def is_zeinfo_candidate(path: Path) -> bool:
    name_lower = path.name.lower()
    if name_lower.endswith(".ze_info.json"):
        return True
    if not name_lower.endswith(".json") or name_lower == "manifest.json" or name_lower.endswith(".sarif.json"):
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and "device" in data and "kernels" in data


def discover_targets(scan_dirs: list[Path]) -> tuple[list[Path], list[Path], list[Path], list[Path], list[Path]]:
    zeinfo_files: list[Path] = []
    other_json_files: list[Path] = []
    spv_files: list[Path] = []
    manifests: list[Path] = []
    src_build_files: list[Path] = []

    for root in scan_dirs:
        if not root.exists():
            continue
        items = [root] if root.is_file() else sorted(root.rglob("*"))
        for p in items:
            if not p.is_file():
                continue
            name_lower = p.name.lower()
            suffix_lower = p.suffix.lower()
            if name_lower == "manifest.json":
                manifests.append(p)
            elif name_lower.endswith((".sarif.json", ".sarif")):
                continue
            elif suffix_lower == ".json":
                if is_zeinfo_candidate(p):
                    zeinfo_files.append(p)
                else:
                    other_json_files.append(p)
            elif name_lower.endswith((".spv", ".spvdis", ".spvasm", ".spv.txt")):
                spv_files.append(p)
            elif name_lower in BUILD_NAMES or suffix_lower in BUILD_EXTS or suffix_lower in SOURCE_EXTS:
                src_build_files.append(p)

    return zeinfo_files, other_json_files, spv_files, manifests, src_build_files


def build_combined_sarif(
    findings: list[GateFinding],
    repo_root: Path | None,
    audit_mod: ModuleType | None = None,
    mode: str = "builtin",
) -> dict[str, Any]:
    merged_rules: dict[str, dict[str, str]] = {}
    if mode == "bundle" and audit_mod is not None and isinstance(getattr(audit_mod, "RULES", None), dict):
        merged_rules.update(audit_mod.RULES)
    else:
        merged_rules.update(XE2_RULES)
    merged_rules.update(NUM_RULES)

    rules_list = [
        {
            "id": rule_id,
            "name": meta["name"],
            "shortDescription": {"text": meta["shortDescription"]},
            "helpUri": meta.get("helpUri", SPEC_HELP_URI),
            "defaultConfiguration": {"level": "error"},
        }
        for rule_id, meta in merged_rules.items()
    ]

    results = []
    for f in findings:
        if mode == "bundle" and audit_mod is not None and hasattr(audit_mod, "normalize_uri"):
            uri = audit_mod.normalize_uri(f.file_path, repo_root)
        else:
            uri = _normalize_uri(f.file_path, repo_root)
        item: dict[str, Any] = {
            "ruleId": f.rule_id,
            "level": f.level,
            "message": {"text": f.message},
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": {"uri": uri},
                        "region": {"startLine": max(1, f.line)},
                    }
                }
            ],
        }
        if f.source_rule_id:
            item["properties"] = {"sourceRuleId": f.source_rule_id}
        results.append(item)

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


def run_audit(
    scan_dirs: list[Path],
    *,
    manifests: list[Path] = (),
    repo_root: Path | None = None,
    audit_xe2_pack: Path | None = None,
    forbid_all_denorms_are_zero: bool = False,
    ban_float64_spirv: bool = True,
    enforce_zero_spill: bool = True,
    require_ftz: bool = False,
    allow_empty: bool = False,
) -> tuple[int, dict[str, Any], dict[str, Any]]:
    audit_mod, mode = _load_audit_module(audit_xe2_pack)

    zeinfo_files, other_json_files, spv_files, discovered_manifests, src_build_files = discover_targets(scan_dirs)
    all_manifests = list(dict.fromkeys([*discovered_manifests, *manifests]))

    all_findings: list[GateFinding] = []
    audited_kernels = 0
    audited_manifest_entries = 0

    for zf in zeinfo_files:
        if mode == "bundle" and audit_mod is not None:
            f_list, k_count = audit_mod.audit_zeinfo_json(
                zf,
                enforce_grf256_wg512=True,
                enforce_zero_spill=enforce_zero_spill,
                require_ftz_default=require_ftz,
            )
            all_findings.extend(_wrap_bundle_finding(f) for f in f_list)
        else:
            f_list, k_count = _audit_zeinfo_builtin_or_repo(
                zf,
                audit_mod=audit_mod,
                mode=mode,
                enforce_zero_spill=enforce_zero_spill,
                require_ftz_default=require_ftz,
            )
            all_findings.extend(f_list)
        audited_kernels += k_count
        all_findings.extend(
            audit_json_numerics(
                zf,
                audit_mod=audit_mod,
                mode=mode,
                forbid_all_denorms_zero=forbid_all_denorms_are_zero,
                xe2_audit_ran_on_file=True,
            )
        )

    for jf in other_json_files:
        all_findings.extend(
            audit_json_numerics(
                jf,
                audit_mod=audit_mod,
                mode=mode,
                forbid_all_denorms_zero=forbid_all_denorms_are_zero,
                xe2_audit_ran_on_file=False,
            )
        )

    for sf in spv_files:
        all_findings.extend(_audit_spirv_any(sf, audit_mod, mode, ban_float64=ban_float64_spirv))

    for mf in all_manifests:
        base_dir = repo_root if repo_root is not None else mf.parent
        if mode == "bundle" and audit_mod is not None:
            f_list, m_count = audit_mod.audit_manifest(mf, base_dir)
            all_findings.extend(_wrap_bundle_finding(f) for f in f_list)
        else:
            f_list, m_count = _audit_manifest_builtin(mf, base_dir)
            all_findings.extend(f_list)
        audited_manifest_entries += m_count
        all_findings.extend(
            audit_json_numerics(
                mf,
                audit_mod=audit_mod,
                mode=mode,
                forbid_all_denorms_zero=forbid_all_denorms_are_zero,
                xe2_audit_ran_on_file=False,
            )
        )

    for sb in src_build_files:
        all_findings.extend(audit_source_or_build_file(sb))

    total_targets = len(zeinfo_files) + len(other_json_files) + len(spv_files) + len(all_manifests) + len(src_build_files)
    if total_targets == 0 and not allow_empty:
        all_findings.append(
            GateFinding(
                "NUM006",
                "No auditable manifests, .ze_info.json, .spv, build files, or source headers found.",
                (scan_dirs[0] if scan_dirs else Path(".")),
                1,
            )
        )

    sarif_doc = build_combined_sarif(all_findings, repo_root, audit_mod=audit_mod, mode=mode)
    ok = not all_findings
    report: dict[str, Any] = {
        "tool": TOOL_NAME,
        "version": TOOL_VERSION,
        "ok": ok,
        "status": "pass" if ok else "fail",
        "audit_backend": mode,
        "counts": {
            "zeinfo": len(zeinfo_files),
            "kernels": audited_kernels,
            "json": len(other_json_files),
            "spirv": len(spv_files),
            "manifests": len(all_manifests),
            "manifest_entries": audited_manifest_entries,
            "src_build": len(src_build_files),
            "findings": len(all_findings),
        },
        "findings": [
            {
                "rule_id": f.rule_id,
                "level": f.level,
                "message": f.message,
                "file": _normalize_uri(f.file_path, repo_root),
                "line": max(1, f.line),
                **({"source_rule_id": f.source_rule_id} if f.source_rule_id else {}),
            }
            for f in all_findings
        ],
    }
    return (0 if ok else 1), report, sarif_doc


def format_human(report: dict[str, Any]) -> str:
    c = report["counts"]
    if report["ok"]:
        return (
            f"[OK] {TOOL_NAME} passed: zeinfo={c['zeinfo']} kernels={c['kernels']} "
            f"json={c['json']} spirv={c['spirv']} manifests={c['manifests']} "
            f"manifest_entries={c['manifest_entries']} src_build={c['src_build']} findings=0"
        )
    return "\n".join(
        f"[FAIL] {f['rule_id']} {f['file']}:{f['line']} - {f['message']}"
        for f in report["findings"]
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("paths", nargs="*", type=Path, help="Optional files or directories to audit.")
    parser.add_argument("--dir", "--artifacts-dir", dest="scan_dirs", type=Path, action="append", default=[])
    parser.add_argument("--mock-fixtures", dest="scan_dirs", type=Path, action="append")
    parser.add_argument("--manifest", type=Path, action="append", default=[])
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--audit-xe2-pack", type=Path, default=None, help="Path to audit_xe2_pack.py.")
    parser.add_argument("--sarif", metavar="FILE_OR_DASH", default=None, help="Write combined SARIF v2.1.0 report or '-' for stdout.")
    parser.add_argument("--badge", metavar="FILE_OR_DASH", default=None, help="Write status badge JSON or SVG to file or '-' for stdout.")
    parser.add_argument("--badge-format", choices=("json", "svg"), default=None, help="Override badge format.")
    parser.add_argument("--json", action="store_true", default=False, help="Print structured JSON report.")
    parser.add_argument("--forbid-all-denorms-are-zero", action="store_true", default=False)
    parser.add_argument("--no-ban-float64-spirv", dest="ban_float64_spirv", action="store_false", default=True)
    parser.add_argument("--no-enforce-zero-spill", dest="enforce_zero_spill", action="store_false", default=True)
    parser.add_argument("--require-ftz", action="store_true", default=False)
    parser.add_argument("--allow-empty", action="store_true", default=False)


def cmd_audit_pack(args: argparse.Namespace) -> tuple[int, Any]:
    """Audit packs, .ze_info reports, SPIR-V, manifests, and headers (XE2001-XE2006 + NUM001-NUM006)."""
    scan_dirs = list(getattr(args, "scan_dirs", []) or []) + list(getattr(args, "paths", []) or [])
    manifests = list(getattr(args, "manifest", []) or [])
    if not scan_dirs and not manifests:
        print("[ERROR] Provide at least one path / --dir / --artifacts-dir / --mock-fixtures / --manifest.", file=sys.stderr)
        args._sarif_emitted = True
        return 2, ""
    if str(getattr(args, "sarif", None)) == "-" and str(getattr(args, "badge", None)) == "-":
        raise ValueError("cannot write both --sarif and --badge to stdout ('-')")
    try:
        code, report, sarif_doc = run_audit(
            scan_dirs,
            manifests=manifests,
            repo_root=getattr(args, "repo_root", None),
            audit_xe2_pack=getattr(args, "audit_xe2_pack", None),
            forbid_all_denorms_are_zero=bool(getattr(args, "forbid_all_denorms_are_zero", False)),
            ban_float64_spirv=bool(getattr(args, "ban_float64_spirv", True)),
            enforce_zero_spill=bool(getattr(args, "enforce_zero_spill", True)),
            require_ftz=bool(getattr(args, "require_ftz", False)),
            allow_empty=bool(getattr(args, "allow_empty", False)),
        )
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        args._sarif_emitted = True
        return 2, ""

    sarif_target = getattr(args, "sarif", None)
    if sarif_target is not None:
        sarif_text = json.dumps(sarif_doc, indent=2) + "\n"
        args._sarif_emitted = True
        if str(sarif_target) == "-":
            return code, sarif_text
        sarif_path = Path(sarif_target)
        sarif_path.parent.mkdir(parents=True, exist_ok=True)
        sarif_path.write_text(sarif_text, encoding="utf-8", newline="\n")

    if getattr(args, "json", False):
        return code, report
    text = format_human(report)
    if code != 0 and getattr(args, "badge", None) != "-":
        print(text, file=sys.stderr)
        return code, ""
    return code, text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IKC v2 numerics & FP8/FP4 fail-closed gate (XE2001-XE2006 + NUM001-NUM006).")
    add_arguments(parser)
    args = parser.parse_args(argv)
    code, result = cmd_audit_pack(args)
    if isinstance(result, str):
        if result:
            print(result, end="" if result.endswith("\n") else "\n")
    else:
        print(json.dumps(result, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
