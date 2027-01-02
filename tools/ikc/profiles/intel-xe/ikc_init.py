#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ikc_init.py — Safe offline IKC v2 kernel-pack scaffold generator.

Ported from the Backlog I2 `ikc_init.py` MIT-0 reference helper and packaged
under Apache-2.0 inside `tools/ikc/profiles/intel-xe/` so `tools/ikc/` core
stays vendor-neutral while standalone `ikc.pyz init` works offline. Generated
pack templates carry `MIT-0` license headers.

Security invariants (fail-closed):
  - Validates pack name against ^[A-Za-z][A-Za-z0-9_-]{0,63}$
  - Rejects null bytes, '..' path traversal components, and escapes outside --base-dir
  - Refuses symlink targets and symlink parents within --base-dir / output tree
  - Writes files with os.O_NOFOLLOW to block symlink overwrite races
  - Refuses overwriting non-empty output directories unless --force is passed
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

PACK_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
SUPPORTED_VENDORS = ("intel", "nvidia", "amd", "metal", "multi")
SUPPORTED_DTYPES = ("q4_k", "fp8_e4m3fn", "mxfp4")

MIT0_LICENSE = """MIT No Attribution

Copyright 2027 IKC Pack Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files (the "Software"), to deal in the Software
without restriction, including without limitation the rights to use, copy, modify,
merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _c_ident(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def _validate_pack_name(name: str) -> str:
    if not name or "\x00" in name or not PACK_NAME_RE.match(name):
        raise ValueError(
            f"Invalid pack name {name!r}: must match {PACK_NAME_RE.pattern} "
            "(ASCII letter start, alphanumeric/_/- only, no path separators or '..')."
        )
    return name


def _validate_out_dir(out_dir: Path, base_dir: Path | None, *, force: bool) -> Path:
    raw = str(out_dir)
    if not raw or "\x00" in raw:
        raise ValueError("Output path must be non-empty and contain no NUL bytes.")
    if ".." in raw.replace("\\", "/").split("/"):
        raise ValueError(f"Refusing path traversal component '..' in output path: {out_dir}")
    if out_dir.is_symlink():
        raise ValueError(f"Refusing symlink target directory: {out_dir}")

    if base_dir is not None:
        if "\x00" in str(base_dir) or ".." in str(base_dir).replace("\\", "/").split("/"):
            raise ValueError(f"Invalid --base-dir: {base_dir}")
        if base_dir.is_symlink():
            raise ValueError(f"Refusing symlink --base-dir: {base_dir}")
        base_resolved = base_dir.resolve(strict=False)
        candidate = out_dir if out_dir.is_absolute() else (base_dir / out_dir)
        try:
            rel_parts = candidate.relative_to(base_dir).parts
        except ValueError:
            rel_parts = None
        if rel_parts is not None:
            cur = base_dir
            for part in rel_parts:
                cur = cur / part
                if cur.is_symlink():
                    raise ValueError(f"Refusing symlink component inside output path: {cur}")
        out_resolved = candidate.resolve(strict=False)
        if not out_resolved.is_relative_to(base_resolved):
            raise ValueError(f"Output path {out_dir} escapes --base-dir {base_dir}.")
        target = candidate
    else:
        target = out_dir

    if target.exists():
        if not target.is_dir():
            raise ValueError(f"Output path exists and is not a directory: {target}")
        if any(target.iterdir()) and not force:
            raise ValueError(f"Output directory is non-empty: {target} (pass --force to overwrite).")
    return target


def _safe_write_file(root: Path, rel_posix: str, content: bytes) -> Path:
    parts = rel_posix.split("/")
    if not parts or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Invalid relative scaffold path: {rel_posix!r}")
    root_resolved = root.resolve(strict=False)
    cur = root
    for part in parts[:-1]:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Refusing symlink directory inside scaffold: {cur}")
        cur.mkdir(exist_ok=True)
    dest = cur / parts[-1]
    if dest.is_symlink():
        raise ValueError(f"Refusing symlink file target inside scaffold: {dest}")
    if not dest.resolve(strict=False).is_relative_to(root_resolved):
        raise ValueError(f"Scaffold file escapes output root: {dest}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(dest, flags, 0o644)
    with os.fdopen(fd, "wb") as f:
        f.write(content)
    return dest


def _build_header(name: str, dtype: str) -> str:
    ident = _c_ident(name)
    upper = ident.upper()
    dtype_enum = {
        "q4_k": "IKC_DTYPE_Q4_K",
        "fp8_e4m3fn": "IKC_DTYPE_FP8_E4M3FN",
        "mxfp4": "IKC_DTYPE_MXFP4",
    }[dtype]
    return f"""/* {ident}_ikc.h — Minimal MIT-0 IKC v2 kernel-pack header stub.
 * Pure ISO C99, zero heap allocation, fail-closed explicit dtype tags.
 * SPDX-License-Identifier: MIT-0
 */
#ifndef {upper}_IKC_H
#define {upper}_IKC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {{
#endif

#define {upper}_POISON_SENTINEL 0x7FC01234u

typedef enum {{
    {upper}_OK = 0,
    {upper}_ERR_BAD_ARG = 1,
    {upper}_ERR_BAD_DTYPE = 2,
    {upper}_ERR_XE2_GRF256_WG = 3
}} {ident}_status_t;

typedef enum {{
    IKC_DTYPE_UNSPECIFIED = 0,
    IKC_DTYPE_Q4_K = 1,
    IKC_DTYPE_FP8_E4M3FN = 2,
    IKC_DTYPE_FP8_E4M3FNUZ = 3,
    IKC_DTYPE_FP8_E5M2 = 4,
    IKC_DTYPE_MXFP4 = 5,
    IKC_DTYPE_NVFP4 = 6
}} {ident}_dtype_t;

typedef struct {{
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t block_size;
    {ident}_dtype_t weight_dtype;
    uint8_t ue8m0_split_scale_ge129; /* Required =1 for MXFP4 FP32 folded scale safety. */
    uint8_t reserved[3];
}} {ident}_desc_t;

static inline {ident}_status_t {ident}_check_xe2_launch(
    uint32_t grf_count,
    uint32_t simd_size,
    uint32_t wg_size
) {{
    if (grf_count == 256u && wg_size > 512u) {{
        return {upper}_ERR_XE2_GRF256_WG; /* Prevents zeKernelCreate 0x78000013 crash. */
    }}
    if (grf_count == 128u && simd_size == 16u && wg_size > 1024u) {{
        return {upper}_ERR_BAD_ARG;
    }}
    return {upper}_OK;
}}

static inline {ident}_dtype_t {ident}_default_dtype(void) {{
    return {dtype_enum};
}}

#ifdef __cplusplus
}}
#endif

#endif /* {upper}_IKC_H */
"""


def _build_vendor_metadata(name: str, vendor: str, dtype: str) -> dict[str, object]:
    kernel_common: dict[str, object] = {
        "name": f"{name}_gemm_ref",
        "weight_dtype": dtype,
        "accum_dtype": "fp32",
        "ftz_policy": "forbid",
        "compile_options": ["-fno-fast-math"],
    }
    if dtype == "mxfp4":
        kernel_common["scale_dtype"] = "ue8m0"
        kernel_common["block_size"] = 32
        kernel_common["ue8m0_split_scale_ge129"] = True
    elif dtype == "fp8_e4m3fn":
        kernel_common["allow_emulation"] = False

    if vendor == "intel":
        return {
            "module": name,
            "vendor": "intel",
            "device": "bmg_g31",
            "kernels": [
                {
                    **kernel_common,
                    "grf_count": 256,
                    "simd_size": 16,
                    "wg_size": 512,
                    "spill_mem_size": 0,
                    "private_mem_size": 0,
                    "scratch_size": 0,
                    "thread_buffer_bytes": 0,
                    "slm_bytes": 16384,
                }
            ],
        }
    if vendor == "nvidia":
        k = {
            **kernel_common,
            "lmem_bytes": 0,
            "spill_stores": 0,
            "spill_loads": 0,
            "smem_bytes": 16384,
        }
        if dtype == "fp8_e4m3fn":
            k["allow_emulation"] = True
        return {"module": name, "vendor": "nvidia", "device": "sm_75", "kernels": [k]}
    if vendor == "amd":
        return {
            "module": name,
            "vendor": "amd",
            "device": "gfx1200",
            "kernels": [
                {
                    **kernel_common,
                    "vgpr_spill_count": 0,
                    "sgpr_spill_count": 0,
                    "scratch_size": 0,
                    "lds_bytes": 16384,
                }
            ],
        }
    if vendor == "metal":
        return {
            "module": name,
            "vendor": "metal",
            "device": "metal",
            "kernels": [
                {
                    **kernel_common,
                    "threadgroup_spill_bytes": 0,
                    "register_spill_bytes": 0,
                    "threadgroup_bytes": 16384,
                }
            ],
        }
    raise ValueError(f"Unsupported vendor: {vendor}")


def _build_vector_test(name: str, dtype: str) -> str:
    ident = _c_ident(name)
    return f'''#!/usr/bin/env python3
"""Vector & manifest integrity test stub for {name} (SPDX-License-Identifier: MIT-0)."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

PACK_ROOT = Path(__file__).resolve().parent.parent


class Test{ident.title().replace("_", "")}Pack(unittest.TestCase):
    def test_manifest_sha256_and_explicit_dtype(self) -> None:
        manifest = json.loads((PACK_ROOT / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], "ikc.pack.v1")
        self.assertEqual(manifest["weight_dtype"], "{dtype}")
        for entry in manifest["files"]:
            target = (PACK_ROOT / entry["path"]).resolve()
            self.assertTrue(target.is_relative_to(PACK_ROOT.resolve()))
            self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), entry["sha256"])

    def test_header_contains_poison_sentinel(self) -> None:
        hdr = (PACK_ROOT / "include" / "{ident}_ikc.h").read_text(encoding="utf-8")
        self.assertIn("0x7FC01234u", hdr)


if __name__ == "__main__":
    unittest.main()
'''


def _build_ci_workflow(name: str) -> str:
    return f"""name: IKC audit-pack ({name})
on: [push, pull_request]
permissions:
  contents: read
  security-events: write
jobs:
  audit-pack:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Run vector test stub
        run: python3 -B -m unittest discover -s tests -p "test_*.py" -v
      - name: Run IKC audit-pack gate
        run: >
          python3 -I -S ikc/ikc.pyz audit-pack
          --dir .
          --repo-root .
          --sarif ikc-audit.sarif
          --badge ikc-badge.svg
          --strict
      - uses: github/codeql-action/upload-sarif@v3
        if: always()
        with:
          sarif_file: ikc-audit.sarif
"""


def _build_readme(name: str, vendor: str, dtype: str) -> str:
    ident = _c_ident(name)
    return f"""# {name} (IKC v2 Kernel Pack Skeleton)

MIT-0 offline scaffold generated by `ikc_init.py` (target: `{vendor}`, dtype: `{dtype}`).

## Quickstart (3 Steps)
1. Implement your kernel descriptor hooks in `include/{ident}_ikc.h` and real golden vectors in `tests/test_{ident}_vectors.py`.
2. Update `metadata/` with real compiler spill/GRF/SMEM/LDS reports and refresh SHA-256 entries in `manifest.json`.
3. Run the fail-closed PR gate:
   ```bash
   python3 -I -S ikc/ikc.pyz audit-pack --dir . --repo-root . --sarif ikc-audit.sarif --badge ikc-badge.svg --strict
   ```
"""


def scaffold_pack(
    out_dir: Path,
    name: str,
    *,
    vendor: str = "multi",
    dtype: str = "q4_k",
    base_dir: Path | None = None,
    force: bool = False,
) -> dict[str, object]:
    _validate_pack_name(name)
    if vendor not in SUPPORTED_VENDORS:
        raise ValueError(f"Unsupported vendor {vendor!r}; expected one of {SUPPORTED_VENDORS}.")
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {SUPPORTED_DTYPES}.")

    target = _validate_out_dir(out_dir, base_dir, force=force)
    target.mkdir(parents=True, exist_ok=True)
    ident = _c_ident(name)

    files_to_write: dict[str, bytes] = {
        "LICENSE": MIT0_LICENSE.encode("utf-8"),
        "README.md": _build_readme(name, vendor, dtype).encode("utf-8"),
        f"include/{ident}_ikc.h": _build_header(name, dtype).encode("utf-8"),
        f"tests/test_{ident}_vectors.py": _build_vector_test(name, dtype).encode("utf-8"),
        ".github/workflows/ikc-audit-pack.yml": _build_ci_workflow(name).encode("utf-8"),
    }

    vendors = ["intel", "nvidia", "amd", "metal"] if vendor == "multi" else [vendor]
    for v in vendors:
        meta = _build_vendor_metadata(name, v, dtype)
        rel = f"metadata/{ident}_{v}.ze_info.json" if v == "intel" else f"metadata/{ident}_{v}.json"
        files_to_write[rel] = (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8")

    manifest_entries = []
    for rel_posix in sorted(files_to_write):
        payload = files_to_write[rel_posix]
        _safe_write_file(target, rel_posix, payload)
        manifest_entries.append({"path": rel_posix, "sha256": _sha256_bytes(payload)})

    manifest: dict[str, object] = {
        "schema": "ikc.pack.v1",
        "name": name,
        "license": "MIT-0",
        "vendors": vendors,
        "weight_dtype": dtype,
        "files": manifest_entries,
    }
    if dtype == "mxfp4":
        manifest["scale_dtype"] = "ue8m0"
        manifest["block_size"] = 32
        manifest["ue8m0_split_scale_ge129"] = True

    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _safe_write_file(target, "manifest.json", manifest_bytes)
    return {
        "out_dir": str(target),
        "name": name,
        "vendors": vendors,
        "dtype": dtype,
        "files_created": len(files_to_write) + 1,
    }


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", required=True, type=Path, help="Output directory path (no '..' or symlinks).")
    parser.add_argument("--name", required=True, help="Pack identifier matching ^[A-Za-z][A-Za-z0-9_-]{0,63}$.")
    parser.add_argument("--vendor", choices=SUPPORTED_VENDORS, default="multi")
    parser.add_argument("--dtype", choices=SUPPORTED_DTYPES, default="q4_k")
    parser.add_argument("--base-dir", type=Path, default=None, help="Optional sandbox root that --out must stay within.")
    parser.add_argument("--force", action="store_true", default=False, help="Allow writing into a non-empty directory.")


def cmd_init(args: argparse.Namespace) -> tuple[int, str]:
    """Safely scaffold a minimal MIT-0 IKC v2 kernel pack."""
    try:
        result = scaffold_pack(
            args.out,
            args.name,
            vendor=args.vendor,
            dtype=args.dtype,
            base_dir=args.base_dir,
            force=args.force,
        )
    except (ValueError, OSError) as exc:
        print(f"[ERROR] ikc_init refused: {exc}", file=sys.stderr)
        return 1, ""
    return 0, (
        f"[OK] ikc_init created pack '{result['name']}' at {result['out_dir']} "
        f"({result['files_created']} files, vendors={','.join(result['vendors'])}, dtype={result['dtype']})"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] in ("init", "init-pack"):
        args_list = args_list[1:]
    parser = argparse.ArgumentParser(
        prog="ikc_init",
        description="Safely scaffold a minimal MIT-0 IKC v2 kernel pack.",
    )
    add_arguments(parser)
    return parser.parse_args(args_list)


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2
    code, msg = cmd_init(args)
    if msg:
        print(msg)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
