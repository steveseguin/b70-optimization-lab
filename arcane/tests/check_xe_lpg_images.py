#!/usr/bin/env python3
"""Check selected per-kernel SYCL SPIR-V images without launching a GPU.

Run from arcane/tests with the oneAPI environment on PATH:
  python check_xe_lpg_images.py test_xe_lpg_qwen4_expert.exe --qwen4-expert
  python check_xe_lpg_images.py test_xe_lpg_qwen4_ops.exe --qwen4-ops
  python check_xe_lpg_images.py q4probe.exe --qwen4-probe
  python check_xe_lpg_images.py arcane.exe --qwen4-chat
  python check_xe_lpg_images.py worker.exe --match 'UniformQ4K' --list

Use --json audit.json to keep the executable and image hashes. Each required
pattern must match and each selected whole image must be matrix-free and
compile for arl-s. The presets enumerate expected kernels. They cannot detect
new runtime paths automatically. Review --list after changing dispatch.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile


# Names as emitted by Intel oneAPI 2026.2.1 with -fsycl-device-code-split=per_kernel.
# The router request covers both SIMD16 launch_moe_route variants. The test
# has <128 rows, so the dedicated 128+ row ESIMD router cannot run.
QWEN4_EXPERT = (
    "launch_gemm_typedILj0ELi8E",  # FP32 router matrix
    "launch_moe_route.*handler",  # 256 or fewer experts
    "launch_moe_route.*Pf.*OpsDispatchPlan|launch_moe_route.*PfEUl",    # larger router fallback, also emitted
    "MoeGateUpActScalarKernelILj12ELb0E",  # Q4_K SwiGLU
    "MoeGateUpActScalarKernelILj13ELb0E",  # Q5_K SwiGLU
    "MoeDownReduceScalarKernelILj13E",     # Q5_K
    "MoeDownReduceScalarKernelILj14E",     # Q6_K
)

QWEN4_OPS = (
    "launch_gemm_typedILj8ELi8ELb0E", "launch_gemm_typedILj8ELi8ELb1E",
    "launch_gemm_typedILj14ELi8E",
    "launch_gemm_typedILj30ELi8E", "launch_gemv_m1_r4ILj8E",
    "launch_gqa_attn_kernelILb0ELi16ELb0E",
    "GdnStepNormSigQwen4KernelILi128ELb0E", "launch_gdn_step_qwen4_implILi128E",
    "launch_gdn_beta_g_merged", "launch_gated_rmsnorm_sigmoid_strided",
)

# Additional single-slot Qwen4-35B UD-Q4_K_XL coverage. This includes
# optional prefill and norm paths, even when a test forces sequential GDN.
QWEN4_PROBE = QWEN4_EXPERT + QWEN4_OPS + (
    "launch_gemm_typedILj13ELi8E", "GdnStepNormSigQwen4KernelILi128ELb1E",
    "GdnPrefillSlm128Kernel", "GdnPrefill128EsimdKernel",
    "launch_hc_grouped_rmsnorm", "launch_hc_pre_gated_mean",
    "launch_hc_silu_scale_split", "launch_hc_post_combine",
    "launch_ple_gate_norm", "launch_ple_dilated_conv1d_add_implILb0E",
    "launch_swiglu", "launch_add_sigmoid_gated_shexp",
    "launch_argmax_val_batched", "EmbedLookupKernel", "launch_hc_init", "launch_head_rmsnorm",
    "launch_ropeE", "launch_kv_write_f16", "launch_mul_sigmoid_gate", "launch_split_q_gate",
    "QsaNormRopeKvWriteF16Kernel", "QsaSplitNormRopeQ256Kernel", "QsaPrepQkvF16Kernel",
    "HcPostCombineAndNorm2048Kernel", "Conv1dSiluL2NormSplitPrefillKernelILi128E",
    "launch_conv1d_silu_l2norm_split_stridedILi128E",
)

# The private 32K worker enables the indexer, with BF16 Q/K projections
# (type 30 above), and the non-tree FP16 sparse attention paths.
QWEN4_SPARSE = (
    "launch_qsa_score_128_implILb0E", "launch_qsa_topk_blocks_implILb0E",
    "GqaSparseAttn256Gqa8Kernel", "launch_qsa_sparse_attn_256ILb0ELb0E",
)
QWEN4_CHAT = QWEN4_PROBE + QWEN4_SPARSE + ("launch_qsa_store_k_raw", "launch_qsa_pool_blocks_128E")

MAGIC = b"\x03\x02\x23\x07"


def images(data):
    """Scan linked, uncompressed, little-endian SPIR-V 1.x modules."""
    for match in re.finditer(re.escape(MAGIC), data):
        offset = match.start()
        if offset + 24 > len(data):
            continue
        version, _, bound, schema = struct.unpack_from("<4I", data, offset + 4)
        if version >> 16 != 1 or not bound or schema:
            continue  # Coincidental magic in machine code or a literal.
        pos = offset + 20
        names, matrix = [], set()
        while pos + 4 <= len(data):
            opcode, words = struct.unpack_from("<HH", data, pos)
            end = pos + words * 4
            if not words or end > len(data):
                if names:
                    raise ValueError(f"Malformed instruction in SPIR-V at {offset}")
                break
            if opcode == 15 and words >= 4:  # OpEntryPoint
                names.append(data[pos + 12:end].split(b"\0", 1)[0].decode("ascii"))
            elif opcode == 10:  # OpExtension
                ext = data[pos + 4:end].split(b"\0", 1)[0].decode("ascii")
                if "matrix" in ext.lower():
                    matrix.add(ext)
            elif 4456 <= opcode <= 4460:  # Op{Type,Load,Store,MulAdd,Length}CooperativeMatrixKHR
                matrix.add(f"opcode={opcode}")
            pos = end
            # Logical layout ends with the function definitions. A helper
            # function or an imported declaration can precede the kernel.
            if opcode == 56 and data[pos:pos + 2] != b"\x36\0":  # FunctionEnd not followed by Function
                if names:
                    yield offset, names, sorted(matrix), data[offset:pos]
                break
        else:
            if names:
                raise ValueError(f"Truncated SPIR-V at {offset}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exe", type=Path)
    preset = parser.add_mutually_exclusive_group()
    preset.add_argument("--qwen4-expert", dest="preset", action="store_const", const=QWEN4_EXPERT)
    preset.add_argument("--qwen4-ops", dest="preset", action="store_const", const=QWEN4_OPS + QWEN4_SPARSE)
    preset.add_argument("--qwen4-probe", dest="preset", action="store_const", const=QWEN4_PROBE)
    preset.add_argument("--qwen4-chat", dest="preset", action="store_const", const=QWEN4_CHAT)
    parser.add_argument("--match", action="append", default=[], help="required regex on the entry name (repeatable)")
    parser.add_argument("--list", action="store_true", help="inspect names only, without offline compilation")
    parser.add_argument("--json", type=Path, help="write an audit record")
    parser.add_argument("--ocloc", default="ocloc")
    args = parser.parse_args()
    if args.json and args.json.exists() and args.json.samefile(args.exe):
        parser.error("use a separate audit file")
    required = list(args.preset or ()) + args.match
    if not required and not args.list:
        parser.error("select at least one --match or a Qwen4 preset")
    if any(not pattern.strip() for pattern in required):
        parser.error("empty image pattern")
    try:
        patterns = [re.compile(s) for s in required]
    except re.error as error:
        parser.error(f"invalid image pattern: {error}")
    data = args.exe.read_bytes()
    total = matrix_count = 0
    matched, failures, selected = set(), [], []
    with tempfile.TemporaryDirectory(prefix="xe-lpg-") as work:
        for offset, names, matrix, binary in images(data):
            total += 1
            matrix_count += bool(matrix)
            hits = {r.pattern for r in patterns if any(r.search(n) for n in names)}
            if not hits and patterns:
                continue
            matched.update(hits)
            record = dict(offset=offset, names=names, matrix=matrix, sha256=hashlib.sha256(binary).hexdigest())
            selected.append(record)
            label = ", ".join(names)
            if args.list:
                print(offset, label, matrix)
                continue
            if matrix:
                failures.append(f"Unsupported matrix image at {offset}: {label} {matrix}")
                continue
            path = Path(work) / f"image-{offset}.spv"
            path.write_bytes(binary)
            result = subprocess.run(
                [args.ocloc, "-spirv_input", "-file", path.name, "-device", "arl-s",
                 "-options", "-ze-fp32-correctly-rounded-divide-sqrt"],
                cwd=work, capture_output=True, text=True, errors="replace", timeout=120,
            )
            record["returncode"] = result.returncode
            if result.returncode:
                failures.append(f"{label} rc={result.returncode}\n{result.stdout}\n{result.stderr}")
            else:
                print(f"arl-s OK {offset} {label}")
    for pattern in sorted(set(required) - matched):
        failures.append("Missing entry matching " + pattern)
    if not selected:
        failures.append("No matching SPIR-V images found")
    report = dict(exe_sha256=hashlib.sha256(data).hexdigest(), images=total, matrix_images=matrix_count,
                  device="arl-s", list_only=args.list, required=required, compiled=sum(r.get("returncode") == 0 for r in selected),
                  selected=selected, failures=failures)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"images={total} matrix_images={matrix_count} selected={len(selected)} failures={len(failures)}")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
