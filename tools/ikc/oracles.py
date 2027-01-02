# SPDX-License-Identifier: Apache-2.0
"""Cross-engine numerical parity oracles and the check-oracle command."""
from collections import namedtuple
import hashlib
import math
from pathlib import Path
import struct
import subprocess
import tempfile

from .common import gate, split_command
from . import layouts

OracleCase = namedtuple("OracleCase", "name M N K")
OracleSpec = namedtuple(
    "OracleSpec",
    "oracle_id layout_id weight_type contract_class description cases "
    "max_ulp tol_max_abs tol_rel_l2 tol_invariance seed",
)

ORACLES = {
    "q8_0_planar_gemv_exact_v0": OracleSpec(
        oracle_id="q8_0_planar_gemv_exact_v0",
        layout_id=layouts.Q8,
        weight_type=layouts.Q8_TYPE,
        contract_class="EXACT",
        description="Exact dyadic Q8_0 planar GEMV (0-ULP bit-identical FP32 across reduction orders)",
        cases=(OracleCase("1x4x64", 1, 4, 64),),
        max_ulp=0,
        tol_max_abs=0.0,
        tol_rel_l2=0.0,
        tol_invariance=None,
        seed=0x2026123101,
    ),
    "q8_0_planar_gemv_fp32_v0": OracleSpec(
        oracle_id="q8_0_planar_gemv_fp32_v0",
        layout_id=layouts.Q8,
        weight_type=layouts.Q8_TYPE,
        contract_class="BOUNDED",
        description="Bounded FP32 Q8_0 planar GEMV against FP64 reference",
        cases=(
            OracleCase("1x4x64", 1, 4, 64),
            OracleCase("1x16x128", 1, 16, 128),
        ),
        max_ulp=None,
        tol_max_abs=1e-4,
        tol_rel_l2=1e-5,
        tol_invariance=None,
        seed=0x2026123102,
    ),
    "q8_0_planar_gemm_m1_8_v0": OracleSpec(
        oracle_id="q8_0_planar_gemm_m1_8_v0",
        layout_id=layouts.Q8,
        weight_type=layouts.Q8_TYPE,
        contract_class="BOUNDED",
        description="Batched M=1..8 Q8_0 planar GEMM with FP64 reference and M=1..8 row-invariance gate",
        cases=(
            OracleCase("1x8x64", 1, 8, 64),
            OracleCase("4x8x64", 4, 8, 64),
            OracleCase("8x8x64", 8, 8, 64),
        ),
        max_ulp=None,
        tol_max_abs=2e-3,
        tol_rel_l2=1e-3,
        tol_invariance=1e-4,
        seed=0x2026123103,
    ),
    "xetile16_q4_k_gemv_fp32_v0": OracleSpec(
        oracle_id="xetile16_q4_k_gemv_fp32_v0",
        layout_id=layouts.XETILE16,
        weight_type="Q4_K",
        contract_class="BOUNDED",
        description="Bounded FP32 tiled Q4_K GEMV over 1x1 and 2x2 xetile16 bands against FP64 reference",
        cases=(
            OracleCase("1x16x256", 1, 16, 256),
            OracleCase("1x32x512", 1, 32, 512),
        ),
        max_ulp=None,
        tol_max_abs=5e-4,
        tol_rel_l2=1e-4,
        tol_invariance=None,
        seed=0x2026123104,
    ),
    "xetile16_q4_0_gemv_fp32_v0": OracleSpec(
        oracle_id="xetile16_q4_0_gemv_fp32_v0",
        layout_id=layouts.XETILE16,
        weight_type="Q4_0",
        contract_class="BOUNDED",
        description="Bounded FP32 tiled Q4_0 GEMV over 1x1 and 2x2 xetile16 bands against FP64 reference",
        cases=(
            OracleCase("1x16x256", 1, 16, 256),
            OracleCase("1x32x512", 1, 32, 512),
        ),
        max_ulp=None,
        tol_max_abs=5e-4,
        tol_rel_l2=1e-4,
        tol_invariance=None,
        seed=0x2026123105,
    ),
    "xetile16_q6_k_gemv_fp32_v0": OracleSpec(
        oracle_id="xetile16_q6_k_gemv_fp32_v0",
        layout_id=layouts.XETILE16,
        weight_type="Q6_K",
        contract_class="BOUNDED",
        description="Bounded FP32 tiled Q6_K GEMV over 1x1 and 2x2 xetile16 bands against FP64 reference",
        cases=(
            OracleCase("1x16x256", 1, 16, 256),
            OracleCase("1x32x512", 1, 32, 512),
        ),
        max_ulp=None,
        tol_max_abs=5e-4,
        tol_rel_l2=1e-4,
        tol_invariance=None,
        seed=0x2026123106,
    ),
    "xetile16_mxfp8_gemv_fp32_v0": OracleSpec(
        oracle_id="xetile16_mxfp8_gemv_fp32_v0",
        layout_id=layouts.XETILE16,
        weight_type="MXFP8",
        contract_class="BOUNDED",
        description="Bounded FP32 tiled OCP MXFP8 (E4M3FN + E8M0) GEMV over 1x1 and 2x2 xetile16 bands against FP64 reference",
        cases=(
            OracleCase("1x16x256", 1, 16, 256),
            OracleCase("1x32x512", 1, 32, 512),
        ),
        max_ulp=None,
        tol_max_abs=5e-4,
        tol_rel_l2=1e-4,
        tol_invariance=None,
        seed=0x2026123107,
    ),
    "xetile16_iq4_xs_gemv_fp32_v0": OracleSpec(
        oracle_id="xetile16_iq4_xs_gemv_fp32_v0",
        layout_id=layouts.XETILE16,
        weight_type="IQ4_XS",
        contract_class="BOUNDED",
        description="Bounded FP32 tiled IQ4_XS non-linear 4-bit GEMV over 1x1 and 2x2 xetile16 bands against FP64 reference",
        cases=(
            OracleCase("1x16x256", 1, 16, 256),
            OracleCase("1x32x512", 1, 32, 512),
        ),
        max_ulp=None,
        tol_max_abs=5e-4,
        tol_rel_l2=1e-4,
        tol_invariance=None,
        seed=0x2026123108,
    ),
}

_MASK64 = (1 << 64) - 1
_EXACT_SCALES = (-1.0, -0.5, -0.25, -0.125, 0.125, 0.25, 0.5, 1.0)
_EXACT_ACTS = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
_KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def _splitmix64(state):
    state = (state + 0x9E3779B97F4A7C15) & _MASK64
    z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return state, (z ^ (z >> 31)) & _MASK64


def _rand_f32_unit(state):
    state, word = _splitmix64(state)
    # Uniform in [-1.5, 1.5] rounded to binary32.
    val = ((word & 0xFFFFFF) / float(0x1000000)) * 3.0 - 1.5
    return state, struct.unpack("<f", struct.pack("<f", val))[0]


def _f16_bytes(val):
    return struct.pack("<e", val)


def _generate_q8_raw(N, K, seed, exact=False):
    blocks = N * (K // 32)
    state = seed ^ (N * 1315423911 + K * 2654435761)
    raw = bytearray()
    for _ in range(blocks):
        state, w = _splitmix64(state)
        if exact:
            scale = _EXACT_SCALES[w % len(_EXACT_SCALES)]
        else:
            # Finite non-trivial scales in [-0.25, -0.01] U [0.01, 0.25].
            mag = 0.01 + ((w & 0xFFFF) / 65535.0) * 0.24
            scale = -mag if ((w >> 16) & 1) else mag
        raw.extend(_f16_bytes(scale))
        for _ in range(32):
            state, qb = _splitmix64(state)
            q = (qb % 255) - 127  # [-127, 127]
            raw.append(q & 0xFF)
    return bytes(raw)


def _generate_q4_k_raw(N, K, seed):
    blocks = N * (K // 256)
    state = seed ^ (N * 1315423911 + K * 2654435761)
    raw = bytearray()
    for _ in range(blocks):
        state, w0 = _splitmix64(state)
        state, w1 = _splitmix64(state)
        d = 0.005 + ((w0 & 0xFFFF) / 65535.0) * 0.045
        if (w0 >> 16) & 1:
            d = -d
        dmin = 0.002 + ((w1 & 0xFFFF) / 65535.0) * 0.025
        raw.extend(_f16_bytes(d))
        raw.extend(_f16_bytes(dmin))
        for _ in range(12 + 128):
            state, b = _splitmix64(state)
            raw.append(b & 0xFF)
    return bytes(raw)


def _generate_q4_0_raw(N, K, seed):
    blocks = N * (K // 32)
    state = seed ^ (N * 1315423911 + K * 2654435761)
    raw = bytearray()
    for _ in range(blocks):
        state, w = _splitmix64(state)
        mag = 0.01 + ((w & 0xFFFF) / 65535.0) * 0.24
        scale = -mag if ((w >> 16) & 1) else mag
        raw.extend(_f16_bytes(scale))
        for _ in range(16):
            state, b = _splitmix64(state)
            raw.append(b & 0xFF)
    return bytes(raw)


def _generate_q6_k_raw(N, K, seed):
    blocks = N * (K // 256)
    state = seed ^ (N * 1315423911 + K * 2654435761)
    raw = bytearray()
    for _ in range(blocks):
        for _ in range(128 + 64):
            state, b = _splitmix64(state)
            raw.append(b & 0xFF)
        for _ in range(16):
            state, sb = _splitmix64(state)
            sc = (sb % 127) - 63  # [-63, 63]
            raw.append(sc & 0xFF)
        state, wd = _splitmix64(state)
        mag = 0.002 + ((wd & 0xFFFF) / 65535.0) * 0.018
        d = -mag if ((wd >> 16) & 1) else mag
        raw.extend(_f16_bytes(d))
    return bytes(raw)


def _generate_mxfp8_raw(N, K, seed):
    blocks = N * (K // 32)
    state = seed ^ (N * 1315423911 + K * 2654435761)
    raw = bytearray()
    for _ in range(blocks):
        state, we = _splitmix64(state)
        # E8M0 exponent in [117, 123] -> scale in [2^-10, 2^-4] (finite, well-conditioned).
        e8m0 = 117 + (we % 7)
        raw.append(e8m0)
        for _ in range(32):
            state, wq = _splitmix64(state)
            # OCP FP8 E4M3FN finite codes: magnitude 0..126 (excludes 0x7F/0xFF NaN).
            mag = wq % 127
            sign = 0x80 if ((wq >> 8) & 1) else 0x00
            raw.append(sign | mag)
    return bytes(raw)


def _generate_iq4_xs_raw(N, K, seed):
    blocks = N * (K // 256)
    state = seed ^ (N * 1315423911 + K * 2654435761)
    raw = bytearray()
    for _ in range(blocks):
        state, wd = _splitmix64(state)
        # Well-conditioned FP16 super-scale d in [-0.004, -0.0005] U [0.0005, 0.004].
        mag = 0.0005 + ((wd & 0xFFFF) / 65535.0) * 0.0035
        d = -mag if ((wd >> 16) & 1) else mag
        raw.extend(_f16_bytes(d))
        # scales_h (2 bytes) + scales_l (4 bytes) + qs (128 bytes) = 134 bytes
        for _ in range(2 + 4 + 128):
            state, b = _splitmix64(state)
            raw.append(b & 0xFF)
    return bytes(raw)


def _generate_activations(M, K, seed, exact=False):
    # Row-prefix invariant across M: row m depends only on (seed, K, m).
    out = []
    for m in range(M):
        state = (seed ^ 0xA5A55A5AF0F00F0F ^ (K * 977) ^ (m * 0x9E3779B9)) & _MASK64
        row = []
        for _ in range(K):
            if exact:
                state, w = _splitmix64(state)
                row.append(_EXACT_ACTS[w % len(_EXACT_ACTS)])
            else:
                state, val = _rand_f32_unit(state)
                row.append(val)
        out.append(row)
    return out


def _pack_f32_rows(rows):
    flat = [v for row in rows for v in row]
    return struct.pack(f"<{len(flat)}f", *flat)


def _unpack_f32(blob):
    if len(blob) % 4 != 0:
        raise ValueError(f"float32 buffer length {len(blob)} is not a multiple of 4")
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def _q8_dequant_rows_f64(packed, N, K):
    blocks_per_row = K // 32
    qs_bytes = N * K
    rows = []
    for n in range(N):
        row = []
        row_q_base = n * K
        row_s_base = qs_bytes + n * blocks_per_row * 2
        for b in range(blocks_per_row):
            scale = float(struct.unpack_from("<e", packed, row_s_base + 2 * b)[0])
            q_off = row_q_base + 32 * b
            for i in range(32):
                q = struct.unpack_from("<b", packed, q_off + i)[0]
                row.append(scale * float(q))
        rows.append(row)
    return rows


def _q4_k_scales_mins(scales12):
    sc = [0] * 8
    mn = [0] * 8
    for j in range(4):
        sc[j] = scales12[j] & 63
        mn[j] = scales12[j + 4] & 63
    for j in range(4, 8):
        sc[j] = (scales12[j + 4] & 0x0F) | ((scales12[j - 4] >> 6) << 4)
        mn[j] = (scales12[j + 4] >> 4) | ((scales12[j] >> 6) << 4)
    return sc, mn


def _q4_k_dequant_raw_rows_f64(raw, N, K):
    blocks_per_row = K // 256
    rows = []
    for n in range(N):
        row = []
        for b in range(blocks_per_row):
            off = (n * blocks_per_row + b) * 144
            d = float(struct.unpack_from("<e", raw, off)[0])
            dmin = float(struct.unpack_from("<e", raw, off + 2)[0])
            sc, mn = _q4_k_scales_mins(raw[off + 4:off + 16])
            qs = raw[off + 16:off + 144]
            for g in range(4):
                d1 = d * float(sc[2 * g])
                m1 = dmin * float(mn[2 * g])
                d2 = d * float(sc[2 * g + 1])
                m2 = dmin * float(mn[2 * g + 1])
                q_base = 32 * g
                for l in range(32):
                    row.append(d1 * float(qs[q_base + l] & 0x0F) - m1)
                for l in range(32):
                    row.append(d2 * float(qs[q_base + l] >> 4) - m2)
        rows.append(row)
    return rows


def _q4_0_dequant_raw_rows_f64(raw, N, K):
    blocks_per_row = K // 32
    rows = []
    for n in range(N):
        row = []
        for b in range(blocks_per_row):
            off = (n * blocks_per_row + b) * 18
            d = float(struct.unpack_from("<e", raw, off)[0])
            qs = raw[off + 2:off + 18]
            for l in range(16):
                row.append(d * float((qs[l] & 0x0F) - 8))
            for l in range(16):
                row.append(d * float((qs[l] >> 4) - 8))
        rows.append(row)
    return rows


def _q6_k_dequant_raw_rows_f64(raw, N, K):
    blocks_per_row = K // 256
    rows = []
    for n in range(N):
        row = []
        for b in range(blocks_per_row):
            off = (n * blocks_per_row + b) * 210
            ql = raw[off:off + 128]
            qh = raw[off + 128:off + 192]
            sc = struct.unpack_from("<16b", raw, off + 192)
            d = float(struct.unpack_from("<e", raw, off + 208)[0])
            for half in range(2):
                ql_off = half * 64
                qh_off = half * 32
                sc_off = half * 8
                vals = [0.0] * 128
                for l in range(32):
                    is_idx = l // 16
                    q1 = ((ql[ql_off + l] & 0x0F) | (((qh[qh_off + l] >> 0) & 3) << 4)) - 32
                    q2 = ((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 3) << 4)) - 32
                    q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) - 32
                    q4 = ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) - 32
                    vals[l + 0] = d * float(sc[sc_off + is_idx + 0]) * float(q1)
                    vals[l + 32] = d * float(sc[sc_off + is_idx + 2]) * float(q2)
                    vals[l + 64] = d * float(sc[sc_off + is_idx + 4]) * float(q3)
                    vals[l + 96] = d * float(sc[sc_off + is_idx + 6]) * float(q4)
                row.extend(vals)
        rows.append(row)
    return rows


def _e4m3fn_to_f64(code):
    sign = -1.0 if (code & 0x80) else 1.0
    exp = (code >> 3) & 0x0F
    man = code & 0x07
    if exp == 15 and man == 7:
        return float("nan")
    if exp == 0:
        return sign * math.ldexp(man / 8.0, -6)
    return sign * math.ldexp(1.0 + man / 8.0, exp - 7)


def _mxfp8_dequant_raw_rows_f64(raw, N, K):
    blocks_per_row = K // 32
    rows = []
    for n in range(N):
        row = []
        for b in range(blocks_per_row):
            off = (n * blocks_per_row + b) * 33
            e8m0 = raw[off]
            scale = float("nan") if e8m0 == 255 else math.ldexp(1.0, e8m0 - 127)
            for i in range(32):
                row.append(scale * _e4m3fn_to_f64(raw[off + 1 + i]))
        rows.append(row)
    return rows


def _iq4_xs_dequant_raw_rows_f64(raw, N, K):
    blocks_per_row = K // 256
    rows = []
    for n in range(N):
        row = []
        for b in range(blocks_per_row):
            off = (n * blocks_per_row + b) * 136
            d = float(struct.unpack_from("<e", raw, off)[0])
            scales_h = struct.unpack_from("<H", raw, off + 2)[0]
            scales_l = raw[off + 4:off + 8]
            for ib in range(8):
                ls = ((scales_l[ib // 2] >> (4 * (ib & 1))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4)
                dl = d * float(ls - 32)
                qs = raw[off + 8 + ib * 16:off + 8 + (ib + 1) * 16]
                for j in range(16):
                    row.append(dl * float(_KVALUES_IQ4NL[qs[j] & 0x0F]))
                for j in range(16):
                    row.append(dl * float(_KVALUES_IQ4NL[qs[j] >> 4]))
        rows.append(row)
    return rows


def _gemm_f64(weights_f64, acts_rows):
    out = []
    for x_row in acts_rows:
        for w_row in weights_f64:
            acc = 0.0
            for w, x in zip(w_row, x_row):
                acc += w * x
            out.append(acc)
    return out


def _float32_ordered_int(value):
    if value == 0.0:
        return 0x80000000
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    if bits & 0x80000000:
        return (~bits) & 0xFFFFFFFF
    return bits | 0x80000000


def _ulp_distance_f32(got, want_f32):
    return abs(_float32_ordered_int(got) - _float32_ordered_int(want_f32))


def _metrics(got, ref_f64):
    if len(got) != len(ref_f64):
        return None, [f"expected {len(ref_f64)} float32 outputs, got {len(got)}"]
    bad = [i for i, v in enumerate(got) if not math.isfinite(v)]
    if bad:
        return None, [f"non-finite output at index {bad[0]}: {got[bad[0]]!r}"]
    max_abs = 0.0
    max_ulp = 0
    err_sq = 0.0
    ref_sq = 0.0
    for g, r in zip(got, ref_f64):
        diff = abs(float(g) - r)
        if diff > max_abs:
            max_abs = diff
        err_sq += diff * diff
        ref_sq += r * r
        ref_f32 = struct.unpack("<f", struct.pack("<f", r))[0]
        ulp = _ulp_distance_f32(g, ref_f32)
        if ulp > max_ulp:
            max_ulp = ulp
    rel_l2 = math.sqrt(err_sq) / max(math.sqrt(ref_sq), 1e-12)
    return dict(max_abs=max_abs, rel_l2=rel_l2, max_ulp=max_ulp), []


def build_case_artifacts(spec, case):
    """Deterministically generate packed weights, activations, and FP64 reference for one oracle case."""
    exact = spec.contract_class == "EXACT"
    if spec.layout_id == layouts.Q8:
        raw = _generate_q8_raw(case.N, case.K, spec.seed, exact=exact)
        packed = layouts.pack(layouts.Q8, layouts.Q8_TYPE, raw, case.N, case.K)
        w_f64 = _q8_dequant_rows_f64(packed, case.N, case.K)
    elif spec.layout_id == layouts.XETILE16 and spec.weight_type in ("Q4_K", "Q4_0", "Q6_K", "MXFP8", "IQ4_XS"):
        gen_and_deq = {
            "Q4_K": (_generate_q4_k_raw, _q4_k_dequant_raw_rows_f64),
            "Q4_0": (_generate_q4_0_raw, _q4_0_dequant_raw_rows_f64),
            "Q6_K": (_generate_q6_k_raw, _q6_k_dequant_raw_rows_f64),
            "MXFP8": (_generate_mxfp8_raw, _mxfp8_dequant_raw_rows_f64),
            "IQ4_XS": (_generate_iq4_xs_raw, _iq4_xs_dequant_raw_rows_f64),
        }
        gen_fn, deq_fn = gen_and_deq[spec.weight_type]
        raw = gen_fn(case.N, case.K, spec.seed)
        packed = layouts.pack(layouts.XETILE16, spec.weight_type, raw, case.N, case.K)
        # Re-verify roundtrip unpack before FP64 reference so layout and math stay coupled.
        unpacked = layouts.unpack(layouts.XETILE16, spec.weight_type, packed, case.N, case.K)
        w_f64 = deq_fn(unpacked, case.N, case.K)
    else:
        raise ValueError(f"unsupported oracle layout/type: {spec.layout_id}/{spec.weight_type}")
    acts_rows = _generate_activations(case.M, case.K, spec.seed, exact=exact)
    acts_bytes = _pack_f32_rows(acts_rows)
    ref_f64 = _gemm_f64(w_f64, acts_rows)
    return packed, acts_bytes, ref_f64


def _run_external_oracle(command, oracle_id, case, packed, acts_bytes, timeout):
    expected_bytes = case.M * case.N * 4
    with tempfile.TemporaryDirectory(prefix="ikc-oracle-") as tmp:
        w_path = Path(tmp, "weights.packed.bin")
        x_path = Path(tmp, "activations.f32.bin")
        y_path = Path(tmp, "output.f32.bin")
        w_path.write_bytes(packed)
        x_path.write_bytes(acts_bytes)
        argv = [
            *command,
            oracle_id,
            str(case.M),
            str(case.N),
            str(case.K),
            str(w_path),
            str(x_path),
            str(y_path),
        ]
        try:
            code, stderr = layouts._run_bounded(argv, timeout)
        except subprocess.TimeoutExpired:
            return None, [f"command exceeded {timeout} s"]
        if code:
            detail = stderr.decode("utf-8", "replace").strip()[-400:]
            return None, [f"command exited with {code}" + (f": {detail}" if detail else "")]
        if not y_path.is_file():
            return None, ["command wrote no output file"]
        with y_path.open("rb") as stream:
            blob = stream.read(expected_bytes + 1)
        if len(blob) != expected_bytes:
            return None, [f"expected {expected_bytes} output bytes ({case.M}x{case.N} f32), got {len(blob)}"]
        return _unpack_f32(blob), []


def _check_tolerances(spec, metrics):
    errors = []
    if spec.contract_class == "EXACT":
        if metrics["max_ulp"] > spec.max_ulp:
            errors.append(f"max_ulp {metrics['max_ulp']} exceeds EXACT limit {spec.max_ulp}")
    else:
        if metrics["max_abs"] > spec.tol_max_abs:
            errors.append(f"max_abs {metrics['max_abs']:.6g} exceeds limit {spec.tol_max_abs:.6g}")
        if metrics["rel_l2"] > spec.tol_rel_l2:
            errors.append(f"rel_l2 {metrics['rel_l2']:.6g} exceeds limit {spec.tol_rel_l2:.6g}")
    return errors


def _check_row_invariance(spec, outputs_by_m):
    if spec.tol_invariance is None:
        return None, []
    ms = sorted(outputs_by_m)
    if len(ms) < 2:
        return None, []
    max_diff = 0.0
    pairs = []
    for idx in range(len(ms) - 1):
        m_small = ms[idx]
        m_large = ms[idx + 1]
        y_small = outputs_by_m[m_small]
        y_large = outputs_by_m[m_large]
        prefix = len(y_small)
        diff = max((abs(a - b) for a, b in zip(y_small, y_large[:prefix])), default=0.0)
        if diff > max_diff:
            max_diff = diff
        pairs.append(dict(m_a=m_small, m_b=m_large, compared_elements=prefix, max_abs=diff))
    ok = max_diff <= spec.tol_invariance
    errors = [] if ok else [
        f"M=1..{ms[-1]} row invariance max_abs {max_diff:.6g} exceeds limit {spec.tol_invariance:.6g}"
    ]
    return dict(ok=ok, tol_max_abs=spec.tol_invariance, max_abs=max_diff, pairs=pairs), errors


def _list_oracles():
    entries = []
    for spec in ORACLES.values():
        entries.append(dict(
            oracle_id=spec.oracle_id,
            layout_id=spec.layout_id,
            weight_type=spec.weight_type,
            contract_class=spec.contract_class,
            description=spec.description,
            cases=[dict(name=c.name, M=c.M, N=c.N, K=c.K) for c in spec.cases],
            tolerances=dict(
                max_ulp=spec.max_ulp,
                max_abs=spec.tol_max_abs,
                rel_l2=spec.tol_rel_l2,
                row_invariance=spec.tol_invariance,
            ),
        ))
    return dict(ok=True, status="pass", oracles=entries)


def format_check_oracle(code, report):
    """Render a concise human summary for `ikc check-oracle`."""
    if not isinstance(report, dict) or "oracle_id" not in report:
        return f"FAIL {report.get('error', report) if isinstance(report, dict) else report}"
    status = "PASS" if code == 0 and report.get("ok") else "FAIL"
    checks = report.get("checks") or []
    passed = sum(1 for c in checks if c.get("ok"))
    lines = [
        f"{status} [{report['oracle_id']}] class={report['contract_class']} "
        f"layout={report['layout_id']} source={report['source']} ({passed}/{len(checks)} cases)"
    ]
    for c in checks:
        c_status = "PASS" if c.get("ok") else "FAIL"
        m = c.get("metrics")
        if m:
            detail = f"max_abs={m['max_abs']:.3e} rel_l2={m['rel_l2']:.3e} max_ulp={m['max_ulp']}"
        else:
            detail = "; ".join(c.get("errors") or ["failed"])
        line = f"  case {c['case']} ({c['M']}x{c['N']}x{c['K']}): {c_status} {detail}"
        if not c.get("ok") and m and c.get("errors"):
            line += " -- " + "; ".join(c["errors"])
        lines.append(line)
    inv = report.get("invariance")
    if isinstance(inv, dict):
        i_status = "PASS" if inv.get("ok") else "FAIL"
        lines.append(
            f"  invariance: {i_status} max_abs={inv['max_abs']:.3e} (limit {inv['tol_max_abs']:.3e})"
        )
    for err in report.get("errors") or []:
        lines.append(f"  error: {err}")
    return "\n".join(lines)


@gate
def cmd_check_oracle(args):
    """Check a kernel runner against deterministic golden numerical oracles."""
    oracle_id = args.oracle_flag or args.oracle_pos
    if args.oracle_flag and args.oracle_pos and args.oracle_flag != args.oracle_pos:
        raise ValueError("conflicting positional oracle_id and --oracle value")
    if args.list:
        if any(v is not None for v in (oracle_id, args.cmd_external)):
            raise ValueError("--list takes no oracle or --cmd options")
        return 0, _list_oracles()
    if not oracle_id:
        raise ValueError("name an oracle (or pass --oracle ID), or use --list")
    if oracle_id not in ORACLES:
        raise ValueError(f"unknown oracle {oracle_id!r}; known: {', '.join(ORACLES)}")
    if args.timeout <= 0:
        raise ValueError("--timeout must be positive")

    spec = ORACLES[oracle_id]
    command = split_command(args.cmd_external) if args.cmd_external is not None else None
    source = "command" if command else "builtin"

    checks = []
    outputs_by_m = {}
    for case in spec.cases:
        packed, acts_bytes, ref_f64 = build_case_artifacts(spec, case)
        if command is None:
            got = [struct.unpack("<f", struct.pack("<f", v))[0] for v in ref_f64]
            run_errors = []
        else:
            got, run_errors = _run_external_oracle(
                command, spec.oracle_id, case, packed, acts_bytes, args.timeout
            )
        metrics = None
        errors = list(run_errors)
        if not errors:
            metrics, m_errors = _metrics(got, ref_f64)
            errors.extend(m_errors)
        if not errors:
            errors.extend(_check_tolerances(spec, metrics))
            outputs_by_m[case.M] = got
        checks.append(dict(
            case=case.name,
            M=case.M,
            N=case.N,
            K=case.K,
            ok=not errors,
            metrics=metrics,
            errors=errors,
            weights_sha256=hashlib.sha256(packed).hexdigest(),
            activations_sha256=hashlib.sha256(acts_bytes).hexdigest(),
        ))

    invariance = None
    top_errors = []
    if spec.tol_invariance is not None:
        if len(outputs_by_m) == len(spec.cases):
            invariance, inv_errors = _check_row_invariance(spec, outputs_by_m)
            top_errors.extend(inv_errors)
        else:
            top_errors.append("row invariance skipped because one or more batch cases failed")

    ok = all(c["ok"] for c in checks) and not top_errors
    report = dict(
        ok=ok,
        status="pass" if ok else "fail",
        oracle_id=spec.oracle_id,
        layout_id=spec.layout_id,
        weight_type=spec.weight_type,
        contract_class=spec.contract_class,
        source=source,
        tolerances=dict(
            max_ulp=spec.max_ulp,
            max_abs=spec.tol_max_abs,
            rel_l2=spec.tol_rel_l2,
            row_invariance=spec.tol_invariance,
        ),
        checks=checks,
        invariance=invariance,
        errors=top_errors,
    )
    return int(not ok), report


def register_check_oracle(sub):
    p = sub.add_parser("check-oracle", help=cmd_check_oracle.__doc__)
    p.add_argument("oracle_pos", nargs="?", metavar="oracle_id", help="oracle ID")
    p.add_argument("--oracle", dest="oracle_flag", metavar="ID", help="oracle ID (alias for positional argument)")
    p.add_argument("--list", action="store_true", help="list built-in oracles, layouts and tolerances")
    p.add_argument("--cmd", dest="cmd_external", metavar="CMD",
                   help="external runner to test, run as: CMD ORACLE_ID M N K WEIGHTS ACTS OUT")
    p.add_argument("--timeout", type=int, default=60, help="per-case subprocess timeout in seconds")
    p.add_argument("--json", action="store_true", help="print full structured JSON report")
    p.add_argument("--sarif", metavar="FILE_OR_DASH", help="write SARIF 2.1.0 report to file or '-' for stdout")
    p.add_argument("--badge", metavar="FILE_OR_DASH", help="write status badge JSON or SVG to file or '-' for stdout")
    p.add_argument("--badge-format", choices=("json", "svg"), help="override badge format (default: svg for .svg, else json)")
    p.set_defaults(func=cmd_check_oracle)
    return p
