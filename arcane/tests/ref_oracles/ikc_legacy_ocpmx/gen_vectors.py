#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT-0

Deterministic Python 3 stdlib generator for IKC v2 Ticket I4 binary packs:
  - vectors/q_gguf_legacy_v2.ikcvec (pack_id = 2)
  - vectors/ocp_mx_v2.ikcvec        (pack_id = 3)
  - vectors/manifest.json

Zero external dependencies. Zero timestamps. Identical bytes on every run.
Total vectors/ size strictly < 1.5 MiB.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import struct
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
VECTORS_DIR = HERE / "vectors"
MAX_TOTAL_BYTES = int(1.5 * 1024 * 1024)

# Constants matching ikc_legacy_ocpmx.h
MAGIC = b"IKCVEC2\x00"
VERSION = 2
ENDIAN_TAG = 0x01020304
HDR_BYTES = 64
ENTRY_BYTES = 64

PACK_ID_Q_GGUF_LEGACY = 2
PACK_ID_OCP_MX = 3

# Status codes
IKC_LO_OK = 0
IKC_LO_ERR_INVALID_ARG = -1
IKC_LO_ERR_UNSUPPORTED = -2
IKC_LO_ERR_BAD_ALIGN = -3
IKC_LO_ERR_BAD_DTYPE = -4
IKC_LO_ERR_BUFFER_TOO_SMALL = -5
IKC_LO_ERR_NAN_POISON = -6
IKC_LO_ERR_BAD_PAD = -12
IKC_LO_ERR_LAYOUT_MISMATCH = -13

# Dtypes
DTYPE_FP8_E4M3FN = 10
DTYPE_FP8_E4M3FNUZ = 11
DTYPE_FP8_E5M2 = 12
DTYPE_Q4_K = 20
DTYPE_Q5_0 = 21
DTYPE_Q5_1 = 22
DTYPE_Q6_K = 23
DTYPE_Q8_0 = 24
DTYPE_Q8_1 = 25
DTYPE_IQ4_NL = 27
DTYPE_OCP_MXFP4 = 30
DTYPE_OCP_MXFP8 = 31
DTYPE_NVFP4 = 32
DTYPE_UE8M0 = 34

# Layouts
LAYOUT_ROW_MAJOR = 0
LAYOUT_GGML_RAW = 2
LAYOUT_SOATILE16_PLANAR = 3
LAYOUT_MX_INTERLEAVE_128X4 = 4

# Ops
OP_DEQUANT = 1
OP_SCALE_MIN_K4 = 20
OP_Q4K_TO_MLX_AFFINE = 21
OP_SOATILE16_REPACK = 22
OP_MX_INTERLEAVE_128X4 = 30
OP_MX_DEINTERLEAVE_128X4 = 31
OP_MX_ROW_SHUFFLE_128X4 = 32
OP_MX_PAD_MOE_K = 33
OP_MX_BATCHED_128X4 = 34

# Descriptor case_flags (32-byte LE descriptor preceding input)
CF_REQUIRE_ALIGNED_ROWS = 1 << 0
CF_REQUIRE_ALIGNED_K4 = 1 << 1
CF_ALLOW_NAN_SCALE = 1 << 2
CF_STRICT_ZERO_PAD = 1 << 3
CF_ALLOW_NONFINITE_OUT = 1 << 4
CF_USE_UE8M0_DOMAIN = 1 << 5
CF_USE_E4M3FN_DOMAIN = 1 << 6
CF_HAS_ROW_PERM = 1 << 7
CF_CORRUPT_ROWMAJOR_NEG = 1 << 8
CF_CORRUPT_PAD_NEG = 1 << 9
CF_SUB_SHORT_BUF_NEG = 1 << 10
CF_TEST_MLX_AFFINE = 1 << 11
CF_SCALE_ONLY_OP = 1 << 12

KVALUES_IQ4NL = (
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
)

E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

GGUF_INFO = {
    DTYPE_Q4_K: (256, 144),
    DTYPE_Q5_0: (32, 22),
    DTYPE_Q5_1: (32, 24),
    DTYPE_Q6_K: (256, 210),
    DTYPE_Q8_0: (32, 34),
    DTYPE_Q8_1: (32, 36),
    DTYPE_IQ4_NL: (32, 18),
}


def crc32c(data: bytes, seed: int = 0) -> int:
    crc = (~seed) & 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0x82F63B78
            else:
                crc >>= 1
    return (~crc) & 0xFFFFFFFF


class SplitMix64:
    """Deterministic PRNG across Python versions."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def rand_byte(self) -> int:
        return self.u64() & 0xFF

    def rand_bytes(self, n: int) -> bytes:
        return bytes(self.rand_byte() for _ in range(n))

    def rand_range(self, hi: int) -> int:
        return self.u64() % hi


def fp16_to_f64(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]


def f64_to_fp16_u16(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", x))[0]


def fp8_e4m3fn_to_f64(v: int) -> float:
    sign = -1.0 if (v & 0x80) else 1.0
    exp = (v >> 3) & 0x0F
    mant = v & 0x07
    if exp == 15 and mant == 7:
        return math.copysign(math.nan, sign)
    if exp == 0:
        if mant == 0:
            return math.copysign(0.0, sign)
        return sign * mant * (2.0 ** -9)
    return sign * (8 + mant) * (2.0 ** (exp - 10))


def fp8_e5m2_to_f64(v: int) -> float:
    sign = -1.0 if (v & 0x80) else 1.0
    exp = (v >> 2) & 0x1F
    mant = v & 0x03
    if exp == 31:
        if mant == 0:
            return math.copysign(math.inf, sign)
        return math.copysign(math.nan, sign)
    if exp == 0:
        if mant == 0:
            return math.copysign(0.0, sign)
        return sign * mant * (2.0 ** -16)
    return sign * (4 + mant) * (2.0 ** (exp - 17))


def ue8m0_to_f64(e: int) -> float:
    if e == 255:
        return math.nan
    return 2.0 ** (e - 127)


def pack_scale_min_k4(sc: list[int], mn: list[int]) -> bytes:
    tmp = [0] * 12
    for j in range(4):
        tmp[j] = sc[j] & 63
        tmp[j + 4] = mn[j] & 63
    for j in range(4, 8):
        tmp[j + 4] = (sc[j] & 0x0F) | ((mn[j] & 0x0F) << 4)
        tmp[j - 4] |= (sc[j] >> 4) << 6
        tmp[j] |= (mn[j] >> 4) << 6
    return bytes(tmp)


def unpack_scale_min_k4(s12: bytes) -> tuple[list[int], list[int]]:
    sc = [0] * 8
    mn = [0] * 8
    for j in range(4):
        sc[j] = s12[j] & 63
        mn[j] = s12[j + 4] & 63
    for j in range(4, 8):
        sc[j] = (s12[j + 4] & 0x0F) | ((s12[j - 4] >> 6) << 4)
        mn[j] = (s12[j + 4] >> 4) | ((s12[j] >> 6) << 4)
    return sc, mn


def dequant_q4k_block(blk: bytes) -> list[float]:
    d = fp16_to_f64(struct.unpack_from("<H", blk, 0)[0])
    dmin = fp16_to_f64(struct.unpack_from("<H", blk, 2)[0])
    sc, mn = unpack_scale_min_k4(blk[4:16])
    out = [0.0] * 256
    for c in range(4):
        q = blk[16 + c * 32 : 16 + (c + 1) * 32]
        d1 = d * sc[2 * c]
        m1 = dmin * mn[2 * c]
        d2 = d * sc[2 * c + 1]
        m2 = dmin * mn[2 * c + 1]
        for l in range(32):
            out[c * 64 + l] = d1 * (q[l] & 0x0F) - m1
            out[c * 64 + 32 + l] = d2 * (q[l] >> 4) - m2
    return out


def dequant_q5_0_block(blk: bytes) -> list[float]:
    d = fp16_to_f64(struct.unpack_from("<H", blk, 0)[0])
    qh = struct.unpack_from("<I", blk, 2)[0]
    qs = blk[6:22]
    out = [0.0] * 32
    for j in range(16):
        xh0 = ((qh >> j) & 1) << 4
        xh1 = ((qh >> (j + 16)) & 1) << 4
        x0 = ((qs[j] & 0x0F) | xh0) - 16
        x1 = ((qs[j] >> 4) | xh1) - 16
        out[j] = x0 * d
        out[j + 16] = x1 * d
    return out


def dequant_q5_1_block(blk: bytes) -> list[float]:
    d = fp16_to_f64(struct.unpack_from("<H", blk, 0)[0])
    m = fp16_to_f64(struct.unpack_from("<H", blk, 2)[0])
    qh = struct.unpack_from("<I", blk, 4)[0]
    qs = blk[8:24]
    out = [0.0] * 32
    for j in range(16):
        xh0 = ((qh >> j) & 1) << 4
        xh1 = ((qh >> (j + 16)) & 1) << 4
        out[j] = ((qs[j] & 0x0F) | xh0) * d + m
        out[j + 16] = ((qs[j] >> 4) | xh1) * d + m
    return out


def dequant_q6k_block(blk: bytes) -> list[float]:
    ql_all = blk[0:128]
    qh_all = blk[128:192]
    sc_all = struct.unpack("<16b", blk[192:208])
    d = fp16_to_f64(struct.unpack_from("<H", blk, 208)[0])
    out = [0.0] * 256
    for n in (0, 128):
        ql = ql_all[n // 2 : n // 2 + 64]
        qh = qh_all[n // 4 : n // 4 + 32]
        sc = sc_all[n // 16 : n // 16 + 8]
        for l in range(32):
            is_idx = l // 16
            q1 = ((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32
            q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32
            q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32
            q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32
            out[n + l + 0] = d * sc[is_idx + 0] * q1
            out[n + l + 32] = d * sc[is_idx + 2] * q2
            out[n + l + 64] = d * sc[is_idx + 4] * q3
            out[n + l + 96] = d * sc[is_idx + 6] * q4
    return out


def dequant_q8_0_block(blk: bytes) -> list[float]:
    d = fp16_to_f64(struct.unpack_from("<H", blk, 0)[0])
    qs = struct.unpack("<32b", blk[2:34])
    return [d * q for q in qs]


def dequant_q8_1_block(blk: bytes) -> list[float]:
    d = fp16_to_f64(struct.unpack_from("<H", blk, 0)[0])
    qs = struct.unpack("<32b", blk[4:36])
    return [d * q for q in qs]


def dequant_iq4nl_block(blk: bytes) -> list[float]:
    d = fp16_to_f64(struct.unpack_from("<H", blk, 0)[0])
    qs = blk[2:18]
    out = [0.0] * 32
    for j in range(16):
        out[j] = d * KVALUES_IQ4NL[qs[j] & 0x0F]
        out[j + 16] = d * KVALUES_IQ4NL[qs[j] >> 4]
    return out


def dequant_ggml_matrix(dtype: int, raw: bytes) -> list[float]:
    blk_elems, blk_bytes = GGUF_INFO[dtype]
    dec_fn = {
        DTYPE_Q4_K: dequant_q4k_block,
        DTYPE_Q5_0: dequant_q5_0_block,
        DTYPE_Q5_1: dequant_q5_1_block,
        DTYPE_Q6_K: dequant_q6k_block,
        DTYPE_Q8_0: dequant_q8_0_block,
        DTYPE_Q8_1: dequant_q8_1_block,
        DTYPE_IQ4_NL: dequant_iq4nl_block,
    }[dtype]
    out: list[float] = []
    for off in range(0, len(raw), blk_bytes):
        out.extend(dec_fn(raw[off : off + blk_bytes]))
    assert len(out) == (len(raw) // blk_bytes) * blk_elems
    return out


def swizzle_128x4(rows: int, k_blocks: int, rm: bytes, pad_byte: int = 0) -> bytes:
    m_tiles = (rows + 127) // 128
    k_tiles = (k_blocks + 3) // 4
    out = bytearray([pad_byte] * (m_tiles * k_tiles * 512))
    for r in range(rows):
        m_tile = r // 128
        outer_m = r % 32
        inner_m = (r % 128) // 32
        for kb in range(k_blocks):
            k_tile = kb // 4
            inner_k = kb % 4
            off = m_tile * k_tiles * 512 + k_tile * 512 + outer_m * 16 + inner_m * 4 + inner_k
            out[off] = rm[r * k_blocks + kb]
    return bytes(out)


def pack_f64_le(vals: list[float]) -> bytes:
    if not vals:
        return b""
    return struct.pack(f"<{len(vals)}d", *vals)


def make_desc(
    dtype_primary: int,
    dtype_secondary: int,
    layout: int,
    batch: int,
    rows: int,
    k: int,
    k_pad_or_aux: int = 0,
    case_flags: int = 0,
) -> bytes:
    return struct.pack(
        "<8I",
        dtype_primary,
        dtype_secondary,
        layout,
        batch,
        rows,
        k,
        k_pad_or_aux,
        case_flags,
    )


def align64(buf: bytearray) -> None:
    rem = len(buf) % 64
    if rem:
        buf.extend(b"\x00" * (64 - rem))


class PackBuilder:
    def __init__(self, pack_id: int, flags: int = 0) -> None:
        self.pack_id = pack_id
        self.flags = flags
        self.payload = bytearray()
        self.entries: list[bytes] = []
        self.manifest_cases: list[dict[str, Any]] = []

    def add_case(
        self,
        case_id: int,
        name: str,
        op: int,
        expected_status: int,
        desc: bytes,
        inp: bytes,
        golden: bytes,
        shape_flags: int = 0,
        meta: dict[str, Any] | None = None,
    ) -> None:
        assert len(desc) == 32
        align64(self.payload)
        desc_off = HDR_BYTES + len(self.payload)
        self.payload.extend(desc)
        align64(self.payload)
        in_off = HDR_BYTES + len(self.payload)
        self.payload.extend(inp)
        align64(self.payload)
        g_off = HDR_BYTES + len(self.payload)
        self.payload.extend(golden)
        align64(self.payload)
        g_crc = crc32c(golden) if golden else 0

        entry = struct.pack(
            "<IIiIQQQQQII",
            case_id,
            op,
            expected_status,
            shape_flags,
            desc_off,
            in_off,
            len(inp),
            g_off if golden else 0,
            len(golden),
            g_crc,
            0,
        )
        assert len(entry) == ENTRY_BYTES
        self.entries.append(entry)

        rec: dict[str, Any] = {
            "case_id": case_id,
            "name": name,
            "op": op,
            "expected_status": expected_status,
            "is_negative_control": expected_status != IKC_LO_OK,
            "input_bytes": len(inp),
            "golden_bytes": len(golden),
            "golden_crc32c": f"0x{g_crc:08x}",
        }
        if meta:
            rec.update(meta)
        self.manifest_cases.append(rec)

    def build(self) -> bytes:
        toc_offset = HDR_BYTES + len(self.payload)
        hdr_no_crc = struct.pack(
            "<8sIIIIIIQQ16s",
            MAGIC,
            VERSION,
            ENDIAN_TAG,
            self.pack_id,
            len(self.entries),
            self.flags,
            0,
            len(self.payload),
            toc_offset,
            b"\x00" * 16,
        )
        assert len(hdr_no_crc) == HDR_BYTES
        hcrc = crc32c(hdr_no_crc)
        hdr = hdr_no_crc[:28] + struct.pack("<I", hcrc) + hdr_no_crc[32:]
        return hdr + bytes(self.payload) + b"".join(self.entries)


# Fixed safe FP16 scales for deterministic tests (finite, incl. 0, -0, subnormal 2^-24)
SAFE_F16_SCALES = (
    0x0000,  # +0.0
    0x8000,  # -0.0
    0x0001,  # subnormal 2^-24
    0x03FF,  # max subnormal
    0x0400,  # min normal 2^-14
    0x2C00,  # 0.0625
    0x3400,  # 0.25
    0x3800,  # 0.5
    0x3C00,  # 1.0
    0xBC00,  # -1.0
    0x4200,  # 3.0
    0x4500,  # 5.0
)


def make_q4k_blocks(rng: SplitMix64, count: int, force_edge: bool = False) -> bytes:
    buf = bytearray()
    for i in range(count):
        if force_edge and i == 0:
            d_h, dmin_h = 0x0000, 0x0001  # d=0, dmin=2^-24
            sc = [63] * 8
            mn = [63] * 8
        elif force_edge and i == 1:
            d_h, dmin_h = 0x3C00, 0x0001  # d=1.0, dmin=2^-24
            sc = [0, 1, 31, 63, 15, 16, 47, 63]
            mn = [63, 47, 16, 15, 0, 1, 31, 63]
        elif force_edge and i == 2:
            d_h, dmin_h = 0x0001, 0x3800  # d=2^-24, dmin=0.5
            sc = [0] * 8
            mn = [0] * 8
        else:
            d_h = SAFE_F16_SCALES[rng.rand_range(len(SAFE_F16_SCALES))]
            dmin_h = SAFE_F16_SCALES[rng.rand_range(len(SAFE_F16_SCALES))]
            sc = [rng.rand_range(64) for _ in range(8)]
            mn = [rng.rand_range(64) for _ in range(8)]
        buf.extend(struct.pack("<HH", d_h, dmin_h))
        buf.extend(pack_scale_min_k4(sc, mn))
        buf.extend(rng.rand_bytes(128))
    return bytes(buf)


def build_q_gguf_legacy_pack() -> tuple[bytes, dict[str, Any]]:
    rng = SplitMix64(0x494B4334_20270102)
    pb = PackBuilder(PACK_ID_Q_GGUF_LEGACY, flags=0x3)  # sparse + neg_control

    # Case 1: scale_min_k4 edge vectors (8 * 12B -> 8 * 16 uint8 stored in golden)
    k4_cases = [
        ([0] * 8, [0] * 8),
        ([63] * 8, [63] * 8),
        ([63] * 8, [0] * 8),
        ([0] * 8, [63] * 8),
        ([1, 2, 4, 8, 16, 32, 48, 63], [63, 48, 32, 16, 8, 4, 2, 1]),
        ([0, 15, 30, 45, 5, 20, 35, 50], [50, 35, 20, 5, 45, 30, 15, 0]),
        ([rng.rand_range(64) for _ in range(8)], [rng.rand_range(64) for _ in range(8)]),
        ([rng.rand_range(64) for _ in range(8)], [rng.rand_range(64) for _ in range(8)]),
    ]
    k4_in = bytearray()
    k4_gold = bytearray()
    for sc, mn in k4_cases:
        k4_in.extend(pack_scale_min_k4(sc, mn))
        k4_gold.extend(bytes(sc) + bytes(mn))
    pb.add_case(
        1, "q4k_scale_min_k4_edge_8", OP_SCALE_MIN_K4, IKC_LO_OK,
        make_desc(DTYPE_Q4_K, 0, LAYOUT_GGML_RAW, 1, len(k4_cases), 12, 0, CF_SCALE_ONLY_OP),
        bytes(k4_in), bytes(k4_gold), shape_flags=4,
        meta={"dtype": "Q4_K", "notes": "All 0, all 63, j<4 vs j>=4 high-bit boundary"},
    )

    # Case 2: Q4_K adversarial 4-row super-blocks
    q4k_adv = make_q4k_blocks(rng, 4, force_edge=True)
    pb.add_case(
        2, "q4k_adversarial_n4_k256", OP_DEQUANT, IKC_LO_OK,
        make_desc(DTYPE_Q4_K, 0, LAYOUT_GGML_RAW, 1, 4, 256),
        q4k_adv, pack_f64_le(dequant_ggml_matrix(DTYPE_Q4_K, q4k_adv)), shape_flags=2,
        meta={"dtype": "Q4_K", "shape": [4, 256], "notes": "d=0, dmin=2^-24, sc=63, mn=63"},
    )

    # Case 3: Q4_K -> MLX affine group_size=32 (MLX#5131)
    q4k_mlx = make_q4k_blocks(rng, 2, force_edge=True)
    pb.add_case(
        3, "q4k_mlx_affine_n2_k256", OP_Q4K_TO_MLX_AFFINE, IKC_LO_OK,
        make_desc(DTYPE_Q4_K, 0, LAYOUT_GGML_RAW, 1, 2, 256, 0, CF_TEST_MLX_AFFINE),
        q4k_mlx, pack_f64_le(dequant_ggml_matrix(DTYPE_Q4_K, q4k_mlx)),
        meta={"dtype": "Q4_K", "shape": [2, 256], "notes": "MLX#5131 group_size=32 exact FP64"},
    )

    # Case 4: Q4_K unaligned N=33, K=256 (GGML_RAW + SOATILE16_PLANAR round-trip)
    q4k_33 = make_q4k_blocks(rng, 33, force_edge=True)
    pb.add_case(
        4, "q4k_xetile16_n33_k256", OP_SOATILE16_REPACK, IKC_LO_OK,
        make_desc(DTYPE_Q4_K, 0, LAYOUT_SOATILE16_PLANAR, 1, 33, 256, 0, CF_STRICT_ZERO_PAD),
        q4k_33, pack_f64_le(dequant_ggml_matrix(DTYPE_Q4_K, q4k_33)), shape_flags=1,
        meta={"dtype": "Q4_K", "shape": [33, 256], "notes": "Unaligned N=33 tail zero-pad"},
    )

    # Case 5: Q5_0 N=33, K=64 (66 blocks)
    q5_0 = bytearray()
    for b in range(33 * 2):
        d_h = SAFE_F16_SCALES[b % len(SAFE_F16_SCALES)] if b < 12 else SAFE_F16_SCALES[rng.rand_range(len(SAFE_F16_SCALES))]
        qh = 0xFFFFFFFF if b == 0 else (0xAAAAAAAA if b == 1 else (rng.u64() & 0xFFFFFFFF))
        q5_0.extend(struct.pack("<HI", d_h, qh))
        q5_0.extend(rng.rand_bytes(16))
    pb.add_case(
        5, "q5_0_xetile16_n33_k64", OP_SOATILE16_REPACK, IKC_LO_OK,
        make_desc(DTYPE_Q5_0, 0, LAYOUT_SOATILE16_PLANAR, 1, 33, 64, 0, CF_STRICT_ZERO_PAD),
        bytes(q5_0), pack_f64_le(dequant_ggml_matrix(DTYPE_Q5_0, bytes(q5_0))), shape_flags=1,
        meta={"dtype": "Q5_0", "shape": [33, 64]},
    )

    # Case 6: Q5_1 N=33, K=64 (66 blocks)
    q5_1 = bytearray()
    for b in range(33 * 2):
        d_h = SAFE_F16_SCALES[b % len(SAFE_F16_SCALES)] if b < 12 else SAFE_F16_SCALES[rng.rand_range(len(SAFE_F16_SCALES))]
        m_h = SAFE_F16_SCALES[(b + 3) % len(SAFE_F16_SCALES)] if b < 12 else SAFE_F16_SCALES[rng.rand_range(len(SAFE_F16_SCALES))]
        qh = 0x55555555 if b == 0 else (rng.u64() & 0xFFFFFFFF)
        q5_1.extend(struct.pack("<HHI", d_h, m_h, qh))
        q5_1.extend(rng.rand_bytes(16))
    pb.add_case(
        6, "q5_1_xetile16_n33_k64", OP_SOATILE16_REPACK, IKC_LO_OK,
        make_desc(DTYPE_Q5_1, 0, LAYOUT_SOATILE16_PLANAR, 1, 33, 64, 0, CF_STRICT_ZERO_PAD),
        bytes(q5_1), pack_f64_le(dequant_ggml_matrix(DTYPE_Q5_1, bytes(q5_1))), shape_flags=1,
        meta={"dtype": "Q5_1", "shape": [33, 64]},
    )

    # Case 7: Q6_K N=17, K=256 (17 blocks)
    q6k = bytearray()
    for b in range(17):
        q6k.extend(rng.rand_bytes(128))
        q6k.extend(rng.rand_bytes(64))
        if b == 0:
            sc_bytes = struct.pack("<16b", -128, -64, -1, 0, 1, 64, 127, -128, -32, 31, -16, 15, 7, -7, 127, 0)
        else:
            sc_bytes = rng.rand_bytes(16)
        q6k.extend(sc_bytes)
        d_h = SAFE_F16_SCALES[b % len(SAFE_F16_SCALES)]
        q6k.extend(struct.pack("<H", d_h))
    pb.add_case(
        7, "q6k_xetile16_n17_k256", OP_SOATILE16_REPACK, IKC_LO_OK,
        make_desc(DTYPE_Q6_K, 0, LAYOUT_SOATILE16_PLANAR, 1, 17, 256, 0, CF_STRICT_ZERO_PAD),
        bytes(q6k), pack_f64_le(dequant_ggml_matrix(DTYPE_Q6_K, bytes(q6k))), shape_flags=1,
        meta={"dtype": "Q6_K", "shape": [17, 256], "notes": "Includes int8 scale -128 & 127"},
    )

    # Case 8: Q8_0 unaligned N=129, K=32 (129 blocks)
    q8_0 = bytearray()
    for b in range(129):
        d_h = SAFE_F16_SCALES[b % len(SAFE_F16_SCALES)]
        q8_0.extend(struct.pack("<H", d_h))
        if b == 0:
            q8_0.extend(bytes([(i - 128) & 0xFF for i in range(32)]))
        elif b == 1:
            q8_0.extend(bytes([127 if i % 2 else 128 for i in range(32)]))
        else:
            q8_0.extend(rng.rand_bytes(32))
    pb.add_case(
        8, "q8_0_xetile16_n129_k32", OP_SOATILE16_REPACK, IKC_LO_OK,
        make_desc(DTYPE_Q8_0, 0, LAYOUT_SOATILE16_PLANAR, 1, 129, 32, 0, CF_STRICT_ZERO_PAD),
        bytes(q8_0), pack_f64_le(dequant_ggml_matrix(DTYPE_Q8_0, bytes(q8_0))), shape_flags=1,
        meta={"dtype": "Q8_0", "shape": [129, 32], "notes": "Includes int8 -128 extremes"},
    )

    # Case 9: Q8_1 N=33, K=64 (66 blocks; exact s = f16(d * sum(qs)))
    q8_1 = bytearray()
    for b in range(33 * 2):
        d_h = SAFE_F16_SCALES[b % len(SAFE_F16_SCALES)]
        d_val = fp16_to_f64(d_h)
        qs_bytes = rng.rand_bytes(32)
        qs_signed = struct.unpack("<32b", qs_bytes)
        s_h = f64_to_fp16_u16(d_val * sum(qs_signed))
        q8_1.extend(struct.pack("<HH", d_h, s_h))
        q8_1.extend(qs_bytes)
    pb.add_case(
        9, "q8_1_xetile16_n33_k64", OP_SOATILE16_REPACK, IKC_LO_OK,
        make_desc(DTYPE_Q8_1, 0, LAYOUT_SOATILE16_PLANAR, 1, 33, 64, 0, CF_STRICT_ZERO_PAD),
        bytes(q8_1), pack_f64_le(dequant_ggml_matrix(DTYPE_Q8_1, bytes(q8_1))), shape_flags=1,
        meta={"dtype": "Q8_1", "shape": [33, 64], "notes": "Validates d * sum(qs) -> s"},
    )

    # Case 10: IQ4_NL unaligned N=255, K=32 (all 16 kvalues_iq4nl entries covered)
    iq4_255 = bytearray()
    for b in range(255):
        d_h = SAFE_F16_SCALES[b % len(SAFE_F16_SCALES)]
        iq4_255.extend(struct.pack("<H", d_h))
        if b == 0:
            iq4_255.extend(bytes([(j & 0x0F) | (((15 - j) & 0x0F) << 4) for j in range(16)]))
        else:
            iq4_255.extend(rng.rand_bytes(16))
    pb.add_case(
        10, "iq4nl_xetile16_n255_k32", OP_SOATILE16_REPACK, IKC_LO_OK,
        make_desc(DTYPE_IQ4_NL, 0, LAYOUT_SOATILE16_PLANAR, 1, 255, 32, 0, CF_STRICT_ZERO_PAD),
        bytes(iq4_255), pack_f64_le(dequant_ggml_matrix(DTYPE_IQ4_NL, bytes(iq4_255))), shape_flags=1,
        meta={"dtype": "IQ4_NL", "shape": [255, 32]},
    )

    # Case 11: IQ4_NL aligned N=256, K=32
    iq4_256 = bytearray()
    for b in range(256):
        iq4_256.extend(struct.pack("<H", SAFE_F16_SCALES[(b + 4) % len(SAFE_F16_SCALES)]))
        iq4_256.extend(rng.rand_bytes(16))
    pb.add_case(
        11, "iq4nl_xetile16_n256_k32", OP_SOATILE16_REPACK, IKC_LO_OK,
        make_desc(DTYPE_IQ4_NL, 0, LAYOUT_SOATILE16_PLANAR, 1, 256, 32, 0, CF_STRICT_ZERO_PAD),
        bytes(iq4_256), pack_f64_le(dequant_ggml_matrix(DTYPE_IQ4_NL, bytes(iq4_256))),
        meta={"dtype": "IQ4_NL", "shape": [256, 32]},
    )

    # Case 12: Q8_0 aligned N=288, K=32 (18 tiles of 16)
    q8_288 = bytearray()
    for b in range(288):
        q8_288.extend(struct.pack("<H", SAFE_F16_SCALES[(b + 5) % len(SAFE_F16_SCALES)]))
        q8_288.extend(rng.rand_bytes(32))
    pb.add_case(
        12, "q8_0_xetile16_n288_k32", OP_SOATILE16_REPACK, IKC_LO_OK,
        make_desc(DTYPE_Q8_0, 0, LAYOUT_SOATILE16_PLANAR, 1, 288, 32, 0, CF_STRICT_ZERO_PAD),
        bytes(q8_288), pack_f64_le(dequant_ggml_matrix(DTYPE_Q8_0, bytes(q8_288))),
        meta={"dtype": "Q8_0", "shape": [288, 32]},
    )

    # Negative controls
    pb.add_case(
        90, "neg_q4k_bad_k128", OP_DEQUANT, IKC_LO_ERR_BAD_ALIGN,
        make_desc(DTYPE_Q4_K, 0, LAYOUT_GGML_RAW, 1, 1, 128),
        bytes(144), b"", meta={"notes": "K=128 not multiple of 256"},
    )
    pb.add_case(
        91, "neg_q4k_xetile16_dirty_pad", OP_SOATILE16_REPACK, IKC_LO_ERR_BAD_PAD,
        make_desc(DTYPE_Q4_K, 0, LAYOUT_SOATILE16_PLANAR, 1, 33, 256, 0, CF_STRICT_ZERO_PAD | CF_CORRUPT_PAD_NEG),
        q4k_33, b"", meta={"notes": "Non-zero tail pad byte in row 33..47"},
    )
    bad_q5_0 = struct.pack("<HI", 0x7E00, 0) + bytes(16)
    pb.add_case(
        92, "neg_q5_0_nan_scale", OP_DEQUANT, IKC_LO_ERR_NAN_POISON,
        make_desc(DTYPE_Q5_0, 0, LAYOUT_GGML_RAW, 1, 1, 32),
        bad_q5_0, b"", meta={"notes": "FP16 d=0x7E00 (qNaN)"},
    )
    bad_q8_0 = struct.pack("<H", 0x7C00) + bytes(32)
    pb.add_case(
        93, "neg_q8_0_pos_inf_scale", OP_DEQUANT, IKC_LO_ERR_NAN_POISON,
        make_desc(DTYPE_Q8_0, 0, LAYOUT_GGML_RAW, 1, 1, 32),
        bad_q8_0, b"", meta={"notes": "FP16 d=0x7C00 (+Inf)"},
    )
    bad_iq4 = struct.pack("<H", 0xFC00) + bytes(16)
    pb.add_case(
        94, "neg_iq4nl_neg_inf_scale", OP_DEQUANT, IKC_LO_ERR_NAN_POISON,
        make_desc(DTYPE_IQ4_NL, 0, LAYOUT_GGML_RAW, 1, 1, 32),
        bad_iq4, b"", meta={"notes": "FP16 d=0xFC00 (-Inf)"},
    )
    pb.add_case(
        95, "neg_xetile16_bad_dtype_fnuz", OP_SOATILE16_REPACK, IKC_LO_ERR_BAD_DTYPE,
        make_desc(DTYPE_FP8_E4M3FNUZ, 0, LAYOUT_SOATILE16_PLANAR, 1, 16, 32),
        bytes(512), b"", meta={"notes": "Unsupported dtype rejected fail-closed"},
    )

    return pb.build(), {
        "file": "q_gguf_legacy_v2.ikcvec",
        "pack_id": PACK_ID_Q_GGUF_LEGACY,
        "num_cases": len(pb.entries),
        "cases": pb.manifest_cases,
    }


def build_ocp_mx_pack() -> tuple[bytes, dict[str, Any]]:
    rng = SplitMix64(0x4F43504D_58202701)
    pb = PackBuilder(PACK_ID_OCP_MX, flags=0x3)

    # Case 1: MXFP4 raw/split N=33, K=128 (k_blocks=4)
    # Input = packed_e2m1 (33*64=2112 B) + rowmajor_ue8m0 (33*4=132 B)
    ue8_pool = (0, 1, 2, 120, 126, 127, 128, 130, 140, 254)
    n1, k1 = 33, 128
    kb1 = k1 // 32
    p1 = bytearray()
    s1 = bytearray()
    g1: list[float] = []
    for r in range(n1):
        for kb in range(kb1):
            if r == 0 and kb == 0:
                blk_p = bytes([(2 * i) | ((2 * i + 1) << 4) for i in range(8)] * 2)
                e = 0  # 2^-127
            elif r == 0 and kb == 1:
                blk_p = bytes([0x7F] * 16)  # +6.0 / -6.0
                e = 127  # 1.0
            else:
                blk_p = rng.rand_bytes(16)
                e = ue8_pool[rng.rand_range(len(ue8_pool))]
            p1.extend(blk_p)
            s1.append(e)
            sc = ue8m0_to_f64(e)
            for b in blk_p:
                g1.append(E2M1_TABLE[b & 0x0F] * sc)
                g1.append(E2M1_TABLE[b >> 4] * sc)
    pb.add_case(
        1, "mxfp4_n33_k128_swizzled", OP_DEQUANT, IKC_LO_OK,
        make_desc(DTYPE_OCP_MXFP4, DTYPE_UE8M0, LAYOUT_MX_INTERLEAVE_128X4, 1, n1, k1, 0, CF_USE_UE8M0_DOMAIN),
        bytes(p1) + bytes(s1), pack_f64_le(g1), shape_flags=1,
        meta={"dtype": "OCP_MXFP4", "shape": [n1, k1], "notes": "All 16 E2M1 codes, UE8M0=0/1/127/254"},
    )

    # Case 2: MXFP8 E4M3FN N=33, K=128 (finite values incl. 0x00, 0x80, 0x01, 0x7E, 0xFE)
    e4m3_pool = (0x00, 0x80, 0x01, 0x07, 0x08, 0x38, 0x40, 0x7E, 0x81, 0xB8, 0xFE)
    e2 = bytearray()
    s2 = bytearray()
    g2: list[float] = []
    for r in range(33):
        for kb in range(4):
            if r == 0 and kb == 0:
                eb = bytes([e4m3_pool[i % len(e4m3_pool)] for i in range(32)])
                e = 127
            else:
                eb = bytes(
                    (b if (b & 0x7F) != 0x7F else 0x7E) for b in rng.rand_bytes(32)
                )
                e = ue8_pool[rng.rand_range(len(ue8_pool))]
            e2.extend(eb)
            s2.append(e)
            sc = ue8m0_to_f64(e)
            for v in eb:
                g2.append(fp8_e4m3fn_to_f64(v) * sc)
    pb.add_case(
        2, "mxfp8_e4m3fn_n33_k128", OP_DEQUANT, IKC_LO_OK,
        make_desc(DTYPE_OCP_MXFP8, DTYPE_FP8_E4M3FN, LAYOUT_MX_INTERLEAVE_128X4, 1, 33, 128, 0, CF_USE_UE8M0_DOMAIN),
        bytes(e2) + bytes(s2), pack_f64_le(g2), shape_flags=1,
        meta={"dtype": "OCP_MXFP8_E4M3FN", "shape": [33, 128], "notes": "0x00,-0x80,subnorm 0x01,max 448.0"},
    )

    # Case 3: MXFP8 E5M2 N=17, K=128 (finite values incl. 0x00, 0x80, 0x01, 0x7B, 0xFB)
    e5m2_pool = (0x00, 0x80, 0x01, 0x03, 0x04, 0x3C, 0x40, 0x7B, 0x81, 0xBC, 0xFB)
    e3 = bytearray()
    s3 = bytearray()
    g3: list[float] = []
    for r in range(17):
        for kb in range(4):
            if r == 0 and kb == 0:
                eb = bytes([e5m2_pool[i % len(e5m2_pool)] for i in range(32)])
                e = 127
            else:
                eb = bytes(
                    (b if (b & 0x7C) != 0x7C else 0x7B) for b in rng.rand_bytes(32)
                )
                e = ue8_pool[rng.rand_range(len(ue8_pool))]
            e3.extend(eb)
            s3.append(e)
            sc = ue8m0_to_f64(e)
            for v in eb:
                g3.append(fp8_e5m2_to_f64(v) * sc)
    pb.add_case(
        3, "mxfp8_e5m2_n17_k128", OP_DEQUANT, IKC_LO_OK,
        make_desc(DTYPE_OCP_MXFP8, DTYPE_FP8_E5M2, LAYOUT_MX_INTERLEAVE_128X4, 1, 17, 128, 0, CF_USE_UE8M0_DOMAIN),
        bytes(e3) + bytes(s3), pack_f64_le(g3), shape_flags=1,
        meta={"dtype": "OCP_MXFP8_E5M2", "shape": [17, 128], "notes": "Finite E5M2 incl. 57344.0"},
    )

    # Case 4: NVFP4 (gs=16, E4M3FN block scale + FP32 tensor scale = 0.125)
    # Input = packed_e2m1 (33*32=1056) + e4m3fn_scales (33*4=132) + tensor_scale_f32 (4 B)
    n4, k4 = 33, 64
    kb4 = k4 // 16
    ts4 = 0.125
    p4 = bytearray()
    s4 = bytearray()
    g4: list[float] = []
    for r in range(n4):
        for kb in range(kb4):
            blk_p = rng.rand_bytes(8)
            sb = e4m3_pool[(r * kb4 + kb) % len(e4m3_pool)]
            p4.extend(blk_p)
            s4.append(sb)
            comb = fp8_e4m3fn_to_f64(sb) * ts4
            for b in blk_p:
                g4.append(E2M1_TABLE[b & 0x0F] * comb)
                g4.append(E2M1_TABLE[b >> 4] * comb)
    pb.add_case(
        4, "nvfp4_n33_k64_swizzled", OP_DEQUANT, IKC_LO_OK,
        make_desc(DTYPE_NVFP4, DTYPE_FP8_E4M3FN, LAYOUT_MX_INTERLEAVE_128X4, 1, n4, k4, 0, CF_USE_E4M3FN_DOMAIN),
        bytes(p4) + bytes(s4) + struct.pack("<f", ts4), pack_f64_le(g4), shape_flags=1,
        meta={"dtype": "NVFP4", "shape": [n4, k4], "tensor_scale": ts4, "notes": "scale=0, -0, subnormal 0x01, 448.0"},
    )

    # Case 5: NVFP4 with global tensor_scale = 0.0f
    p5 = rng.rand_bytes(4 * 16)
    s5 = bytes([0x38, 0x40, 0x7E, 0x01, 0x00, 0x80, 0x3C, 0x38])
    g5 = [
        (E2M1_TABLE[p5[r * 16 + kb * 8 + i // 2] & 0x0F if i % 2 == 0 else p5[r * 16 + kb * 8 + i // 2] >> 4]
         * (fp8_e4m3fn_to_f64(s5[r * 2 + kb]) * 0.0))
        for r in range(4) for kb in range(2) for i in range(16)
    ]
    pb.add_case(
        5, "nvfp4_zero_tensor_scale", OP_DEQUANT, IKC_LO_OK,
        make_desc(DTYPE_NVFP4, DTYPE_FP8_E4M3FN, LAYOUT_ROW_MAJOR, 1, 4, 32, 0, CF_USE_E4M3FN_DOMAIN),
        p5 + s5 + struct.pack("<f", 0.0), pack_f64_le(g5),
        meta={"dtype": "NVFP4", "shape": [4, 32], "tensor_scale": 0.0},
    )

    # Case 6: FlashInfer#4087 row-shuffled N=256, K=512 (k_blocks=16) 128x4 scale interleave
    n6, kb6 = 256, 16
    rm6 = bytes(b if b != 255 else 254 for b in rng.rand_bytes(n6 * kb6))
    # Deterministic non-trivial bijection (stride-17 mod 256 is coprime to 256!)
    perm6 = [(r * 17 + 53) % n6 for r in range(n6)]
    shuf_rm6 = bytearray(n6 * kb6)
    for dst_r, src_r in enumerate(perm6):
        shuf_rm6[dst_r * kb6 : (dst_r + 1) * kb6] = rm6[src_r * kb6 : (src_r + 1) * kb6]
    gold6 = swizzle_128x4(n6, kb6, bytes(shuf_rm6), pad_byte=0)
    inp6 = rm6 + struct.pack(f"<{n6}I", *perm6)
    pb.add_case(
        6, "flashinfer_4087_row_shuffle_n256_k512", OP_MX_ROW_SHUFFLE_128X4, IKC_LO_OK,
        make_desc(DTYPE_UE8M0, DTYPE_UE8M0, LAYOUT_MX_INTERLEAVE_128X4, 1, n6, kb6, 0, CF_HAS_ROW_PERM | CF_STRICT_ZERO_PAD | CF_USE_UE8M0_DOMAIN | CF_SCALE_ONLY_OP),
        inp6, gold6,
        meta={"issue": "FlashInfer#4087", "rows": n6, "k_blocks": kb6, "k_elems_mxfp8": kb6 * 32},
    )

    # Cases 7..11: Unaligned & aligned N in {33, 129, 255, 256, 288}, k_blocks=5 (unaligned K4)
    for idx, n_val in enumerate((33, 129, 255, 256, 288), start=7):
        kb_val = 5
        rm = bytes(b if b != 255 else 254 for b in rng.rand_bytes(n_val * kb_val))
        gold = swizzle_128x4(n_val, kb_val, rm, pad_byte=0)
        pb.add_case(
            idx, f"mx_128x4_n{n_val}_kb{kb_val}", OP_MX_INTERLEAVE_128X4, IKC_LO_OK,
            make_desc(DTYPE_UE8M0, DTYPE_UE8M0, LAYOUT_MX_INTERLEAVE_128X4, 1, n_val, kb_val, 0, CF_STRICT_ZERO_PAD | CF_USE_UE8M0_DOMAIN | CF_SCALE_ONLY_OP),
            rm, gold, shape_flags=1 if (n_val % 128 != 0) else 0,
            meta={"rows": n_val, "k_blocks": kb_val, "swizzled_bytes": len(gold)},
        )

    # Case 12: FlashInfer#3604 batched unaligned B=3, M=17, k_blocks=8 (K=256)
    b12, m12, kb12 = 3, 17, 8
    rm12 = bytes(b if b != 255 else 254 for b in rng.rand_bytes(b12 * m12 * kb12))
    gold12 = bytearray()
    for bi in range(b12):
        sl = rm12[bi * m12 * kb12 : (bi + 1) * m12 * kb12]
        gold12.extend(swizzle_128x4(m12, kb12, sl, pad_byte=0))
    pb.add_case(
        12, "flashinfer_3604_batched_b3_m17_k256", OP_MX_BATCHED_128X4, IKC_LO_OK,
        make_desc(DTYPE_UE8M0, DTYPE_UE8M0, LAYOUT_MX_INTERLEAVE_128X4, b12, m12, kb12, 0, CF_STRICT_ZERO_PAD | CF_USE_UE8M0_DOMAIN | CF_SCALE_ONLY_OP),
        rm12, bytes(gold12), shape_flags=1,
        meta={"issue": "FlashInfer#3604", "batch": b12, "rows": m12, "k_blocks": kb12, "swizzled_bytes": len(gold12)},
    )

    # Case 13: vllm-torchtpu#3895 MoE intermediate K=2880 -> 2944 zero-padding (MXFP4)
    r13, kin13, kpad13 = 8, 2880, 2944
    w_in13 = rng.rand_bytes(r13 * (kin13 // 2))
    s_in13 = bytes(b if b != 255 else 254 for b in rng.rand_bytes(r13 * (kin13 // 32)))
    w_out13 = bytearray()
    s_out13 = bytearray()
    for r in range(r13):
        w_out13.extend(w_in13[r * (kin13 // 2) : (r + 1) * (kin13 // 2)])
        w_out13.extend(bytes((kpad13 - kin13) // 2))
        s_out13.extend(s_in13[r * (kin13 // 32) : (r + 1) * (kin13 // 32)])
        s_out13.extend(bytes((kpad13 - kin13) // 32))
    pb.add_case(
        13, "vllm_torchtpu_3895_moe_k2880_to_2944", OP_MX_PAD_MOE_K, IKC_LO_OK,
        make_desc(DTYPE_OCP_MXFP4, DTYPE_UE8M0, LAYOUT_ROW_MAJOR, 1, r13, kin13, kpad13, CF_REQUIRE_ALIGNED_K4 | CF_USE_UE8M0_DOMAIN),
        w_in13 + s_in13, bytes(w_out13) + bytes(s_out13),
        meta={"issue": "vllm-torchtpu#3895", "rows": r13, "k_in": kin13, "k_pad": kpad13},
    )

    # Negative controls
    rm_neg = bytes([((i * 7 + 3) % 254) for i in range(33 * 5)])
    swiz_neg = bytearray(swizzle_128x4(33, 5, rm_neg, pad_byte=0))
    # Case 90: row-major scales where 128x4 expected (zero-padded to same length)
    rm_as_swiz = rm_neg + bytes(len(swiz_neg) - len(rm_neg))
    pb.add_case(
        90, "neg_rowmajor_vs_128x4_mismatch", OP_MX_INTERLEAVE_128X4, IKC_LO_ERR_LAYOUT_MISMATCH,
        make_desc(DTYPE_UE8M0, DTYPE_UE8M0, LAYOUT_MX_INTERLEAVE_128X4, 1, 33, 5, 0, CF_CORRUPT_ROWMAJOR_NEG | CF_STRICT_ZERO_PAD | CF_USE_UE8M0_DOMAIN | CF_SCALE_ONLY_OP),
        rm_neg + rm_as_swiz, b"",
        meta={"issue": "FlashInfer#4087", "notes": "Row-major buffer passed to 128x4 verifier"},
    )
    # Case 91: corrupted pad byte
    bad_pad = bytearray(swiz_neg)
    bad_pad[-1] = 0x5A
    pb.add_case(
        91, "neg_128x4_dirty_pad_byte", OP_MX_DEINTERLEAVE_128X4, IKC_LO_ERR_BAD_PAD,
        make_desc(DTYPE_UE8M0, DTYPE_UE8M0, LAYOUT_MX_INTERLEAVE_128X4, 1, 33, 5, 0, CF_CORRUPT_PAD_NEG | CF_STRICT_ZERO_PAD | CF_USE_UE8M0_DOMAIN | CF_SCALE_ONLY_OP),
        bytes(bad_pad), b"", meta={"notes": "Non-zero tail pad byte in swizzled 128x4 tile"},
    )
    # Case 92: unaligned N=33 with REQUIRE_ALIGNED_ROWS
    pb.add_case(
        92, "neg_128x4_unaligned_n33_strict", OP_MX_INTERLEAVE_128X4, IKC_LO_ERR_BAD_ALIGN,
        make_desc(DTYPE_UE8M0, DTYPE_UE8M0, LAYOUT_MX_INTERLEAVE_128X4, 1, 33, 5, 0, CF_REQUIRE_ALIGNED_ROWS | CF_USE_UE8M0_DOMAIN | CF_SCALE_ONLY_OP),
        rm_neg, b"", meta={"notes": "N=33 rejected when REQUIRE_ALIGNED_ROWS set"},
    )
    # Case 93: unpadded buffer too small
    pb.add_case(
        93, "neg_128x4_unpadded_buf_too_small", OP_MX_INTERLEAVE_128X4, IKC_LO_ERR_BUFFER_TOO_SMALL,
        make_desc(DTYPE_UE8M0, DTYPE_UE8M0, LAYOUT_MX_INTERLEAVE_128X4, 1, 33, 5, 0, CF_SUB_SHORT_BUF_NEG | CF_USE_UE8M0_DOMAIN | CF_SCALE_ONLY_OP),
        rm_neg, b"", meta={"issue": "FlashInfer#3604", "notes": "Unpadded length < 1024 B swizzled tile"},
    )
    # Case 94: MXFP8 passed CDNA3 E4M3FNUZ
    pb.add_case(
        94, "neg_mxfp8_reject_e4m3fnuz", OP_DEQUANT, IKC_LO_ERR_BAD_DTYPE,
        make_desc(DTYPE_OCP_MXFP8, DTYPE_FP8_E4M3FNUZ, LAYOUT_ROW_MAJOR, 1, 1, 32, 0, CF_USE_UE8M0_DOMAIN),
        bytes(32 + 1), b"", meta={"notes": "OCP MXFP8 rejects CDNA3 E4M3FNUZ"},
    )
    # Case 95: NVFP4 passed UE8M0 scale tag
    pb.add_case(
        95, "neg_nvfp4_reject_ue8m0_scale", OP_DEQUANT, IKC_LO_ERR_BAD_DTYPE,
        make_desc(DTYPE_NVFP4, DTYPE_UE8M0, LAYOUT_ROW_MAJOR, 1, 1, 32, 0, CF_USE_E4M3FN_DOMAIN),
        bytes(16 + 2 + 4), b"", meta={"notes": "NVFP4 requires E4M3FN scale, rejects UE8M0"},
    )
    # Case 96: MXFP4 UE8M0=255 (NaN)
    pb.add_case(
        96, "neg_mxfp4_ue8m0_255_nan", OP_DEQUANT, IKC_LO_ERR_NAN_POISON,
        make_desc(DTYPE_OCP_MXFP4, DTYPE_UE8M0, LAYOUT_ROW_MAJOR, 1, 1, 32, 0, CF_USE_UE8M0_DOMAIN),
        bytes(16) + bytes([255]), b"", meta={"notes": "UE8M0=255 NaN rejected fail-closed"},
    )
    # Case 97: NVFP4 E4M3FN=0x7F (NaN)
    pb.add_case(
        97, "neg_nvfp4_e4m3fn_nan_scale", OP_DEQUANT, IKC_LO_ERR_NAN_POISON,
        make_desc(DTYPE_NVFP4, DTYPE_FP8_E4M3FN, LAYOUT_ROW_MAJOR, 1, 1, 16, 0, CF_USE_E4M3FN_DOMAIN),
        bytes(8) + bytes([0x7F]) + struct.pack("<f", 1.0), b"",
        meta={"notes": "E4M3FN=0x7F NaN scale rejected fail-closed"},
    )
    # Case 98: MXFP8 E5M2=0x7C (+Inf)
    pb.add_case(
        98, "neg_mxfp8_e5m2_inf_elem", OP_DEQUANT, IKC_LO_ERR_NAN_POISON,
        make_desc(DTYPE_OCP_MXFP8, DTYPE_FP8_E5M2, LAYOUT_ROW_MAJOR, 1, 1, 32, 0, CF_USE_UE8M0_DOMAIN),
        bytes([0x7C] + [0] * 31) + bytes([127]), b"",
        meta={"notes": "E5M2=0x7C +Inf rejected fail-closed"},
    )
    # Case 99: pad_moe_k with scale_pad_byte=0xFF
    pb.add_case(
        99, "neg_pad_moe_k_nan_pad_byte", OP_MX_PAD_MOE_K, IKC_LO_ERR_NAN_POISON,
        make_desc(DTYPE_OCP_MXFP4, DTYPE_UE8M0, LAYOUT_ROW_MAJOR, 1, 1, 32, 128, CF_REQUIRE_ALIGNED_K4 | CF_USE_UE8M0_DOMAIN),
        bytes(16 + 1), b"", meta={"notes": "scale_pad_byte=0xFF rejected fail-closed"},
    )

    return pb.build(), {
        "file": "ocp_mx_v2.ikcvec",
        "pack_id": PACK_ID_OCP_MX,
        "num_cases": len(pb.entries),
        "cases": pb.manifest_cases,
    }


def main() -> int:
    VECTORS_DIR.mkdir(parents=True, exist_ok=True)
    p1_bytes, p1_meta = build_q_gguf_legacy_pack()
    p2_bytes, p2_meta = build_ocp_mx_pack()

    packs = [
        (p1_bytes, p1_meta),
        (p2_bytes, p2_meta),
    ]
    manifest_packs: list[dict[str, Any]] = []
    total_pack_bytes = 0
    for blob, meta in packs:
        out_path = VECTORS_DIR / meta["file"]
        out_path.write_bytes(blob)
        entry = dict(meta)
        entry["bytes"] = len(blob)
        entry["sha256"] = hashlib.sha256(blob).hexdigest()
        entry["crc32c"] = f"0x{crc32c(blob):08x}"
        manifest_packs.append(entry)
        total_pack_bytes += len(blob)

    manifest = {
        "schema": "ikcvec2-manifest/v1",
        "ticket": "I4",
        "license": "MIT-0",
        "tolerance_status": "[MODEL_ASSUMPTION] — no vendor silicon receipts claimed",
        "tolerance_envelopes": {
            "exact_int_no_fma": {"max_ulp": 0, "max_abs_err": 0.0, "is_model_assumption": True},
            "mlx_affine_f16": {"max_abs_err": 1.0e-2, "max_rel_rms": 1.0e-3, "min_sqnr_db": 60.0, "is_model_assumption": True},
            "ocp_mx_cpu_ref": {"max_ulp": 2, "max_abs_err": 1.0e-6, "max_rel_rms": 1.0e-6, "min_sqnr_db": 80.0, "is_model_assumption": True},
        },
        "total_pack_bytes": total_pack_bytes,
        "packs": manifest_packs,
    }
    manifest_text = json.dumps(manifest, indent=2, sort_keys=False) + "\n"
    manifest_path = VECTORS_DIR / "manifest.json"
    manifest_path.write_text(manifest_text, encoding="utf-8")

    total_dir_bytes = sum(p.stat().st_size for p in VECTORS_DIR.iterdir() if p.is_file())
    if total_dir_bytes >= MAX_TOTAL_BYTES:
        raise RuntimeError(f"vectors/ size {total_dir_bytes} exceeds {MAX_TOTAL_BYTES} bytes")
    print(f"Generated {len(manifest_packs)} packs, total vectors/ = {total_dir_bytes} bytes (< {MAX_TOTAL_BYTES})")
    for mp in manifest_packs:
        print(f"  {mp['file']}: {mp['bytes']} B, {mp['num_cases']} cases, sha256={mp['sha256']}")
    print(f"  manifest.json: {manifest_path.stat().st_size} B, sha256={hashlib.sha256(manifest_text.encode('utf-8')).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
