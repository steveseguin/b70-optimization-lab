#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT-0

Deterministic generator for the BACKLOG K5 reference binary test vector packs
(`vectors/*.ikcvec` + `vectors/manifest.json`) in IKCVEC2 format.

Uses Python 3 stdlib ONLY (zero third-party packages, zero compiler calls).
Total output in `vectors/` is strictly enforced below 1 MiB.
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
MAX_TOTAL_BYTES = 1024 * 1024  # Strict < 1 MiB budget

MAGIC = b"IKCVEC2\x00"
VEC_VERSION = 2
ENDIAN_TAG = 0x01020304
PACK_ID_K5 = 105  # [MODEL_ASSUMPTION] matches K5_VEC_PACK_S8X8_PREFILL
HDR_BYTES = 64
CASE_BYTES = 64
ALIGN_BYTES = 64

VEC_FLAG_HAS_SPARSE_INT = 1 << 0
VEC_FLAG_HAS_NEG_CONTROL = 1 << 1

CASE_FLAG_ODD_SHAPE = 1 << 0
CASE_FLAG_OVERFLOW_OR_INF = 1 << 1
CASE_FLAG_SPARSE_EXACT = 1 << 2
CASE_FLAG_UNALIGNED = 1 << 3
CASE_FLAG_NEG_CONTROL = 1 << 4
CASE_FLAG_SATURATE_I32 = 1 << 5

# Ops
OP_PACK_16R8X1C = 1
OP_DOT_S8S8_I32 = 2
OP_GEMM_S8S8_F64 = 3
OP_TILE_MAP = 4
OP_GUARD_CHECK = 5

# Targets
SKU_UNKNOWN = 0
SKU_BMG_G31_B70 = 1
SKU_BMG_G31_B65 = 2
SKU_BMG_G21_B60 = 3
SKU_BMG_G21_B580 = 4
SKU_BMG_G21_B50 = 5

# Modes
ALIGN_ANY = 0
ALIGN_HW_2D_BLOCK = 1
ALIGN_HW_FULL_TILE = 2

ACC_FAIL_CLOSED_I32 = 0
ACC_SATURATE_I32 = 1

# Status codes (must match k5_s8x8_guard.h exactly)
K5_OK = 0
K5_ERR_BAD_TARGET = -3
K5_ERR_BAD_SHAPE = -4
K5_ERR_BAD_STRIDE = -5
K5_ERR_BAD_ALIGN = -6
K5_ERR_INT32_OVERFLOW = -8
K5_ERR_NONFINITE = -9
K5_ERR_XE2_GRF256_WG512_CRASH = -14
K5_ERR_XE2_GRF128_WG1024 = -15
K5_ERR_BAD_NUM_SG = -16
K5_ERR_LOCAL256_REJECTED = -17
K5_ERR_SLM_FORBIDDEN = -19
K5_ERR_SPILL_NONZERO = -20
K5_ERR_EXTRA_VRAM_FORBIDDEN = -21
K5_ERR_BAD_DPAS_A_OPERAND = -22
K5_ERR_W4A4_FORBIDDEN = -23
K5_ERR_FP64_SPV_FORBIDDEN = -24
K5_ERR_OOB_TILE = -26

ZE_HAZARD_0X78000013 = 0x78000013
I32_MIN = -(1 << 31)
I32_MAX = (1 << 31) - 1

SKU_TABLE: dict[int, tuple[int, int]] = {
    # sku -> (xe_core_count, l2_strip_cap_bytes)
    SKU_BMG_G31_B70: (32, 8 * 1024 * 1024),
    SKU_BMG_G31_B65: (20, 8 * 1024 * 1024),
    SKU_BMG_G21_B60: (20, 6 * 1024 * 1024),
    SKU_BMG_G21_B580: (20, 6 * 1024 * 1024),
    SKU_BMG_G21_B50: (16, 6 * 1024 * 1024),
}


def _make_crc32c_table() -> list[int]:
    poly = 0x82F63B78
    tbl: list[int] = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = ((c >> 1) ^ poly) if (c & 1) else (c >> 1)
        tbl.append(c & 0xFFFFFFFF)
    return tbl


_CRC32C_TBL = _make_crc32c_table()


def crc32c(data: bytes, seed: int = 0) -> int:
    crc = (seed ^ 0xFFFFFFFF) & 0xFFFFFFFF
    for b in data:
        crc = _CRC32C_TBL[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (crc ^ 0xFFFFFFFF) & 0xFFFFFFFF


class XorShift64Star:
    """Deterministic PRNG independent of Python version / hash seed."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        x = self.state
        x ^= (x >> 12) & 0xFFFFFFFFFFFFFFFF
        x ^= (x << 25) & 0xFFFFFFFFFFFFFFFF
        x ^= (x >> 27) & 0xFFFFFFFFFFFFFFFF
        self.state = x
        return (x * 2685821657736338717) & 0xFFFFFFFFFFFFFFFF

    def next_i8(self) -> int:
        v = self.next_u64() & 0xFF
        return v - 256 if v >= 128 else v


def align_up(x: int, a: int) -> int:
    r = x % a
    return x if r == 0 else x + (a - r)


def pack_i8_list(vals: list[int]) -> bytes:
    return struct.pack(f"<{len(vals)}b", *vals)


def pack_16r8x1c_tile(
    b_rows: list[list[int]], N: int, K: int, n0: int, k0: int
) -> bytes:
    words: list[int] = []
    for k_group in range(8):
        base_k = k_group * 4
        for n_local in range(16):
            w = 0
            if n_local < (N - n0):
                row = b_rows[n0 + n_local]
                for b in range(4):
                    k_off = base_k + b
                    if k_off < (K - k0):
                        u8 = row[k0 + k_off] & 0xFF
                        w |= u8 << (b * 8)
            words.append(w)
    return struct.pack("<128I", *words)


def make_row_major_bytes(rows: list[list[int]], stride: int, pad_byte: int = 0x5A) -> bytes:
    out = bytearray()
    pad_i8 = pad_byte - 256 if pad_byte >= 128 else pad_byte
    for row in rows:
        out.extend(struct.pack(f"<{len(row)}b", *row))
        if stride > len(row):
            out.extend(struct.pack("b", pad_i8) * (stride - len(row)))
    return bytes(out)


def gemm_ref_f64_bytes(
    a_rows: list[list[int]],
    b_rows: list[list[int]],
    a_scale: list[float],
    b_scale: list[float],
    M: int,
    N: int,
    K: int,
) -> bytes:
    out = bytearray()
    for m in range(M):
        as_m = a_scale[m]
        ra = a_rows[m]
        for n in range(N):
            rb = b_rows[n]
            acc = sum(ra[k] * rb[k] for k in range(K))
            assert I32_MIN <= acc <= I32_MAX
            val = (float(acc) * as_m) * b_scale[n]
            assert math.isfinite(val)
            out.extend(struct.pack("<d", val))
    return bytes(out)


def ref_wave_slots(sku: int, grf: int, simd: int, wg: int, launch_wgs: int) -> tuple[int, int]:
    xc = SKU_TABLE[sku][0]
    t_per_xc = 32 if grf == 256 else 64
    sgs = wg // simd
    ws = (xc * t_per_xc) // sgs
    k_fold = 2 if (launch_wgs > ws and launch_wgs <= (3 * ws) // 2) else 1
    return ws, k_fold


def ref_tile_map_golden(
    sku: int, M: int, N: int, group_m: int, pid: int, sg_id: int
) -> bytes:
    gm = 8 if group_m == 0 else group_m
    num_m_tiles = (M + 255) // 256
    num_n_tiles = (N + 127) // 128
    total_wgs = num_m_tiles * num_n_tiles
    group_wgs = gm * num_n_tiles
    group_id = pid // group_wgs
    first_m = group_id * gm
    cur_gm = min(num_m_tiles - first_m, gm)
    in_group = pid % group_wgs
    tile_m = first_m + (in_group % cur_gm)
    tile_n = in_group // cur_gm
    sg_m = sg_id >> 2
    sg_n = sg_id & 3
    m0 = tile_m * 256 + sg_m * 32
    n0 = tile_n * 128 + sg_n * 32
    valid_m = 0 if m0 >= M else min(32, M - m0)
    valid_n = 0 if n0 >= N else min(32, N - n0)
    ws, kf = ref_wave_slots(sku, 256, 16, 512, total_wgs)
    return struct.pack(
        "<17I",
        num_m_tiles,
        num_n_tiles,
        total_wgs,
        tile_m,
        tile_n,
        sg_m,
        sg_n,
        m0,
        n0,
        valid_m,
        valid_n,
        1 if valid_m < 32 else 0,
        1 if valid_n < 32 else 0,
        ws,
        kf,
        64,
        192,
    )


def pack_guard_desc(
    target: int = SKU_BMG_G31_B70,
    grf_size: int = 256,
    simd_size: int = 16,
    wg_size: int = 512,
    num_sg: int = 32,
    sg_m: int = 8,
    sg_n: int = 4,
    slm_bytes: int = 0,
    spill_bytes: int = 0,
    private_bytes: int = 0,
    scratch_bytes: int = 0,
    launch_wgs: int = 32,
    extra_vram: int = 0,
    short_a: int = 1,
    w4a4: int = 0,
    fp64_spv: int = 0,
) -> bytes:
    buf = struct.pack(
        "<12IQ3I",
        target,
        grf_size,
        simd_size,
        wg_size,
        num_sg,
        sg_m,
        sg_n,
        slm_bytes,
        spill_bytes,
        private_bytes,
        scratch_bytes,
        launch_wgs,
        extra_vram,
        short_a,
        w4a4,
        fp64_spv,
    )
    return buf + b"\x00" * (128 - len(buf))


def pack_guard_golden(
    status: int,
    ze_hazard: int = 0,
    threads_per_xc: int = 0,
    wave_slots: int = 0,
    acc_grfs: int = 0,
    headroom_grfs: int = 0,
    k_fold: int = 0,
) -> bytes:
    return struct.pack(
        "<i6I", status, ze_hazard, threads_per_xc, wave_slots, acc_grfs, headroom_grfs, k_fold
    )


class PackBuilder:
    def __init__(self, pack_id: int, flags: int) -> None:
        self.pack_id = pack_id
        self.flags = flags
        self.blob = bytearray(HDR_BYTES)
        self.cases: list[bytes] = []

    def append_aligned(self, data: bytes) -> int:
        pad = align_up(len(self.blob), ALIGN_BYTES) - len(self.blob)
        if pad:
            self.blob.extend(b"\x00" * pad)
        off = len(self.blob)
        self.blob.extend(data)
        return off

    def add_case(
        self,
        case_id: int,
        op: int,
        expected_status: int,
        shape_flags: int,
        desc: bytes,
        inp: bytes,
        golden: bytes,
        reuse_input_off: int | None = None,
        reuse_input_len: int | None = None,
    ) -> int:
        assert len(desc) in (64, 128)
        desc_off = self.append_aligned(desc)
        if reuse_input_off is not None:
            in_off = reuse_input_off
            in_len = reuse_input_len if reuse_input_len is not None else len(inp)
        else:
            in_off = self.append_aligned(inp)
            in_len = len(inp)
        gold_off = self.append_aligned(golden)
        gold_len = len(golden)
        gold_crc = crc32c(golden) if gold_len > 0 else 0
        entry = struct.pack(
            "<IIiIQQQQQII",
            case_id,
            op,
            expected_status,
            shape_flags,
            desc_off,
            in_off,
            in_len,
            gold_off,
            gold_len,
            gold_crc,
            0,
        )
        assert len(entry) == CASE_BYTES
        self.cases.append(entry)
        return in_off

    def build(self) -> bytes:
        toc_off = self.append_aligned(b"".join(self.cases))
        payload_bytes = len(self.blob) - HDR_BYTES
        hdr_no_crc = struct.pack(
            "<8sIIIIIIQQ16s",
            MAGIC,
            VEC_VERSION,
            ENDIAN_TAG,
            self.pack_id,
            len(self.cases),
            self.flags,
            0,
            payload_bytes,
            toc_off,
            b"\x00" * 16,
        )
        hcrc = crc32c(hdr_no_crc)
        hdr = hdr_no_crc[:28] + struct.pack("<I", hcrc) + hdr_no_crc[32:]
        self.blob[0:HDR_BYTES] = hdr
        return bytes(self.blob)


def build_pack_16r8x1c_and_gemm() -> tuple[bytes, dict[str, Any]]:
    pb = PackBuilder(PACK_ID_K5, VEC_FLAG_HAS_SPARSE_INT | VEC_FLAG_HAS_NEG_CONTROL)
    rng = XorShift64Star(0x58585F3136523831)
    dummy64 = b"\x00" * 64

    # Case 1: Normal aligned full 16r8x1c tile (includes -128, -127, -1, 0, +1, +127)
    extremes = [-128, -127, -64, -1, 0, 1, 63, 127]
    b1 = [
        [extremes[(r + c) % len(extremes)] if r < 2 else rng.next_i8() for c in range(32)]
        for r in range(16)
    ]
    desc1 = struct.pack("<6IQQ24s", 16, 32, 0, 0, ALIGN_HW_2D_BLOCK, 0, 64, 0x1000, b"\x00" * 24)
    pb.add_case(1, OP_PACK_16R8X1C, K5_OK, 0, desc1, make_row_major_bytes(b1, 64), pack_16r8x1c_tile(b1, 16, 32, 0, 0))

    # Case 2: Sparse unit-impulse permutation trap
    b2 = [[0 for _ in range(32)] for _ in range(16)]
    b2[13][29] = 127
    b2[2][7] = -128
    b2[0][3] = -1
    b2[15][31] = 42
    desc2 = struct.pack("<6IQQ24s", 16, 32, 0, 0, ALIGN_HW_2D_BLOCK, 0, 64, 0x2000, b"\x00" * 24)
    pb.add_case(
        2, OP_PACK_16R8X1C, K5_OK, CASE_FLAG_SPARSE_EXACT,
        desc2, make_row_major_bytes(b2, 64), pack_16r8x1c_tile(b2, 16, 32, 0, 0),
    )

    # Case 3: Unaligned tail (N=11, K=29, ldb=32, base=0x1003) -> HW zero-fill check
    b3 = [[rng.next_i8() for _ in range(29)] for _ in range(11)]
    desc3 = struct.pack("<6IQQ24s", 11, 29, 0, 0, ALIGN_ANY, 0, 32, 0x1003, b"\x00" * 24)
    pb.add_case(
        3, OP_PACK_16R8X1C, K5_OK, CASE_FLAG_ODD_SHAPE | CASE_FLAG_UNALIGNED,
        desc3, make_row_major_bytes(b3, 32, 0x7F), pack_16r8x1c_tile(b3, 11, 29, 0, 0),
    )

    # Case 4: Offset sub-tile (N=37, K=64, n0=16, k0=32) HW_2D_BLOCK
    b4 = [[rng.next_i8() for _ in range(64)] for _ in range(37)]
    desc4 = struct.pack("<6IQQ24s", 37, 64, 16, 32, ALIGN_HW_2D_BLOCK, 0, 64, 0x4000, b"\x00" * 24)
    pb.add_case(
        4, OP_PACK_16R8X1C, K5_OK, CASE_FLAG_ODD_SHAPE,
        desc4, make_row_major_bytes(b4, 64), pack_16r8x1c_tile(b4, 37, 64, 16, 32),
    )

    # Case 5: Neg control — bad stride (ldb=16 < K=32)
    desc5 = struct.pack("<6IQQ24s", 16, 32, 0, 0, ALIGN_ANY, 0, 16, 0x1000, b"\x00" * 24)
    pb.add_case(5, OP_PACK_16R8X1C, K5_ERR_BAD_STRIDE, CASE_FLAG_NEG_CONTROL, desc5, dummy64, b"")

    # Case 6: Neg control — unaligned pitch (ldb=48) under HW_2D_BLOCK
    desc6 = struct.pack("<6IQQ24s", 16, 32, 0, 0, ALIGN_HW_2D_BLOCK, 0, 48, 0x1000, b"\x00" * 24)
    pb.add_case(6, OP_PACK_16R8X1C, K5_ERR_BAD_ALIGN, CASE_FLAG_NEG_CONTROL | CASE_FLAG_UNALIGNED, desc6, dummy64, b"")

    # Case 7: Neg control — unaligned base (0x1020) under HW_2D_BLOCK
    desc7 = struct.pack("<6IQQ24s", 16, 32, 0, 0, ALIGN_HW_2D_BLOCK, 0, 64, 0x1020, b"\x00" * 24)
    pb.add_case(7, OP_PACK_16R8X1C, K5_ERR_BAD_ALIGN, CASE_FLAG_NEG_CONTROL | CASE_FLAG_UNALIGNED, desc7, dummy64, b"")

    # Case 8: Neg control — K=30 (not multiple of 4) under HW_2D_BLOCK
    desc8 = struct.pack("<6IQQ24s", 16, 30, 0, 0, ALIGN_HW_2D_BLOCK, 0, 64, 0x1000, b"\x00" * 24)
    pb.add_case(8, OP_PACK_16R8X1C, K5_ERR_BAD_SHAPE, CASE_FLAG_NEG_CONTROL | CASE_FLAG_ODD_SHAPE, desc8, dummy64, b"")

    # Case 9: Exact -128 * -128 dot (K=32 => +524288)
    desc9 = struct.pack("<2I56s", 32, ACC_FAIL_CLOSED_I32, b"\x00" * 56)
    pb.add_case(
        9, OP_DOT_S8S8_I32, K5_OK, 0,
        desc9, bytes([0x80]) * 64, struct.pack("<iIq", 524288, 0, 524288),
    )

    # Case 10: Exact -128 * +127 dot (K=32 => -520192)
    desc10 = struct.pack("<2I56s", 32, ACC_FAIL_CLOSED_I32, b"\x00" * 56)
    pb.add_case(
        10, OP_DOT_S8S8_I32, K5_OK, 0,
        desc10, bytes([0x80]) * 32 + bytes([0x7F]) * 32, struct.pack("<iIq", -520192, 0, -520192),
    )

    # Case 11: Exact just-below INT32_MAX (K=131071, -128 * -128 => 2,147,467,264)
    k11 = 131071
    desc11 = struct.pack("<2I56s", k11, ACC_FAIL_CLOSED_I32, b"\x00" * 56)
    pb.add_case(
        11, OP_DOT_S8S8_I32, K5_OK, CASE_FLAG_OVERFLOW_OR_INF,
        desc11, bytes([0x80]) * (2 * k11), struct.pack("<iIq", k11 * 16384, 0, k11 * 16384),
    )

    # Case 12: Neg control — INT32 positive overflow (K=131072, -128 * -128 => 2,147,483,648)
    k12 = 131072
    pos_ovf_in = bytes([0x80]) * (2 * k12)
    desc12 = struct.pack("<2I56s", k12, ACC_FAIL_CLOSED_I32, b"\x00" * 56)
    in12_off = pb.add_case(
        12, OP_DOT_S8S8_I32, K5_ERR_INT32_OVERFLOW, CASE_FLAG_OVERFLOW_OR_INF | CASE_FLAG_NEG_CONTROL,
        desc12, pos_ovf_in, b"",
    )

    # Case 13: Positive INT32 saturation (reuses case 12 input buffer => 0 extra bytes!)
    desc13 = struct.pack("<2I56s", k12, ACC_SATURATE_I32, b"\x00" * 56)
    pb.add_case(
        13, OP_DOT_S8S8_I32, K5_OK, CASE_FLAG_OVERFLOW_OR_INF | CASE_FLAG_SATURATE_I32,
        desc13, b"", struct.pack("<iIq", I32_MAX, 1, k12 * 16384),
        reuse_input_off=in12_off, reuse_input_len=len(pos_ovf_in),
    )

    # Case 14: Neg control — INT32 negative overflow (K=132105, -128 * +127 => -2,147,498,880 < INT32_MIN)
    k14 = 132105
    neg_ovf_in = bytes([0x80]) * k14 + bytes([0x7F]) * k14
    desc14 = struct.pack("<2I56s", k14, ACC_FAIL_CLOSED_I32, b"\x00" * 56)
    in14_off = pb.add_case(
        14, OP_DOT_S8S8_I32, K5_ERR_INT32_OVERFLOW, CASE_FLAG_OVERFLOW_OR_INF | CASE_FLAG_NEG_CONTROL,
        desc14, neg_ovf_in, b"",
    )

    # Case 15: Negative INT32 saturation (reuses case 14 input buffer)
    desc15 = struct.pack("<2I56s", k14, ACC_SATURATE_I32, b"\x00" * 56)
    pb.add_case(
        15, OP_DOT_S8S8_I32, K5_OK, CASE_FLAG_OVERFLOW_OR_INF | CASE_FLAG_SATURATE_I32,
        desc15, b"", struct.pack("<iIq", I32_MIN, 1, k14 * (-16256)),
        reuse_input_off=in14_off, reuse_input_len=len(neg_ovf_in),
    )

    def pack_gemm_input(
        a_rows: list[list[int]],
        b_rows: list[list[int]],
        lda: int,
        ldb: int,
        a_sc: list[float],
        b_sc: list[float],
        pad_byte: int = 0x5A,
    ) -> bytes:
        ab = make_row_major_bytes(a_rows, lda, pad_byte)
        ab += b"\x00" * (align_up(len(ab), 8) - len(ab))
        bb = make_row_major_bytes(b_rows, ldb, pad_byte)
        bb += b"\x00" * (align_up(len(bb), 8) - len(bb))
        sb = struct.pack(f"<{len(a_sc)}d", *a_sc) + struct.pack(f"<{len(b_sc)}d", *b_sc)
        return ab + bb + sb

    # Case 16: Normal aligned GEMM (M=16, N=32, K=64)
    M16, N16, K16 = 16, 32, 64
    a16 = [[rng.next_i8() for _ in range(K16)] for _ in range(M16)]
    b16 = [[rng.next_i8() for _ in range(K16)] for _ in range(N16)]
    asc16 = [((m + 1) / 16.0) * (1.0 if m % 2 == 0 else -0.5) for m in range(M16)]
    bsc16 = [((n + 3) / 128.0) * (1.0 if n % 3 != 0 else -0.25) for n in range(N16)]
    desc16 = struct.pack("<6I5Q", M16, N16, K16, ALIGN_HW_2D_BLOCK, ACC_FAIL_CLOSED_I32, 0, 64, 64, 32, 0x1000, 0x4000)
    pb.add_case(
        16, OP_GEMM_S8S8_F64, K5_OK, 0,
        desc16, pack_gemm_input(a16, b16, 64, 64, asc16, bsc16),
        gemm_ref_f64_bytes(a16, b16, asc16, bsc16, M16, N16, K16),
    )

    # Case 17: All (-128 * -128) GEMM tile (M=8, N=16, K=32)
    M17, N17, K17 = 8, 16, 32
    a17 = [[-128 for _ in range(K17)] for _ in range(M17)]
    b17 = [[-128 for _ in range(K17)] for _ in range(N17)]
    asc17 = [0.0078125 * (m + 1) for m in range(M17)]  # exact 2^-7 multiples
    bsc17 = [0.00390625 * (n + 1) for n in range(N17)]  # exact 2^-8 multiples
    desc17 = struct.pack("<6I5Q", M17, N17, K17, ALIGN_HW_2D_BLOCK, ACC_FAIL_CLOSED_I32, 0, 64, 64, 16, 0x8000, 0x9000)
    pb.add_case(
        17, OP_GEMM_S8S8_F64, K5_OK, CASE_FLAG_SPARSE_EXACT,
        desc17, pack_gemm_input(a17, b17, 64, 64, asc17, bsc17),
        gemm_ref_f64_bytes(a17, b17, asc17, bsc17, M17, N17, K17),
    )

    # Case 18: Odd/unaligned shape GEMM (M=13, N=19, K=37, lda=41, ldb=43, ldc=23, garbage padding)
    M18, N18, K18 = 13, 19, 37
    a18 = [[rng.next_i8() for _ in range(K18)] for _ in range(M18)]
    b18 = [[rng.next_i8() for _ in range(K18)] for _ in range(N18)]
    asc18 = [0.125 * (m - 6) for m in range(M18)]
    bsc18 = [0.0625 * (n - 9) for n in range(N18)]
    desc18 = struct.pack("<6I5Q", M18, N18, K18, ALIGN_ANY, ACC_FAIL_CLOSED_I32, 0, 41, 43, 23, 0x1005, 0x2007)
    pb.add_case(
        18, OP_GEMM_S8S8_F64, K5_OK, CASE_FLAG_ODD_SHAPE | CASE_FLAG_UNALIGNED,
        desc18, pack_gemm_input(a18, b18, 41, 43, asc18, bsc18, pad_byte=0x7E),
        gemm_ref_f64_bytes(a18, b18, asc18, bsc18, M18, N18, K18),
    )

    # Case 19: Neg control — bad stride (lda=16 < K=32)
    desc19 = struct.pack("<6I5Q", 8, 16, 32, ALIGN_ANY, ACC_FAIL_CLOSED_I32, 0, 16, 64, 16, 0x1000, 0x2000)
    in19 = pack_gemm_input([[0] * 16 for _ in range(8)], [[0] * 64 for _ in range(16)], 16, 64, [1.0] * 8, [1.0] * 16)
    pb.add_case(19, OP_GEMM_S8S8_F64, K5_ERR_BAD_STRIDE, CASE_FLAG_NEG_CONTROL, desc19, in19, b"")

    # Case 20: Neg control — NaN scale
    asc20 = [1.0] * 8
    asc20[3] = math.nan
    desc20 = struct.pack("<6I5Q", 8, 16, 32, ALIGN_HW_2D_BLOCK, ACC_FAIL_CLOSED_I32, 0, 64, 64, 16, 0x1000, 0x2000)
    in20 = pack_gemm_input([[1] * 32 for _ in range(8)], [[1] * 32 for _ in range(16)], 64, 64, asc20, [1.0] * 16)
    pb.add_case(20, OP_GEMM_S8S8_F64, K5_ERR_NONFINITE, CASE_FLAG_NEG_CONTROL | CASE_FLAG_OVERFLOW_OR_INF, desc20, in20, b"")

    # Case 21: Neg control — unaligned base_b_addr under HW_2D_BLOCK
    desc21 = struct.pack("<6I5Q", 8, 16, 32, ALIGN_HW_2D_BLOCK, ACC_FAIL_CLOSED_I32, 0, 64, 64, 16, 0x1000, 0x1010)
    in21 = pack_gemm_input([[1] * 32 for _ in range(8)], [[1] * 32 for _ in range(16)], 64, 64, [1.0] * 8, [1.0] * 16)
    pb.add_case(21, OP_GEMM_S8S8_F64, K5_ERR_BAD_ALIGN, CASE_FLAG_NEG_CONTROL | CASE_FLAG_UNALIGNED, desc21, in21, b"")

    # Case 22: Neg control — FP64 output overflow (1e200 * 1e200 * acc -> +Inf)
    desc22 = struct.pack("<6I5Q", 8, 16, 32, ALIGN_HW_2D_BLOCK, ACC_FAIL_CLOSED_I32, 0, 64, 64, 16, 0x1000, 0x2000)
    in22 = pack_gemm_input([[1] * 32 for _ in range(8)], [[1] * 32 for _ in range(16)], 64, 64, [1e200] * 8, [1e200] * 16)
    pb.add_case(22, OP_GEMM_S8S8_F64, K5_ERR_NONFINITE, CASE_FLAG_NEG_CONTROL | CASE_FLAG_OVERFLOW_OR_INF, desc22, in22, b"")

    data = pb.build()
    meta = {"num_cases": len(pb.cases), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    return data, meta


def build_pack_tile_and_guard() -> tuple[bytes, dict[str, Any]]:
    pb = PackBuilder(PACK_ID_K5, VEC_FLAG_HAS_NEG_CONTROL)

    def tile_desc(
        sku: int, M: int, N: int, K: int, gm: int,
        sg_m: int, sg_n: int, wg: int, simd: int, grf: int,
        pid: int, sg_id: int, align_mode: int,
        lda: int, ldb: int, ldc: int,
        ba: int = 0x10000, bb: int = 0x20000, bc: int = 0x30000,
    ) -> bytes:
        buf = struct.pack(
            "<14I6Q",
            sku, M, N, K, gm, sg_m, sg_n, wg, simd, grf, pid, sg_id, align_mode, 0,
            lda, ldb, ldc, ba, bb, bc,
        )
        return buf + b"\x00" * (128 - len(buf))

    # Case 101: B70 full-tile Local=512 (8x4)
    pb.add_case(
        101, OP_TILE_MAP, K5_OK, 0,
        tile_desc(SKU_BMG_G31_B70, 2048, 1024, 4096, 8, 8, 4, 512, 16, 256, 19, 29, ALIGN_HW_FULL_TILE, 4096, 4096, 1024),
        b"", ref_tile_map_golden(SKU_BMG_G31_B70, 2048, 1024, 8, 19, 29),
    )
    # Case 102: B580 tail tile (M=257, N=129, HW_2D_BLOCK)
    pb.add_case(
        102, OP_TILE_MAP, K5_OK, CASE_FLAG_ODD_SHAPE,
        tile_desc(SKU_BMG_G21_B580, 257, 129, 64, 0, 8, 4, 512, 16, 256, 3, 5, ALIGN_HW_2D_BLOCK, 64, 64, 129),
        b"", ref_tile_map_golden(SKU_BMG_G21_B580, 257, 129, 0, 3, 5),
    )
    # Case 103: B50 wave-folding k_fold=2 (total_wgs = 3*8 = 24, wave_slots = 16)
    pb.add_case(
        103, OP_TILE_MAP, K5_OK, 0,
        tile_desc(SKU_BMG_G21_B50, 768, 1024, 128, 8, 8, 4, 512, 16, 256, 7, 12, ALIGN_HW_FULL_TILE, 128, 128, 1024),
        b"", ref_tile_map_golden(SKU_BMG_G21_B50, 768, 1024, 8, 7, 12),
    )
    # Case 104: Neg control — Local=256 (4x4 SGs, Trap #16)
    pb.add_case(
        104, OP_TILE_MAP, K5_ERR_LOCAL256_REJECTED, CASE_FLAG_NEG_CONTROL,
        tile_desc(SKU_BMG_G31_B70, 512, 512, 64, 8, 4, 4, 256, 16, 256, 0, 0, ALIGN_HW_FULL_TILE, 64, 64, 512),
        b"", b"",
    )
    # Case 105: Neg control — grf=256, wg=1024 (0x78000013)
    pb.add_case(
        105, OP_TILE_MAP, K5_ERR_XE2_GRF256_WG512_CRASH, CASE_FLAG_NEG_CONTROL,
        tile_desc(SKU_BMG_G31_B70, 512, 512, 64, 8, 16, 4, 1024, 16, 256, 0, 0, ALIGN_HW_FULL_TILE, 64, 64, 512),
        b"", b"",
    )
    # Case 106: Neg control — bad stride ldb < K
    pb.add_case(
        106, OP_TILE_MAP, K5_ERR_BAD_STRIDE, CASE_FLAG_NEG_CONTROL,
        tile_desc(SKU_BMG_G31_B70, 512, 512, 128, 8, 8, 4, 512, 16, 256, 0, 0, ALIGN_ANY, 128, 64, 512),
        b"", b"",
    )
    # Case 107: Neg control — unaligned base_b_addr
    pb.add_case(
        107, OP_TILE_MAP, K5_ERR_BAD_ALIGN, CASE_FLAG_NEG_CONTROL | CASE_FLAG_UNALIGNED,
        tile_desc(SKU_BMG_G21_B60, 256, 128, 64, 8, 8, 4, 512, 16, 256, 0, 0, ALIGN_HW_2D_BLOCK, 64, 64, 128, 0x10000, 0x20010, 0x30000),
        b"", b"",
    )
    # Case 108: Neg control — pid out of bounds
    pb.add_case(
        108, OP_TILE_MAP, K5_ERR_OOB_TILE, CASE_FLAG_NEG_CONTROL,
        tile_desc(SKU_BMG_G31_B70, 256, 128, 64, 8, 8, 4, 512, 16, 256, 1, 0, ALIGN_HW_FULL_TILE, 64, 64, 128),
        b"", b"",
    )

    # Guard check valid SKUs (201..205)
    for idx, (sku, launch_wgs) in enumerate(
        [
            (SKU_BMG_G31_B70, 40),   # 32 slots -> k_fold = 2
            (SKU_BMG_G31_B65, 20),   # 20 slots -> k_fold = 1
            (SKU_BMG_G21_B60, 28),   # 20 slots -> k_fold = 2
            (SKU_BMG_G21_B580, 64),  # 20 slots -> k_fold = 1 (> 1.5x)
            (SKU_BMG_G21_B50, 16),   # 16 slots -> k_fold = 1
        ],
        start=201,
    ):
        ws, kf = ref_wave_slots(sku, 256, 16, 512, launch_wgs)
        pb.add_case(
            idx, OP_GUARD_CHECK, K5_OK, 0,
            pack_guard_desc(target=sku, launch_wgs=launch_wgs),
            b"", pack_guard_golden(K5_OK, 0, 32, ws, 64, 192, kf),
        )

    # Guard check negative controls (210..221)
    neg_guards = [
        (210, dict(grf_size=256, wg_size=1024, num_sg=64, sg_m=8, sg_n=8), K5_ERR_XE2_GRF256_WG512_CRASH, ZE_HAZARD_0X78000013, 0),
        (211, dict(grf_size=256, wg_size=528, num_sg=33, sg_m=11, sg_n=3), K5_ERR_XE2_GRF256_WG512_CRASH, ZE_HAZARD_0X78000013, 0),
        (212, dict(grf_size=128, wg_size=2048, num_sg=128, sg_m=16, sg_n=8), K5_ERR_XE2_GRF128_WG1024, 0, 0),
        (213, dict(wg_size=256, num_sg=16, sg_m=4, sg_n=4), K5_ERR_LOCAL256_REJECTED, 0, 32),
        (214, dict(num_sg=16, sg_m=4, sg_n=4), K5_ERR_BAD_NUM_SG, 0, 32),
        (215, dict(slm_bytes=512), K5_ERR_SLM_FORBIDDEN, 0, 32),
        (216, dict(spill_bytes=16), K5_ERR_SPILL_NONZERO, 0, 32),
        (217, dict(extra_vram=64), K5_ERR_EXTRA_VRAM_FORBIDDEN, 0, 32),
        (218, dict(short_a=0), K5_ERR_BAD_DPAS_A_OPERAND, 0, 32),
        (219, dict(w4a4=1), K5_ERR_W4A4_FORBIDDEN, 0, 32),
        (220, dict(fp64_spv=1), K5_ERR_FP64_SPV_FORBIDDEN, 0, 32),
        (221, dict(target=SKU_UNKNOWN), K5_ERR_BAD_TARGET, 0, 0),
    ]
    for cid, kw, exp_st, haz, t_xc in neg_guards:
        pb.add_case(
            cid, OP_GUARD_CHECK, exp_st, CASE_FLAG_NEG_CONTROL,
            pack_guard_desc(**kw),
            b"", pack_guard_golden(exp_st, haz, t_xc, 0, 0, 0, 0),
        )

    data = pb.build()
    meta = {"num_cases": len(pb.cases), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    return data, meta


def main() -> int:
    VECTORS_DIR.mkdir(parents=True, exist_ok=True)
    p1_data, p1_meta = build_pack_16r8x1c_and_gemm()
    p2_data, p2_meta = build_pack_tile_and_guard()

    p1_path = VECTORS_DIR / "k5_16r8x1c_and_gemm_v2.ikcvec"
    p2_path = VECTORS_DIR / "k5_tile_and_grf_guard_v2.ikcvec"
    p1_path.write_bytes(p1_data)
    p2_path.write_bytes(p2_data)

    manifest = {
        "schema": "k5.ikcvec.manifest.v1",
        "license": "MIT-0",
        "format": "IKCVEC2",
        "pack_id": PACK_ID_K5,
        "packs": [
            {"file": p1_path.name, **p1_meta},
            {"file": p2_path.name, **p2_meta},
        ],
        "total_ikcvec_bytes": len(p1_data) + len(p2_data),
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    manifest_path = VECTORS_DIR / "manifest.json"
    manifest_path.write_bytes(manifest_bytes)

    total_bytes = len(p1_data) + len(p2_data) + len(manifest_bytes)
    if total_bytes >= MAX_TOTAL_BYTES:
        raise RuntimeError(f"vectors/ exceeded 1 MiB budget: {total_bytes} bytes")
    print(f"Generated {p1_path.name}: {len(p1_data)} B ({p1_meta['num_cases']} cases)")
    print(f"Generated {p2_path.name}: {len(p2_data)} B ({p2_meta['num_cases']} cases)")
    print(f"Generated {manifest_path.name}: {len(manifest_bytes)} B")
    print(f"Total vectors/ bytes: {total_bytes} / {MAX_TOTAL_BYTES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
