#!/usr/bin/env python3
"""Pure-CPU reference tests for PRO-KV, KeepL0, and Gumbel clamp invariants.

Designed for fast-cpu-ci.yml (<2s, zero GPU, zero external dependencies).
Exercises:
  1. Existing repo Python helpers & C++-matched reference logic:
     - cli.b70_cli.planner._kv_rank_bytes (FP16 / Q8_0 / Q4_0 KV byte accounting)
     - arcane.serve.host_ram.estimate_kv_snapshot_bytes &
       estimate_deepseek41_kv_snapshot_bytes (f16 / q8_0 / hybrid / fp4)
     - arcane.serve.universal_server._sampling_command (domain & FP32 clamp checks)
     - Bit-exact Python oracle of arcane/include/kernels/sampling/xe2_sampler.hpp
       (philox4x32_10, uniform_from_bits, det_logf, gumbel_from_uniform, gumbel_score)
  2. Mathematical reference-oracle tests:
     - PRO-KV: sink+recent zero-corruption, outlier-channel precision retention,
       deterministic bit-exact quant/dequant roundtrip, monotonic error bounds vs FP64.
     - KeepL0: layer-0 exemption invariant, exact 1-layer VRAM accounting delta,
       and end-to-end numerical error reduction vs quantizing layer 0.
     - Gumbel clamp: u in (eps, 1 - eps) finiteness across extreme uniform draws,
       Gumbel-Softmax stability, T -> 0 greedy convergence, and valid in-vocab IDs.
"""
from __future__ import annotations

import hashlib
import math
import random
import struct
import sys
import unittest
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVE_DIR = REPO_ROOT / "arcane" / "serve"
CLI_DIR = REPO_ROOT / "cli"
for _p in (SERVE_DIR, CLI_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import host_ram  # noqa: E402
import universal_server as srv  # noqa: E402
from b70_cli import planner  # noqa: E402


# ---------------------------------------------------------------------------
# IEEE-754 scalar & block-quantization helpers (pure Python, deterministic)
# ---------------------------------------------------------------------------

def _f32(x: float) -> float:
    return struct.unpack("!f", struct.pack("!f", float(x)))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("!I", struct.pack("!f", float(x)))[0]


def _f32_from_bits(bits: int) -> float:
    return struct.unpack("!f", struct.pack("!I", bits & 0xFFFFFFFF))[0]


def _f16(x: float) -> float:
    return struct.unpack("!e", struct.pack("!e", float(x)))[0]


def _bf16(x: float) -> float:
    bits = _f32_bits(_f32(x))
    # Round-to-nearest-even from FP32 to BF16.
    lsb = (bits >> 16) & 1
    rounded = (bits + 0x7FFF + lsb) & 0xFFFF0000
    return _f32_from_bits(rounded)


def _round_half_away_from_zero(x: float) -> int:
    return int(math.floor(x + 0.5)) if x >= 0.0 else -int(math.floor(-x + 0.5))


def _quantize_q8_0_block(block: Sequence[float]) -> tuple[bytes, list[int]]:
    """Quantize up to 32 values to Q8_0 (2-byte FP16 scale + signed int8 [-127, 127])."""
    amax = max((abs(v) for v in block), default=0.0)
    scale = _f16(amax / 127.0) if amax > 0.0 else 0.0
    scale_bytes = struct.pack("!e", scale)
    if scale == 0.0:
        return scale_bytes, [0] * len(block)
    inv_scale = 1.0 / scale
    qs = [max(-127, min(127, _round_half_away_from_zero(v * inv_scale))) for v in block]
    return scale_bytes, qs


def _dequantize_q8_0_block(scale_bytes: bytes, qs: Sequence[int]) -> list[float]:
    scale = struct.unpack("!e", scale_bytes)[0]
    return [float(q) * scale for q in qs]


def _quantize_q4_0_block(block: Sequence[float]) -> tuple[bytes, bytes]:
    """Quantize up to 32 values to Q4_0 (2-byte FP16 scale + packed uint4 nibbles)."""
    amax = max((abs(v) for v in block), default=0.0)
    # Positive magnitude scale for symmetric [-8, 7] mapping via abs max / 7.5.
    scale = _f16(amax / 7.5) if amax > 0.0 else 0.0
    scale_bytes = struct.pack("!e", scale)
    if scale == 0.0:
        packed = bytes((0x88,) * ((len(block) + 1) // 2))
        return scale_bytes, packed
    inv_scale = 1.0 / scale
    nibbles = [max(0, min(15, _round_half_away_from_zero(v * inv_scale) + 8)) for v in block]
    if len(nibbles) % 2:
        nibbles.append(8)
    packed = bytes(((nibbles[i] & 0xF) | ((nibbles[i + 1] & 0xF) << 4)) for i in range(0, len(nibbles), 2))
    return scale_bytes, packed


def _dequantize_q4_0_block(scale_bytes: bytes, packed: bytes, length: int) -> list[float]:
    scale = struct.unpack("!e", scale_bytes)[0]
    out: list[float] = []
    for b in packed:
        out.append(float((b & 0xF) - 8) * scale)
        out.append(float(((b >> 4) & 0xF) - 8) * scale)
    return out[:length]


def _quantize_row_blocks(row: Sequence[float], dtype: str) -> bytes:
    """Serialize a vector using FP32, FP16, BF16, Q8_0, or Q4_0/INT4/FP4."""
    norm = dtype.upper()
    if norm == "FP32":
        return b"".join(struct.pack("!f", _f32(v)) for v in row)
    if norm == "FP16":
        return b"".join(struct.pack("!e", _f16(v)) for v in row)
    if norm == "BF16":
        return b"".join(struct.pack("!I", _f32_bits(_bf16(v)))[:2] for v in row)
    chunks: list[bytes] = []
    for off in range(0, len(row), 32):
        blk = row[off : off + 32]
        if norm == "Q8_0":
            sc, qs = _quantize_q8_0_block(blk)
            chunks.append(sc + struct.pack(f"!{len(qs)}b", *qs))
        elif norm in ("Q4_0", "INT4", "FP4"):
            sc, pk = _quantize_q4_0_block(blk)
            chunks.append(sc + pk)
        else:
            raise ValueError(f"Unsupported kv dtype: {dtype}")
    return b"".join(chunks)


def _dequantize_row_blocks(blob: bytes, length: int, dtype: str) -> list[float]:
    norm = dtype.upper()
    if norm == "FP32":
        return list(struct.unpack(f"!{length}f", blob))
    if norm == "FP16":
        return list(struct.unpack(f"!{length}e", blob))
    if norm == "BF16":
        return [_f32_from_bits(int.from_bytes(blob[2 * i : 2 * i + 2], "big") << 16) for i in range(length)]
    out: list[float] = []
    pos = 0
    remaining = length
    while remaining > 0:
        blk_len = min(32, remaining)
        sc = blob[pos : pos + 2]
        pos += 2
        if norm == "Q8_0":
            qs = struct.unpack(f"!{blk_len}b", blob[pos : pos + blk_len])
            pos += blk_len
            out.extend(_dequantize_q8_0_block(sc, qs))
        elif norm in ("Q4_0", "INT4", "FP4"):
            nbytes = (blk_len + 1) // 2
            pk = blob[pos : pos + nbytes]
            pos += nbytes
            out.extend(_dequantize_q4_0_block(sc, pk, blk_len))
        else:
            raise ValueError(f"Unsupported kv dtype: {dtype}")
        remaining -= blk_len
    return out


# ---------------------------------------------------------------------------
# PRO-KV reference oracle: sink + recent window + outlier-channel protection
# ---------------------------------------------------------------------------

def _select_outlier_channels(matrix: Sequence[Sequence[float]], top_k: int) -> set[int]:
    if top_k <= 0 or not matrix:
        return set()
    dim = len(matrix[0])
    col_peaks = [max(abs(row[c]) for row in matrix) for c in range(dim)]
    ranked = sorted(range(dim), key=lambda c: (-col_peaks[c], c))
    return set(ranked[: min(top_k, dim)])


def _pro_kv_roundtrip(
    matrix: Sequence[Sequence[float]],
    *,
    sink_len: int,
    window_len: int,
    middle_dtype: str = "Q4_0",
    protected_dtype: str = "FP16",
    outlier_channels: set[int] | None = None,
) -> tuple[list[list[float]], bytes]:
    """Compress & restore a (T, D) KV cache under PRO-KV protection rules.

    Positions [0, sink_len) and [T - window_len, T) stay in `protected_dtype`.
    Middle positions quantize residual channels in `middle_dtype` while keeping
    `outlier_channels` in `protected_dtype`. Returns (restored_matrix, payload_digest).
    """
    t_len = len(matrix)
    if t_len == 0:
        return [], b""
    dim = len(matrix[0])
    outliers = sorted(outlier_channels or set())
    outlier_set = set(outliers)
    residual_idx = [c for c in range(dim) if c not in outlier_set]
    recent_start = max(0, t_len - max(0, window_len))
    sink_end = min(t_len, max(0, sink_len))

    restored: list[list[float]] = []
    hasher = hashlib.sha256()
    for t, row in enumerate(matrix):
        is_protected = (t < sink_end) or (t >= recent_start)
        if is_protected:
            blob = _quantize_row_blocks(row, protected_dtype)
            hasher.update(b"P")
            hasher.update(blob)
            restored.append(_dequantize_row_blocks(blob, dim, protected_dtype))
        else:
            out_row = [0.0] * dim
            if outliers:
                out_vals = [row[c] for c in outliers]
                o_blob = _quantize_row_blocks(out_vals, protected_dtype)
                hasher.update(b"O")
                hasher.update(o_blob)
                for c, val in zip(outliers, _dequantize_row_blocks(o_blob, len(outliers), protected_dtype)):
                    out_row[c] = val
            if residual_idx:
                res_vals = [row[c] for c in residual_idx]
                r_blob = _quantize_row_blocks(res_vals, middle_dtype)
                hasher.update(b"R")
                hasher.update(r_blob)
                for c, val in zip(residual_idx, _dequantize_row_blocks(r_blob, len(residual_idx), middle_dtype)):
                    out_row[c] = val
            restored.append(out_row)
    return restored, hasher.digest()


def _causal_attention_fp64(
    q: Sequence[float],
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
) -> list[float]:
    """Exact FP64 single-query causal attention over keys[0..T-1], values[0..T-1]."""
    dim = len(q)
    scale = 1.0 / math.sqrt(float(dim))
    logits = [sum(q[d] * k[d] for d in range(dim)) * scale for k in keys]
    m = max(logits)
    exps = [math.exp(s - m) for s in logits]
    denom = sum(exps)
    weights = [e / denom for e in exps]
    return [sum(weights[t] * values[t][d] for t in range(len(keys))) for d in range(dim)]


# ---------------------------------------------------------------------------
# KeepL0 policy & VRAM / multi-layer error reference oracle
# ---------------------------------------------------------------------------

def _bytes_per_plane_row(width: int, dtype: str) -> int:
    norm = dtype.upper()
    if norm in ("FP16", "BF16"):
        return 2 * width
    if norm == "Q8_0":
        return ((width + 31) // 32) * 34
    if norm in ("Q4_0", "INT4", "FP4"):
        return ((width + 31) // 32) * 18
    raise ValueError(f"Unsupported KV dtype: {dtype}")


def _assign_layer_kv_dtypes(
    num_layers: int,
    aggressive_dtype: str,
    *,
    keep_l0: bool,
    l0_dtype: str = "FP16",
) -> list[str]:
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    agg = aggressive_dtype.upper()
    l0 = l0_dtype.upper()
    return [l0 if (keep_l0 and layer_idx == 0) else agg for layer_idx in range(num_layers)]


def _compute_kv_vram_bytes(
    num_layers: int,
    ctx: int,
    kv_heads: int,
    head_dim: int,
    value_dim: int,
    aggressive_dtype: str,
    *,
    keep_l0: bool,
    l0_dtype: str = "FP16",
) -> int:
    dtypes = _assign_layer_kv_dtypes(num_layers, aggressive_dtype, keep_l0=keep_l0, l0_dtype=l0_dtype)
    return sum(
        ctx * kv_heads * (_bytes_per_plane_row(head_dim, dt) + _bytes_per_plane_row(value_dim, dt))
        for dt in dtypes
    )


# ---------------------------------------------------------------------------
# Gumbel clamp & bit-exact xe2_sampler.hpp reference oracle
# ---------------------------------------------------------------------------

def _clamp_uniform_fp64(u: float, eps: float = 1e-12) -> float:
    return min(max(float(u), eps), 1.0 - eps)


def _clamp_uniform_fp32(u: float, eps: float = 2.0**-24) -> float:
    lo = _f32(eps)
    hi = _f32(1.0 - eps)
    assert 0.0 < lo < hi < 1.0
    return min(max(_f32(u), lo), hi)


def _gumbel_from_uniform_fp64(u: float, eps: float = 1e-12) -> float:
    uc = _clamp_uniform_fp64(u, eps)
    return -math.log(-math.log(uc))


def _gumbel_softmax_fp64(logits: Sequence[float], uniforms: Sequence[float], temp: float, eps: float = 1e-12) -> list[float]:
    if temp <= 0.0:
        raise ValueError("Gumbel-Softmax requires temp > 0")
    noisy = [(l + _gumbel_from_uniform_fp64(u, eps)) / temp for l, u in zip(logits, uniforms)]
    m = max(noisy)
    exps = [math.exp(x - m) for x in noisy]
    z = sum(exps)
    return [e / z for e in exps]


def _gumbel_max_pick(logits: Sequence[float], gumbel_noise: Sequence[float], temp: float) -> int:
    """Canonical max-shifted Gumbel-Max argmax; tie-breaks by ascending token ID."""
    live = [i for i, l in enumerate(logits) if math.isfinite(l)]
    if not live:
        return -1
    if temp <= 0.0:
        best_i = live[0]
        for i in live[1:]:
            if logits[i] > logits[best_i]:
                best_i = i
        return best_i
    gmax = max(logits[i] for i in live)
    inv_temp = 1.0 / temp
    best_i = live[0]
    best_score = (logits[best_i] - gmax) * inv_temp + gumbel_noise[best_i]
    for i in live[1:]:
        score = (logits[i] - gmax) * inv_temp + gumbel_noise[i]
        if score > best_score:
            best_score = score
            best_i = i
    return best_i


def _philox4x32_10(c0: int, c1: int, c2: int, c3: int, k0: int, k1: int) -> tuple[int, int, int, int]:
    """Bit-exact Python match for b70::sampler::philox4x32_10 in xe2_sampler.hpp."""
    m0 = 0xD2511F53
    m1 = 0xCD9E8D57
    w0 = 0x9E3779B9
    w1 = 0xBB67AE85
    mask32 = 0xFFFFFFFF
    c0, c1, c2, c3 = c0 & mask32, c1 & mask32, c2 & mask32, c3 & mask32
    k0, k1 = k0 & mask32, k1 & mask32
    for _ in range(10):
        p0 = m0 * c0
        p1 = m1 * c2
        hi0, lo0 = (p0 >> 32) & mask32, p0 & mask32
        hi1, lo1 = (p1 >> 32) & mask32, p1 & mask32
        c0 = (hi1 ^ c1 ^ k0) & mask32
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & mask32
        c3 = lo0
        k0 = (k0 + w0) & mask32
        k1 = (k1 + w1) & mask32
    return c0, c1, c2, c3


def _uniform_from_bits_xe2(r: int) -> float:
    """Bit-exact match for b70::sampler::uniform_from_bits in xe2_sampler.hpp."""
    return _f32(_f32(2 * ((r & 0xFFFFFFFF) >> 9) + 1) * _f32(1.0 / 16777216.0))


def _det_logf_xe2(x: float) -> float:
    """Bit-exact Python match for b70::sampler::det_logf in xe2_sampler.hpp."""
    b = _f32_bits(x)
    e = ((b >> 23) & 0xFF) - 127
    m = _f32_from_bits((b & 0x007FFFFF) | 0x3F800000)
    if m > _f32(1.41421356):
        m = _f32(m * _f32(0.5))
        e += 1
    f = _f32(m - _f32(1.0))
    s = _f32(f / _f32(_f32(2.0) + f))
    z = _f32(s * s)
    poly = _f32(
        _f32(0.33333333)
        + _f32(z * _f32(
            _f32(0.2)
            + _f32(z * _f32(
                _f32(0.14285715)
                + _f32(z * _f32(_f32(0.11111111) + _f32(z * _f32(0.09090909))))
            ))
        ))
    )
    poly = _f32(z * poly)
    s2 = _f32(s + s)
    lm = _f32(s2 + _f32(s2 * poly))
    fe = _f32(e)
    return _f32(_f32(fe * _f32(0.693145751953125)) + _f32(_f32(fe * _f32(1.428606765330187e-06)) + lm))


def _gumbel_from_uniform_xe2(u: float) -> float:
    return _f32(-_det_logf_xe2(_f32(-_det_logf_xe2(u))))


def _philox_gumbel_xe2(seed: int, abs_pos: int, vocab_id: int) -> float:
    r = _philox4x32_10(
        vocab_id,
        abs_pos & 0xFFFFFFFF,
        (abs_pos >> 32) & 0xFFFFFFFF,
        0x53414D50,
        seed & 0xFFFFFFFF,
        (seed >> 32) & 0xFFFFFFFF,
    )
    return _gumbel_from_uniform_xe2(_uniform_from_bits_xe2(r[0]))


# ---------------------------------------------------------------------------
# Test Suites
# ---------------------------------------------------------------------------

class TestRepoKvAndSamplingHelpers(unittest.TestCase):
    """Direct tests of existing repo Python planners, estimators, and sampler validators."""

    def test_planner_kv_rank_bytes_modes_and_1layer_delta(self) -> None:
        base_dims = {
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
        }
        ctx = 8192
        b_fp16 = planner._kv_rank_bytes(base_dims, ctx, ranks=1, dtype="FP16")
        b_q8 = planner._kv_rank_bytes(base_dims, ctx, ranks=1, dtype="Q8_0")
        b_q4 = planner._kv_rank_bytes(base_dims, ctx, ranks=1, dtype="Q4_0")
        self.assertIsNotNone(b_fp16)
        self.assertGreater(b_fp16, b_q8)
        self.assertGreater(b_q8, b_q4)

        # Verify exact 1-layer KeepL0 VRAM delta against planner._kv_rank_bytes.
        one_layer = dict(base_dims, num_hidden_layers=1)
        rest_layers = dict(base_dims, num_hidden_layers=31)
        b_keepl0_q4 = planner._kv_rank_bytes(one_layer, ctx, 1, "FP16") + planner._kv_rank_bytes(rest_layers, ctx, 1, "Q4_0")
        expected_delta = planner._kv_rank_bytes(one_layer, ctx, 1, "FP16") - planner._kv_rank_bytes(one_layer, ctx, 1, "Q4_0")
        self.assertEqual(b_keepl0_q4 - b_q4, expected_delta)
        # 1 layer x 8192 ctx x 8 kv_heads x (K+V): (2*128 - 4*18) per plane * 2 planes.
        self.assertEqual(expected_delta, 8192 * 8 * 2 * (2 * 128 - 4 * 18))

        # Absorbed MLA path (kv_lora_rank + rope_dim = 576).
        mla_dims = {"num_hidden_layers": 61, "kv_lora_rank": 512, "rope_dim": 64}
        m_fp16 = planner._kv_rank_bytes(mla_dims, 4096, 1, "FP16")
        m_q8 = planner._kv_rank_bytes(mla_dims, 4096, 1, "Q8_0")
        m_q4 = planner._kv_rank_bytes(mla_dims, 4096, 1, "Q4_0")
        self.assertGreater(m_fp16, m_q8)
        self.assertGreater(m_q8, m_q4)

    def test_host_ram_kv_snapshot_estimators_monotonic(self) -> None:
        geom = host_ram.KvSnapshotGeometry(n_full_layers=16, n_swa_layers=16, swa_window=1024, kv_dim=1024)
        b_f16 = host_ram.estimate_kv_snapshot_bytes(geom, "f16", 4096)
        b_hyb = host_ram.estimate_kv_snapshot_bytes(geom, "hybrid", 4096)
        b_q8 = host_ram.estimate_kv_snapshot_bytes(geom, "q8_0", 4096)
        self.assertGreater(b_f16, b_hyb)
        self.assertGreater(b_hyb, b_q8)
        self.assertIsNone(host_ram.estimate_kv_snapshot_bytes(geom, "unknown", 4096))

        # DeepSeek-V4.1 compressed-row FP4 vs FP16 snapshot accounting.
        ds_f16 = host_ram.estimate_deepseek41_kv_snapshot_bytes("f16", 1024, ep_ranks=6)
        ds_fp4 = host_ram.estimate_deepseek41_kv_snapshot_bytes("fp4", 1024, ep_ranks=6)
        self.assertEqual(ds_f16, (9 * 1280 * 1024) // 2)
        self.assertEqual(ds_fp4, (9 * 356 * 1024) // 2)
        self.assertGreater(ds_f16, ds_fp4)

    def test_universal_server_sampling_command_clamp_and_validation(self) -> None:
        # Greedy returns None (no Gumbel path triggered).
        self.assertIsNone(srv._sampling_command({"temperature": 0.0}))

        cmd = srv._sampling_command({"temperature": 0.7, "top_p": 0.95, "top_k": 40, "min_p": 0.05, "seed": 123})
        self.assertIsNotNone(cmd)
        self.assertTrue(cmd.startswith(b"S temp=0.7 "))
        self.assertTrue(cmd.endswith(b"seed=123\n"))

        # Reject non-finite, underflowing subnormal, and FP32-rounded min_p == 1.0.
        bad_requests = [
            {"temperature": float("nan")},
            {"temperature": float("inf")},
            {"temperature": float("-inf")},
            {"temperature": -0.1},
            {"temperature": 1e-40},
            {"top_p": 0.0},
            {"top_p": 1.0001},
            {"min_p": -1e-4},
            {"min_p": 1.0},
            {"min_p": 1.0 - 1e-8},  # Rounds to 1.0f in IEEE-754 float32!
            {"seed": -1},
            {"seed": 1 << 64},
        ]
        for req in bad_requests:
            with self.subTest(req=req):
                with self.assertRaises(srv.ChatRequestError):
                    srv._sampling_command(req)

    def test_xe2_sampler_philox_kat_and_open01_gumbel_finiteness(self) -> None:
        # Exact Philox-4x32-10 Known Answer Tests matching test_xe2_sampler.cpp.
        self.assertEqual(_philox4x32_10(0, 0, 0, 0, 0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8))
        self.assertEqual(
            _philox4x32_10(0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF),
            (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD),
        )
        self.assertEqual(
            _philox4x32_10(0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344, 0xA4093822, 0x299F31D0),
            (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
        )

        # Extreme uint32 draws never hit 0.0 or 1.0 and yield strictly finite Gumbel draws.
        for r in (0, 1, 511, 512, 0x7FFFFFFF, 0xFFFFFE00, 0xFFFFFFFF):
            u = _uniform_from_bits_xe2(r)
            self.assertGreater(u, 0.0)
            self.assertLess(u, 1.0)
            self.assertGreaterEqual(u, 2.0**-24)
            self.assertLessEqual(u, 1.0 - 2.0**-24)
            g = _gumbel_from_uniform_xe2(u)
            self.assertTrue(math.isfinite(g), f"Non-finite Gumbel for r={r:#x}: {g}")

        # Seed / high-word / position sensitivity & determinism.
        g_ref = _philox_gumbel_xe2(1, 2, 3)
        self.assertEqual(g_ref, _philox_gumbel_xe2(1, 2, 3))
        self.assertNotEqual(g_ref, _philox_gumbel_xe2(2, 2, 3))
        self.assertNotEqual(g_ref, _philox_gumbel_xe2(1, 2 + (1 << 32), 3))
        self.assertNotEqual(_philox_gumbel_xe2(1 << 40, 2, 3), _philox_gumbel_xe2(0, 2, 3))


class TestProKvReferenceInvariants(unittest.TestCase):
    """Reference-oracle tests for PRO-KV protected precision & quantization invariants."""

    def test_sink_and_recent_window_zero_corruption(self) -> None:
        rng = random.Random(202701)
        seq_len, dim = 40, 64
        kv = [[rng.uniform(-3.0, 3.0) for _ in range(dim)] for _ in range(seq_len)]
        sink_len, window_len = 4, 8

        restored_fp32, _ = _pro_kv_roundtrip(
            kv, sink_len=sink_len, window_len=window_len, middle_dtype="Q4_0", protected_dtype="FP32"
        )
        restored_fp16, _ = _pro_kv_roundtrip(
            kv, sink_len=sink_len, window_len=window_len, middle_dtype="Q4_0", protected_dtype="FP16"
        )

        protected_indices = list(range(sink_len)) + list(range(seq_len - window_len, seq_len))
        for t in protected_indices:
            expected_fp32 = [_f32(x) for x in kv[t]]
            expected_fp16 = [_f16(x) for x in kv[t]]
            self.assertEqual(restored_fp32[t], expected_fp32, f"Sink/recent token {t} corrupted in FP32 protected mode")
            self.assertEqual(restored_fp16[t], expected_fp16, f"Sink/recent token {t} corrupted in FP16 protected mode")

        # When seq_len <= sink_len + window_len, 100% of positions are protected with zero Q4 loss.
        short_kv = kv[:10]
        short_restored, _ = _pro_kv_roundtrip(
            short_kv, sink_len=4, window_len=8, middle_dtype="Q4_0", protected_dtype="FP32"
        )
        for t in range(len(short_kv)):
            self.assertEqual(short_restored[t], [_f32(x) for x in short_kv[t]])

    def test_outlier_channel_protection_reduces_error_vs_uniform_q4(self) -> None:
        rng = random.Random(202702)
        seq_len, dim = 48, 64
        outlier_cols = {3, 19, 41, 58}
        keys = []
        values = []
        for t in range(seq_len):
            k_row = [rng.gauss(0.0, 0.35) for _ in range(dim)]
            v_row = [rng.gauss(0.0, 0.35) for _ in range(dim)]
            for c in outlier_cols:
                k_row[c] = (1.0 if (t + c) % 2 == 0 else -1.0) * rng.uniform(28.0, 42.0)
                v_row[c] = (1.0 if (t * 3 + c) % 2 == 0 else -1.0) * rng.uniform(24.0, 36.0)
            keys.append(k_row)
            values.append(v_row)

        detected = _select_outlier_channels(keys, top_k=4)
        self.assertEqual(detected, outlier_cols)

        # Uniform Q4_0 across all channels/positions vs PRO-KV (sinks + window + outlier channels).
        k_unif, _ = _pro_kv_roundtrip(keys, sink_len=0, window_len=0, middle_dtype="Q4_0")
        v_unif, _ = _pro_kv_roundtrip(values, sink_len=0, window_len=0, middle_dtype="Q4_0")
        k_pro, _ = _pro_kv_roundtrip(
            keys, sink_len=4, window_len=8, middle_dtype="Q4_0", protected_dtype="FP16", outlier_channels=detected
        )
        v_pro, _ = _pro_kv_roundtrip(
            values, sink_len=4, window_len=8, middle_dtype="Q4_0", protected_dtype="FP16",
            outlier_channels=_select_outlier_channels(values, top_k=4),
        )

        def mse(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
            n = len(a) * len(a[0])
            return sum((a[i][j] - b[i][j]) ** 2 for i in range(len(a)) for j in range(len(a[0]))) / n

        self.assertLess(mse(keys, k_pro), mse(keys, k_unif) * 0.25)
        self.assertLess(mse(values, v_pro), mse(values, v_unif) * 0.25)

        # Verify downstream attention output L2 error against FP64 reference.
        q = [rng.gauss(0.0, 0.5) for _ in range(dim)]
        ref_out = _causal_attention_fp64(q, keys, values)
        unif_out = _causal_attention_fp64(q, k_unif, v_unif)
        pro_out = _causal_attention_fp64(q, k_pro, v_pro)

        err_unif = math.sqrt(sum((a - b) ** 2 for a, b in zip(ref_out, unif_out)))
        err_pro = math.sqrt(sum((a - b) ** 2 for a, b in zip(ref_out, pro_out)))
        self.assertLess(err_pro, err_unif * 0.35)
        self.assertLess(err_pro, 0.08)

    def test_deterministic_bit_exact_roundtrip_and_monotonic_bounds(self) -> None:
        for seed in (11, 29, 47):
            rng = random.Random(seed)
            seq_len, dim = 32, 64
            mat = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(seq_len)]
            outliers = _select_outlier_channels(mat, top_k=4)

            r_fp16_a, d_fp16_a = _pro_kv_roundtrip(mat, sink_len=32, window_len=0, protected_dtype="FP16")
            r_fp16_b, d_fp16_b = _pro_kv_roundtrip(mat, sink_len=32, window_len=0, protected_dtype="FP16")
            r_q8_a, d_q8_a = _pro_kv_roundtrip(mat, sink_len=0, window_len=0, middle_dtype="Q8_0")
            r_q8_b, d_q8_b = _pro_kv_roundtrip(mat, sink_len=0, window_len=0, middle_dtype="Q8_0")
            r_pro_a, d_pro_a = _pro_kv_roundtrip(
                mat, sink_len=4, window_len=6, middle_dtype="Q4_0", protected_dtype="FP16", outlier_channels=outliers
            )
            r_pro_b, d_pro_b = _pro_kv_roundtrip(
                mat, sink_len=4, window_len=6, middle_dtype="Q4_0", protected_dtype="FP16", outlier_channels=outliers
            )
            r_q4, _ = _pro_kv_roundtrip(mat, sink_len=0, window_len=0, middle_dtype="Q4_0")

            # Bit-exact determinism across runs.
            self.assertEqual(d_fp16_a, d_fp16_b)
            self.assertEqual(r_fp16_a, r_fp16_b)
            self.assertEqual(d_q8_a, d_q8_b)
            self.assertEqual(r_q8_a, r_q8_b)
            self.assertEqual(d_pro_a, d_pro_b)
            self.assertEqual(r_pro_a, r_pro_b)

            def rmse(recon: Sequence[Sequence[float]]) -> float:
                n = len(mat) * dim
                return math.sqrt(sum((mat[t][c] - recon[t][c]) ** 2 for t in range(len(mat)) for c in range(dim)) / n)

            e_fp16 = rmse(r_fp16_a)
            e_q8 = rmse(r_q8_a)
            e_pro = rmse(r_pro_a)
            e_q4 = rmse(r_q4)

            # Strict monotonic accuracy ordering & bounded FP64 error.
            self.assertLessEqual(e_fp16, e_q8)
            self.assertLessEqual(e_q8, e_pro)
            self.assertLessEqual(e_pro, e_q4)
            self.assertLess(e_fp16, 1e-3)
            self.assertLess(e_q8, 1.5e-2)
            self.assertLess(e_q4, 0.25)


class TestKeepL0ReferenceInvariants(unittest.TestCase):
    """Reference-oracle tests for KeepL0 (layer-0 precision exemption) invariants."""

    def test_layer0_exemption_policy_invariant(self) -> None:
        for l0_dt in ("FP16", "BF16", "Q8_0"):
            for agg_dt in ("Q4_0", "FP4", "INT4"):
                plan = _assign_layer_kv_dtypes(28, agg_dt, keep_l0=True, l0_dtype=l0_dt)
                self.assertEqual(plan[0], l0_dt)
                self.assertTrue(all(dt == agg_dt for dt in plan[1:]))

                unprotected = _assign_layer_kv_dtypes(28, agg_dt, keep_l0=False, l0_dtype=l0_dt)
                self.assertTrue(all(dt == agg_dt for dt in unprotected))

        # Edge case: single-layer model keeps sole layer 0 at l0_dtype.
        self.assertEqual(_assign_layer_kv_dtypes(1, "FP4", keep_l0=True, l0_dtype="FP16"), ["FP16"])

    def test_vram_accounting_exact_one_layer_delta(self) -> None:
        ctx, kv_heads, head_dim, value_dim = 16384, 8, 128, 128
        for num_layers in (1, 2, 16, 40):
            for l0_dt in ("FP16", "BF16", "Q8_0"):
                for agg_dt in ("Q4_0", "FP4", "INT4"):
                    with self.subTest(L=num_layers, l0=l0_dt, agg=agg_dt):
                        v_keep = _compute_kv_vram_bytes(
                            num_layers, ctx, kv_heads, head_dim, value_dim, agg_dt, keep_l0=True, l0_dtype=l0_dt
                        )
                        v_all_agg = _compute_kv_vram_bytes(
                            num_layers, ctx, kv_heads, head_dim, value_dim, agg_dt, keep_l0=False, l0_dtype=l0_dt
                        )
                        v_all_l0 = _compute_kv_vram_bytes(
                            num_layers, ctx, kv_heads, head_dim, value_dim, l0_dt, keep_l0=False, l0_dtype=l0_dt
                        )
                        one_layer_delta = ctx * kv_heads * (
                            (_bytes_per_plane_row(head_dim, l0_dt) - _bytes_per_plane_row(head_dim, agg_dt))
                            + (_bytes_per_plane_row(value_dim, l0_dt) - _bytes_per_plane_row(value_dim, agg_dt))
                        )
                        self.assertEqual(v_keep - v_all_agg, one_layer_delta)
                        self.assertGreater(one_layer_delta, 0)
                        if num_layers >= 2:
                            self.assertLess(v_keep, v_all_l0)
                        else:
                            self.assertEqual(v_keep, v_all_l0)

    def test_keepl0_reduces_l0_and_end_to_end_error_vs_quantized_l0(self) -> None:
        rng = random.Random(202703)
        num_layers, seq_len, dim = 4, 24, 64

        # Build deterministic projections & KV caches; Layer 0 carries high-sensitivity sink/outlier structure.
        layers_k = []
        layers_v = []
        queries = [rng.gauss(0.0, 0.4) for _ in range(dim)]
        for l_idx in range(num_layers):
            amp = 20.0 if l_idx == 0 else 1.2
            ks = [[rng.gauss(0.0, 0.6) for _ in range(dim)] for _ in range(seq_len)]
            vs = [[rng.gauss(0.0, 0.6) for _ in range(dim)] for _ in range(seq_len)]
            if l_idx == 0:
                # Inject sharp sink/outlier channel at Layer 0 where aggressive Q4 quantization hurts most.
                for t in range(seq_len):
                    ks[t][0] = amp * (1.0 if t == 0 else -0.5)
                    vs[t][0] = amp * (1.0 if t == 0 else 0.25)
            layers_k.append(ks)
            layers_v.append(vs)

        def run_stack(dtypes: Sequence[str]) -> tuple[list[float], list[float]]:
            state = list(queries)
            l0_out: list[float] = []
            for l_idx, dt in enumerate(dtypes):
                ks = [
                    _dequantize_row_blocks(_quantize_row_blocks(row, dt), dim, dt)
                    for row in layers_k[l_idx]
                ]
                vs = [
                    _dequantize_row_blocks(_quantize_row_blocks(row, dt), dim, dt)
                    for row in layers_v[l_idx]
                ]
                attn = _causal_attention_fp64(state, ks, vs)
                if l_idx == 0:
                    l0_out = attn
                # Residual update carried to next layer.
                state = [0.75 * s + 0.5 * a for s, a in zip(state, attn)]
            return l0_out, state

        ref_l0, ref_final = run_stack(["FP32"] * num_layers)
        all_q4_l0, all_q4_final = run_stack(_assign_layer_kv_dtypes(num_layers, "Q4_0", keep_l0=False))

        def l2_err(a: Sequence[float], b: Sequence[float]) -> float:
            return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

        err_all_q4_l0 = l2_err(ref_l0, all_q4_l0)
        err_all_q4_final = l2_err(ref_final, all_q4_final)

        for l0_dt in ("FP16", "BF16", "Q8_0"):
            keep_l0, keep_final = run_stack(_assign_layer_kv_dtypes(num_layers, "Q4_0", keep_l0=True, l0_dtype=l0_dt))
            self.assertLess(l2_err(ref_l0, keep_l0), err_all_q4_l0 * 0.25)
            self.assertLess(l2_err(ref_final, keep_final), err_all_q4_final * 0.5)


class TestGumbelClampReferenceInvariants(unittest.TestCase):
    """Reference-oracle tests for Gumbel-Max / Gumbel-Softmax clamping and stability."""

    def test_uniform_clamp_avoids_log_zero_and_stays_finite_across_extremes(self) -> None:
        # Unclamped extremes fail mathematically: log(0) -> -inf / ValueError, log(1)=0 -> -log(0) -> +inf.
        with self.assertRaises(ValueError):
            math.log(0.0)
        with self.assertRaises(ValueError):
            math.log(-math.log(1.0))

        extreme_draws = [
            0.0,
            -0.0,
            1e-38,
            1e-20,
            1e-12,
            1e-7,
            2.0**-24,
            0.5,
            1.0 - 2.0**-24,
            1.0 - 1e-7,
            math.nextafter(1.0, 0.0),
            1.0,
        ]
        for u in extreme_draws:
            with self.subTest(u=u):
                u64 = _clamp_uniform_fp64(u, eps=1e-12)
                self.assertGreater(u64, 0.0)
                self.assertLess(u64, 1.0)
                g64 = _gumbel_from_uniform_fp64(u, eps=1e-12)
                self.assertTrue(math.isfinite(g64))

                # FP32-safe clamp (eps >= 2^-24) ensures 1.0 - eps does not round back to 1.0f.
                u32 = _clamp_uniform_fp32(u, eps=2.0**-24)
                self.assertGreater(u32, 0.0)
                self.assertLess(u32, 1.0)
                g32 = _gumbel_from_uniform_xe2(u32)
                self.assertTrue(math.isfinite(g32))

    def test_gumbel_max_greedy_convergence_and_valid_token_ids(self) -> None:
        rng = random.Random(202704)
        vocab = 64
        # Test across 20 random logit rows, including extreme magnitudes and masked (-inf / NaN) entries.
        for row_idx in range(20):
            logits = [rng.uniform(-15.0, 15.0) for _ in range(vocab)]
            # Ensure a clear greedy gap >= 0.05 so T -> 0 converges cleanly.
            greedy_id = (row_idx * 7) % vocab
            logits[greedy_id] = max(logits) + 0.5
            # Ban a few tokens via -inf and NaN; banned tokens must never be picked.
            banned_ids = {(greedy_id + 1) % vocab, (greedy_id + 2) % vocab}
            logits[(greedy_id + 1) % vocab] = float("-inf")
            logits[(greedy_id + 2) % vocab] = float("nan")

            # Include extreme clamped draws u = 0.0, 1e-38, 1.0 - 1e-7, 1.0 inside the noise vector.
            extreme_u = [0.0, 1e-38, 1.0 - 1e-7, 1.0]
            gumbels = [
                _gumbel_from_uniform_fp64(extreme_u[i] if i < len(extreme_u) else rng.random())
                for i in range(vocab)
            ]
            self.assertTrue(all(math.isfinite(g) for g in gumbels))

            for temp in (1e-4, 1e-6):
                pick = _gumbel_max_pick(logits, gumbels, temp=temp)
                self.assertEqual(pick, greedy_id)
                self.assertGreaterEqual(pick, 0)
                self.assertLess(pick, vocab)
                self.assertNotIn(pick, banned_ids)

            for temp in (0.1, 1.0, 2.5):
                pick = _gumbel_max_pick(logits, gumbels, temp=temp)
                self.assertGreaterEqual(pick, 0)
                self.assertLess(pick, vocab)
                self.assertNotIn(pick, banned_ids)
                self.assertTrue(math.isfinite(logits[pick]))

        # Tie-breaking invariant: identical scores select lowest token ID.
        tied_logits = [1.0, 5.0, 5.0, 2.0]
        zero_g = [0.0, 0.0, 0.0, 0.0]
        self.assertEqual(_gumbel_max_pick(tied_logits, zero_g, temp=1.0), 1)
        # All-banned / all-NaN returns sentinel -1 cleanly without NaN propagation.
        self.assertEqual(_gumbel_max_pick([float("-inf"), float("nan")], [0.0, 0.0], temp=1.0), -1)

    def test_gumbel_softmax_stability_and_unbiased_sampling(self) -> None:
        logits = [2.0, 1.0, 0.0, -2.0]
        extreme_uniforms = [0.0, 1e-38, 1.0 - 1e-7, 1.0]
        for temp in (0.05, 0.5, 1.0, 5.0):
            probs = _gumbel_softmax_fp64(logits, extreme_uniforms, temp=temp)
            self.assertEqual(len(probs), len(logits))
            self.assertTrue(all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in probs))
            self.assertAlmostEqual(sum(probs), 1.0, places=12)

        # Verify large-magnitude logits stay finite when max-shifted.
        huge_probs = _gumbel_softmax_fp64([1e4, 1e4 - 2.0, -1e4, 0.0], extreme_uniforms, temp=1.0)
        self.assertTrue(all(math.isfinite(p) and p >= 0.0 for p in huge_probs))
        self.assertAlmostEqual(sum(huge_probs), 1.0, places=12)

        # Verify clamped Gumbel-Max matches exact softmax distribution over deterministic trials.
        exps = [math.exp(l) for l in logits]
        target_p = [e / sum(exps) for e in exps]
        counts = [0] * len(logits)
        trials = 500
        for step in range(trials):
            g = [_philox_gumbel_xe2(seed=777, abs_pos=step, vocab_id=vid) for vid in range(len(logits))]
            counts[_gumbel_max_pick(logits, g, temp=1.0)] += 1
        max_diff = max(abs(counts[i] / trials - target_p[i]) for i in range(len(logits)))
        self.assertLess(max_diff, 0.06)


if __name__ == "__main__":
    unittest.main()
