#!/usr/bin/env python3
"""Wave-75M5E Track B: stdlib-only CPU unit & static-hygiene proofs for MiniCPM-o 5.5 Token2Mel.

Pure Python stdlib (zero SYCL runtime, zero GPU, zero compiler invocations). Models and checks:
  1. VNNI scaled-FP16 (x2048.0f) prepack bijection ([N/16][K/16][256 hi, 256 lo_s], inner index
     (kk/2)*32 + c*2 + (kk&1)) across all DiT & Conformer GEMM shapes, FP16 non-overflow bounds for
     |w| <= 65504, rel_rmse <= 1e-6 dot-product accuracy vs FP64 and FTZ immunity vs unscaled hi+lo,
     and tap-major Conv3Gemm packing [N/16][3][K/16][512] bijection.
  2. MT=2, NT=1 XMX GEMM row/col coverage and masking for rows in {1, 2, 8, 9, 16, 25, 50, 100};
     Conv3Gemm causal tap/tail indexing source = m0 + mi*8 + tap - 2 against tail_src[2][512] + x[T][512];
     est_cnn_ ping-pong parity state machine across win0..win5(final) -> begin_turn(42) -> win0, including
     T < 2 skipping tail_dst writes and parity flipping only on non-final windows.
  3. SplitKFA (BQ=8, BK=16, HD=64, KS=16) BK-aligned contiguous partition coverage and SplitKReduce
     ascending merge with -inf/empty splits in leading, middle, trailing, and all-empty positions.
  4. Static hygiene in minicpmo_token2mel.hpp (zero getenv/env_* calls, zero grf_size<256>, zero banned
     shuffles; naming-agnostic toward Track A helpers) and #790 receipt consistency for
     results/minicpmo55-stage5e-token2mel.json (skips cleanly when absent; validator also self-tested).

Run:
  python3 -B -m unittest -v arcane/tests/test_minicpmo55_stage5e_cpu.py
"""
import json
import math
from pathlib import Path
import random
import re
import statistics
import struct
import unittest

ARCANE = Path(__file__).resolve().parents[1]
REPO = ARCANE.parent
TOKEN2MEL_HPP = ARCANE / "src/models/minicpmo_token2mel.hpp"
RECEIPT_JSON = REPO / "results/minicpmo55-stage5e-token2mel.json"

# Model dimensions from minicpmo_token2mel.hpp (DIM = 512, FF = 2048, kMelChannels = 80).
DIM = 512
FF = 2048
K_MEL = 80
HD = 64
KV_PER_ROW = 2 * HD
K_HEADS = 8

# (K, N) pairs of GEMM weights used by Conformer and DiT linear projections.
DIT_CONFORMER_GEMM_SHAPES = (
    (DIM, DIM),          # q/k/v/out projections, embed, up_embed
    (DIM, FF),           # Conformer / DiT FFN up
    (FF, DIM),           # Conformer / DiT FFN down
    (4 * K_MEL, DIM),    # DiT estimator.in_proj (K = 320)
    (DIM, K_MEL),        # DiT final_layer.linear & encoder_proj (N = 80, multiple of 16)
    (DIM, 2 * DIM),      # adaLN modulation (K=512, N=1024)
)

# Inner VNNI 16x16 K x N tile layout constants.
VNNI_TILE_ELEMS = 256        # 16 K x 16 N halves for one plane
PACKED_TILE_HALVES = 512     # 256 hi + 256 lo_s per [N/16][K/16] tile

# Conv3Gemm / SplitKFA geometry.
MT = 2
NT = 1
A_TILE_ROWS = 8              # joint_matrix use::a 8x16 -> MT=2 covers 16 rows per tile step
BM = MT * A_TILE_ROWS        # 16
BN = NT * 16                 # 16

BQ = 8
BK = 16
KS = 16
ATTENTION_SCALE = 0.125
TURN_AUDIO_MS = 3160.0

_F16 = struct.Struct("<e")


def f16(x: float) -> float:
    """Round a Python float to IEEE-754 binary16 (round-to-nearest-even, inf on overflow)."""
    try:
        return _F16.unpack(_F16.pack(x))[0]
    except OverflowError:
        return math.inf if x > 0.0 else -math.inf


def ftz16(v: float) -> float:
    """Flush FP16 subnormal magnitudes (< 2^-14) to signed zero (FTZ hardware model)."""
    if v != 0.0 and abs(v) < 2.0 ** -14:
        return math.copysign(0.0, v)
    return v


def vnni_inner_index(kk: int, c: int) -> int:
    """Inner VNNI offset in [0..255] for local K row kk and local N col c."""
    return (kk // 2) * 32 + c * 2 + (kk & 1)


def vnni_inner_inverse(idx: int) -> tuple[int, int]:
    """Inverse of vnni_inner_index: return (kk, c) for inner offset idx in [0..255]."""
    return 2 * (idx // 32) + (idx % 2), (idx % 32) // 2


def prepack_linear_vnni(w: list[list[float]]) -> list[float]:
    """Pack row-major W[N][K] (K, N multiples of 16) into [N/16][K/16][256 hi, 256 lo_s] halves."""
    n_tot = len(w)
    k_tot = len(w[0])
    out = [0.0] * ((n_tot // 16) * (k_tot // 16) * PACKED_TILE_HALVES)
    for n_t in range(n_tot // 16):
        for k_t in range(k_tot // 16):
            base = (n_t * (k_tot // 16) + k_t) * PACKED_TILE_HALVES
            for kk in range(16):
                for c in range(16):
                    wv = w[n_t * 16 + c][k_t * 16 + kk]
                    hi = f16(wv)
                    lo_s = f16((wv - hi) * 2048.0)
                    pos = base + vnni_inner_index(kk, c)
                    out[pos] = hi
                    out[pos + VNNI_TILE_ELEMS] = lo_s
    return out


def prepack_conv3_tap_major(w_taps: list[list[list[float]]]) -> list[float]:
    """Pack 3 taps of row-major W_tap[N][K] into tap-major [N/16][3][K/16][512] halves.

    Here K is the per-tap input channel count (K = DIM = 512 for Token2Mel causal Conv3).
    """
    n_tap = len(w_taps)
    n_tot = len(w_taps[0])
    k_tot = len(w_taps[0][0])
    assert n_tap == 3 and n_tot % 16 == 0 and k_tot % 16 == 0
    kt_count = k_tot // 16
    out = [0.0] * ((n_tot // 16) * 3 * kt_count * PACKED_TILE_HALVES)
    for n_t in range(n_tot // 16):
        for tap in range(3):
            for k_t in range(kt_count):
                base = ((n_t * 3 + tap) * kt_count + k_t) * PACKED_TILE_HALVES
                for kk in range(16):
                    for c in range(16):
                        wv = w_taps[tap][n_t * 16 + c][k_t * 16 + kk]
                        hi = f16(wv)
                        lo_s = f16((wv - hi) * 2048.0)
                        pos = base + vnni_inner_index(kk, c)
                        out[pos] = hi
                        out[pos + VNNI_TILE_ELEMS] = lo_s
    return out


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


# ----------------------------------------------------------------------------------------------------
# SplitKFA (BQ=8, BK=16, HD=64, KS=16) reference partition, partials and guarded ascending merge.
# ----------------------------------------------------------------------------------------------------

def splitkfa_partition(kv_count: int, ks: int = KS, bk: int = BK) -> list[tuple[int, int]]:
    """Contiguous BK-block-balanced partition of [0, kv_count) into ks splits.

    Every interior boundary is a multiple of BK so no BK=16 tile is shared across splits.
    """
    num_blocks = (kv_count + bk - 1) // bk
    q, r = divmod(num_blocks, ks)
    bounds = []
    cur_blk = 0
    for s in range(ks):
        n_blk = q + (1 if s < r else 0)
        sb = cur_blk
        eb = cur_blk + n_blk
        start = min(kv_count, sb * bk)
        end = min(kv_count, eb * bk)
        bounds.append((start, end))
        cur_blk = eb
    return bounds


def _splitkfa_partial(scores: list[float], values: list[list[float]], start: int, end: int,
                      kv_count: int, pos: int | None = None) -> tuple[float, float, list[float]]:
    """Online-softmax partial over [start, end) with causal (j > pos) and KV tail (j >= kv_count) masks."""
    m = -math.inf
    for j in range(start, end):
        if j >= kv_count or (pos is not None and j > pos):
            continue
        s = scores[j] * ATTENTION_SCALE
        if s > m:
            m = s
    if m == -math.inf:
        return (-math.inf, 0.0, [0.0] * HD)
    l_sum = 0.0
    acc = [0.0] * HD
    for j in range(start, end):
        if j >= kv_count or (pos is not None and j > pos):
            continue
        s = scores[j] * ATTENTION_SCALE
        if s == -math.inf:
            continue
        w = math.exp(s - m)
        l_sum += w
        vj = values[j]
        for d in range(HD):
            acc[d] += w * vj[d]
    return (m, l_sum, acc)


def _splitkfa_reduce(partials: list[tuple[float, float, list[float]]], track_steps: bool = False):
    """Deterministic ascending merge s = 0..len(partials)-1 with -inf/empty guards (zero NaNs).

    Returns (out_vec, l_total, step_max_abs_or_none, step_records).
    """
    m = -math.inf
    l = 0.0
    acc = [0.0] * HD
    steps = []
    for s, (pm, pl, pacc) in enumerate(partials):
        m_new = m if m >= pm else pm
        if m_new == -math.inf:
            # Both running and partial maxima are -inf: never compute (-inf) - (-inf).
            alpha = 0.0
            beta = 0.0
        else:
            alpha = math.exp(m - m_new) if m != -math.inf else 0.0
            beta = math.exp(pm - m_new) if (pm != -math.inf and pl > 0.0) else 0.0
        l_new = l * alpha + pl * beta
        acc_new = [acc[d] * alpha + pacc[d] * beta for d in range(HD)]
        if not math.isfinite(l_new) or any(not math.isfinite(x) for x in acc_new):
            raise AssertionError(f"SplitKReduce non-finite running state at split s={s}: l={l_new}")
        if l_new == 0.0 and m_new != -math.inf:
            # A non-empty running max with zero weight mass would be an inconsistent partial.
            raise AssertionError(f"SplitKReduce zero mass with finite max at split s={s}")
        m, l, acc = m_new, l_new, acc_new
        if track_steps:
            steps.append((m, l, acc[:]))
    out = [x / l for x in acc] if l > 0.0 else [0.0] * HD
    return out, l, steps


def _reference_softmax(scores: list[float], kv_count: int, values: list[list[float]],
                       pos: int | None = None) -> list[float]:
    valid = [j for j in range(min(kv_count, len(scores)))
             if (pos is None or j <= pos) and scores[j] * ATTENTION_SCALE != -math.inf]
    m = max(scores[j] * ATTENTION_SCALE for j in valid)
    weights = [math.exp(scores[j] * ATTENTION_SCALE - m) for j in valid]
    l_sum = sum(weights)
    return [sum(w * values[j][d] for w, j in zip(weights, valid)) / l_sum for d in range(HD)]


# ----------------------------------------------------------------------------------------------------
# est_cnn_ ping-pong parity state machine model.
# ----------------------------------------------------------------------------------------------------

class EstCnnPingPongModel:
    """Models [2][...] ping-pong est_cnn_ slots: parity selects tail_src, tail_dst = parity ^ 1."""

    def __init__(self):
        self.base = [[f"base_s0_r{r}_c{c}" for c in range(4)] for r in range(2)]
        self.slots = [[row[:] for row in self.base] for _ in range(2)]
        self.parity = 0
        self.finalized = False
        self.turn_id = 0
        self.parity_flips = 0
        self.tail_writes: list[tuple[int, int, int]] = []  # (src_slot, dst_slot, window_seq)
        self.win_seq = 0

    def begin_turn(self, seed: int = 42) -> None:
        assert seed == 42
        self.turn_id += 1
        self.slots = [[row[:] for row in self.base] for _ in range(2)]
        self.parity = 0
        self.finalized = False

    def process_window(self, rows: list[list[str]], is_final: bool) -> list[list[str]]:
        """Simulate one window of `rows` (already T rows). Returns tail rows read from tail_src."""
        if self.finalized:
            raise RuntimeError("finalized turn requires begin_turn")
        src = self.parity
        dst = self.parity ^ 1
        assert src != dst, f"aliased est_cnn_ parity slots: {src} == {dst}"
        # Snapshot what the window's causal 3-tap convs read from tail_src before any cache update.
        tail_read = [row[:] for row in self.slots[src]]
        src_before = [row[:] for row in self.slots[src]]

        T = len(rows)
        # Final windows never write a post-window tail cache; T < 2 also skips tail_dst write.
        if (not is_final) and T >= 2:
            assert src != dst, f"tail_src == tail_dst on write ({src})"
            self.slots[dst] = [r[:] for r in rows[T - 2:]]
            self.tail_writes.append((src, dst, self.win_seq))
            assert self.slots[src] == src_before, "tail_dst write clobbered tail_src slot"

        # Parity flips ONLY on non-final windows.
        if not is_final:
            self.parity ^= 1
            self.parity_flips += 1
        self.win_seq += 1
        self.finalized = is_final
        return tail_read


class Stage5ECpuTests(unittest.TestCase):

    # ---- 1. VNNI scaled-FP16 prepack bijection & math bounds -------------------------------------
    def test_vnni_inner_index_bijection(self):
        seen = set()
        for kk in range(16):
            for c in range(16):
                idx = vnni_inner_index(kk, c)
                self.assertTrue(0 <= idx < 256)
                self.assertNotIn(idx, seen)
                seen.add(idx)
                # Inverse map round-trips for every cell.
                self.assertEqual(vnni_inner_inverse(idx), (kk, c))
        self.assertEqual(seen, set(range(256)))
        for idx in range(256):
            kk, c = vnni_inner_inverse(idx)
            self.assertEqual(vnni_inner_index(kk, c), idx)
        # Adjacent K elements form VNNI pairs within one 32-half stripe per column c.
        for c in range(16):
            for pair in range(8):
                lo_idx = vnni_inner_index(2 * pair, c)
                hi_idx = vnni_inner_index(2 * pair + 1, c)
                self.assertEqual(hi_idx, lo_idx + 1)
                self.assertEqual(lo_idx, pair * 32 + c * 2)

    def test_vnni_prepack_outer_and_inner_bijection_dit_conformer(self):
        inner_perm = [vnni_inner_index(kk, c) for kk in range(16) for c in range(16)]
        self.assertEqual(sorted(inner_perm), list(range(256)))
        for K, N in DIT_CONFORMER_GEMM_SHAPES:
            self.assertEqual(K % 16, 0, f"K={K} not multiple of 16")
            self.assertEqual(N % 16, 0, f"N={N} not multiple of 16")
            n_tiles, k_tiles = N // 16, K // 16
            total = n_tiles * k_tiles * PACKED_TILE_HALVES
            outer_bases = []
            for n_t in range(n_tiles):
                for k_t in range(k_tiles):
                    base = (n_t * k_tiles + k_t) * PACKED_TILE_HALVES
                    self.assertEqual(base % PACKED_TILE_HALVES, 0)
                    # hi and lo_s halves occupy disjoint 256-half sub-blocks.
                    hi_set = {base + i for i in range(256)}
                    lo_set = {base + 256 + i for i in range(256)}
                    self.assertFalse(hi_set & lo_set)
                    outer_bases.append(base)
            self.assertEqual(sorted(outer_bases), list(range(0, total, PACKED_TILE_HALVES)))
            self.assertEqual(len(outer_bases), len(set(outer_bases)))
            self.assertEqual(n_tiles * k_tiles * PACKED_TILE_HALVES, total)

        # Full element-level prepack + unpack round-trip on non-trivial shapes (including N=80).
        for K, N in ((320, 512), (512, 80), (48, 80)):
            rng = random.Random(0x5E00 + K + N)
            w = [[rng.uniform(-2.0, 2.0) for _ in range(K)] for _ in range(N)]
            packed = prepack_linear_vnni(w)
            self.assertEqual(len(packed), (N // 16) * (K // 16) * PACKED_TILE_HALVES)
            k_tiles = K // 16
            covered = bytearray(len(packed))
            for n_t in range(N // 16):
                for k_t in range(k_tiles):
                    base = (n_t * k_tiles + k_t) * PACKED_TILE_HALVES
                    for kk in range(16):
                        for c in range(16):
                            pos = base + vnni_inner_index(kk, c)
                            for p in (pos, pos + VNNI_TILE_ELEMS):
                                self.assertEqual(covered[p], 0, f"duplicate packed offset {p}")
                                covered[p] = 1
                            hi = packed[pos]
                            lo_s = packed[pos + VNNI_TILE_ELEMS]
                            self.assertEqual(hi, f16(w[n_t * 16 + c][k_t * 16 + kk]))
                            self.assertAlmostEqual(w[n_t * 16 + c][k_t * 16 + kk],
                                                  hi + lo_s / 2048.0, delta=1e-4)
            self.assertTrue(all(v == 1 for v in covered), "prepack buffer not fully covered")

    def test_conv3_tap_major_prepack_bijection(self):
        K = DIM  # per-tap input channels (DIM = 512); also stress general K values below.
        for K_val, N_val in ((DIM, DIM), (64, 80), (128, 512)):
            kt_count = K_val // 16
            total = (N_val // 16) * 3 * kt_count * PACKED_TILE_HALVES
            offsets = []
            for n_t in range(N_val // 16):
                for tap in range(3):
                    tap_slab_start = ((n_t * 3 + tap) * kt_count) * PACKED_TILE_HALVES
                    for k_t in range(kt_count):
                        base = ((n_t * 3 + tap) * kt_count + k_t) * PACKED_TILE_HALVES
                        # Tap-major contiguity: all K-tiles of (n_t, tap) form one contiguous slab.
                        self.assertEqual(base, tap_slab_start + k_t * PACKED_TILE_HALVES)
                        self.assertLess(base + PACKED_TILE_HALVES,
                                        ((n_t * 3 + tap + 1) * kt_count) * PACKED_TILE_HALVES + 1)
                        offsets.append(base)
            self.assertEqual(sorted(offsets), list(range(0, total, PACKED_TILE_HALVES)))

            # Element-level round-trip + exact bijection over (n_global, tap, k_global).
            rng = random.Random(0xC033 + K_val)
            w_taps = [[[rng.uniform(-1.5, 1.5) for _ in range(K_val)] for _ in range(N_val)]
                      for _ in range(3)]
            packed = prepack_conv3_tap_major(w_taps)
            covered = bytearray(total)
            for tap in range(3):
                for n in range(N_val):
                    n_t, c = divmod(n, 16)
                    for k in range(K_val):
                        k_t, kk = divmod(k, 16)
                        idx_in_256 = vnni_inner_index(kk, c)
                        off_hi = ((n_t * 3 + tap) * kt_count + k_t) * PACKED_TILE_HALVES + idx_in_256
                        off_lo = off_hi + VNNI_TILE_ELEMS
                        for off in (off_hi, off_lo):
                            self.assertTrue(0 <= off < total)
                            self.assertEqual(covered[off], 0)
                            covered[off] = 1
                        wv = w_taps[tap][n][k]
                        self.assertEqual(packed[off_hi], f16(wv))
                        self.assertEqual(packed[off_lo], f16((wv - f16(wv)) * 2048.0))
            self.assertTrue(all(v == 1 for v in covered))

    def test_scaled_fp16_never_overflows_and_lo_bounds(self):
        # Analytical sweep over binades, exact FP16 midpoints and nextafter neighbors, up to 65504.
        max_lo = 0.0
        max_resid = 0.0
        for bits in range(1, 0x7C00, 7):
            hi_val = struct.unpack("<e", struct.pack("<H", bits))[0]
            if not math.isfinite(hi_val):
                continue
            if bits + 1 < 0x7C00:
                next_val = struct.unpack("<e", struct.pack("<H", bits + 1))[0]
                if math.isfinite(next_val) and next_val > hi_val:
                    mid = 0.5 * (hi_val + next_val)
                    for cand in (hi_val, math.nextafter(mid, -math.inf), mid,
                                 math.nextafter(mid, math.inf), next_val):
                        for v in (cand, -cand):
                            if abs(v) > 65504.0:
                                continue
                            whi = f16(v)
                            self.assertTrue(math.isfinite(whi) and abs(whi) <= 65504.0)
                            resid = v - whi
                            lo_s = f16(resid * 2048.0)
                            self.assertTrue(math.isfinite(lo_s), f"overflow for v={v}: lo_s={lo_s}")
                            self.assertLessEqual(abs(lo_s), 32768.0)
                            max_lo = max(max_lo, abs(lo_s))
                            max_resid = max(max_resid, abs(resid))
        # Exact boundary 65504 and tie region below FP16 overflow threshold 65520 (restricted to <= 65504).
        for v in (-65504.0, 65504.0, -65504.0, 65503.99, -32768.0, 32768.0, 0.0, -0.0,
                  1e-30, -1e-30, 5.960464477539063e-8):
            whi = f16(v)
            lo_s = f16((v - whi) * 2048.0)
            self.assertTrue(math.isfinite(whi) and math.isfinite(lo_s))
            self.assertLessEqual(abs(lo_s), 32768.0)
        self.assertLessEqual(max_resid, 16.0 + 1e-9)
        self.assertAlmostEqual(max_lo, 32768.0, delta=0.01)

        # Log-uniform random magnitudes spanning tiny subnormals up to max normal FP16.
        rng = random.Random(0x2048)
        for _ in range(30000):
            exp = rng.uniform(-30.0, math.log2(65504.0))
            v = math.copysign(2.0 ** exp, rng.choice((-1.0, 1.0)))
            self.assertLessEqual(abs(v), 65504.0)
            whi = f16(v)
            lo_s = f16((v - whi) * 2048.0)
            self.assertTrue(math.isfinite(whi) and math.isfinite(lo_s))
            self.assertLessEqual(abs(lo_s), 32768.0)

    def test_scaled_fp16_dot_rel_rmse_and_ftz_immunity(self):
        # FP16-exact activations isolate the weight prepack representation error vs FP64 dot product.
        # Under FTZ, scaled w_lo_s (magnitude ~ w*2^-12*2048 ~ O(0.1)) stays in FP16 normal range,
        # whereas unscaled w_lo (magnitude ~ w*2^-12 ~ 1e-4..1e-5) is largely subnormal and flushed.
        rng = random.Random(0x5E75E)
        for scale in (1.0, 0.5):
            K, N, M = 512, 16, 8
            w = [[rng.gauss(0.0, scale) for _ in range(N)] for _ in range(K)]
            x = [[f16(rng.gauss(0.0, 1.0)) for _ in range(K)] for _ in range(M)]
            se_scaled_ftz = se_scaled_nof = se_unscaled_ftz = se_ref = 0.0
            for m in range(M):
                for n in range(N):
                    ref = sum(x[m][k] * w[k][n] for k in range(K))
                    y_s_ftz = 0.0
                    y_s_no = 0.0
                    y_u_ftz = 0.0
                    for k in range(K):
                        wv = w[k][n]
                        whi = f16(wv)
                        wlo = f16(wv - whi)
                        wlos = f16((wv - whi) * 2048.0)
                        y_s_ftz += x[m][k] * (whi + ftz16(wlos) / 2048.0)
                        y_s_no += x[m][k] * (whi + wlos / 2048.0)
                        y_u_ftz += x[m][k] * (whi + ftz16(wlo))
                    se_scaled_ftz += (y_s_ftz - ref) ** 2
                    se_scaled_nof += (y_s_no - ref) ** 2
                    se_unscaled_ftz += (y_u_ftz - ref) ** 2
                    se_ref += ref * ref
            self.assertGreater(se_ref, 0.0)
            rmse_s_ftz = math.sqrt(se_scaled_ftz / se_ref)
            rmse_s_no = math.sqrt(se_scaled_nof / se_ref)
            rmse_u_ftz = math.sqrt(se_unscaled_ftz / se_ref)
            self.assertLessEqual(rmse_s_ftz, 1e-6, f"scaled FTZ rel_rmse={rmse_s_ftz} > 1e-6")
            self.assertLessEqual(rmse_s_no, 1e-6, f"scaled no-FTZ rel_rmse={rmse_s_no} > 1e-6")
            # FTZ immunity: unscaled hi+lo under FTZ is orders of magnitude worse (> 1e-5 and >> scaled).
            self.assertGreater(rmse_u_ftz, 1e-5, f"test vacuous: unscaled FTZ rel_rmse={rmse_u_ftz}")
            self.assertGreater(rmse_u_ftz, 50.0 * rmse_s_ftz,
                               f"FTZ immunity ratio too small: {rmse_u_ftz} vs {rmse_s_ftz}")

        # Full prepack -> unpack -> dot path on an actual K=512/N=80 GEMM tile slice.
        w_mat = [[rng.uniform(-1.0, 1.0) for _ in range(512)] for _ in range(80)]
        packed = prepack_linear_vnni(w_mat)
        x_vec = [f16(rng.uniform(-1.0, 1.0)) for _ in range(512)]
        k_tiles = 512 // 16
        max_rel = 0.0
        for n in range(80):
            n_t, c = divmod(n, 16)
            ref = sum(x_vec[k] * w_mat[n][k] for k in range(512))
            got = 0.0
            for k_t in range(k_tiles):
                base = (n_t * k_tiles + k_t) * PACKED_TILE_HALVES
                for kk in range(16):
                    k = k_t * 16 + kk
                    pos = base + vnni_inner_index(kk, c)
                    got += x_vec[k] * (packed[pos] + packed[pos + 256] / 2048.0)
            rel = abs(got - ref) / max(1.0, abs(ref))
            max_rel = max(max_rel, rel)
            self.assertTrue(math.isfinite(got))
        self.assertLessEqual(max_rel, 1e-6)

    # ---- 2. MT=2, NT=1 GEMM & Conv3Gemm tap/tail/ping-pong ----------------------------------------
    def test_mt2_nt1_row_and_column_tile_coverage(self):
        self.assertEqual(BM, 16)
        self.assertEqual(BN, 16)
        for rows in (1, 2, 8, 9, 16, 25, 50, 100):
            num_row_tiles = (rows + BM - 1) // BM
            canary = [-7777] * (rows + 32)
            stored_rows = []
            valid_per_tile = []
            for bt in range(num_row_tiles):
                m0 = bt * BM
                tile_valid = 0
                # Guard sub-tile bases from XMX 8x16 A loads (clamped read pointer, masked store).
                mi_bases = []
                for mi in range(MT):
                    sub_base = m0 + mi * A_TILE_ROWS
                    mi_bases.append(sub_base)
                    self.assertTrue(0 <= min(sub_base, rows - 1) < rows,
                                    f"clamped A row pointer OOB at rows={rows}, m0={m0}, mi={mi}")
                    for r in range(A_TILE_ROWS):
                        row = sub_base + r
                        if row < rows:
                            # In-bounds store.
                            canary[row + 16] = row
                            stored_rows.append(row)
                            tile_valid += 1
                        else:
                            # Masked store: must not touch any row >= rows (or canary margin).
                            self.assertGreaterEqual(row, rows)
                # MT=2 sub-tiles are disjoint consecutive 8-row blocks.
                self.assertEqual(mi_bases, [m0, m0 + 8])
                valid_per_tile.append(tile_valid)
            self.assertEqual(stored_rows, list(range(rows)),
                             f"MT=2 coverage must be exact 0..{rows - 1} with zero duplicates")
            self.assertTrue(all(v == BM for v in valid_per_tile[:-1]))
            expected_last = rows - (num_row_tiles - 1) * BM
            self.assertEqual(valid_per_tile[-1], expected_last)
            self.assertTrue(1 <= expected_last <= BM)
            self.assertTrue(all(canary[i] == -7777 for i in list(range(16)) + list(range(16 + rows, rows + 32))),
                            "canary region outside [0, rows) modified")

        # NT=1 column tiles of width 16 cover model output widths exactly once.
        for N in (16, 80, 512, 1024, 2048):
            n_tiles = (N + BN - 1) // BN
            cols = [n0 + c for n0 in range(0, N, BN) for c in range(BN) if n0 + c < N]
            self.assertEqual(len(cols) if N % BN == 0 else N, N)
            self.assertEqual(cols, list(range(N)))
            self.assertEqual(n_tiles * BN, N)  # all model N are multiples of 16

    def test_conv3_source_causal_padding_against_tail_and_x(self):
        # Literal prompt ranges: m0 in {0,16,32,48}, mi in {0,1}, tap in {0,1,2}, T=64 covers all rows.
        T = 64
        rng = random.Random(0xC03)
        tail_src = [[-1000.0 * (j + 1) + 0.001 * c for c in range(8)] for j in range(2)]
        x = [[float(1000 * t + c) for c in range(8)] for t in range(T)]
        # Combined contiguous history+current buffer: index = source + 2 == t_local + tap.
        cat = [row[:] for row in tail_src] + [row[:] for row in x]
        self.assertEqual(len(cat), T + 2)

        sources_checked = []
        for m0 in (0, 16, 32, 48):
            for mi in (0, 1):
                for tap in (0, 1, 2):
                    source = m0 + mi * 8 + tap - 2
                    sources_checked.append(source)
                    # Also check each row r inside the 8-row joint_matrix tile.
                    for r in range(A_TILE_ROWS):
                        t_local = m0 + mi * 8 + r
                        src_r = t_local + tap - 2
                        self.assertEqual(src_r, source + r)
                        self.assertLessEqual(t_local, 63)
                        # In-bounds on x relative to [-2, T-1]: never reads before tail_src[0] or past x[T-1].
                        self.assertTrue(-2 <= src_r <= T - 1, f"src_r={src_r} out of [-2, {T - 1}]")
                        buf_idx = src_r + 2
                        self.assertTrue(0 <= buf_idx < len(cat), f"cat index {buf_idx} OOB")
                        val = tail_src[src_r + 2] if src_r < 0 else x[src_r]
                        self.assertEqual(val, cat[buf_idx])
                        # Explicit index bounds in both split arrays:
                        if src_r < 0:
                            self.assertIn(src_r, (-2, -1))
                            self.assertTrue(0 <= src_r + 2 < 2)
                        else:
                            self.assertTrue(0 <= src_r < T)
        # Exact prompt min/max anchors: m0=0,mi=0,tap=0 -> -2; m0=48,mi=1,tap=2 -> 56.
        self.assertIn(-2, sources_checked)
        self.assertEqual(max(sources_checked), 56)

        # Numeric causal Conv3 output match (including partial T values and row masking) using packed taps.
        for T_win in (2, 3, 17, 50, 56):
            tail = [[rng.uniform(-1, 1) for _ in range(16)] for _ in range(2)]
            xw = [[rng.uniform(-1, 1) for _ in range(16)] for _ in range(T_win)]
            wt = [[[rng.uniform(-0.5, 0.5) for _ in range(16)] for _ in range(16)] for _ in range(3)]
            packed_t = prepack_conv3_tap_major(wt)
            kt_c = 1
            full_cat = tail + xw

            def ref_conv(t_local: int, n: int) -> float:
                total = 0.0
                for tap in range(3):
                    vec = full_cat[t_local + tap]
                    for k in range(16):
                        total += vec[k] * wt[tap][n][k]
                return total

            n0_tiles = 16 // 16  # N = 16 here -> 1 N-tile; Conv3Gemm tap source indexing independent of N
            self.assertEqual(n0_tiles, 1)
            num_m_tiles = (T_win + BM - 1) // BM
            checked_valid = 0
            for bt in range(num_m_tiles):
                m0 = bt * BM
                for mi in range(MT):
                    for r in range(A_TILE_ROWS):
                        t_local = m0 + mi * 8 + r
                        # Gather via exact kernel source formula (only for stored rows t_local < T_win).
                        if t_local >= T_win:
                            continue
                        got_vec = []
                        for n in range(16):
                            acc = 0.0
                            for tap in range(3):
                                source = m0 + mi * 8 + r + tap - 2
                                buf_idx = source + 2
                                self.assertTrue(0 <= buf_idx < len(full_cat))
                                inp = full_cat[buf_idx]
                                k_t = 0
                                base = ((0 * 3 + tap) * kt_c + k_t) * PACKED_TILE_HALVES
                                pos = base + vnni_inner_index(0, n)
                                # Sum over 16 channels for this tap from packed VNNI hi + lo_s.
                                tap_dot = 0.0
                                for kk in range(16):
                                    p = base + vnni_inner_index(kk, n)
                                    tap_dot += inp[kk] * (packed_t[p] + packed_t[p + 256] / 2048.0)
                                self.assertTrue(0 <= pos < len(packed_t))
                                acc += tap_dot
                            got_vec.append(acc)
                        for n in range(16):
                            self.assertAlmostEqual(got_vec[n], ref_conv(t_local, n), delta=2e-4)
                        checked_valid += 1
            self.assertEqual(checked_valid, T_win)

    def test_est_cnn_pingpong_parity_state_machine(self):
        m = EstCnnPingPongModel()
        m.begin_turn(42)
        self.assertEqual(m.parity, 0)

        # Build 5 non-final windows (win0..win4) + win5(final), with distinct tagged last-2 rows.
        def mk_rows(tag: str, t: int = 50) -> list[list[str]]:
            return [[f"{tag}_r{i}_c{c}" for c in range(4)] for i in range(t)]

        # Window n_tokens in {5..} gives T1 = n_tokens-3, T = 2*T1 >= 4; use T=50 mel frames.
        expected_parity_after = []
        prev_tail_written = None
        win_rows_list = [mk_rows(f"win{i}", 50) for i in range(5)]
        for i, wrows in enumerate(win_rows_list):
            exp_src = m.parity
            exp_dst = exp_src ^ 1
            self.assertNotEqual(exp_src, exp_dst)
            pre_dst = [r[:] for r in m.slots[exp_dst]]
            read_tail = m.process_window(wrows, is_final=False)
            # tail_src before write equaled either initial base (win0) or previous window's last 2 rows.
            if i == 0:
                self.assertEqual(read_tail, m.base)
            else:
                self.assertEqual(read_tail, prev_tail_written[-2:])
            # tail_dst slot now holds this window's last 2 rows.
            self.assertEqual(m.slots[exp_dst], [r[:] for r in wrows[-2:]])
            self.assertNotEqual(m.slots[exp_dst], pre_dst)
            prev_tail_written = m.slots[exp_dst]
            expected_parity_after.append(m.parity)

        # After 5 non-final flips from parity 0: parity sequence is 1,0,1,0,1.
        self.assertEqual(expected_parity_after, [1, 0, 1, 0, 1])
        self.assertEqual(m.parity, 1)

        # win5(final): parity does NOT flip; tail_src is slot 1 (holding win4's tail).
        win5_rows = mk_rows("win5_final", 50)
        par_before = m.parity
        writes_before = len(m.tail_writes)
        read_final = m.process_window(win5_rows, is_final=True)
        self.assertEqual(m.parity, par_before)
        self.assertEqual(m.parity, 1)
        self.assertEqual(read_final, prev_tail_written[-2:])
        self.assertEqual(len(m.tail_writes), writes_before, "final window must not write tail_dst")
        self.assertTrue(m.finalized)

        # Every write so far had tail_src != tail_dst.
        self.assertEqual(len(m.tail_writes), 5)
        for src, dst, _seq in m.tail_writes:
            self.assertNotEqual(src, dst)

        # begin_turn(42) resets parity to 0 and restores prompt base cache; win0 uses parity 0 again.
        m.begin_turn(42)
        self.assertEqual(m.parity, 0)
        self.assertFalse(m.finalized)
        self.assertEqual(m.slots, [[row[:] for row in m.base] for _ in range(2)])
        new_win0 = mk_rows("turn2_win0", 50)
        exp_dst = m.parity ^ 1
        t2_read = m.process_window(new_win0, is_final=False)
        self.assertEqual(t2_read, m.base)
        self.assertEqual(m.slots[exp_dst], new_win0[-2:])
        self.assertEqual(m.parity, 1)  # non-final flipped 0 -> 1

        # All parity transitions across the full chain flipped only on non-final calls.
        self.assertEqual(m.parity_flips, 6)

        # T < 2 skips tail_dst write (test T=1 and T=0, both final and non-final calls).
        for is_final in (False, True):
            for T_small in (1, 0):
                sm = EstCnnPingPongModel()
                sm.begin_turn(42)
                # Advance one normal non-final window to make parity and slot contents non-trivial.
                sm.process_window(mk_rows("pre", 8), is_final=False)
                par0 = sm.parity
                dst0 = par0 ^ 1
                dst_before = [r[:] for r in sm.slots[dst0]]
                writes0 = len(sm.tail_writes)
                small_rows = mk_rows(f"small_T{T_small}", T_small)
                read_sm = sm.process_window(small_rows, is_final=is_final)
                self.assertEqual(sm.slots[dst0], dst_before, "T < 2 must skip tail_dst write")
                self.assertEqual(len(sm.tail_writes), writes0)
                self.assertEqual(read_sm, [r[:] for r in sm.slots[par0]])
                self.assertEqual(sm.parity, par0 if is_final else (par0 ^ 1))
                # Final small window closes turn cleanly; next call requires begin_turn.
                if is_final:
                    with self.assertRaises(RuntimeError):
                        sm.process_window(mk_rows("after_final", 8), is_final=False)
                    sm.begin_turn(42)
                    self.assertEqual(sm.parity, 0)

    # ---- 3. SplitKFA partition & -inf merge guards -----------------------------------------------
    def test_splitkfa_partition_coverage_and_bk_alignment(self):
        kv_counts = (1, 15, 16, 17, 303, 352, 402, 452, 480)
        for N in kv_counts:
            bounds = splitkfa_partition(N, KS, BK)
            self.assertEqual(len(bounds), KS)
            self.assertEqual(bounds[0][0], 0)
            self.assertEqual(bounds[-1][1], N)
            cov = [0] * (N + 2)  # index 0 guards position -1; index N+1 guards position N.
            blk_counts = []
            for s, (start, end) in enumerate(bounds):
                self.assertTrue(0 <= start <= end <= N, f"bad bounds {start},{end} for N={N}")
                if s + 1 < KS:
                    self.assertEqual(end, bounds[s + 1][0], f"gap/overlap at split {s} for N={N}")
                # Every non-empty split (and non-tail empty split) starts on a BK=16 boundary;
                # empty splits clamped to [N, N) sit exactly at the range end.
                if end > start or start < N:
                    self.assertEqual(start % BK, 0, f"split {s} start {start} not BK={BK} aligned")
                if end != N:
                    self.assertEqual(end % BK, 0, f"interior end {end} not BK={BK} aligned")
                for j in range(start, end):
                    cov[j + 1] += 1
                blk_counts.append((end - start + BK - 1) // BK if end > start else 0)

            self.assertEqual(cov[0], 0, "position -1 touched (OOB)")
            self.assertEqual(cov[N + 1], 0, "position N touched (OOB)")
            self.assertTrue(all(c == 1 for c in cov[1:-1]),
                            f"N={N}: coverage not exact 0..{N - 1}: bad={[(i, c) for i, c in enumerate(cov) if (0 < i <= N and c != 1)]}")

            # Balanced block counts: differ by at most 1 block, non-empty splits = min(KS, num_blocks).
            self.assertLessEqual(max(blk_counts) - min(blk_counts), 1)
            num_blocks = (N + BK - 1) // BK
            non_empty = sum(1 for s, e in bounds if e > s)
            self.assertEqual(non_empty, min(KS, num_blocks))
            empty_splits = [s for s, (st, en) in enumerate(bounds) if st == en]
            self.assertEqual(len(empty_splits), max(0, KS - num_blocks))

            # Inner BK=16 tile iteration over each split stays strictly inside [start, end).
            visited = []
            for start, end in bounds:
                for kt in range(start, end, BK):
                    for j in range(kt, min(kt + BK, N)):
                        self.assertTrue(start <= j < end,
                                        f"BK tile j={j} crossed split [{start},{end})")
                        visited.append(j)
            self.assertEqual(sorted(visited), list(range(N)))

    def test_splitk_reduce_neg_inf_guards_leading_middle_trailing(self):
        # Control sanity: unguarded (-inf) - (-inf) really is NaN, so guards are load-bearing.
        nan_hazard = -math.inf - (-math.inf)
        self.assertTrue(math.isnan(nan_hazard))
        self.assertTrue(math.isnan(math.exp(nan_hazard)))

        HD_d = HD
        pA = (0.5, 3.0, [0.25 * (d + 1) for d in range(HD_d)])
        pB = (1.25, 2.5, [-0.5 * (d + 1) for d in range(HD_d)])
        pC = (-0.75, 4.0, [0.125 * (d - 5) for d in range(HD_d)])
        empty = (-math.inf, 0.0, [0.0] * HD_d)
        non_empty = [pA, pB, pC]

        # Expected result of merging just the non-empty partials (order-independent mathematically).
        ref_out, ref_l, _ = _splitkfa_reduce(non_empty, track_steps=True)
        self.assertGreater(ref_l, 0.0)
        self.assertTrue(all(math.isfinite(x) for x in ref_out))

        placements = {
            "all_leading": [empty] * 13 + non_empty,
            "all_trailing": non_empty + [empty] * 13,
            "middle_alternating": [pA, empty, empty, pB, empty, pC, empty, empty, empty, empty,
                                   empty, empty, empty, empty, empty, empty],
            "interleaved_even": [non_empty[i // 2] if (i % 2 == 0 and i // 2 < 3) else empty
                                 for i in range(KS)],
            "leading_and_trailing": [empty, empty] + non_empty + [empty] * 11,
            "middle_pair": [pA] + [empty] * 5 + [pB, pC] + [empty] * 8,
        }
        for name, parts in placements.items():
            self.assertEqual(len(parts), KS)
            self.assertEqual(sum(1 for p in parts if p[1] == 0.0), KS - len(non_empty))
            out, l_tot, steps = _splitkfa_reduce(parts, track_steps=True)
            self.assertEqual(len(steps), KS)
            self.assertTrue(math.isfinite(l_tot) and l_tot > 0.0)
            for m_step, l_step, acc_step in steps:
                self.assertFalse(math.isnan(m_step) or math.isinf(m_step) and m_step != -math.inf)
                self.assertTrue(math.isfinite(l_step))
                self.assertTrue(all(math.isfinite(x) for x in acc_step))
            self.assertTrue(all(math.isfinite(x) and not math.isnan(x) for x in out), f"{name} NaN/inf")
            for got, exp in zip(out, ref_out):
                self.assertAlmostEqual(got, exp, delta=1e-12, msg=f"{name} mismatch")

        # All-empty (-inf) inputs: guarded to finite zeros, never NaN.
        out_e, l_e, steps_e = _splitkfa_reduce([empty] * KS, track_steps=True)
        self.assertEqual(l_e, 0.0)
        self.assertTrue(all(x == 0.0 and math.isfinite(x) for x in out_e))
        self.assertTrue(all(m == -math.inf and l == 0.0 and all(x == 0.0 for x in a)
                            for m, l, a in steps_e))

    def test_splitkfa_end_to_end_8split_and_kv_count_sweep(self):
        rng = random.Random(0x5FA16)
        kv_counts = (1, 15, 16, 17, 303, 352, 402, 452, 480)
        for N in kv_counts:
            scores = [rng.uniform(-40.0, 40.0) for _ in range(N)]
            values = [[math.sin(0.07 * j + 0.31 * d) + 0.2 * math.cos(0.13 * j - 0.11 * d)
                       for d in range(HD)] for j in range(N)]
            bounds = splitkfa_partition(N, KS, BK)

            # (a) Single non-causal query row (all KV 0..N-1 valid): natural empty splits for N <= 17.
            partials = [_splitkfa_partial(scores, values, st, en, N, pos=None)
                        for st, en in bounds]
            for (st, en), (pm, pl, pacc) in zip(bounds, partials):
                if st == en:
                    self.assertEqual(pm, -math.inf)
                    self.assertEqual(pl, 0.0)
                    self.assertTrue(all(x == 0.0 for x in pacc))
            out, l_tot, _ = _splitkfa_reduce(partials)
            self.assertTrue(math.isfinite(l_tot) and l_tot > 0.0)
            self.assertTrue(all(math.isfinite(x) for x in out))
            ref = _reference_softmax(scores, N, values)
            for got, exp in zip(out, ref):
                self.assertAlmostEqual(got, exp, delta=1e-11)

            # (b) BQ=8 query rows with causal masking: trailing -inf partials; pos in various spots.
            q_positions = sorted({min(N - 1, p) for p in (0, 1, 6, 7, 8, 15, 16, N // 2, N - 2, N - 1)
                                  if p <= N - 1 and p >= 0})
            q_positions += [min(N - 1, q) for q in range(max(0, N - BQ), N)]
            q_positions = sorted(set(q_positions))[:BQ]
            while len(q_positions) < BQ:
                q_positions.append(N - 1)
            for q_idx, pos in enumerate(q_positions):
                self.assertEqual(q_idx, q_positions.index(pos) if len(set(q_positions)) == BQ else q_idx)
            # Explicitly verify every position in [0, N-1] for a contiguous BQ=8 block when N >= BQ.
            starts = {0, max(0, N // 2 - 4), max(0, N - BQ)}
            for q0 in starts:
                for b in range(BQ):
                    pos = min(N - 1, q0 + b)
                    p_parts = [_splitkfa_partial(scores, values, st, en, N, pos=pos)
                               for st, en in bounds]
                    m_out, l_o, st_rec = _splitkfa_reduce(p_parts, track_steps=True)
                    self.assertTrue(math.isfinite(l_o) and l_o > 0.0)
                    self.assertTrue(all(math.isfinite(x) and not math.isnan(x) for x in m_out))
                    ref_c = _reference_softmax(scores, N, values, pos=pos)
                    for got, exp in zip(m_out, ref_c):
                        self.assertAlmostEqual(got, exp, delta=1e-11)

            # (c) Leading -inf score masks: leading splits have part_m = -inf, middle ones too.
            for prefix in sorted({0, 1, min(N - 1, BK - 1), min(N - 1, BK), min(N - 1, 33), max(0, N - 1)}):
                if prefix >= N:
                    continue
                mscores = [(-math.inf if j < prefix else scores[j]) for j in range(N)]
                p_parts = [_splitkfa_partial(mscores, values, st, en, N) for st, en in bounds]
                leading_empties = 0
                for pm, pl, pacc in p_parts:
                    if pm == -math.inf:
                        self.assertEqual(pl, 0.0)
                        self.assertTrue(all(x == 0.0 for x in pacc))
                        if all(p == -math.inf for p in mscores[:max(1, min(N, prefix + 1))]):
                            leading_empties += 1
                m_out, l_o, _ = _splitkfa_reduce(p_parts)
                self.assertTrue(math.isfinite(l_o) and l_o > 0.0)
                self.assertTrue(all(math.isfinite(x) and not math.isnan(x) for x in m_out))
                ref_m = _reference_softmax(mscores, N, values)
                for got, exp in zip(m_out, ref_m):
                    self.assertAlmostEqual(got, exp, delta=1e-11)

            # (d) Extreme magnitude logits and spikes across splits (m rescale stability).
            spike_scores = list(scores)
            spike_scores[N // 2] = 5000.0
            spike_scores[-1] = -5000.0
            p_sp = [_splitkfa_partial(spike_scores, values, st, en, N) for st, en in bounds]
            m_out, l_o, _ = _splitkfa_reduce(p_sp)
            self.assertTrue(math.isfinite(l_o) and l_o > 0.0)
            ref_sp = _reference_softmax(spike_scores, N, values)
            for got, exp in zip(m_out, ref_sp):
                self.assertAlmostEqual(got, exp, delta=1e-10)

    # ---- 4. Static hygiene & receipt consistency (#790) -------------------------------------------
    def test_stage5e_static_hygiene(self):
        self.assertTrue(TOKEN2MEL_HPP.is_file(), f"missing {TOKEN2MEL_HPP}")
        clean = strip_comments(TOKEN2MEL_HPP.read_text(encoding="utf-8"))
        nospace = re.sub(r"\s+", "", clean)
        self.assertTrue(len(clean) > 1000)

        # Zero environment reads / env_* helper calls.
        self.assertIsNone(re.search(r"\bgetenv\s*\(", clean),
                          "minicpmo_token2mel.hpp must not call getenv(")
        self.assertIsNone(re.search(r"\benv_[a-zA-Z0-9_]*\s*\(", clean),
                          "minicpmo_token2mel.hpp must not call env_* helpers")
        self.assertIsNone(re.search(r"\bgetenv\b", clean), "getenv must not appear at all")

        # Zero grf_size<256> (whitespace-tolerant).
        self.assertIsNone(re.search(r"grf_size\s*<\s*256\s*>", clean),
                          "grf_size<256> must not be requested in minicpmo_token2mel.hpp")
        self.assertNotIn("grf_size<256>", nospace)

        # Zero banned subgroup shuffle/broadcast ops (naming-agnostic to Track A helpers).
        for op in ("select_from_group", "group_broadcast", "shift_group_left"):
            self.assertIsNone(re.search(rf"\b{op}\b", clean),
                              f"{op} must not appear in minicpmo_token2mel.hpp")

        # Core public Token2Mel surface retained (used by harness & decoupled tests).
        for method in ("begin_turn", "process_window"):
            self.assertRegex(clean, rf"\b{method}\s*\(", f"Token2Mel::{method} must remain present")

    def _collect_all(self, node, pred):
        found = []
        if isinstance(node, dict):
            for k, v in node.items():
                if pred(k, v):
                    found.append((k, v))
                found.extend(self._collect_all(v, pred))
        elif isinstance(node, list):
            for item in node:
                found.extend(self._collect_all(item, pred))
        return found

    def _validate_stage5e_receipt(self, doc: dict) -> None:
        self.assertIsInstance(doc, dict)
        self.assertTrue(doc, "receipt JSON must not be empty")

        def is_num(x):
            return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

        # 1) samples vs median/mean/min/max (also tolerate samples_ms naming from earlier waves).
        for node in self._iter_dicts(doc):
            for skey in ("samples", "samples_ms"):
                samples = node.get(skey)
                if isinstance(samples, list) and samples and all(is_num(s) for s in samples):
                    expected = {
                        "median": statistics.median(samples),
                        "mean": statistics.fmean(samples),
                        "min": min(samples),
                        "max": max(samples),
                    }
                    candidate_keys = {
                        "median": ("median", f"{skey}_median", "median_turn_ms", "median_ms"),
                        "mean": ("mean", f"{skey}_mean", "mean_turn_ms", "mean_ms"),
                        "min": ("min", f"{skey}_min", "min_turn_ms", "min_ms"),
                        "max": ("max", f"{skey}_max", "max_turn_ms", "max_ms"),
                    }
                    for stat, keys in candidate_keys.items():
                        for k in keys:
                            if k in node and is_num(node[k]):
                                self.assertTrue(
                                    math.isclose(node[k], expected[stat], rel_tol=1e-5, abs_tol=1e-4),
                                    f"receipt {k}={node[k]} disagrees with {len(samples)} {skey} "
                                    f"({expected[stat]})",
                                )

        # 2) win0 / stream / final parity: cos >= 0.999995, rmse <= 1e-5.
        for label in ("win0", "stream", "final"):
            entries = []
            for node in self._iter_dicts(doc):
                sub = node.get(label)
                if isinstance(sub, dict) and ("cos" in sub or "rmse" in sub):
                    entries.append(sub)
                if is_num(node.get(f"{label}_cos")) or is_num(node.get(f"{label}_rmse")):
                    entries.append({"cos": node.get(f"{label}_cos"),
                                    "rmse": node.get(f"{label}_rmse")})
            self.assertTrue(entries, f"receipt missing {label} parity metrics")
            for e in entries:
                self.assertTrue(is_num(e.get("cos")) and e["cos"] >= 0.999995,
                                f"{label} cos={e.get('cos')} < 0.999995")
                self.assertTrue(is_num(e.get("rmse")) and e["rmse"] <= 1e-5,
                                f"{label} rmse={e.get('rmse')} > 1e-5")

        # 3) begin_turn bit-exact 0.0.
        bt_checks = 0
        for node in self._iter_dicts(doc):
            for k, v in node.items():
                if "begin_turn" not in k:
                    continue
                if is_num(v) and ("bit_exact" in k or "max_abs" in k):
                    self.assertEqual(v, 0.0, f"{k} must be bit-exact 0.0, got {v}")
                    bt_checks += 1
                elif isinstance(v, dict):
                    for sk, sv in v.items():
                        if sk in ("max_abs", "bit_exact_max_abs", "max_abs_diff") and is_num(sv):
                            self.assertEqual(sv, 0.0, f"{k}.{sk} must be 0.0, got {sv}")
                            bt_checks += 1
        self.assertGreater(bt_checks, 0, "receipt missing numeric begin_turn bit-exact max_abs field")

        # 4) vram_bytes > 0.
        vram_vals = [v for _, v in self._collect_all(doc, lambda k, v: k == "vram_bytes")]
        self.assertTrue(vram_vals, "receipt missing vram_bytes")
        for v in vram_vals:
            self.assertTrue(is_num(v) and v > 0, f"vram_bytes must be > 0, got {v}")

        # 5) rtf == turn_ms / 3160.0.
        def turn_bases_in(d: dict) -> list[float]:
            bases = []
            t = d.get("turn_ms")
            if is_num(t):
                bases.append(float(t))
            elif isinstance(t, dict):
                for sk in ("median", "mean"):
                    if is_num(t.get(sk)):
                        bases.append(float(t[sk]))
            for sk in ("median_turn_ms", "mean_turn_ms", "turn_ms_median"):
                if is_num(d.get(sk)):
                    bases.append(float(d[sk]))
            return bases

        global_bases = turn_bases_in(doc)
        for node in self._iter_dicts(doc):
            global_bases.extend(turn_bases_in(node))

        rtf_checks = 0
        for node in self._iter_dicts(doc):
            rtf = node.get("rtf")
            if is_num(rtf):
                self.assertGreater(rtf, 0.0)
                bases = turn_bases_in(node) or global_bases
                self.assertTrue(bases, "receipt has rtf but no turn_ms base to check it against")
                self.assertTrue(
                    any(math.isclose(rtf, b / TURN_AUDIO_MS, rel_tol=1e-4, abs_tol=1e-9) for b in bases),
                    f"rtf={rtf} != turn_ms/3160.0 for candidate turn_ms={bases}",
                )
                rtf_checks += 1
        self.assertGreater(rtf_checks, 0, "receipt missing numeric rtf field")

    @staticmethod
    def _iter_dicts(node):
        if isinstance(node, dict):
            yield node
            for v in node.values():
                yield from Stage5ECpuTests._iter_dicts(v)
        elif isinstance(node, list):
            for item in node:
                yield from Stage5ECpuTests._iter_dicts(item)

    def test_stage5e_receipt_consistency_if_present(self):
        if not RECEIPT_JSON.is_file():
            self.skipTest("stage5e receipt not written yet: " + str(RECEIPT_JSON))
        doc = json.loads(RECEIPT_JSON.read_text(encoding="utf-8"))
        self._validate_stage5e_receipt(doc)

    def test_stage5e_receipt_validator_synthetic_and_mutations(self):
        # Exercises the receipt validator even while the real GPU receipt is absent (Track A parallel).
        turn_ms = 27.1234
        doc = {
            "wave": "Wave-75M5E",
            "turn_ms": {"samples": [27.0, 27.2, 27.1234, 27.3, 27.1],
                        "median": 27.1234, "mean": 27.14468, "min": 27.0, "max": 27.3},
            "turn_ms_median": turn_ms,
            "rtf": turn_ms / TURN_AUDIO_MS,
            "vram_bytes": 1_003_840_576,
            "parity": {
                "win0": {"cos": 0.9999995, "rmse": 2.1e-6},
                "stream": {"cos": 0.9999994, "rmse": 2.3e-6},
                "final": {"cos": 0.9999996, "rmse": 1.9e-6},
            },
            "begin_turn_42_bit_exact_max_abs": 0.0,
        }
        self._validate_stage5e_receipt(doc)

        import copy
        mutations = []
        bad1 = copy.deepcopy(doc); bad1["turn_ms"]["median"] = 99.0; mutations.append(bad1)
        bad2 = copy.deepcopy(doc); bad2["parity"]["win0"]["cos"] = 0.99999; mutations.append(bad2)
        bad3 = copy.deepcopy(doc); bad3["parity"]["stream"]["rmse"] = 2e-5; mutations.append(bad3)
        bad4 = copy.deepcopy(doc); bad4["begin_turn_42_bit_exact_max_abs"] = 1e-7; mutations.append(bad4)
        bad5 = copy.deepcopy(doc); bad5["vram_bytes"] = 0; mutations.append(bad5)
        bad6 = copy.deepcopy(doc); bad6["rtf"] = turn_ms / 1000.0; mutations.append(bad6)
        for i, bad in enumerate(mutations):
            with self.assertRaises(AssertionError, msg=f"mutation {i} should have failed"):
                self._validate_stage5e_receipt(bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
