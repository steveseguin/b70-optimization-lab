#!/usr/bin/env python3
"""Wave-75M5F: stdlib-only CPU unit & static-hygiene proofs for MiniCPM-o 5.5 CausalVocoder.

Pure Python stdlib (zero SYCL runtime, zero GPU, zero compiler invocations). Covers:
  1. MT=2, NT=1 tap-innermost scaled-FP16 (x2048.0f) prepack bijection
     [oc/16][ic/16][tap][2][hi 128 | lo 128] across all stages[0..2] XMX Conv1d shapes:
     exact 4 B/param parity vs FP32, zero collisions, full coverage, round-trip accuracy,
     and FP16 non-overflow / FTZ immunity for |w| <= 65504 (incl. |w| <= 1.8, |x| <= 316).
  2. BMG-G31 16-byte pitch alignment proofs for aligned_pitch(n) = (n + 3) & ~3 across
     n = 1..10681 (incl. n=450 -> 452, n=50 -> 52, n=1 -> 4, n=10681 -> 10684).
  3. Causal Conv1d boundary/dilation/skip/Snake/BranchMode 2/3 math vs FP64 reference,
     plus sin_squared polynomial reduction accuracy proof for |z| <= 1000.0.
  4. Static hygiene on arcane/src/models/minicpmo_vocoder.hpp (zero getenv/env_*,
     zero grf_size<256>, zero select_from_group/group_broadcast/shift_group_left).
  5. #790 receipt validator for results/minicpmo55-stage5f-vocoder.json (skips cleanly
     when absent; self-tested with synthetic + mutation cases).

Run:
  python3 -B -m unittest -v arcane/tests/test_minicpmo55_stage5f_cpu.py
"""
import copy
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
VOCODER_HPP = ARCANE / "src/models/minicpmo_vocoder.hpp"
RECEIPT_JSON = REPO / "results/minicpmo55-stage5f-vocoder.json"

TURN_AUDIO_MS = 3160.0
LO_SCALE = 2048.0
K_STEP = 256  # halfs per [8 oc][16 ic] tile: 128 hi + 128 lo
MT = 2

# All stages[0..2] XMX Conv1d shapes: (in_ch, out_ch, taps)
VOCODER_XMX_SHAPES = (
    # stage 0
    (512, 256, 16),  # up
    (256, 256, 7),   # source
    (256, 256, 3),   # br0
    (256, 256, 7),   # br1
    (256, 256, 11),  # br2
    # stage 1
    (256, 128, 11),  # up
    (128, 128, 7),   # source
    (128, 128, 3),   # br0
    (128, 128, 7),   # br1
    (128, 128, 11),  # br2
    # stage 2
    (128, 64, 7),    # up
    (64, 64, 11),    # source
    (64, 64, 3),     # br0
    (64, 64, 7),     # br1
    (64, 64, 11),    # br2
)

_F16 = struct.Struct("<e")


def f16(x: float) -> float:
    try:
        return _F16.unpack(_F16.pack(x))[0]
    except OverflowError:
        return math.inf if x > 0.0 else -math.inf


def aligned_pitch(n: int) -> int:
    return (n + 3) & ~3


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def pack_index(o: int, i: int, k: int, in_ch: int, taps: int, mt: int = MT) -> int:
    step = ((o // (8 * mt)) * (in_ch // 16) + (i // 16)) * taps + k
    return (step * mt + (o // 8) % mt) * K_STEP + (o % 8) * 16 + (i % 16)


def sin_squared_poly(z: float) -> float:
    k = round(z * 0.318309886183790672)
    r = z - k * 3.140625
    r = r - k * 9.67502593994140625e-4
    r = r - k * 1.509957990978376432e-7
    q = r * r
    p = q * -2.50521083854417188e-8 + 2.75573192239858907e-6
    p = p * q - 1.98412698412698413e-4
    p = p * q + 8.33333333333333333e-3
    p = p * q - 1.66666666666666667e-1
    s = r + r * q * p
    return s * s


def _iter_dicts(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _iter_dicts(v)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_dicts(item)


class Stage5FCpuTests(unittest.TestCase):
    # ---- 1. Prepack bijection & scaled-FP16 safety -----------------------------------------
    def test_prepack_bytes_and_bijection_all_stages(self):
        for in_ch, out_ch, taps in VOCODER_XMX_SHAPES:
            self.assertEqual(in_ch % 16, 0)
            self.assertEqual(out_ch % (8 * MT), 0)
            n_params = out_ch * in_ch * taps
            total_halves = 2 * n_params
            # Exact 4 B/param parity vs FP32 weights
            self.assertEqual(total_halves * 2, n_params * 4)

            # Fast exhaustive outer-tile bijection over every (oc_tile, ic_tile, tap, m)
            seen_steps = set()
            n_ob = out_ch // (8 * MT)
            n_ib = in_ch // 16
            for ob in range(n_ob):
                for ib in range(n_ib):
                    for k in range(taps):
                        step = (ob * n_ib + ib) * taps + k
                        for m in range(MT):
                            base = (step * MT + m) * K_STEP
                            self.assertEqual(base % K_STEP, 0)
                            self.assertTrue(0 <= base and base + K_STEP <= total_halves)
                            self.assertNotIn(base, seen_steps)
                            seen_steps.add(base)
            self.assertEqual(len(seen_steps), n_ob * n_ib * taps * MT)
            self.assertEqual(len(seen_steps) * K_STEP, total_halves)

        # Element-level round-trip bijection on representative shapes (incl. even K=16)
        for in_ch, out_ch, taps in ((32, 16, 16), (16, 16, 11), (32, 32, 3)):
            rng = random.Random(0x5F00 + in_ch + out_ch + taps)
            n_params = out_ch * in_ch * taps
            packed = [0.0] * (2 * n_params)
            covered = bytearray(2 * n_params)
            for o in range(out_ch):
                for i in range(in_ch):
                    for k in range(taps):
                        w = rng.uniform(-1.8, 1.8)
                        idx = pack_index(o, i, k, in_ch, taps)
                        idx_lo = idx + 128
                        for p in (idx, idx_lo):
                            self.assertEqual(covered[p], 0)
                            covered[p] = 1
                        hi = f16(w)
                        lo_s = f16((w - hi) * LO_SCALE)
                        packed[idx] = hi
                        packed[idx_lo] = lo_s
                        self.assertAlmostEqual(w, hi + lo_s / LO_SCALE, delta=1e-6)
            self.assertTrue(all(v == 1 for v in covered))

    def test_scaled_fp16_overflow_and_ftz_immunity(self):
        # Analytical check up to FP16 max 65504
        for v in (-65504.0, 65504.0, -316.0, 316.0, -1.8, 1.8, 0.0, -0.0, 1e-6, -1e-6, 5.960464477539063e-8):
            hi = f16(v)
            lo_s = f16((v - hi) * LO_SCALE)
            self.assertTrue(math.isfinite(hi) and math.isfinite(lo_s))
            self.assertLessEqual(abs(lo_s), 32768.0)

        # Typical live weight/activation magnitudes (max_w <= 1.8, max_x <= 316) stay normal after x2048
        rng = random.Random(0x5F2048)
        sq_err_3p = 0.0
        sq_err_1p = 0.0
        sq_ref = 0.0
        for _ in range(4000):
            w = rng.uniform(-1.8, 1.8)
            x = rng.uniform(-316.0, 316.0)
            whi, wlo = f16(w), f16((w - f16(w)) * LO_SCALE)
            xhi, xlo = f16(x), f16((x - f16(x)) * LO_SCALE)
            self.assertTrue(math.isfinite(whi) and math.isfinite(wlo))
            self.assertTrue(math.isfinite(xhi) and math.isfinite(xlo))
            ref = w * x
            est_1p = whi * xhi
            est_3p = est_1p + (wlo * xhi + whi * xlo) / LO_SCALE
            sq_ref += ref * ref
            sq_err_1p += (est_1p - ref) ** 2
            sq_err_3p += (est_3p - ref) ** 2
        rel_1p = math.sqrt(sq_err_1p / sq_ref)
        rel_3p = math.sqrt(sq_err_3p / sq_ref)
        self.assertLess(rel_3p, 1e-6)
        self.assertLess(rel_3p, rel_1p * 1e-2)

    # ---- 2. 16-byte pitch alignment proofs --------------------------------------------------
    def test_aligned_pitch_all_valid_lengths(self):
        self.assertEqual(aligned_pitch(1), 4)
        self.assertEqual(aligned_pitch(50), 52)
        self.assertEqual(aligned_pitch(450), 452)
        self.assertEqual(aligned_pitch(452), 452)
        self.assertEqual(aligned_pitch(10681), 10684)
        for n in range(1, 10682):
            p = aligned_pitch(n)
            self.assertEqual(p % 4, 0, f"n={n} -> p={p}")
            self.assertEqual((p * 4) % 16, 0, f"n={n} -> bytes={p*4}")
            self.assertGreaterEqual(p, n)
            self.assertLessEqual(p - n, 3)

    # ---- 3. Conv1d boundary/dilation/epilogue & sin_squared accuracy -----------------------
    def test_causal_conv1d_boundary_dilation_epilogues_vs_fp64(self):
        rng = random.Random(0xC041)
        in_ch, out_ch, taps, dilation, n, left = 16, 16, 11, 5, 35, 50
        x = [[rng.uniform(-50.0, 50.0) for _ in range(n)] for _ in range(in_ch)]
        w = [[[rng.uniform(-0.2, 0.2) for _ in range(taps)] for _ in range(in_ch)] for _ in range(out_ch)]
        bias = [rng.uniform(-0.5, 0.5) for _ in range(out_ch)]
        skip = [[rng.uniform(-10.0, 10.0) for _ in range(n)] for _ in range(out_ch)]
        old = [[rng.uniform(-10.0, 10.0) for _ in range(n)] for _ in range(out_ch)]
        alpha = [rng.uniform(0.1, 3.0) for _ in range(out_ch)]

        # Verify zero-padded left head + interior + epilogues match FP64 under 3-pass FP16
        for epi in ("store", "snake", "add", "average"):
            sq_err = 0.0
            sq_ref = 0.0
            for o in range(out_ch):
                for t in range(n):
                    ref = bias[o]
                    acc_hi = 0.0
                    acc_lo = 0.0
                    for ic in range(in_ch):
                        for k in range(taps):
                            at = t - left + k * dilation
                            xv = x[ic][at] if 0 <= at < n else 0.0
                            wv = w[o][ic][k]
                            ref += xv * wv
                            xhi, xlo = f16(xv), f16((xv - f16(xv)) * LO_SCALE)
                            whi, wlo = f16(wv), f16((wv - f16(wv)) * LO_SCALE)
                            acc_hi += xhi * whi
                            acc_lo += xhi * wlo + xlo * whi
                    got = acc_hi + acc_lo / LO_SCALE + bias[o]
                    if epi != "store":
                        ref += skip[o][t]
                        got += skip[o][t]
                    if epi == "snake":
                        a = alpha[o]
                        ref += math.sin(ref * a) ** 2 / (a + 1e-9)
                        got += sin_squared_poly(got * a) / (a + 1e-9)
                    elif epi == "add":
                        ref += old[o][t]
                        got += old[o][t]
                    elif epi == "average":
                        ref = (ref + old[o][t]) / 3.0
                        got = (got + old[o][t]) / 3.0
                    sq_ref += ref * ref
                    sq_err += (got - ref) ** 2
            self.assertLess(math.sqrt(sq_err / sq_ref), 1e-6, f"epi={epi}")

    def test_sin_squared_poly_accuracy(self):
        max_abs = 0.0
        for i in range(-1000, 1001):
            z = i * 0.005 * math.pi
            got = sin_squared_poly(z)
            ref = math.sin(z) ** 2
            max_abs = max(max_abs, abs(got - ref))
        for z in (-1000.0, -315.245, -100.0, -1.23456, 0.0, 1.23456, 100.0, 315.245, 1000.0):
            got = sin_squared_poly(z)
            ref = math.sin(z) ** 2
            max_abs = max(max_abs, abs(got - ref))
        self.assertLess(max_abs, 1e-6)

    # ---- 4. Static hygiene ------------------------------------------------------------------
    def test_vocoder_stage5f_static_hygiene(self):
        self.assertTrue(VOCODER_HPP.is_file())
        clean = strip_comments(VOCODER_HPP.read_text(encoding="utf-8"))
        self.assertIsNone(re.search(r"\bgetenv\b", clean))
        self.assertIsNone(re.search(r"\benv_[a-zA-Z0-9_]*\s*\(", clean))
        self.assertIsNone(re.search(r"grf_size\s*<\s*256\s*>", clean))
        for op in ("select_from_group", "group_broadcast", "shift_group_left"):
            self.assertIsNone(re.search(rf"\b{op}\b", clean), op)
        for sym in ("CausalVocoder", "begin_turn", "process_mel", "aligned_pitch"):
            self.assertRegex(clean, rf"\b{sym}\b", sym)

    # ---- 5. #790 receipt validator ----------------------------------------------------------
    def _validate_receipt(self, doc: dict) -> None:
        self.assertIsInstance(doc, dict)
        self.assertTrue(doc)

        def is_num(x):
            return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

        stat_hits = 0
        for node in _iter_dicts(doc):
            samples = node.get("samples")
            if isinstance(samples, list) and samples and all(is_num(s) for s in samples):
                for key, exp in (
                    ("median", statistics.median(samples)),
                    ("mean", statistics.fmean(samples)),
                    ("min", min(samples)),
                    ("max", max(samples)),
                ):
                    if key in node and is_num(node[key]):
                        self.assertTrue(
                            math.isclose(node[key], exp, rel_tol=1e-5, abs_tol=1e-4),
                            f"{key}={node[key]} != {exp}",
                        )
                        stat_hits += 1
        self.assertGreater(stat_hits, 0)

        # cos >= 0.999999, rmse <= 5e-6, zero_prefix_samples == 3840
        p = doc.get("parity", {})
        self.assertTrue(is_num(p.get("cos")) and p["cos"] >= 0.999999, f"cos={p.get('cos')}")
        self.assertTrue(is_num(p.get("rmse")) and p["rmse"] <= 5e-6, f"rmse={p.get('rmse')}")
        self.assertEqual(p.get("zero_prefix_samples"), 3840)
        self.assertEqual(p.get("zero_prefix_max_abs"), 0.0)
        self.assertEqual(doc.get("begin_turn_42_bit_exact_max_abs"), 0.0)

        # vram_bytes > 0
        vram = doc.get("vram_bytes")
        self.assertTrue(is_num(vram) and vram > 0, f"vram_bytes={vram}")

        # rtf == turn_ms.median / 3160.0
        t_med = doc["turn_ms"]["median"]
        self.assertTrue(is_num(doc.get("rtf")) and math.isclose(doc["rtf"], t_med / TURN_AUDIO_MS, rel_tol=1e-4))

    def test_stage5f_receipt_consistency_if_present(self):
        if not RECEIPT_JSON.is_file():
            self.skipTest("stage5f receipt not written yet: " + str(RECEIPT_JSON))
        doc = json.loads(RECEIPT_JSON.read_text(encoding="utf-8"))
        self._validate_receipt(doc)

    def test_stage5f_receipt_validator_synthetic_and_mutations(self):
        samples = [10.0, 10.2, 10.4, 10.6]
        t_med = statistics.median(samples)
        doc = {
            "wave": "Wave-75M5F",
            "vram_bytes": 104427008,
            "turn_ms": {
                "samples": samples,
                "median": t_med,
                "mean": statistics.fmean(samples),
                "min": min(samples),
                "max": max(samples),
            },
            "rtf": t_med / TURN_AUDIO_MS,
            "begin_turn_42_bit_exact_max_abs": 0.0,
            "parity": {
                "cos": 0.99999995,
                "rmse": 1.2e-6,
                "zero_prefix_samples": 3840,
                "zero_prefix_max_abs": 0.0,
            },
        }
        self._validate_receipt(doc)

        mutations = []
        b1 = copy.deepcopy(doc); b1["turn_ms"]["median"] = 99.0; mutations.append(b1)
        b2 = copy.deepcopy(doc); b2["parity"]["cos"] = 0.99999; mutations.append(b2)
        b3 = copy.deepcopy(doc); b3["parity"]["rmse"] = 6e-6; mutations.append(b3)
        b4 = copy.deepcopy(doc); b4["parity"]["zero_prefix_samples"] = 0; mutations.append(b4)
        b5 = copy.deepcopy(doc); b5["begin_turn_42_bit_exact_max_abs"] = 1e-7; mutations.append(b5)
        b6 = copy.deepcopy(doc); b6["vram_bytes"] = 0; mutations.append(b6)
        b7 = copy.deepcopy(doc); b7["rtf"] = t_med / 1000.0; mutations.append(b7)
        for i, bad in enumerate(mutations):
            with self.assertRaises(AssertionError, msg=f"mutation {i} should fail"):
                self._validate_receipt(bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
