#!/usr/bin/env python3
"""Wave-17B #318. Check the launch policy and model Q6_K MoE down on CPU.

Both schedules use scalar FP32 dots in place of DPAS. Compare the bits after
the kernel's ordered FP32 FMAs and thread reduction, including signed zero.
"""

import ctypes
from pathlib import Path
import random
import re
import struct
import unittest


HEADER = Path(__file__).resolve().parents[1] / "include/kernels/moe/xe2_kquant_moe_dpas_m8.hpp"
SOURCE = re.sub(r"//[^\n]*", "", HEADER.read_text())
HALF = struct.Struct("<e")
FLOAT = struct.Struct("<f")
TILE_BYTES = 16 * 210
fmaf = ctypes.CDLL(None).fmaf
fmaf.argtypes = [ctypes.c_float] * 3
fmaf.restype = ctypes.c_float


def section(name):
    body = SOURCE.split(name, 1)[1].split("\n}", 1)[0]
    return " ".join(body.split())


def fixture(n, ff, count):
    rng = random.Random(318)
    # Use the last of two experts. Low bits, high bits and signed scales
    # are arbitrary bytes. Give each column a finite FP16 block multiplier.
    bank = bytearray(rng.randbytes(2 * n * (ff // 256) * 210))
    for base in range(0, len(bank), TILE_BYTES):
        for lane in range(16):
            HALF.pack_into(bank, base + 3328 + lane * 2, rng.uniform(-0.02, 0.02))
    slots = (63, 2, 17, 0, 56, 19, 31, 8)[:count]
    row = struct.Struct(f"<{ff}e")
    rows = {s: row.unpack(row.pack(*(rng.uniform(-2, 2) for _ in range(ff)))) for s in slots}
    return memoryview(bank), rows


def accumulate(tile, lane, half, x, acc):
    """One 128-value activation slice, eight successive 16-value dots."""
    d = HALF.unpack_from(tile, 3328 + 2 * lane)[0]
    for group in range(8):
        quarter, part = divmod(group, 2)
        lo = half * 1024 + (quarter % 2) * 512
        hi = 2048 + half * 512
        dot = 0.0
        for i in range(16):
            off = part * 256 + (i // 4) * 64 + lane * 4 + i % 4
            low = (tile[lo + off] >> (4 * (quarter // 2))) & 15
            high = (tile[hi + off] >> (2 * quarter)) & 3
            q = (low | (high << 4)) - 32
            dot = ctypes.c_float(dot + q * x[group * 16 + i]).value
        sc = tile[3072 + half * 128 + (group // 4) * 64 + lane * 4 + group % 4]
        scale = (sc if sc < 128 else sc - 256) * d
        acc = fmaf(scale, dot, acc)
    return acc


def one_tile_reference(bank, rows, n, ff):
    """Original full-width grid, one independent 16-column band at a time."""
    blocks = ff // 256
    threads = 1 if blocks == 1 else 2
    result = {}
    for slot, x in rows.items():
        for band in range(n // 16):
            for lane in range(16):
                sums = [0.0] * threads
                for b in range(blocks):
                    base = ((n // 16 + band) * blocks + b) * TILE_BYTES
                    tile = bank[base:base + TILE_BYTES]
                    tid = b % threads
                    for half in (0, 1):
                        k = b * 256 + half * 128
                        sums[tid] = accumulate(tile, lane, half, x[k:k + 128], sums[tid])
                value = sums[0] if threads == 1 else sums[0] + sums[1]
                result[slot, band * 16 + lane] = FLOAT.pack(value)
    return result


def down_stripe(bank, rows, n, ff, first, width, tiles):
    """Model the new grid, shared activation loads and per-tile SLM offsets."""
    blocks = ff // 256
    threads = 2 if ff >= 512 else 1
    stripe = (n + first) * blocks * 210
    slots = list(rows)
    out = [None] * ((max(slots) + 1) * width)
    for wg in range(width // (16 * tiles)):
        partial = [0.0] * (tiles * threads * 128)
        for tid in range(threads):
            for b in range(tid, blocks, threads):
                for half in (0, 1):
                    k = b * 256 + half * 128
                    activations = [rows[s][k:k + 128] for s in slots]
                    for nt in range(tiles):
                        base = stripe + ((wg * tiles + nt) * blocks + b) * TILE_BYTES
                        tile = bank[base:base + TILE_BYTES]
                        for c, x in enumerate(activations):
                            for lane in range(16):
                                i = (nt * threads + tid) * 128 + c * 16 + lane
                                partial[i] = accumulate(tile, lane, half, x, partial[i])
        for tid in range(threads):
            for task in range(tid, len(slots) * tiles, threads):
                c, nt = divmod(task, tiles)
                for lane in range(16):
                    i = nt * threads * 128 + c * 16 + lane
                    value = partial[i] if threads == 1 else partial[i] + partial[i + 128]
                    dst = slots[c] * width + (wg * tiles + nt) * 16 + lane
                    if out[dst] is not None:
                        raise AssertionError(f"duplicate store at {dst}")
                    out[dst] = FLOAT.pack(value)
    return {(s, first + col): out[s * width + col] for s in slots for col in range(width)}


class MoeQ6K(unittest.TestCase):
    def test_layer_eligibility(self):
        # The final slot reduction reads 32 columns. A single-tile down
        # fallback does not make an odd number of bands a valid full layer.
        guard = section("inline bool can_launch_kquant_moe_dpas_m8(")
        match = re.search(r"\(E % (\d+)\) == 0 && E >= (\d+)", guard)
        self.assertIsNotNone(match)
        multiple, minimum = map(int, match.groups())
        for n in (0, 1, 15, 16, 31, 32, 33, 48, 64, 96, 2048):
            with self.subTest(n=n):
                self.assertEqual(n >= minimum and n % multiple == 0, n in (32, 64, 96, 2048))
        self.assertIn("(FF_exp % 256) == 0", guard)
        self.assertIn("dn_wtype == GGML_Q6_K", guard)
        prefill = section("inline DpasEvents launch_kquant_moe_grouped_prefill(")
        self.assertIn("!can_launch_kquant_moe_dpas_m8(", prefill)
        self.assertIn("FF != 256 && FF != 512", prefill)

    def test_ordinary_dispatch(self):
        launch = section("inline DpasEvents launch_kquant_moe_ffn_dpas_m8(")
        down = launch.split("auto down6 =", 1)[1]
        self.assertIn("if ((E % 32) == 0) {", down)
        aligned, fallback = down.split("if ((E % 32) == 0) {", 1)[1].split("} return", 1)
        for branch, tiles in ((aligned, 2), (fallback, 1)):
            grid = f"{{max_u, static_cast<size_t>(E / {16 * tiles}) * Threads}}, {{1, Threads}}"
            self.assertIn(grid, branch)
            self.assertIn(f"EsimdMoeDownQ6KDpasKernel<{tiles}, Threads>", branch)
            self.assertIn("eb_dn_b, E, FF_exp", branch)
        self.assertIn("(FF_exp >= 512) ? down6.template operator()<2>() "
                      ": down6.template operator()<1>()", down)

    def test_grouped_dispatch(self):
        launch = section("inline sycl::event launch_grouped_down_stripe(")
        self.assertIn("width <= 0 || width % 32 || first_col < 0 || "
                      "first_col % 32 || first_col > E - width", launch)
        self.assertIn("exp_bytes = row_bytes * E", launch)
        self.assertIn("first_col * row_bytes", launch)
        q6, k45 = launch.split("if constexpr (WT == GGML_Q6_K)", 1)[1].split("} else {", 1)
        self.assertIn("{max_tiles, static_cast<size_t>(width / 32) * Threads}, {1, Threads}", q6)
        self.assertIn("EsimdMoeDownQ6KDpasKernel<2, Threads, true>", q6)
        self.assertIn("exp_bytes, width, FF, tile_starts", q6)
        self.assertIn("width / 16) * Threads", k45)
        self.assertIn("EsimdMoeDownK45DpasKernel<WT, 1, Threads, true>", k45)
        self.assertIn("if (FF == 256) return launch.template operator()<WT, 1>()", launch)
        self.assertIn("return launch.template operator()<WT, 2>()", launch)

    def test_kernel_order(self):
        kernel = section("struct EsimdMoeDownQ6KDpasKernel {")
        self.assertIn("grf_size<128>", kernel)
        self.assertIn("for (int b = tid; b < nb; b += WG_TH)", kernel)
        # Each half-block is loaded once before traversing both N tiles.
        half = kernel.split("for (int h = 0; h < 2; ++h)", 1)[1]
        loads, tiles = half.split("for (int nt = 0; nt < N_TILES; ++nt)", 1)
        self.assertIn("es::block_load<hf, 64>(ap)", loads)
        self.assertIn("es::block_load<hf, 64>(ap + 64)", loads)
        self.assertIn("((wg_n * N_TILES + nt) * nb + b) * TILE_BYTES", tiles)
        self.assertIn("(wg_n * N_TILES + nt) * 16", tiles)
        self.assertIn("esx::fma(s1, r1, esx::fma(s0, r0, cur))", kernel)
        offsets = re.findall(r"apply_quarter\((\d+), d0, d1\)", kernel)
        self.assertEqual(offsets, ["0", "2", "64", "66"])
        self.assertIn("WG_TH * N_TILES * 512", kernel)
        self.assertIn("(nt * WG_TH + t) * 512 + c * 64", kernel)

    def test_bit_exact_down(self):
        # 16 and 48 exercise only the down fallback. 768 and 2048 exercise
        # multiple K blocks on a single thread before the ordered reduction.
        for n, ff, count in ((16, 256, 1), (48, 512, 3), (32, 256, 8),
                             (32, 512, 1), (64, 768, 3), (32, 2048, 2)):
            with self.subTest(n=n, ff=ff, count=count):
                bank, rows = fixture(n, ff, count)
                expected = one_tile_reference(bank, rows, n, ff)
                actual = down_stripe(bank, rows, n, ff, 0, n, 2 if n % 32 == 0 else 1)
                self.assertEqual(actual, expected)

    def test_grouped_short_last_stripe(self):
        for ff in (256, 512):
            with self.subTest(ff=ff):
                bank, rows = fixture(96, ff, 8)
                expected = one_tile_reference(bank, rows, 96, ff)
                actual = down_stripe(bank, rows, 96, ff, 0, 64, 2)
                actual.update(down_stripe(bank, rows, 96, ff, 64, 32, 2))
                self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
