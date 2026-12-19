#!/usr/bin/env python3
"""Regression coverage for IGC metadata. No graphics driver needed."""
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from arcane_zeinfo import added_spills, scan


def image(*rows):
    def kernel(name, fields, buffer):
        header = f"  - name: {name}\n    execution_env:\n      simd_size: 16\n"
        header += "".join(f"      {k}: {v}\n" for k, v in fields.items())
        if buffer:
            header += f"    per_thread_memory_buffers:\n      - type: scratch\n        usage: {buffer}\n        size: 8192\n"
        return header

    section = ("---\nkernels:\n" + "".join(kernel(*r) for r in rows) +
               "kernels_misc_info:\n  - name: ignored\n    args_info: []\n...\n").encode()
    names = b"\x00.ze_info\x00"
    table = bytearray(4 * 64)
    table[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<H", table, 18, 205)
    struct.pack_into("<Q", table, 40, 64)
    struct.pack_into("<HHH", table, 58, 64, 3, 1)
    struct.pack_into("<QQ", table, 128 + 24, len(table), len(names))
    struct.pack_into("<I", table, 192, 1)
    struct.pack_into("<QQ", table, 192 + 24, len(table) + len(names), len(section))
    return table + names + section


class ZeInfo(unittest.TestCase):
    def read(self, data):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "example"
            p.write_bytes(b"host binary" + data)
            return scan(p)

    def test_versions(self):
        a = image(("old", {"spill_mem_size": 8}, None),
                  ("new", {"spill_size": 16}, "single_space"), ("both", {"spill_size": 32, "spill_mem_size": 32}, None))
        b = image(("allocation", {}, "spill_fill"), ("private", {"private_size": 64}, "private_space"),
                  ("scratch", {"scratch_memory_size": 128}, "single_space"), ("clean", {"spill_size": 0}, None))
        report = self.read(a + b)
        self.assertEqual((report["images"], report["kernels"], report["spills"]), (2, 7, 4))
        self.assertEqual((report["thread_buffer_kernels"], report["private_kernels"]), (4, 1))
        self.assertEqual([k["spill_bytes"] for k in report["spill_kernels"]], [8, 16, 32, 0])
        self.assertEqual(report["spill_kernels"][-1]["spill_fill_bytes"], 8192)

    def test_compare(self):
        a = image(("Q", {"spill_size": 16}, None))
        b = image(("Q", {"spill_size": 32}, None))
        ref = self.read(a)
        self.assertEqual(added_spills(ref, ref), [])
        self.assertEqual(added_spills(self.read(b), ref), [("Q", 32, 0)])
        self.assertEqual(added_spills(self.read(a + a), ref), [("Q", 16, 0)])

    def test_missing_or_truncated(self):
        for data in (b"", image(("Q", {}, None))[:-4], image()):
            with self.assertRaises(ValueError):
                self.read(data)


if __name__ == "__main__":
    unittest.main()
