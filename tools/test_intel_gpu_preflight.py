"""Offline Intel preflight checks with synthetic device records and SYCL wrappers."""
import contextlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

if __package__:
    from . import intel_gpu_preflight as preflight
else:
    import intel_gpu_preflight as preflight


def wrapper(*, windows=False, jit=False):
    """One image, one v3 descriptor and its compile target property."""
    data = bytearray(1024)
    if windows:
        data[:2] = b"MZ"
        struct.pack_into("<I", data, 60, 64)
        struct.pack_into("<4sHH", data, 64, b"PE\0\0", 0x8664, 1)
        struct.pack_into("<HHH", data, 84, 32, 0, 0x20B)
        struct.pack_into("<8sIIII", data, 120, b".rdata", 768, 256, 768, 256)
    else:
        data[:6] = b"\x7fELF\x02\x01"
        struct.pack_into("<Q", data, 40, 64)
        struct.pack_into("<HHH", data, 58, 64, 2, 0)
        struct.pack_into("<QQ", data, 64 + 24, 192, 8)
        data[192:200] = b".rodata\0"
        struct.pack_into("<IIQQQQ", data, 128, 0, 1, 2, 256, 256, 768)
    struct.pack_into("<HHI9Q", data, 256, 3, 4, 0, 336, 0, 0, 384, 448, 0, 0, 448, 472)
    if jit:
        data[336:342] = b"spir64"
        data[384:388] = b"\x03\x02#\x07"
    else:
        data[336:346] = b"spir64_gen"
        data[384:390] = b"\x7fELF\x02\x01"
        struct.pack_into("<H", data, 384 + 18, 205)
        struct.pack_into("<3Q", data, 448, 512, 472, 504)
        label = b"intel_gpu_bmg_g21"
        struct.pack_into("<4Q", data, 472, 560, 592, 2, 8 + len(label))
        data[512:536] = b"SYCL/device requirements"
        data[560:574] = b"compile_target"
        struct.pack_into("<Q", data, 592, 8 * len(label))
        data[600:600+len(label)] = label
    return data


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(preflight.C, "CDLL", side_effect=AssertionError("live probe")))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.engine = self.root / "fixture"
        self.engine.write_bytes(wrapper())
        self.card = ("--pci-id", "8086:e20b", "--subgroups", "16,32", "--slm-bytes", "131072")

    def run_cli(self, code, *args):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(preflight.main([*map(str, args), "--json"]), code)
        return json.loads(output.getvalue())

    def test_binary_formats(self):
        for windows in (False, True):
            for jit in (False, True):
                with self.subTest(windows=windows, jit=jit):
                    self.assertEqual(preflight.embedded_images(wrapper(windows=windows, jit=jit)),
                                     {"spir64" if jit else "bmg_g21": 1})

    def test_rejects_incidental_labels_and_invalid_pointers(self):
        bad = wrapper()
        struct.pack_into("<Q", bad, 256 + 32, 4096)
        for data in (b"intel_gpu_bmg_g21", bad, wrapper()[:256]):
            with self.assertRaises(ValueError):
                preflight.embedded_images(data)

    def test_binary_verdict_checks_target(self):
        report = self.run_cli(0, "--binary", self.engine, *self.card)
        self.assertEqual(report["binary"]["image_counts"], {"bmg_g21": 1})
        self.assertEqual(report["devices"][0]["profile"], "b580")
        for target in ("xe2_fat", "bmg_g31", "spir64"):
            report = self.run_cli(1, "--binary", self.engine, "--target", target, *self.card)
            self.assertIn("missing binary images", str(report["issues"]))

    def test_declared_target_only_is_a_plan(self):
        self.assertEqual(self.run_cli(3, "--target", "intel_gpu_bmg_g21", *self.card)["status"], "plan only")
        self.run_cli(1, "--target", "bmg_g31", *self.card)
        self.run_cli(1, "--target", "spir64", "--pci-id", "10de:e223", *self.card[2:])
        self.run_cli(1, "--target", "bmg_g21", "--pci-id", "e20b")

    def test_selected_cards_and_kernel_limits(self):
        inventory = self.root / "devices.json"
        inventory.write_text(json.dumps({"devices": [
            {"index": 2, "pci_id": "56a0", "slm_bytes": 65536, "subgroup_sizes": [8, 16, 32]},
            {"index": 7, "pci_id": "e223", "slm_bytes": 131072, "subgroup_sizes": [32]},
        ]}))
        args = ("--inventory", inventory, "--target", "spir64")
        self.run_cli(3, *args, "--cards", "2", "--kernel", "mla")
        self.assertIn("SLM", str(self.run_cli(1, *args, "--cards", "2")["issues"]))
        self.assertIn("subgroup", str(self.run_cli(1, *args, "--kernel", "mla")["issues"]))
        for cards in ("2,2", "3"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                preflight.main([*map(str, args), "--cards", cards])
            self.assertEqual(exc.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
