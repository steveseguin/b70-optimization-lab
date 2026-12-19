#!/usr/bin/env python3
"""Offline B70 auxiliary counter receipts. No /sys reads, model or GPU."""
import argparse
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

SCRIPT = Path(__file__).with_name("validate-b70-energy.py")
spec = importlib.util.spec_from_file_location("b70_energy", SCRIPT)
energy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(energy)
CARDS = [f"0000:{n:02x}:00.0" for n in (23, 27, 43, 47, 48, 49)]
CARD, PACKAGE = energy.DOMAINS


def fixture():
    return [{"kind": "metadata", "interval_ms": 100, "cards": [{"bdf": b} for b in CARDS]}] + [
        {"kind": "sample", "elapsed_ms": t,
         "cards": [{"bdf": b, CARD: 900000 + t * (i + 1), PACKAGE: 800000 + t} for i, b in enumerate(CARDS)]}
        for t in (0, 100, 200)
    ]


class Validation(unittest.TestCase):
    def test_six_cards_integer_deltas_and_separate_package_domain(self):
        rows = fixture()
        rows[2]["cards"].reverse()
        receipt = energy.validate(rows, CARDS)
        self.assertEqual(receipt["summary"][CARD]["total_uj"], 4200)
        self.assertEqual(receipt["summary"][PACKAGE]["total_uj"], 1200)
        self.assertEqual(receipt["bdfs"], sorted(CARDS))

    def test_zero_deltas_are_not_missing(self):
        rows = fixture()
        rows[2]["cards"][0][CARD] = rows[1]["cards"][0][CARD]
        self.assertEqual(energy.validate(rows, CARDS)["intervals"][0]["domains"][CARD]["cards"][0]["delta_uj"], 0)

    def test_bad_counter_withholds_whole_aggregate_but_keeps_evidence(self):
        for bad, reason in ((None, "missing_counter"), (899999, "counter_went_backwards"),
                            ("900000", "invalid_counter"), (True, "invalid_counter"), (-1, "invalid_counter")):
            with self.subTest(bad=bad, reason=reason):
                rows = fixture()
                rows[2]["cards"][0][CARD] = bad
                receipt = energy.validate(rows, CARDS)
                interval = receipt["intervals"][0]["domains"][CARD]
                self.assertIsNone(interval["total_uj"])
                self.assertEqual(interval["cards"][0]["status"], reason)
                self.assertEqual(interval["cards"][0]["end_uj"], bad)
                self.assertIsNone(receipt["summary"][CARD]["total_uj"])
                self.assertEqual(receipt["summary"][PACKAGE]["total_uj"], 1200)

    def test_package_can_be_unavailable_without_invalidating_card_energy(self):
        rows = fixture()
        rows[3]["cards"][3].pop(PACKAGE)
        receipt = energy.validate(rows, CARDS)
        self.assertEqual(receipt["summary"][CARD]["total_uj"], 4200)
        self.assertIsNone(receipt["summary"][PACKAGE]["total_uj"])

    def test_missing_duplicate_and_extra_card_fail_closed(self):
        for action in ("missing", "duplicate", "extra"):
            with self.subTest(action=action):
                rows = fixture()
                cards = rows[2]["cards"]
                if action == "missing":
                    cards.pop()
                elif action == "duplicate":
                    cards[0]["bdf"] = cards[1]["bdf"]
                else:
                    cards.append({"bdf": "0000:ff:00.0", CARD: 1, PACKAGE: 1})
                receipt = energy.validate(rows, CARDS)
                self.assertIsNone(receipt["summary"][CARD]["total_uj"])
                self.assertEqual(receipt["intervals"][0]["domains"][CARD]["cards"][0]["status"],
                                 "sample_card_set_mismatch")

    def test_invalid_time_and_stale_interval(self):
        for t, reason in ((0, "non_increasing_or_invalid_time"), (-1, "non_increasing_or_invalid_time"),
                          (True, "non_increasing_or_invalid_time"), (301, "sample_gap")):
            with self.subTest(time=t):
                rows = fixture()
                rows[2]["elapsed_ms"] = t
                receipt = energy.validate(rows, CARDS)
                self.assertIsNone(receipt["summary"][CARD]["total_uj"])
                self.assertEqual(receipt["intervals"][0]["domains"][CARD]["cards"][0]["status"], reason)
        self.assertIsNone(energy.validate(fixture(), CARDS, max_gap_ms=99)["summary"][CARD]["total_uj"])

    def test_one_sample_does_not_yield_zero_energy(self):
        receipt = energy.validate(fixture()[:2], CARDS)
        self.assertIsNone(receipt["summary"][CARD]["total_uj"])
        self.assertEqual(receipt["intervals"], [])

    def test_bad_metadata_refuses_to_relabel_four_or_five_as_six(self):
        for bad in ([[*CARDS[:-1]], [*CARDS[:-1], CARDS[0]]]):
            with self.subTest(bdfs=bad), self.assertRaises(ValueError):
                energy.validate(fixture(), bad)
        with self.assertRaises(ValueError):
            energy.validate(fixture()[1:], CARDS)

    def test_command_status_and_invalid_json(self):
        args = [arg for bdf in CARDS for arg in ("--bdf", bdf)]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "trace.jsonl"
            rows = fixture()

            def run():
                return subprocess.run([sys.executable, SCRIPT, source, *args], text=True,
                                      capture_output=True, timeout=5)

            source.write_text("\n".join(map(json.dumps, rows)) + "\n")
            completed = run()
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(json.loads(completed.stdout)["summary"][CARD]["total_uj"], 4200)

            rows[2]["cards"][0][CARD] = 1
            source.write_text("\n".join(map(json.dumps, rows)) + "\n")
            completed = run()
            self.assertEqual(completed.returncode, 1)
            self.assertIsNone(json.loads(completed.stdout)["summary"][CARD]["total_uj"])

            for invalid in ("{", '{"kind":"sample","elapsed_ms":NaN}', '{"kind":"sample","elapsed_ms":1e309}'):
                source.write_text(json.dumps(rows[0]) + "\n" + invalid + "\n")
                completed = run()
                self.assertEqual(completed.returncode, 2)
                self.assertIn("line 2", completed.stderr)
                self.assertEqual(completed.stdout, "")


class SamplerSelection(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.drm = self.root / "drm"
        self.drm.mkdir()
        sampler_path = SCRIPT.with_name("sample-b70-telemetry.py")
        spec = importlib.util.spec_from_file_location("sampler", sampler_path)
        self.sampler = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.sampler)
        self.bdfs = sorted(self.sampler.MUSE_BDFS) + ["0000:5a:00.0", "0000:5b:00.0"]
        self.power = {}
        for index, bdf in enumerate(self.bdfs):
            power = self.root / "pci" / bdf / "hwmon" / "hwmon2"
            power.mkdir(parents=True)
            for file in ("energy1_input", "energy2_input"):
                (power / file).write_text("1000\n")
            self.power[bdf] = power
            self.link("card" + str(index), bdf)

    def link(self, name, bdf):
        device = self.drm / name
        device.mkdir()
        (device / "device").symlink_to(self.root / "pci" / bdf, target_is_directory=True)

    def test_default_four_cards_and_explicit_six_ignore_connector_cards(self):
        self.link("card0-DP-1", self.bdfs[0])
        default = self.sampler.discover_cards(drm_root=self.drm)
        self.assertEqual({x["bdf"] for x in default}, self.sampler.MUSE_BDFS)
        custom = self.sampler.discover_cards(set(self.bdfs), self.drm)
        self.assertEqual({x["bdf"] for x in custom}, set(self.bdfs))
        self.assertEqual(len(custom), 6)
        self.assertEqual(self.sampler.explicit_bdf("0000:5A:00.0"), "0000:5a:00.0")
        with self.assertRaises(argparse.ArgumentTypeError):
            self.sampler.explicit_bdf("not-a-pci-address")

    def test_missing_and_duplicate_card_addresses_stop_discovery(self):
        with self.assertRaisesRegex(RuntimeError, "expected BDFs.*0000:ff:00.0"):
            self.sampler.discover_cards({"0000:ff:00.0"}, self.drm)
        self.link("card8", self.bdfs[0])
        with self.assertRaisesRegex(RuntimeError, "multiple DRM cards"):
            self.sampler.discover_cards(set(self.bdfs), self.drm)

    def test_sampler_cli_metadata_and_validator_agree_for_six_cards(self):
        output = self.root / "six.jsonl"
        now = iter([0, 0, 0, 0, 100000000, 100000000, 100000000, 200000000])
        def sleep(_seconds):
            for power in self.power.values():
                for file in ("energy1_input", "energy2_input"):
                    counter = power / file
                    counter.write_text(str(int(counter.read_text()) + 1000) + "\n")

        args = ["sample-b70-telemetry.py", "--output", str(output), "--duration-s", "0.2"]
        args += [arg for bdf in self.bdfs for arg in ("--bdf", bdf)]
        discover = self.sampler.discover_cards
        with (mock.patch.object(sys, "argv", args),
              mock.patch.object(self.sampler, "time", SimpleNamespace(monotonic_ns=lambda: next(now), sleep=sleep)),
              mock.patch.object(self.sampler.signal, "signal"),
              mock.patch.object(self.sampler, "discover_cards", side_effect=lambda expected: discover(expected, self.drm))):
            self.sampler.main()
        receipt = energy.validate(energy.read_records(output), self.bdfs)
        self.assertEqual(receipt["samples"], 2)
        self.assertEqual(receipt["summary"][CARD]["total_uj"], 6000)
        self.assertEqual(receipt["summary"][PACKAGE]["total_uj"], 6000)
        self.assertEqual(receipt["bdfs"], sorted(self.bdfs))

    def test_cli_rejects_invalid_or_duplicate_argument_before_capture(self):
        output = self.root / "must-not-exist.jsonl"
        for bdf_args in (["--bdf", "garbage"], ["--bdf", "0000:5A:00.0", "--bdf", "0000:5a:00.0"]):
            with self.subTest(args=bdf_args), mock.patch.object(
                    sys, "argv", ["sample-b70-telemetry.py", "--output", str(output), *bdf_args]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
                    self.sampler.main()
                self.assertEqual(result.exception.code, 2)
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
