#!/usr/bin/env python3
"""Offline B70 auxiliary counter receipts. No /sys reads, model or GPU."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
