# SPDX-License-Identifier: Apache-2.0
"""Regression tests for vendor-neutral default profile selection in tools/ikc/cli.py."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.ikc import cli  # noqa: E402


class MultiProfileDefaultTests(unittest.TestCase):
    def test_installed_profiles_declare_single_default(self):
        avail = cli.profiles()
        self.assertIn("intel-xe", avail)
        self.assertIs(avail["intel-xe"].get("default"), True)
        self.assertEqual(cli.default_profile(avail), "intel-xe")

    def test_second_profile_without_default_keeps_bare_check_and_scan_working(self):
        avail = {
            "alpha-mock": {"profile_id": "alpha-mock"},
            "intel-xe": {"profile_id": "intel-xe", "default": True},
            "zeta-mock": {"profile_id": "zeta-mock", "default": False},
        }
        self.assertEqual(cli.default_profile(avail), "intel-xe")
        with mock.patch.object(cli, "profiles", return_value=avail):
            parser = cli.build_parser(ROOT)
            self.assertEqual(parser.parse_args(["check", "--demo"]).profile, "intel-xe")
            self.assertEqual(parser.parse_args(["scan", "dummy.bin"]).profile, "intel-xe")
            self.assertEqual(parser.parse_args(["check", "--profile", "alpha-mock", "--demo"]).profile, "alpha-mock")

    def test_single_profile_without_default_flag_still_defaults(self):
        self.assertEqual(cli.default_profile({"solo": {"profile_id": "solo"}}), "solo")

    def test_multiple_non_default_profiles_return_none(self):
        avail = {"a": {"profile_id": "a"}, "b": {"profile_id": "b"}}
        self.assertIsNone(cli.default_profile(avail))

    def test_multiple_defaults_fail_closed(self):
        avail = {
            "a": {"profile_id": "a", "default": True},
            "b": {"profile_id": "b", "default": True},
        }
        with self.assertRaisesRegex(ValueError, "multiple default profiles declared: a, b"):
            cli.default_profile(avail)

    def test_non_bool_default_in_manifest_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            pkg_root = Path(td)
            pdir = pkg_root / "bad-prof"
            pdir.mkdir()
            (pdir / "profile.json").write_text(
                '{"schema":"ikc.profile.v1","profile_id":"bad-prof","default":"yes"}',
                encoding="utf-8",
            )
            with mock.patch.object(cli.resources, "files", return_value=pkg_root):
                with self.assertRaisesRegex(ValueError, "boolean"):
                    cli.profiles()


if __name__ == "__main__":
    unittest.main()
