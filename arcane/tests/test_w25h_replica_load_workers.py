#!/usr/bin/env python3
"""Unit tests for Wave-25H Track C _replica_load_workers()."""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "serve"))
import universal_server  # noqa: E402


class ReplicaLoadWorkersTest(unittest.TestCase):
    def test_single_and_pair(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("B70_REPLICA_LOAD_WORKERS", None)
            self.assertEqual(universal_server._replica_load_workers(1, mem_available_gib=2.0), 1)
            self.assertEqual(universal_server._replica_load_workers(2, mem_available_gib=2.0), 2)

    def test_mem_available_caps(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("B70_REPLICA_LOAD_WORKERS", None)
            self.assertEqual(universal_server._replica_load_workers(6, mem_available_gib=4.5), 1)
            self.assertEqual(universal_server._replica_load_workers(6, mem_available_gib=6.0), 2)
            self.assertEqual(universal_server._replica_load_workers(6, mem_available_gib=11.9), 2)
            self.assertEqual(universal_server._replica_load_workers(6, mem_available_gib=12.0), 6)
            self.assertEqual(universal_server._replica_load_workers(6, mem_available_gib=32.0), 6)

    def test_env_override_and_validation(self):
        with mock.patch.dict(os.environ, {"B70_REPLICA_LOAD_WORKERS": "3"}, clear=False):
            self.assertEqual(universal_server._replica_load_workers(6, mem_available_gib=2.0), 3)
            self.assertEqual(universal_server._replica_load_workers(2, mem_available_gib=2.0), 2)
        for bad in ("0", "-1", "abc"):
            with mock.patch.dict(os.environ, {"B70_REPLICA_LOAD_WORKERS": bad}, clear=False):
                with self.assertRaises(ValueError):
                    universal_server._replica_load_workers(6, mem_available_gib=32.0)


if __name__ == "__main__":
    unittest.main()
