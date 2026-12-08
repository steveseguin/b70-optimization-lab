"""Smoke-test the documented pipe-to-Bash CLI installer."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent.parent


@unittest.skipUnless(shutil.which("bash") and shutil.which("curl"), "installer requires Bash and curl")
class TestB70Installer(unittest.TestCase):
    def test_pipe_install_can_start_from_an_empty_home(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            bin_dir = home / "bin"
            env = {
                **os.environ,
                "HOME": str(home),
                "B70_HOME": str(home / "b70"),
                "B70_BIN_DIR": str(bin_dir),
                # Exercise the download branch using exact checkout files, with no network.
                "B70_RAW_BASE": ROOT.as_uri(),
            }
            script = (ROOT / "scripts" / "install-b70.sh").read_bytes()
            install = subprocess.run(["bash"], input=script, env=env, cwd=home, capture_output=True, timeout=30)
            self.assertEqual(install.returncode, 0, install.stderr.decode(errors="replace"))

            version = subprocess.run(
                [str(bin_dir / "b70"), "--version"], env=env, cwd=home, capture_output=True, text=True, timeout=10
            )
            self.assertEqual(version.returncode, 0, version.stderr)
            self.assertRegex(version.stdout, r"b70 \d+\.\d+\.\d+")

            catalog = subprocess.run(
                [str(bin_dir / "b70"), "list", "--json"], env=env, cwd=home, capture_output=True, text=True, timeout=10
            )
            self.assertEqual(catalog.returncode, 0, catalog.stderr)
            self.assertIn("qwen4-35b-a3b", {entry["id"] for entry in json.loads(catalog.stdout)})
