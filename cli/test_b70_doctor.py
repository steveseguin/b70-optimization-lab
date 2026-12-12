"""Offline tests for b70 doctor before and after the first runtime download."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock
import json
import tempfile

from b70_cli import hardware, main


class TestDoctorRuntime(TestCase):
    def _report(self, state, *, as_json=False):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            bundle = home / "engines" / "b70-runtime-test"
            library = bundle / "lib" / "libsycl.so.9"
            if state in ("installed", "incomplete", "system"):
                library.parent.mkdir(parents=True)
            if state == "installed":
                library.touch()
            system_lib = "/test/system/libsycl.so.9"
            ldconfig = f"libsycl.so.9 => {system_lib}\n" if state == "system" else ""
            output = StringIO()
            with (
                mock.patch.dict(hardware.os.environ, {"B70_HOME": tmp}),
                mock.patch.object(hardware, "ONEAPI_LIB_CANDIDATES", ()),
                mock.patch.object(hardware.subprocess, "check_output", return_value=ldconfig),
                mock.patch.object(hardware, "parse_glibc_version", return_value=("2.39", True)),
                mock.patch.object(hardware, "_read_meminfo_gib", return_value={
                    "MemTotal": 16.0, "MemAvailable": 12.0, "SwapTotal": 0.0, "SwapFree": 0.0,
                }),
                mock.patch.object(hardware, "_neo_version", return_value=None),
                mock.patch.object(hardware, "detect_intel_gpus", return_value=[
                    hardware.GpuInfo(0, "0000:01:00.0", "0x8086", "0xe223", "B70", True, 32),
                ]),
                mock.patch.object(hardware, "find_server_python", return_value="/test/python"),
                mock.patch.object(hardware, "find_llama_server", return_value=None),
                mock.patch.object(hardware, "find_ctxkeeper", return_value=None),
                mock.patch.object(hardware.shutil, "disk_usage", return_value=SimpleNamespace(free=64 * 1024**3)),
                mock.patch.object(main, "find_installed_inkling2_engine", return_value=None),
                mock.patch.object(main, "find_installed_universal_engine", return_value=None),
                redirect_stdout(output),
            ):
                self.assertEqual(main.cmd_doctor(SimpleNamespace(json=as_json, fix=False)), 0)
            return output.getvalue(), str(library), system_lib

    def test_fresh_text_says_library_downloads_with_runtime(self):
        text, _, _ = self._report("fresh")
        self.assertIn("SYCL Runtime  : not found (included in the B70 runtime download)", text)
        self.assertNotIn("Warnings:", text)
        self.assertNotIn("Suggested Fixes:", text)

    def test_fresh_json_does_not_claim_library_is_installed(self):
        text, _, _ = self._report("fresh", as_json=True)
        status = json.loads(text)
        self.assertFalse(status["sycl_runtime"]["ok"])
        self.assertEqual(status["warnings"], [])
        self.assertEqual(status["fixes"], [])

    def test_installed_bundle_is_still_detected(self):
        text, library, _ = self._report("installed")
        self.assertIn(f"SYCL Runtime  : OK ({library})", text)
        self.assertNotIn("Suggested Fixes:", text)

    def test_incomplete_bundle_suggests_forced_reinstall(self):
        text, _, _ = self._report("incomplete", as_json=True)
        status = json.loads(text)
        self.assertFalse(status["sycl_runtime"]["ok"])
        self.assertTrue(any("libsycl.so.9" in warning for warning in status["warnings"]))
        self.assertEqual(status["fixes"], ["Reinstall the bundled runtime: b70 pull --engine-only --force"])

    def test_system_library_is_still_accepted(self):
        text, _, lib = self._report("system")
        self.assertIn(f"SYCL Runtime  : OK ({lib})", text)
        self.assertNotIn("Suggested Fixes:", text)
