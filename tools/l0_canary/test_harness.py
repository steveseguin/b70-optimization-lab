# SPDX-License-Identifier: MIT-0
"""Comprehensive unittest suite for the standalone L0 teardown, ze_loader collision,
Win11 driver, Arc Pro B65 Super disambiguation, and C99 subgroup-528 canary harness.

Also compiles and runs `subgroup_528_oracle.c` with strict C99 flags and GCC ASan/UBSan.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import doctor_b65_and_loader_checks as mod  # noqa: E402


def _finding_codes(result: dict | mod.SkuIdentificationResult) -> set[str]:
    findings = result.findings if isinstance(result, mod.SkuIdentificationResult) else result["findings"]
    return {f.code if isinstance(f, mod.Finding) else f["code"] for f in findings}


class TestBattlemageSkuIdentification(unittest.TestCase):
    def test_all_seven_known_skus(self) -> None:
        cases = [
            ("0xE223", 32, "bmg_g31_b70", "Intel Arc Pro B70", True, "measured"),
            ("0xE222", 20, "bmg_g31_b65", "Intel Arc Pro B65", True, "heuristic"),
            ("0xE211", 20, "bmg_g21_b60", "Intel Arc Pro B60", True, "heuristic"),
            ("0xE212", 16, "bmg_g21_b50", "Intel Arc Pro B50", True, "heuristic"),
            ("0xE20B", 20, "bmg_g21_b580", "Intel Arc B580", True, "heuristic"),
            ("0xE20C", 18, "bmg_g21_b570", "Intel Arc B570", True, "heuristic"),
        ]
        for dev_id, xe_cores, exp_key, exp_name, exp_verified, exp_src in cases:
            with self.subTest(dev_id=dev_id):
                res = mod.identify_battlemage_sku("0x8086", dev_id, xe_core_count=xe_cores)
                self.assertEqual(res.sku_key, exp_key)
                self.assertEqual(res.name, exp_name)
                self.assertEqual(res.pci_id_verified, exp_verified)
                self.assertEqual(res.estimate_source, exp_src)

        # B65 Super via clock >= 2650 MHz on colliding 0xE222 must honestly flag unverified PCI ID.
        sup = mod.identify_battlemage_sku("0x8086", "0xE222", xe_core_count=20, max_boost_mhz=2750)
        self.assertEqual(sup.sku_key, "bmg_g31_b65_super")
        self.assertEqual(sup.name, "Intel Arc Pro B65 Super")
        self.assertFalse(sup.pci_id_verified)
        self.assertEqual(sup.estimate_source, "heuristic")
        codes = _finding_codes(sup)
        self.assertIn("B65_SUPER_PCI_ID_UNVERIFIED", codes)
        self.assertIn("SKU_DISAMBIGUATED_BY_POWER_CLOCK", codes)
        self.assertIn("SKU_NO_SILICON_RECEIPT", codes)

    def test_0xe222_clock_and_power_boundaries(self) -> None:
        # Strictly below both thresholds -> base B65.
        base = mod.identify_battlemage_sku(
            "0x8086", "0xe222", xe_core_count=20, max_boost_mhz=2649, power_limit_default_w=229
        )
        self.assertEqual(base.sku_key, "bmg_g31_b65")
        self.assertTrue(base.pci_id_verified)

        # Exact clock boundary >= 2650 MHz -> B65 Super.
        by_clk = mod.identify_battlemage_sku(
            "0x8086", "0xe222", xe_core_count=20, max_boost_mhz=2650, power_limit_default_w=200
        )
        self.assertEqual(by_clk.sku_key, "bmg_g31_b65_super")
        self.assertIn("max_boost_mhz>=2650", by_clk.disambiguated_by)
        self.assertFalse(by_clk.pci_id_verified)

        # Exact power boundary >= 230 W -> B65 Super.
        by_pwr = mod.identify_battlemage_sku(
            "0x8086", "0xe222", xe_core_count=20, max_boost_mhz=2400, power_limit_default_w=230
        )
        self.assertEqual(by_pwr.sku_key, "bmg_g31_b65_super")
        self.assertIn("power_limit_default_w>=230", by_pwr.disambiguated_by)
        self.assertFalse(by_pwr.pci_id_verified)

        # Alternate candidate G31 IDs (0xE220 / 0xE221) with 20 Xe + 260 W -> B65 Super + candidate note.
        alt = mod.identify_battlemage_sku(
            "0x8086", "0xe220", xe_core_count=20, power_limit_default_w=260,
            sustained_clock_mhz=2410, card_count=4,
        )
        self.assertEqual(alt.sku_key, "bmg_g31_b65_super")
        alt_codes = _finding_codes(alt)
        self.assertIn("B65_SUPER_CANDIDATE_G31_ID", alt_codes)
        self.assertIn("B65_SUPER_TBP_THERMAL_CHECK", alt_codes)
        self.assertIn("B65_SUPER_CLOCK_THROTTLE", alt_codes)

        # Alternate candidate ID with NO Super signal -> unverified bin warning.
        alt_base = mod.identify_battlemage_sku(
            "0x8086", "0xe221", xe_core_count=20, max_boost_mhz=2400, power_limit_default_w=200
        )
        self.assertEqual(alt_base.sku_key, "bmg_g31_b65_unverified")
        self.assertFalse(alt_base.pci_id_verified)
        self.assertIn("UNKNOWN_G31_CANDIDATE_ID", _finding_codes(alt_base))

    def test_0xe222_32_xe_refuses_b65_super_label(self) -> None:
        res = mod.identify_battlemage_sku(
            "0x8086", "0xe222", xe_core_count=32, max_boost_mhz=2800, power_limit_default_w=260
        )
        self.assertEqual(res.sku_key, "unknown_g31")
        self.assertFalse(res.pci_id_verified)
        self.assertIn("UNKNOWN_G31_SKU", _finding_codes(res))

    def test_0xe222_missing_xe_cores_and_ssid_allowlist(self) -> None:
        missing = mod.identify_battlemage_sku(
            "0x8086", "0xe222", xe_core_count=None, max_boost_mhz=2750, power_limit_default_w=260
        )
        self.assertEqual(missing.sku_key, "bmg_g31_b65_unverified")
        self.assertIn("XE_CORE_COUNT_UNAVAILABLE", _finding_codes(missing))

        # Subsystem allowlist match suppresses SKU_DISAMBIGUATED_BY_POWER_CLOCK.
        by_ssid = mod.identify_battlemage_sku(
            "0x8086", "0xe222", xe_core_count=20, subsystem_id="1043:1234",
            known_b65_super_ssids=("1043:1234",),
        )
        self.assertEqual(by_ssid.sku_key, "bmg_g31_b65_super")
        self.assertIn("subsystem_id_allowlist", by_ssid.disambiguated_by)
        self.assertNotIn("SKU_DISAMBIGUATED_BY_POWER_CLOCK", _finding_codes(by_ssid))

    def test_mismatch_and_unknown_vendor_and_heuristics(self) -> None:
        bad_v = mod.identify_battlemage_sku("0x1002", "0x7590")
        self.assertEqual(bad_v.sku_key, "unknown")
        self.assertIn("UNKNOWN_VENDOR_OR_DEVICE", _finding_codes(bad_v))

        b70_mismatch = mod.identify_battlemage_sku("0x8086", "0xe223", xe_core_count=20)
        self.assertEqual(b70_mismatch.sku_key, "bmg_g31_b70")
        self.assertIn("XE_CORE_COUNT_MISMATCH", _finding_codes(b70_mismatch))

        h4 = mod.compute_b65_super_heuristics(card_count=4)
        self.assertAlmostEqual(h4["compute_scale_vs_b70"], 0.6138, places=4)
        self.assertEqual(h4["bw_scale_vs_b70"], 1.0)
        self.assertEqual(h4["b65_super_tbp_total_w"], 1040)
        self.assertEqual(h4["b70_ref_tbp_total_w"], 920)
        self.assertEqual(h4["tbp_delta_w"], 120)


class TestZeLoaderCollisionChecks(unittest.TestCase):
    def test_clean_bundled_v137_and_v134_on_windows(self) -> None:
        res137 = mod.check_ze_loader_collisions(
            "windows",
            [mod.LoaderCandidate(r"C:\Arcane\bin\ze_loader.dll", "1.37.0", "bundled", True, True)],
            env={"SYCL_UR_USE_LEVEL_ZERO_V2": "0", "UR_LOADER_USE_LEVEL_ZERO_V2": "0"},
        )
        self.assertEqual(res137["status"], "ok")
        self.assertTrue(res137["bundled_pinned"])
        self.assertFalse(res137["stale_system32_v123"])
        self.assertFalse(res137["openvino_conflict_194267"])
        self.assertFalse(res137["below_recommended_1_37_0"])
        self.assertTrue(res137["l0_v2_env_safe"])

        res134 = mod.check_ze_loader_collisions(
            "windows",
            [mod.LoaderCandidate(r"C:\Arcane\bin\ze_loader.dll", "1.34.0", "bundled", True, True)],
            env={"SYCL_UR_USE_LEVEL_ZERO_V2": "0", "UR_LOADER_USE_LEVEL_ZERO_V2": "0"},
        )
        self.assertEqual(res134["status"], "ok")
        self.assertTrue(res134["below_recommended_1_37_0"])
        self.assertIn("ZE_LOADER_BELOW_1_37_0_DLLMAIN_FIX", _finding_codes(res134))

    def test_stale_system32_v123_and_132_boundary(self) -> None:
        # Active stale System32 v1.2.3 -> critical fail.
        active_stale = mod.check_ze_loader_collisions(
            "windows",
            [mod.LoaderCandidate(r"C:\Windows\System32\ze_loader.dll", "1.2.3", "system32", True, False)],
        )
        self.assertEqual(active_stale["status"], "fail")
        self.assertTrue(active_stale["stale_system32_v123"])
        self.assertIn("ZE_LOADER_STALE_ACTIVE", _finding_codes(active_stale))

        # Shadowed stale System32 -> warn, bundled still wins.
        shadowed = mod.check_ze_loader_collisions(
            "windows",
            [
                mod.LoaderCandidate(r"C:\Arcane\bin\ze_loader.dll", "1.37.0", "bundled", True, True),
                mod.LoaderCandidate(r"C:\Windows\System32\ze_loader.dll", "1.2.3", "system32", False, False),
            ],
        )
        self.assertEqual(shadowed["status"], "warn")
        self.assertTrue(shadowed["bundled_pinned"])
        self.assertTrue(shadowed["stale_system32_v123"])
        self.assertIn("ZE_LOADER_STALE_SYSTEM32_SHADOWED", _finding_codes(shadowed))
        self.assertIn("ZE_LOADER_VERSION_COLLISION", _finding_codes(shadowed))

        # Exact <= 1.32 vs > 1.32 boundary.
        self.assertTrue(mod.is_stale_ze_loader_version("1.32"))
        self.assertTrue(mod.is_stale_ze_loader_version("1.32.9"))
        self.assertTrue(mod.is_stale_ze_loader_version("1.2.3"))
        self.assertFalse(mod.is_stale_ze_loader_version("1.33.0"))
        self.assertFalse(mod.is_stale_ze_loader_version("1.34.0"))

    def test_openvino_2026_5_conflict_194267_linux_and_windows(self) -> None:
        linux_res = mod.check_ze_loader_collisions(
            "linux",
            [
                mod.LoaderCandidate("/opt/arcane/lib/libze_loader.so.1.37.0", "1.37.0", "bundled", True, True),
                mod.LoaderCandidate("/opt/intel/openvino_2026.5/runtime/lib/libze_loader.so.1", "1.34.0", "openvino", False, False),
            ],
            tracing_layer_enabled=True,
        )
        self.assertEqual(linux_res["status"], "fail")
        self.assertTrue(linux_res["openvino_conflict_194267"])
        self.assertIn("ZE_LOADER_OPENVINO_194267", _finding_codes(linux_res))

        # Without tracing layer and not active -> warn.
        win_res = mod.check_ze_loader_collisions(
            "windows",
            [
                mod.LoaderCandidate(r"C:\Arcane\bin\ze_loader.dll", "1.37.0", "bundled", True, True),
                mod.LoaderCandidate(r"C:\Program Files\OpenVINO_2026.5\bin\ze_loader.dll", "1.35.0", "openvino", False, False),
            ],
            tracing_layer_enabled=False,
        )
        self.assertEqual(win_res["status"], "warn")
        self.assertTrue(win_res["openvino_conflict_194267"])

    def test_l0_v2_env_hazard_and_dir_discovery(self) -> None:
        bad_env = mod.check_ze_loader_collisions(
            "linux",
            [mod.LoaderCandidate("/opt/arcane/lib/libze_loader.so.1.37.0", "1.37.0", "bundled", True, True)],
            env={"SYCL_UR_USE_LEVEL_ZERO_V2": "1", "UR_LOADER_USE_LEVEL_ZERO_V2": "0"},
        )
        self.assertEqual(bad_env["status"], "fail")
        self.assertFalse(bad_env["l0_v2_env_safe"])
        self.assertIn("UR_L0_V2_ENABLED_HAZARD", _finding_codes(bad_env))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bundled = root / "bundled"
            ov = root / "openvino_2026.5" / "lib"
            bundled.mkdir(parents=True)
            ov.mkdir(parents=True)
            (bundled / "libze_loader.so.1.37.0").write_bytes(b"fake")
            (ov / "libze_loader.so.1.32.0").write_bytes(b"fake")

            cands = mod.discover_loader_candidates_from_dirs(
                [bundled, ov], os_name="linux", bundled_dir=bundled
            )
            self.assertEqual(len(cands), 2)
            self.assertEqual(cands[0].source, "bundled")
            self.assertTrue(cands[0].is_active_resolved)
            self.assertEqual(cands[0].version, "1.37.0")
            self.assertEqual(cands[1].source, "openvino")
            self.assertEqual(cands[1].version, "1.32.0")

            audit = mod.check_ze_loader_collisions("linux", cands)
            self.assertTrue(audit["openvino_conflict_194267"])
            self.assertIn("ZE_LOADER_STALE_PRESENT", _finding_codes(audit))


class TestWin11DriverAndSha512Checks(unittest.TestCase):
    def test_8629_8976_9175_9263(self) -> None:
        old = mod.check_win11_driver("32.0.101.8500", branch="arc_pro")
        self.assertEqual(old["status"], "fail")
        self.assertTrue(old["bsod_0xd1_risk"])
        self.assertTrue(old["gen4_downgrade_hazard"])
        self.assertEqual(old["recommended_arc_batch"], 64)

        d8629 = mod.check_win11_driver("32.0.101.8629", branch="arc_pro")
        self.assertEqual(d8629["status"], "warn")
        self.assertTrue(d8629["bsod_0xd1_risk"])
        self.assertTrue(d8629["gen4_downgrade_hazard"])
        self.assertIn("WIN11_DRIVER_8629_0XD1_AND_GEN4", _finding_codes(d8629))

        d8976_pro = mod.check_win11_driver("32.0.101.8976", branch="arc_pro", driver_date="2026-08-27")
        self.assertEqual(d8976_pro["status"], "ok")
        self.assertTrue(d8976_pro["meets_floor"])
        self.assertTrue(d8976_pro["bsod_0xd1_persists_through_9261"])
        self.assertTrue(d8976_pro["k3_batch64_mandatory"])
        self.assertEqual(d8976_pro["recommended_arc_batch"], 64)
        self.assertIn("WIN11_0XD1_K3_BATCH64_MANDATORY", _finding_codes(d8976_pro))

        d8976_con = mod.check_win11_driver("32.0.101.8976", branch="consumer")
        self.assertFalse(d8976_con["meets_floor"])
        self.assertIn("WIN11_CONSUMER_BELOW_9261", _finding_codes(d8976_con))

        d9175 = mod.check_win11_driver("32.0.101.9175", branch="consumer")
        self.assertIn("WIN11_DRIVER_9150_9175_BEX64_WATCH", _finding_codes(d9175))

        d9263 = mod.check_win11_driver("32.0.101.9263", branch="consumer")
        self.assertIn("WIN11_9263_BETA_NON_WHQL", _finding_codes(d9263))

    def test_9261_beta_vs_whql_sha512_stub(self) -> None:
        whql_sha = "002106c0" + ("a" * 120)
        beta_sha = "6284674a" + ("0" * 120)
        unk_sha = "deadbeef" + ("1" * 120)

        ok_res = mod.check_win11_driver(
            "32.0.101.9261", branch="consumer", driver_date="2026-12-10", installer_sha512=whql_sha
        )
        self.assertEqual(ok_res["status"], "ok")
        self.assertTrue(ok_res["whql_9261_verified"])
        self.assertFalse(ok_res["beta_9261_collision_risk"])
        self.assertEqual(ok_res["recommended_arc_batch"], 64)

        beta_res = mod.check_win11_driver(
            "32.0.101.9261", branch="consumer", driver_date="2026-12-02", installer_sha512=beta_sha
        )
        self.assertEqual(beta_res["status"], "fail")
        self.assertFalse(beta_res["whql_9261_verified"])
        self.assertTrue(beta_res["beta_9261_collision_risk"])
        self.assertIn("WIN11_9261_BETA_OR_DATE_COLLISION", _finding_codes(beta_res))

        # WHQL prefix with pre-Dec-8 date must still fail!
        bad_date = mod.check_win11_driver(
            "32.0.101.9261", branch="consumer", driver_date="2026-12-02", installer_sha512=whql_sha
        )
        self.assertEqual(bad_date["status"], "fail")
        self.assertTrue(bad_date["beta_9261_collision_risk"])

        missing_sha = mod.check_win11_driver("32.0.101.9261", branch="consumer")
        self.assertEqual(missing_sha["status"], "warn")
        self.assertTrue(missing_sha["beta_9261_collision_risk"])

        unk_res = mod.check_win11_driver("32.0.101.9261", branch="consumer", installer_sha512=unk_sha)
        self.assertEqual(unk_res["status"], "warn")
        self.assertFalse(unk_res["whql_9261_verified"])

        # File hashing path check.
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"synthetic driver payload")
            tmp_path = Path(tf.name)
        try:
            fh_res = mod.verify_win11_driver_sha512("32.0.101.9261", file_path=tmp_path)
            self.assertTrue(fh_res["computed_from_file"])
            self.assertEqual(len(fh_res["installer_sha512_prefix"]), 8)
            self.assertEqual(fh_res["status"], "warn")
        finally:
            tmp_path.unlink(missing_ok=True)

    def test_mixed_branch_and_multi_bmg_igpu_hazard(self) -> None:
        res = mod.check_win11_driver(
            "32.0.101.8976",
            branch="arc_pro",
            installed_versions=("32.0.101.8976", "32.0.101.9261"),
            discrete_bmg_count=2,
            has_enabled_igpu=True,
        )
        self.assertEqual(res["branch"], "mixed")
        self.assertTrue(res["multi_bmg_igpu_wddm_hazard"])
        codes = _finding_codes(res)
        self.assertIn("WIN11_MIXED_PRO_CONSUMER_BRANCH", codes)
        self.assertIn("WIN11_MULTI_BMG_IGPU_WDDM_HAZARD", codes)


class TestTeardownStressHarness(unittest.TestCase):
    def test_50x_clean_normal_exit_with_env_and_stdin(self) -> None:
        script = (
            "import os, sys; "
            "assert os.environ.get('SYCL_UR_USE_LEVEL_ZERO_V2') == '0'; "
            "payload = sys.stdin.buffer.read(); "
            "sys.stdout.buffer.write(b'ok:' + payload)"
        )
        env = dict(os.environ)
        env["SYCL_UR_USE_LEVEL_ZERO_V2"] = "0"
        env["UR_LOADER_USE_LEVEL_ZERO_V2"] = "0"
        rep = mod.run_teardown_stress(
            [sys.executable, "-c", script],
            iterations=50,
            timeout_s=5.0,
            env=env,
            stdin_payload=b"ping",
            mode="normal",
        )
        self.assertTrue(rep.ok, msg=f"Unexpected teardown failure: {rep}")
        self.assertEqual(rep.iterations_completed, 50)
        self.assertEqual(rep.passed_count, 50)
        self.assertEqual(rep.failed_count, 0)
        self.assertEqual(rep.hang_count, 0)
        self.assertEqual(rep.crash_signal_count, 0)
        self.assertEqual(rep.unexpected_exit_count, 0)
        self.assertEqual(rep.stderr_crash_count, 0)
        self.assertEqual(rep.results[0].stdout_preview, "ok:ping")

    @unittest.skipIf(os.name == "nt", "POSIX SIGTERM signal handlers are not supported on Windows Python")
    def test_50x_graceful_sigterm_exit(self) -> None:
        script = (
            "import signal, sys, time; "
            "stop = False\n"
            "def _h(s, f):\n"
            "    global stop; stop = True\n"
            "signal.signal(signal.SIGTERM, _h)\n"
            "print('READY', flush=True)\n"
            "while not stop: time.sleep(0.005)\n"
            "sys.exit(0)\n"
        )
        rep = mod.run_teardown_stress(
            [sys.executable, "-u", "-c", script],
            iterations=50,
            timeout_s=5.0,
            grace_timeout_s=5.0,
            mode="sigterm",
            ready_marker=b"READY",
        )
        self.assertTrue(rep.ok, msg=f"Unexpected SIGTERM teardown failure: {rep}")
        self.assertEqual(rep.passed_count, 50)
        self.assertEqual(rep.hang_count, 0)
        self.assertEqual(rep.crash_signal_count, 0)

    def test_detects_crash_signal_hang_nonzero_stderr_and_win_ntstatus(self) -> None:
        # Synthetic SIGABRT crash signal (3x) on POSIX (Windows Python does not report -SIGABRT).
        if os.name != "nt":
            sig_rep = mod.run_teardown_stress(
                [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGABRT)"],
                iterations=3,
                timeout_s=5.0,
            )
            self.assertFalse(sig_rep.ok)
            self.assertEqual(sig_rep.crash_signal_count, 3)
            self.assertEqual(sig_rep.results[0].crash_signal, "SIGABRT")

        # Synthetic hang caught & killed cleanly.
        hang_rep = mod.run_teardown_stress(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            iterations=1,
            timeout_s=0.15,
            grace_timeout_s=2.0,
        )
        self.assertFalse(hang_rep.ok)
        self.assertEqual(hang_rep.hang_count, 1)
        self.assertTrue(hang_rep.results[0].hung)

        # Synthetic unexpected exit code.
        rc_rep = mod.run_teardown_stress(
            [sys.executable, "-c", "import sys; sys.exit(2)"],
            iterations=2,
            timeout_s=5.0,
        )
        self.assertFalse(rc_rep.ok)
        self.assertEqual(rc_rep.unexpected_exit_count, 2)

        # Synthetic stderr crash token with exit code 0.
        err_rep = mod.run_teardown_stress(
            [sys.executable, "-c", "import sys; sys.stderr.write('ZE_RESULT_ERROR_DEVICE_LOST\\n')"],
            iterations=1,
            timeout_s=5.0,
        )
        self.assertFalse(err_rep.ok)
        self.assertEqual(err_rep.stderr_crash_count, 1)

        # Windows NTSTATUS crash classification helper.
        self.assertIn("0xC0000005", mod.classify_crash_exit_code(0xC0000005) or "")
        self.assertIn("0xC0000374", mod.classify_crash_exit_code(-1073740940) or "")
        self.assertIn("0xC0000409", mod.classify_crash_exit_code(0xC0000409) or "")
        self.assertEqual(mod.classify_crash_exit_code(-signal.SIGSEGV), "SIGSEGV")
        self.assertIsNone(mod.classify_crash_exit_code(0))

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(ValueError):
            mod.run_teardown_stress([], iterations=1)
        with self.assertRaises(ValueError):
            mod.run_teardown_stress([sys.executable, "-c", "pass"], iterations=0)
        with self.assertRaises(ValueError):
            mod.run_teardown_stress([sys.executable, "-c", "pass"], timeout_s=0)
        with self.assertRaises(ValueError):
            mod.run_teardown_stress([sys.executable, "-c", "pass"], mode="bogus")


class TestSubgroup528OracleC99(unittest.TestCase):
    src = HERE / "subgroup_528_oracle.c"

    def _compile_and_check(self, extra_flags: list[str], out_bin: Path) -> None:
        gcc = shutil.which("gcc")
        self.assertIsNotNone(gcc, "gcc is required for C99 & ASan/UBSan tests")
        cmd = [
            gcc,
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            *extra_flags,
            "-o",
            str(out_bin),
            str(self.src),
            "-lm",
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        self.assertEqual(
            comp.returncode, 0,
            msg=f"gcc failed: {' '.join(cmd)}\nstdout:\n{comp.stdout}\nstderr:\n{comp.stderr}",
        )

    def _verify_cli_cases(self, binary: Path, env: dict[str, str] | None = None) -> None:
        # Built-in oracle self-tests (JSON mode).
        r = subprocess.run([str(binary), "--json"], capture_output=True, text=True, env=env, timeout=15)
        self.assertEqual(r.returncode, 0, msg=f"oracle failed: {r.stderr}")
        self.assertEqual(r.stderr, "", msg=f"unexpected stderr/sanitizer output: {r.stderr}")
        summary = json.loads(r.stdout)
        self.assertEqual(summary["failed"], 0)
        self.assertGreaterEqual(summary["passed"], 50)
        self.assertEqual(summary["wave32_expected"], 528)
        self.assertEqual(summary["pal_3661_bug"], 136)

        # CLI --check exit code matrix.
        cases = [
            (["--check", "528"], 0),
            (["--check", "136"], 3),                     # AMD PAL 3661.0 bug
            (["--check", "120"], 4),                     # Truncated 15 lanes
            (["--check", "496"], 4),                     # Truncated 31 lanes
            (["--check", "256"], 5),                     # Dropped even lanes
            (["--check", "272"], 5),                     # Dropped odd / dup lower half
            (["--check", "527"], 5),                     # Off-by-one
            (["--check", "2080"], 5),                    # Wave-64 sum on wave-32 check
            (["--check", "nan"], 2),                     # Non-finite
            (["--check", "inf"], 2),                     # Non-finite
            (["--check", "136", "--lanes", "16"], 0),    # Valid for SIMD16
            (["--check", "2080", "--lanes", "64"], 0),   # Valid for Wave64
            (["--check", "528", "--lanes", "64"], 4),    # Wave64 truncated to 32 lanes
            (["--check", "notanumber"], 1),              # Malformed numeric arg
            (["--check", "528", "--lanes", "0"], 1),     # Invalid lanes
        ]
        for args, expected_rc in cases:
            with self.subTest(args=args):
                cr = subprocess.run([str(binary), *args], capture_output=True, text=True, env=env, timeout=10)
                self.assertEqual(
                    cr.returncode, expected_rc,
                    msg=f"args={args} stdout={cr.stdout!r} stderr={cr.stderr!r}",
                )

    def test_c99_o2_strict_and_asan_ubsan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gcc = shutil.which("gcc")
            if gcc is None and os.name == "nt":
                vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / (
                    r"Microsoft Visual Studio\Installer\vswhere.exe"
                )
                if not vswhere.is_file():
                    self.skipTest("Neither gcc nor MSVC vswhere.exe available on Windows")
                vs_path = subprocess.run(
                    [
                        str(vswhere), "-latest", "-products", "*",
                        "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                        "-property", "installationPath",
                    ],
                    capture_output=True, text=True, timeout=15,
                ).stdout.strip()
                vcvars = Path(vs_path) / r"VC\Auxiliary\Build\vcvars64.bat" if vs_path else None
                if vcvars is None or not vcvars.is_file():
                    self.skipTest("Neither gcc nor MSVC vcvars64.bat available on Windows")
                bin_msvc = Path(td) / "subgroup_528_oracle_msvc.exe"
                obj_msvc = Path(td) / "subgroup_528_oracle_msvc.obj"
                bat = Path(td) / "build_msvc.bat"
                bat.write_text(
                    f'@echo off\ncall "{vcvars}" >nul\n'
                    f'cl /nologo /std:c11 /O2 /W4 /WX /Fo:"{obj_msvc}" /Fe:"{bin_msvc}" "{self.src}"\n',
                    encoding="ascii",
                )
                comp = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True, timeout=60)
                self.assertEqual(comp.returncode, 0, msg=f"MSVC failed:\n{comp.stdout}\n{comp.stderr}")
                self._verify_cli_cases(bin_msvc)
                return

            bin_o2 = Path(td) / "subgroup_528_oracle_o2"
            self._compile_and_check(["-O2"], bin_o2)
            self._verify_cli_cases(bin_o2)

            bin_san = Path(td) / "subgroup_528_oracle_asan"
            self._compile_and_check(
                ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"],
                bin_san,
            )
            san_env = dict(os.environ)
            san_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
            san_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
            self._verify_cli_cases(bin_san, env=san_env)


class TestDoctorCliSmoke(unittest.TestCase):
    def test_cli_identify_and_win11_json(self) -> None:
        script = HERE / "doctor_b65_and_loader_checks.py"
        r1 = subprocess.run(
            [sys.executable, str(script), "identify", "--device", "0xE222", "--xe-cores", "20", "--max-boost-mhz", "2750"],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(r1.returncode, 0, msg=r1.stderr)
        d1 = json.loads(r1.stdout)
        self.assertEqual(d1["sku_key"], "bmg_g31_b65_super")
        self.assertFalse(d1["pci_id_verified"])

        beta_sha = "6284674a" + ("0" * 120)
        r2 = subprocess.run(
            [sys.executable, str(script), "check-win11", "--version", "32.0.101.9261", "--branch", "consumer", "--sha512", beta_sha],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(r2.returncode, 1)
        d2 = json.loads(r2.stdout)
        self.assertEqual(d2["status"], "fail")
        self.assertTrue(d2["beta_9261_collision_risk"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
