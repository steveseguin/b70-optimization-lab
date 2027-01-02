"""Tests for Doctor v2 checks, GET /v1/fit Hardware Fit Checker, and HTTP 503 hang isolation."""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import math
import os
import socket
import struct
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from b70_cli import daemon, doctor, hardware, main


def _gpu(index: int, device: str, name: str, vram_gib: float, *, is_b70: bool = False) -> hardware.GpuInfo:
    return hardware.GpuInfo(
        index=index,
        pci_slot=f"0000:{index:02x}:00.0",
        vendor="0x8086",
        device=device,
        name=name,
        is_b70=is_b70,
        vram_gib=vram_gib,
    )


def _dummy_report(**kwargs) -> hardware.DoctorReport:
    defaults = dict(
        os_name="Windows 11",
        glibc_version="n/a",
        glibc_ok=False,
        gpus=[_gpu(0, "0xe223", "Intel Arc Pro B70", 32.0, is_b70=True)],
        b70_count=1,
        free_b70_cards=[0],
        sycl_lib_path=None,
        sycl_ok=False,
        ram_total_gib=64.0,
        ram_avail_gib=48.0,
        disk_free_gib=100.0,
        server_python=None,
        llama_server=None,
        ctxkeeper_path=None,
    )
    defaults.update(kwargs)
    return hardware.DoctorReport(**defaults)


def _checks_by_id(checks: list[dict]) -> dict[str, dict]:
    return {c["id"]: c for c in checks}


def _build_minimal_pe32_plus_with_exports(names: list[str]) -> bytes:
    """Build a tiny valid PE32+ image in memory containing an export name table."""
    buf = bytearray(0x600)
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, 0x80)  # e_lfanew
    pe_off = 0x80
    buf[pe_off : pe_off + 4] = b"PE\x00\x00"
    num_sections = 1
    opt_size = 0xF0  # standard PE32+ optional header size
    struct.pack_into("<HH", buf, pe_off + 6, num_sections, 0)
    struct.pack_into("<H", buf, pe_off + 20, opt_size)
    opt_off = pe_off + 24
    struct.pack_into("<H", buf, opt_off, 0x20B)  # PE32+
    # DataDirectory[0] (Export Table) sits at opt_off + 112
    sec_rva = 0x1000
    sec_raw = 0x200
    struct.pack_into("<II", buf, opt_off + 112, sec_rva, 0x200)
    # Section header
    sec_hdr = opt_off + opt_size
    buf[sec_hdr : sec_hdr + 8] = b".edata\x00\x00"
    struct.pack_into("<IIII", buf, sec_hdr + 8, 0x400, sec_rva, 0x400, sec_raw)
    # Export directory at sec_raw (RVA sec_rva)
    names_table_off = sec_raw + 0x40
    names_table_rva = sec_rva + 0x40
    struct.pack_into("<I", buf, sec_raw + 24, len(names))
    struct.pack_into("<I", buf, sec_raw + 32, names_table_rva)
    cursor = names_table_off + 4 * len(names)
    for i, name in enumerate(names):
        name_rva = sec_rva + (cursor - sec_raw)
        struct.pack_into("<I", buf, names_table_off + 4 * i, name_rva)
        enc = name.encode("ascii") + b"\x00"
        buf[cursor : cursor + len(enc)] = enc
        cursor += len(enc)
    return bytes(buf)


class TestDoctorV2Checks(unittest.TestCase):
    EXPECTED_IDS = {
        "glibc_version",
        "neo_runtime_version",
        "win11_b70_driver",
        "ze_loader_conflict",
        "l0_v2_env",
        "issue_138123_2xbmg_igpu",
        "whea_17_cold_ramp",
        "win11_pcie_aspm_ac",
        "neo_cache_dir",
        "win11_wddm_commit_budget",
        "amd_opencl_pal_subgroup_canary",
        "b65_super_disambiguation",
    }

    def test_neo_runtime_version(self):
        rep = _dummy_report(neo_version="26.44.40734.8")
        c = _checks_by_id(doctor.evaluate_doctor_v2_checks(rep, environ={}, is_windows=False))["neo_runtime_version"]
        self.assertEqual(c["status"], "pass")

        c_fail = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(rep, environ={}, is_windows=False, neo_probe=lambda: "26.22.1")
        )["neo_runtime_version"]
        self.assertEqual(c_fail["status"], "fail")
        self.assertIn("26.44", c_fail["remediation"])

        c_unknown = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(rep, environ={}, is_windows=False, neo_probe=lambda: None)
        )["neo_runtime_version"]
        self.assertEqual(c_unknown["status"], "warn")

        c_skip = _checks_by_id(doctor.evaluate_doctor_v2_checks(rep, environ={}, is_windows=True))["neo_runtime_version"]
        self.assertEqual(c_skip["status"], "skip")

    def test_win11_b70_driver_allowlist_and_binaries(self):
        rep = _dummy_report()
        for good in ("32.0.101.8629", "32.0.101.8976", "32.0.101.9261"):
            with self.subTest(version=good):
                res = _checks_by_id(
                    doctor.evaluate_doctor_v2_checks(
                        rep,
                        environ={},
                        is_windows=True,
                        driver_probe=lambda v=good: {
                            "drivers": [{"desc": "Intel Arc Pro B70", "matching_device_id": "PCI\\VEN_8086&DEV_E223", "version": v}],
                            "binaries": {"ze_intel_gpu64.dll": {"version": "1.2.3.0", "sha256": "deadbeef"}},
                        },
                    )
                )["win11_b70_driver"]
                self.assertEqual(res["status"], "pass")
                self.assertEqual(res["details"]["binaries"]["ze_intel_gpu64.dll"]["sha256"], "deadbeef")

        stale = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep, environ={}, is_windows=True, driver_probe=lambda: {"version": "32.0.101.6881"}
            )
        )["win11_b70_driver"]
        self.assertEqual(stale["status"], "fail")
        self.assertIn("32.0.101.9261", stale["remediation"])

        broken = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep, environ={}, is_windows=True, driver_probe=lambda: {"version": "32.0.101.9999", "broken": True}
            )
        )["win11_b70_driver"]
        self.assertEqual(broken["status"], "fail")

        unlisted = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep, environ={}, is_windows=True, driver_probe=lambda: {"version": "32.0.101.9500"}
            )
        )["win11_b70_driver"]
        self.assertEqual(unlisted["status"], "warn")

        linux_skip = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(rep, environ={}, is_windows=False)
        )["win11_b70_driver"]
        self.assertEqual(linux_skip["status"], "skip")

    def test_ze_loader_conflict_and_pe_exports(self):
        rep = _dummy_report()
        full_exports = list(doctor.REQUIRED_L0_EXPORTS)
        pe_bytes = _build_minimal_pe32_plus_with_exports(full_exports)
        self.assertEqual(doctor.parse_pe_exports(pe_bytes), full_exports)

        clean = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep,
                environ={},
                is_windows=True,
                ze_loader_probe=lambda: {"system32": {"version": "1.2.3.0", "exports": full_exports}, "bundled": None},
            )
        )["ze_loader_conflict"]
        self.assertEqual(clean["status"], "pass")

        mismatch = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep,
                environ={},
                is_windows=True,
                ze_loader_probe=lambda: {
                    "system32": {"version": "1.2.3.0", "exports": full_exports},
                    "bundled": {"version": "1.17.44.0", "exports": full_exports},
                },
            )
        )["ze_loader_conflict"]
        self.assertEqual(mismatch["status"], "warn")
        self.assertIn("System32", mismatch["remediation"])

        old_bundled = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep,
                environ={},
                is_windows=True,
                ze_loader_probe=lambda: {
                    "system32": {"version": "1.2.3.0", "exports": full_exports},
                    "bundled": {"version": "1.1.0.0", "exports": full_exports},
                },
            )
        )["ze_loader_conflict"]
        self.assertEqual(old_bundled["status"], "fail")

        missing_exp = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep,
                environ={},
                is_windows=True,
                ze_loader_probe=lambda: {
                    "system32": {"version": "1.2.3.0", "exports": full_exports},
                    "bundled": {"version": "1.2.3.0", "exports": ["zeInit"]},
                },
            )
        )["ze_loader_conflict"]
        self.assertEqual(missing_exp["status"], "fail")
        self.assertIn("zeMemAllocDevice", missing_exp["details"]["missing_exports"])

    def test_l0_v2_env(self):
        rep = _dummy_report()
        c_warn1 = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(rep, environ={"SYCL_UR_USE_LEVEL_ZERO_V2": "1"}, is_windows=True)
        )["l0_v2_env"]
        self.assertEqual(c_warn1["status"], "warn")
        self.assertIn("SYCL_UR_USE_LEVEL_ZERO_V2", c_warn1["remediation"])
        self.assertIn("PowerShell 5.1", c_warn1["remediation"])
        self.assertNotIn("export ", c_warn1["remediation"])

        c_warn2 = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(rep, environ={"L0_V2": "1"}, is_windows=True)
        )["l0_v2_env"]
        self.assertEqual(c_warn2["status"], "warn")

        c_ok = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(rep, environ={"SYCL_UR_USE_LEVEL_ZERO_V2": "0"}, is_windows=True)
        )["l0_v2_env"]
        self.assertEqual(c_ok["status"], "pass")

        c_unset_win = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(rep, environ={}, is_windows=True)
        )["l0_v2_env"]
        self.assertEqual(c_unset_win["status"], "pass")
        self.assertIn("$env:SYCL_UR_USE_LEVEL_ZERO_V2", c_unset_win["summary"])
        self.assertNotIn("export ", c_unset_win["summary"])

        c_linux_skip = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(rep, environ={}, is_windows=False)
        )["l0_v2_env"]
        self.assertEqual(c_linux_skip["status"], "skip")

    def test_glibc_version_check_skips_on_windows(self):
        rep_win = _dummy_report(glibc_version="n/a", glibc_ok=False)
        c_win = _checks_by_id(doctor.evaluate_doctor_v2_checks(rep_win, environ={}, is_windows=True))["glibc_version"]
        self.assertEqual(c_win["status"], "skip")
        self.assertIsNone(c_win["details"]["ok"])

        rep_ok = _dummy_report(glibc_version="2.39", glibc_ok=True)
        c_ok = _checks_by_id(doctor.evaluate_doctor_v2_checks(rep_ok, environ={}, is_windows=False))["glibc_version"]
        self.assertEqual(c_ok["status"], "pass")
        self.assertTrue(c_ok["details"]["ok"])

        rep_old = _dummy_report(glibc_version="2.35", glibc_ok=False)
        c_old = _checks_by_id(doctor.evaluate_doctor_v2_checks(rep_old, environ={}, is_windows=False))["glibc_version"]
        self.assertEqual(c_old["status"], "fail")
        self.assertFalse(c_old["details"]["ok"])

    def test_issue_138123_2xbmg_igpu(self):
        gpus = [
            _gpu(0, "0xe223", "Intel Arc Pro B70", 32.0, is_b70=True),
            _gpu(1, "0xe223", "Intel Arc Pro B70", 32.0, is_b70=True),
            _gpu(2, "0x7d51", "Intel Core Ultra 200H (Arrow Lake-H)", 0.0, is_b70=False),
        ]
        rep = _dummy_report(gpus=gpus, b70_count=2, free_b70_cards=[0, 1])

        hazard = _checks_by_id(doctor.evaluate_doctor_v2_checks(rep, environ={}, is_windows=True))["issue_138123_2xbmg_igpu"]
        self.assertEqual(hazard["status"], "warn")
        self.assertIn("138123", hazard["summary"])
        self.assertIn("ONEAPI_DEVICE_SELECTOR", hazard["remediation"])

        wildcard = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(rep, environ={"ONEAPI_DEVICE_SELECTOR": "level_zero:*"}, is_windows=True)
        )["issue_138123_2xbmg_igpu"]
        self.assertEqual(wildcard["status"], "warn")

        isolated_sel = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep, environ={"ONEAPI_DEVICE_SELECTOR": "level_zero:0;level_zero:1"}, is_windows=True
            )
        )["issue_138123_2xbmg_igpu"]
        self.assertEqual(isolated_sel["status"], "pass")

        isolated_mask = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(rep, environ={"ZE_AFFINITY_MASK": "0,1"}, is_windows=True)
        )["issue_138123_2xbmg_igpu"]
        self.assertEqual(isolated_mask["status"], "pass")

        safe_rep = _dummy_report(gpus=gpus[:2], b70_count=2, free_b70_cards=[0, 1])
        safe = _checks_by_id(doctor.evaluate_doctor_v2_checks(safe_rep, environ={}, is_windows=True))["issue_138123_2xbmg_igpu"]
        self.assertEqual(safe["status"], "pass")

    def test_whea_17_cold_ramp(self):
        rep = _dummy_report()
        c_pass = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(rep, environ={}, is_windows=True, whea_probe=lambda: {"skipped": False, "count": 0})
        )["whea_17_cold_ramp"]
        self.assertEqual(c_pass["status"], "pass")

        c_warn = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(rep, environ={}, is_windows=True, whea_probe=lambda: {"skipped": False, "count": 2})
        )["whea_17_cold_ramp"]
        self.assertEqual(c_warn["status"], "warn")

        c_fail = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(rep, environ={}, is_windows=True, whea_probe=lambda: {"skipped": False, "count": 6})
        )["whea_17_cold_ramp"]
        self.assertEqual(c_fail["status"], "fail")

        c_denied = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep, environ={}, is_windows=True, whea_probe=lambda: {"skipped": True, "reason": "access denied"}
            )
        )["whea_17_cold_ramp"]
        self.assertEqual(c_denied["status"], "skip")

        c_linux = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(rep, environ={}, is_windows=False)
        )["whea_17_cold_ramp"]
        self.assertEqual(c_linux["status"], "skip")

    def test_win11_pcie_aspm_ac(self):
        rep = _dummy_report()
        c_off = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep, environ={}, is_windows=True, aspm_probe=lambda: {"skipped": False, "ac_index": 0, "mode": "Off"}
            )
        )["win11_pcie_aspm_ac"]
        self.assertEqual(c_off["status"], "pass")

        for ac_idx, mode in ((2, "Maximum power savings"), (1, "Moderate power savings")):
            with self.subTest(ac_index=ac_idx):
                c_warn = _checks_by_id(
                    doctor.evaluate_doctor_v2_checks(
                        rep,
                        environ={},
                        is_windows=True,
                        aspm_probe=lambda i=ac_idx, m=mode: {"skipped": False, "ac_index": i, "mode": m},
                    )
                )["win11_pcie_aspm_ac"]
                self.assertEqual(c_warn["status"], "warn")
                self.assertIn("WHEA", c_warn["summary"])
                self.assertIn(f"{mode} ASPM", c_warn["summary"])
                self.assertNotIn("Balanced ASPM", c_warn["summary"])
                self.assertIn("powercfg /setacvalueindex SCHEME_CURRENT SUB_PCIEXPRESS ASPM 0", c_warn["remediation"])
                self.assertNotIn("&&", c_warn["remediation"])
                self.assertIn(";", c_warn["remediation"])

        c_skip = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(rep, environ={}, is_windows=False)
        )["win11_pcie_aspm_ac"]
        self.assertEqual(c_skip["status"], "skip")

        # Verify powercfg stdout parsing helper directly (no real subprocess needed).
        sample = "Power Scheme GUID: ...\n  Current AC Power Setting Index: 0x00000002\n"
        with (
            mock.patch.object(doctor.sys, "platform", "win32"),
            mock.patch.object(doctor.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=sample, stderr="")),
        ):
            parsed = doctor._read_win11_pcie_aspm_ac(force_refresh=True)
        self.assertFalse(parsed["skipped"])
        self.assertEqual(parsed["ac_index"], 2)

    def test_neo_cache_dir(self):
        rep = _dummy_report()
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "neo-cache"
            unset = _checks_by_id(doctor.evaluate_doctor_v2_checks(rep, environ={}, is_windows=True))["neo_cache_dir"]
            self.assertEqual(unset["status"], "skip")

            missing_ok_parent = _checks_by_id(
                doctor.evaluate_doctor_v2_checks(rep, environ={"NEO_CACHE_DIR": str(cache)}, is_windows=True)
            )["neo_cache_dir"]
            self.assertEqual(missing_ok_parent["status"], "warn")

            cache.mkdir()
            ok = _checks_by_id(
                doctor.evaluate_doctor_v2_checks(
                    rep,
                    environ={"NEO_CACHE_DIR": str(cache)},
                    is_windows=True,
                    disk_usage_fn=lambda _p: SimpleNamespace(free=20 * 1024**3),
                )
            )["neo_cache_dir"]
            self.assertEqual(ok["status"], "pass")

            low = _checks_by_id(
                doctor.evaluate_doctor_v2_checks(
                    rep,
                    environ={"NEO_CACHE_DIR": str(cache)},
                    is_windows=True,
                    disk_usage_fn=lambda _p: SimpleNamespace(free=int(0.5 * 1024**3)),
                )
            )["neo_cache_dir"]
            self.assertEqual(low["status"], "warn")

            full = _checks_by_id(
                doctor.evaluate_doctor_v2_checks(
                    rep,
                    environ={"NEO_CACHE_DIR": str(cache)},
                    is_windows=True,
                    disk_usage_fn=lambda _p: SimpleNamespace(free=int(0.1 * 1024**3)),
                )
            )["neo_cache_dir"]
            self.assertEqual(full["status"], "fail")

            bad_file = Path(tmp) / "not-a-dir"
            bad_file.write_text("x", encoding="utf-8")
            fail_file = _checks_by_id(
                doctor.evaluate_doctor_v2_checks(rep, environ={"NEO_CACHE_DIR": str(bad_file)}, is_windows=True)
            )["neo_cache_dir"]
            self.assertEqual(fail_file["status"], "fail")

    def test_win11_wddm_commit_budget_exact_formula(self):
        for vram, vmm, hpc in ((32768, 0, 1024), (65536, 8192, 2048), (24576, 512, 1024), (0, 0, 1024)):
            expected = math.ceil(1.011 * (vram + vmm) + hpc + 1000)
            self.assertEqual(doctor.compute_win11_commit_budget_mb(vram, vmm, hpc), expected)

        rep = _dummy_report()
        req = math.ceil(1.011 * (32768 + 4096) + 1024 + 1000)

        c_pass = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep,
                environ={},
                is_windows=True,
                vram_mb=32768,
                vmm_reserved_va_mb=4096,
                hpc_budget_mb=1024,
                commit_probe=lambda: {
                    "commit_limit_mb": req + 8192,
                    "commit_avail_mb": req + 2048,
                    "phys_total_mb": 32768,
                    "pagefile_system_managed": True,
                },
            )
        )["win11_wddm_commit_budget"]
        self.assertEqual(c_pass["status"], "pass")
        self.assertEqual(c_pass["details"]["required_commit_mb"], req)
        self.assertTrue(c_pass["details"]["pagefile_system_managed"])
        self.assertIn("auto-grows", c_pass["summary"])
        self.assertGreater(c_pass["details"]["pagefile_total_gib"], 0)

        c_warn = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep,
                environ={},
                is_windows=True,
                vram_mb=32768,
                vmm_reserved_va_mb=4096,
                hpc_budget_mb=1024,
                commit_probe=lambda: {"commit_limit_mb": req + 8192, "commit_avail_mb": req - 1024, "phys_total_mb": 32768},
            )
        )["win11_wddm_commit_budget"]
        self.assertEqual(c_warn["status"], "warn")
        self.assertIn("NVMe pagefile", c_warn["remediation"])

        c_fail = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep,
                environ={},
                is_windows=True,
                vram_mb=32768,
                vmm_reserved_va_mb=4096,
                hpc_budget_mb=1024,
                commit_probe=lambda: {"commit_limit_mb": req - 500, "commit_avail_mb": req - 1000, "phys_total_mb": 32768},
            )
        )["win11_wddm_commit_budget"]
        self.assertEqual(c_fail["status"], "fail")
        self.assertEqual(c_fail["details"]["deficit_mb"], 500)
        self.assertIn("NVMe pagefile", c_fail["remediation"])

    def test_amd_opencl_pal_subgroup_canary(self):
        rep = _dummy_report()

        c_linux_skip = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(rep, environ={}, is_windows=False)
        )["amd_opencl_pal_subgroup_canary"]
        self.assertEqual(c_linux_skip["status"], "skip")

        c_empty_skip = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep,
                environ={},
                is_windows=True,
                opencl_pal_probe=lambda: [],
            )
        )["amd_opencl_pal_subgroup_canary"]
        self.assertEqual(c_empty_skip["status"], "skip")

        c_3661_warn = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep,
                environ={},
                is_windows=True,
                opencl_pal_probe=lambda: [
                    {
                        "platform": "AMD Accelerated Parallel Processing",
                        "driver_version": "3661.0 (PAL,LC)",
                        "device": "gfx1200",
                    }
                ],
            )
        )["amd_opencl_pal_subgroup_canary"]
        self.assertEqual(c_3661_warn["status"], "warn")
        self.assertTrue(c_3661_warn["details"]["matched_3661_pal"])
        for needle in (
            "sub_group_reduce_add(1..32)",
            "136",
            "528",
            "cl_khr_subgroups",
            "LDS",
            "10.5x",
            "cl_command_queue",
            "64.8 MiB",
            "lazy-grow scratch",
        ):
            self.assertIn(needle, c_3661_warn["summary"] + " " + c_3661_warn["remediation"])

        c_canary_fail = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep,
                environ={},
                is_windows=True,
                opencl_pal_probe=lambda: {
                    "platforms": [{"platform": "OpenCL GPU", "driver_version": "9999.0"}],
                    "subgroup_size": 32,
                    "observed_sum": 136,
                },
            )
        )["amd_opencl_pal_subgroup_canary"]
        self.assertEqual(c_canary_fail["status"], "warn")
        self.assertEqual(len(c_canary_fail["details"]["canary_failures"]), 1)
        self.assertIn("136", c_canary_fail["summary"])
        self.assertIn("528", c_canary_fail["summary"])

        c_pass = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep,
                environ={},
                is_windows=True,
                opencl_pal_probe=lambda: {
                    "platform": "AMD Accelerated Parallel Processing",
                    "driver_version": "3670.0 (PAL,LC)",
                    "subgroup_size": 32,
                    "canary_sum": 528,
                },
            )
        )["amd_opencl_pal_subgroup_canary"]
        self.assertEqual(c_pass["status"], "pass")

    def test_b65_super_disambiguation_and_openvino_194267(self):
        # B70 (0xe223) must never be misclassified as B65 / B65 Super
        b70 = doctor.identify_battlemage_sku("0x8086", "0xe223", xe_core_count=32)
        self.assertEqual(b70["sku_key"], "bmg_g31_b70")
        self.assertTrue(b70["pci_id_verified"])
        self.assertEqual(b70["estimate_source"], "measured")

        # 0xe222 disambiguated via clock >= 2650 or power >= 230 stays unverified
        sup = doctor.identify_battlemage_sku("0x8086", "0xe222", xe_core_count=20, max_boost_mhz=2750)
        self.assertEqual(sup["sku_key"], "bmg_g31_b65_super")
        self.assertFalse(sup["pci_id_verified"])
        self.assertIn("B65_SUPER_PCI_ID_UNVERIFIED", sup["finding_codes"])

        base_b65 = doctor.identify_battlemage_sku(
            "0x8086", "0xe222", xe_core_count=20, max_boost_mhz=2649, power_limit_default_w=229
        )
        self.assertEqual(base_b65["sku_key"], "bmg_g31_b65")
        self.assertTrue(base_b65["pci_id_verified"])

        refused = doctor.identify_battlemage_sku(
            "0x8086", "0xe222", xe_core_count=32, max_boost_mhz=2800, power_limit_default_w=260
        )
        self.assertEqual(refused["sku_key"], "unknown_g31")
        self.assertIn("UNKNOWN_G31_SKU", refused["finding_codes"])

        # Prefix-only 9261 SHA-512 verifier stub
        whql_sha = "002106c0" + ("a" * 120)
        beta_sha = "6284674a" + ("0" * 120)
        self.assertTrue(
            doctor.verify_win11_9261_sha512_prefix(
                "32.0.101.9261", installer_sha512=whql_sha, driver_date="2026-12-10"
            )["whql_9261_verified"]
        )
        self.assertEqual(
            doctor.verify_win11_9261_sha512_prefix(
                "32.0.101.9261", installer_sha512=beta_sha, driver_date="2026-12-02"
            )["status"],
            "fail",
        )
        self.assertEqual(
            doctor.verify_win11_9261_sha512_prefix("32.0.101.9261")["status"],
            "warn",
        )

        # OpenVINO #194267 guard (warn when shadowed, fail when ZE_ENABLE_TRACING_LAYER=1)
        rep = _dummy_report()
        full_exports = list(doctor.REQUIRED_L0_EXPORTS)
        ov_probe = lambda: {
            "system32": {"path": r"C:\Windows\System32\ze_loader.dll", "version": "1.34.0.0", "exports": full_exports},
            "bundled": None,
            "openvino": [r"C:\Program Files\OpenVINO_2026.5\bin\ze_loader.dll"],
        }
        ov_warn = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(rep, environ={}, is_windows=True, ze_loader_probe=ov_probe)
        )["ze_loader_conflict"]
        self.assertEqual(ov_warn["status"], "warn")
        self.assertTrue(ov_warn["details"]["openvino_conflict_194267"])
        self.assertFalse(ov_warn["details"]["stale_lte_1_32"])
        self.assertTrue(ov_warn["details"]["below_recommended_1_37_0"])

        ov_fail = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep, environ={"ZE_ENABLE_TRACING_LAYER": "1"}, is_windows=True, ze_loader_probe=ov_probe
            )
        )["ze_loader_conflict"]
        self.assertEqual(ov_fail["status"], "fail")
        self.assertIn("194267", ov_fail["summary"])

        # b65_super_disambiguation check passes on B70 and warns on ambiguous 0xe222 without xe_core_count
        b70_check = _checks_by_id(doctor.evaluate_doctor_v2_checks(rep, environ={}, is_windows=True))[
            "b65_super_disambiguation"
        ]
        self.assertEqual(b70_check["status"], "pass")
        self.assertEqual(b70_check["details"]["colliding_candidates"], 0)

        b65_rep = _dummy_report(gpus=[_gpu(0, "0xe222", "Intel Arc Pro B65", 32.0, is_b70=False)], b70_count=0)
        b65_check = _checks_by_id(doctor.evaluate_doctor_v2_checks(b65_rep, environ={}, is_windows=True))[
            "b65_super_disambiguation"
        ]
        self.assertEqual(b65_check["status"], "warn")
        self.assertEqual(b65_check["details"]["colliding_candidates"], 1)

    def test_doctor_json_v2_schema_and_backward_compat(self):
        rep = _dummy_report()
        stdout = io.StringIO()
        with (
            mock.patch.object(main, "find_installed_inkling2_engine", return_value=None),
            mock.patch.object(main, "find_installed_universal_engine", return_value=None),
            mock.patch.object(main, "run_doctor", return_value=rep),
            mock.patch.object(main, "check_asr_helper", return_value={"ok": False, "detail": "none"}),
            mock.patch.object(main, "check_tts_helper", return_value={"ok": False, "detail": "none"}),
            contextlib.redirect_stdout(stdout),
        ):
            rc = main.cmd_doctor(SimpleNamespace(json=True, fix=False))
        self.assertEqual(rc, 0)
        data = json.loads(stdout.getvalue())
        self.assertEqual(data["schema_version"], 2)
        for legacy_key in (
            "os", "glibc", "gpus", "b70_count", "free_b70_cards", "sycl_runtime",
            "level_zero", "ram_gib", "swap_gib", "host_cache_env", "warnings", "fixes",
        ):
            self.assertIn(legacy_key, data)
        ids = {c["id"] for c in data["checks_v2"]}
        self.assertEqual(ids, self.EXPECTED_IDS)
        for c in data["checks_v2"]:
            self.assertIn(c["status"], {"pass", "warn", "fail", "skip"})
            self.assertIsInstance(c["summary"], str)
            self.assertIsInstance(c["remediation"], str)
            self.assertIsInstance(c["details"], dict)


class TestHardwareFitEndpoint(unittest.TestCase):
    def _serve(self, api_key: str | None = None):
        ctrl = daemon.DaemonController("127.0.0.1", 0)
        server = daemon.ThreadingHTTPServer(("127.0.0.1", 0), daemon.make_handler(ctrl, api_key=api_key))
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(server.shutdown)
        return server.server_port

    def _get(self, port: int, path: str, headers: dict[str, str] | None = None) -> tuple[int, dict]:
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as conn:
            conn.request("GET", path, headers=headers or {})
            with conn.getresponse() as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_fit_ok_warn_no_fit_and_formula(self):
        fake_commit = {"commit_limit_mb": 65536, "commit_avail_mb": 50000, "phys_total_mb": 65536}
        with (
            mock.patch.object(hardware, "detect_intel_gpus", return_value=[_gpu(0, "0xe223", "B70", 32.0, is_b70=True)]),
            mock.patch.object(doctor, "read_commit_status_mb", return_value=fake_commit),
        ):
            port = self._serve()
            # OK fit with exact commit formula
            st, body = self._get(port, "/v1/fit?vram_mb=20000&vmm_reserved_va_mb=4096&hpc_budget_mb=1024&slots=2&ctx=8192&kv=q8_0")
            self.assertEqual(st, 200)
            self.assertEqual(body["object"], "hardware_fit")
            self.assertEqual(body["fit"], "ok")
            self.assertEqual(body["gpu_vram_mb"], 32768)
            self.assertEqual(body["required_vram_mb"], 20000)
            self.assertEqual(body["required_commit_mb"], math.ceil(1.011 * (20000 + 4096) + 1024 + 1000))
            self.assertEqual(body["formula"], "ceil(1.011*(vram+vmm_reserved_va)+hpc_budget+1000)")
            self.assertEqual(body["commit_limit_mb"], 65536)
            self.assertEqual(body["commit_avail_mb"], 50000)

            # WARN fit (tight VRAM >90%)
            st, body = self._get(port, "/v1/fit?vram_mb=31000")
            self.assertEqual(st, 200)
            self.assertEqual(body["fit"], "warn")
            self.assertTrue(body["warnings"])

            # NO_FIT (VRAM exceeds GPU)
            st, body = self._get(port, "/v1/fit?vram_mb=40000")
            self.assertEqual(st, 200)
            self.assertEqual(body["fit"], "no_fit")
            self.assertTrue(body["remediation"])

            # model_gb hint
            st, body = self._get(port, "/v1/fit?model_gb=12.5&slots=1&ctx=4096&kv=q8_0")
            self.assertEqual(st, 200)
            self.assertGreater(body["required_vram_mb"], 12800)

            # Invalid params -> 400
            st, _ = self._get(port, "/v1/fit?vram_mb=-10")
            self.assertEqual(st, 400)
            st, _ = self._get(port, "/v1/fit?kv=bogus")
            self.assertEqual(st, 400)
            st, _ = self._get(port, "/v1/fit?slots=0")
            self.assertEqual(st, 400)

        # NO_FIT (commit limit exceeded even though VRAM fits)
        low_commit = {"commit_limit_mb": 20000, "commit_avail_mb": 18000, "phys_total_mb": 16384}
        with (
            mock.patch.object(hardware, "detect_intel_gpus", return_value=[_gpu(0, "0xe223", "B70", 32.0, is_b70=True)]),
            mock.patch.object(doctor, "read_commit_status_mb", return_value=low_commit),
        ):
            port = self._serve()
            st, body = self._get(port, "/v1/fit?vram_mb=24000")
            self.assertEqual(st, 200)
            self.assertEqual(body["fit"], "no_fit")
            self.assertTrue(any("NVMe pagefile" in r for r in body["remediation"]))

    def test_fit_respects_bearer_auth(self):
        fake_commit = {"commit_limit_mb": 65536, "commit_avail_mb": 50000, "phys_total_mb": 65536}
        with (
            mock.patch.object(hardware, "detect_intel_gpus", return_value=[_gpu(0, "0xe223", "B70", 32.0, is_b70=True)]),
            mock.patch.object(doctor, "read_commit_status_mb", return_value=fake_commit),
        ):
            port = self._serve(api_key="secret-fit-key")
            st, body = self._get(port, "/v1/fit?vram_mb=8192")
            self.assertEqual(st, 401)
            self.assertEqual(body["error"]["type"], "authentication_error")

            st, body = self._get(port, "/v1/fit?vram_mb=8192", {"Authorization": "Bearer secret-fit-key"})
            self.assertEqual(st, 200)
            self.assertEqual(body["fit"], "ok")

    def test_fit_catalog_model_lookup(self):
        fake_commit = {"commit_limit_mb": 65536, "commit_avail_mb": 50000, "phys_total_mb": 65536}
        res = doctor.evaluate_hardware_fit(
            model="inkling-2-mini",
            slots=1,
            ctx=4096,
            kv="q8_0",
            gpu_vram_mb=32768,
            commit_status=fake_commit,
        )
        self.assertEqual(res["object"], "hardware_fit")
        self.assertGreater(res["required_vram_mb"], 10000)
        self.assertEqual(res["fit"], "ok")

    def test_fit_qwen35_balanced_q8_and_multislot_advisories(self):
        fake_commit = {"commit_limit_mb": 65536, "commit_avail_mb": 50000, "phys_total_mb": 65536}
        # --kv q8_0 forces mode=balanced even when mode=lossless -> must warn
        q8_res = doctor.evaluate_hardware_fit(
            model="qwen3.5-9b",
            vram_mb=12000,
            slots=1,
            ctx=4096,
            kv="q8_0",
            mode="lossless",
            gpu_vram_mb=32768,
            commit_status=fake_commit,
        )
        self.assertEqual(q8_res["fit"], "ok")
        self.assertTrue(any("2.33x" in w and "forces mode=balanced" in w and "lossless --kv f16" in w for w in q8_res["warnings"]))
        self.assertTrue(any("--mode lossless --kv f16" in r for r in q8_res["remediation"]))

        # --mode balanced even with --kv f16 -> must warn (f16+balanced 8K=775 vs 1805, 32K=753 vs 1687)
        bal_f16_res = doctor.evaluate_hardware_fit(
            model="qwen3.5-9b",
            vram_mb=12000,
            slots=1,
            ctx=8192,
            kv="f16",
            mode="balanced",
            gpu_vram_mb=32768,
            commit_status=fake_commit,
        )
        self.assertEqual(bal_f16_res["mode"], "balanced")
        self.assertTrue(any("2.33x" in w and "775 vs 1805" in w and "753 vs 1687" in w for w in bal_f16_res["warnings"]))

        # alias quality=balanced via ajax-9b -> must warn
        ajax_res = doctor.evaluate_hardware_fit(
            model="ajax-9b",
            vram_mb=12000,
            slots=1,
            ctx=4096,
            kv="f16",
            quality="balanced",
            gpu_vram_mb=32768,
            commit_status=fake_commit,
        )
        self.assertTrue(any("2.33x" in w and "--mode balanced" in w for w in ajax_res["warnings"]))

        # default lossless + f16 -> clean (no balanced slowdown warning)
        f16_res = doctor.evaluate_hardware_fit(
            model="qwen3.5-9b",
            vram_mb=12000,
            slots=1,
            ctx=4096,
            kv="f16",
            mode="lossless",
            gpu_vram_mb=32768,
            commit_status=fake_commit,
        )
        self.assertFalse(any("2.33x" in w for w in f16_res["warnings"]))

        # HTTP query param forwarding for mode/quality + invalid mode -> 400
        with (
            mock.patch.object(hardware, "detect_intel_gpus", return_value=[_gpu(0, "0xe223", "B70", 32.0, is_b70=True)]),
            mock.patch.object(doctor, "read_commit_status_mb", return_value=fake_commit),
        ):
            port = self._serve()
            st, body = self._get(port, "/v1/fit?model=qwen3.5-9b&vram_mb=12000&kv=f16&mode=balanced")
            self.assertEqual(st, 200)
            self.assertTrue(any("2.33x" in w for w in body["warnings"]))
            st_bad, _ = self._get(port, "/v1/fit?mode=turbo")
            self.assertEqual(st_bad, 400)

        ms_res = doctor.evaluate_hardware_fit(
            vram_mb=12000,
            slots=4,
            ctx=8192,
            kv="f16",
            gpu_vram_mb=32768,
            commit_status=fake_commit,
        )
        self.assertTrue(any("4x8K/4x32K" in w for w in ms_res["warnings"]))
        self.assertTrue(any("multi-slot kernel fix" in w for w in ms_res["warnings"]))

    def _build_ple_gguf_bytes(self, arch: str, tensors: list[tuple[str, list[int], int, int]]) -> bytes:
        """Build a minimal valid GGUF v3 header (optional tiny payload) for PLE sizing tests."""
        def _pstr(s: str) -> bytes:
            raw = s.encode("utf-8")
            return struct.pack("<Q", len(raw)) + raw

        buf = bytearray(b"GGUF")
        buf += struct.pack("<IQQ", 3, len(tensors), 2)
        buf += _pstr("general.architecture") + struct.pack("<I", 8) + _pstr(arch)
        buf += _pstr("general.alignment") + struct.pack("<II", 4, 32)
        for name, dims, ggml_type, offset in tensors:
            buf += _pstr(name) + struct.pack("<I", len(dims))
            for d in dims:
                buf += struct.pack("<Q", d)
            buf += struct.pack("<IQ", ggml_type, offset)
        pad = (-len(buf)) % 32
        buf += b"\x00" * pad
        return bytes(buf)

    def test_fit_host_mapped_ple_venus_35ba3b_modes_and_commit(self):
        fake_commit = {"commit_limit_mb": 65536, "commit_avail_mb": 50000, "phys_total_mb": 65536}
        total_bytes = int(round(32.77 * 1024**3))
        # Q8_0 (type 8): 32 elems -> 34 bytes; exact ~9.30 GiB per_layer_token_embd.weight
        ple_rows = int(round((9.3 * 1024**3) / (8 * 34)))
        header = self._build_ple_gguf_bytes(
            "qwen4exp",
            [("per_layer_token_embd.weight", [256, ple_rows], 8, 0)],
        )
        ple_mb_exact = (ple_rows * 8 * 34) / (1024.0 * 1024.0)

        with tempfile.TemporaryDirectory() as tmp:
            gguf_path = Path(tmp) / "Agent-Venus-35BA3B-Q4_K_M.gguf"
            gguf_path.write_bytes(header)
            fake_entry = SimpleNamespace(
                id="agent-venus-35ba3b-q4-k-m",
                name="Agent-Venus-35BA3B",
                architecture="qwen4exp",
                local_path=str(gguf_path),
                ple_path=None,
                size_bytes=total_bytes,
                files=(),
            )
            with (
                mock.patch("b70_cli.catalog.resolve_model", return_value=fake_entry),
                mock.patch("b70_cli.planner.estimate_model_info", return_value={}),
            ):
                host_none = doctor.evaluate_hardware_fit(
                    model=str(gguf_path), slots=1, ctx=4096, kv="q8_0",
                    gpu_vram_mb=32768, commit_status=fake_commit,
                )
                host_explicit = doctor.evaluate_hardware_fit(
                    model=str(gguf_path), slots=1, ctx=4096, kv="q8_0", ple_vram="host",
                    gpu_vram_mb=32768, commit_status=fake_commit,
                )
                partial = doctor.evaluate_hardware_fit(
                    model=str(gguf_path), slots=1, ctx=4096, kv="q8_0", ple_vram="partial",
                    gpu_vram_mb=32768, commit_status=fake_commit,
                )
                full = doctor.evaluate_hardware_fit(
                    model=str(gguf_path), slots=1, ctx=4096, kv="q8_0", ple_vram="full",
                    gpu_vram_mb=32768, commit_status=fake_commit,
                )

            self.assertEqual(host_none["ple_vram_mode"], "host")
            self.assertEqual(host_none["fit"], "ok")
            self.assertEqual(host_none["required_vram_mb"], host_explicit["required_vram_mb"])
            self.assertEqual(host_none["host_mapped_ple_mb"], math.ceil(ple_mb_exact))
            self.assertLess(host_none["required_vram_mb"], 26000)
            self.assertGreater(host_none["required_vram_mb"], 24000)

            self.assertEqual(partial["ple_vram_mode"], "partial")
            self.assertEqual(partial["host_mapped_ple_mb"], math.ceil(ple_mb_exact * 0.5))
            self.assertLess(host_none["required_vram_mb"], partial["required_vram_mb"])
            self.assertLess(partial["required_vram_mb"], full["required_vram_mb"])
            self.assertEqual(partial["fit"], "warn")

            self.assertEqual(full["ple_vram_mode"], "full")
            self.assertEqual(full["host_mapped_ple_mb"], 0)
            self.assertEqual(full["fit"], "no_fit")
            self.assertGreater(full["required_vram_mb"], 34000)

            # Live Dell T2 23.50 GiB VRAM commit formula matches 26,353 MiB (~3.2% vs 25,519 MiB delta).
            self.assertEqual(doctor.compute_win11_commit_budget_mb(23.50 * 1024, 0, 1024), 26353)

        # Synthetic model_gb + ple_mb caller path & invalid ple_vram / HTTP query param forwarding.
        syn_host = doctor.evaluate_hardware_fit(
            model_gb=32.77, ple_mb=9.3 * 1024, ple_vram="off",
            slots=1, ctx=4096, kv="q8_0", gpu_vram_mb=32768, commit_status=fake_commit,
        )
        syn_auto = doctor.evaluate_hardware_fit(
            model_gb=32.77, ple_mb=9.3 * 1024, ple_vram="auto",
            slots=1, ctx=4096, kv="q8_0", gpu_vram_mb=32768, commit_status=fake_commit,
        )
        syn_full = doctor.evaluate_hardware_fit(
            model_gb=32.77, ple_mb=9.3 * 1024, ple_vram="full",
            slots=1, ctx=4096, kv="q8_0", gpu_vram_mb=32768, commit_status=fake_commit,
        )
        self.assertEqual(syn_host["fit"], "ok")
        self.assertEqual(syn_host["ple_vram_mode"], "host")
        self.assertEqual(syn_auto["ple_vram_mode"], "partial")
        self.assertEqual(syn_full["fit"], "no_fit")
        self.assertEqual(syn_full["ple_vram_mode"], "full")

        # Real small GGUF verifying engram_kv/engram_gate stay in GPU VRAM while
        # per_layer_token_embd and engram lookup tables are excluded.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mixed_ple.gguf"
            # F32 (type 0): 4 bytes/elem
            hdr = self._build_ple_gguf_bytes(
                "deepseek41",
                [
                    ("per_layer_token_embd.weight", [1024 * 1024], 0, 0),    # 4 MiB host-mapped
                    ("engram_table.weight", [1024 * 1024], 0, 0),            # 4 MiB host-mapped
                    ("blk.1.engram_kv.weight", [512 * 1024], 0, 0),          # 2 MiB GPU-resident
                    ("blk.1.engram_gate.weight", [512 * 1024], 0, 0),        # 2 MiB GPU-resident
                    ("blk.0.attn_q.weight", [1024 * 1024], 0, 0),            # 4 MiB GPU-resident
                ],
            )
            p.write_bytes(hdr + b"\x00" * (16 * 1024 * 1024))
            low_ram_commit = {"commit_limit_mb": 65536, "commit_avail_mb": 50000, "phys_total_mb": 4}
            with mock.patch("b70_cli.planner.estimate_model_info", return_value={}):
                res_host = doctor.evaluate_hardware_fit(
                    model=str(p), slots=1, ctx=1024, kv="f16", ple_vram="host",
                    gpu_vram_mb=32768, commit_status=low_ram_commit,
                )
                res_full = doctor.evaluate_hardware_fit(
                    model=str(p), slots=1, ctx=1024, kv="f16", ple_vram="full",
                    gpu_vram_mb=32768, commit_status=low_ram_commit,
                )
            self.assertEqual(res_host["host_mapped_ple_mb"], 8)
            self.assertEqual(res_full["host_mapped_ple_mb"], 0)
            self.assertEqual(res_full["required_vram_mb"] - res_host["required_vram_mb"], 8)
            self.assertTrue(any("exceeds physical RAM" in w for w in res_host["warnings"]))

        with (
            mock.patch.object(hardware, "detect_intel_gpus", return_value=[_gpu(0, "0xe223", "B70", 32.0, is_b70=True)]),
            mock.patch.object(doctor, "read_commit_status_mb", return_value=fake_commit),
        ):
            port = self._serve()
            st, body = self._get(port, "/v1/fit?model_gb=32.77&ple_mb=9523.2&ple_vram=host&slots=1&ctx=4096&kv=q8_0")
            self.assertEqual(st, 200)
            self.assertEqual(body["fit"], "ok")
            self.assertEqual(body["ple_vram_mode"], "host")
            self.assertEqual(body["host_mapped_ple_mb"], 9524)
            st_full, body_full = self._get(port, "/v1/fit?model_gb=32.77&ple_mb=9523.2&ple_vram=full&slots=1&ctx=4096&kv=q8_0")
            self.assertEqual(st_full, 200)
            self.assertEqual(body_full["fit"], "no_fit")
            st_bad, _ = self._get(port, "/v1/fit?model_gb=10&ple_vram=bogus")
            self.assertEqual(st_bad, 400)


class TestProxyHangIsolation503(unittest.TestCase):
    def _make_daemon(self, upstream_port: int):
        ctrl = daemon.DaemonController("127.0.0.1", 0)
        plan = SimpleNamespace(port=upstream_port, model_id="mock-model", ctxkeeper_port=None, env={}, ctx=4096)
        handle = SimpleNamespace(plan=plan, alive=True, started_at=time.time(), process=SimpleNamespace(pid=9999))
        ctrl.slots["mock"] = daemon.ManagedSlot("mock", handle)
        ctrl.primary_slot = "mock"
        server = daemon.ThreadingHTTPServer(("127.0.0.1", 0), daemon.make_handler(ctrl))
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(server.shutdown)
        return server.server_port, ctrl

    def test_stalled_upstream_returns_503_trips_breaker_and_recovers(self):
        mode = {"behavior": "hang"}
        hits = {"count": 0}
        release = threading.Event()

        class MockUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                hits["count"] += 1
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                if mode["behavior"] == "hang":
                    release.wait(5.0)
                    return
                payload = b'{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":1,"completion_tokens":1}}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(payload)

        with ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream) as upstream:
            up_thread = threading.Thread(target=upstream.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            up_thread.start()
            try:
                proxy_port, ctrl = self._make_daemon(upstream.server_port)
                env_patch = {
                    "B70_PROXY_CONNECT_TIMEOUT_S": "1.0",
                    "B70_PROXY_FIRST_BYTE_TIMEOUT_S": "0.2",
                    "B70_PROXY_STREAM_IDLE_TIMEOUT_S": "0.2",
                    "B70_PROXY_HANG_TRIP_COUNT": "2",
                    "B70_PROXY_HANG_COOLDOWN_S": "0.35",
                }
                with mock.patch.dict(os.environ, env_patch, clear=False):
                    def call():
                        t0 = time.monotonic()
                        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=3)) as conn:
                            conn.request(
                                "POST",
                                "/v1/chat/completions",
                                body=b'{"model":"mock","messages":[{"role":"user","content":"hi"}]}',
                                headers={"Content-Type": "application/json"},
                            )
                            with conn.getresponse() as resp:
                                return resp.status, json.loads(resp.read().decode("utf-8")), time.monotonic() - t0

                    # First two hangs time out cleanly with 503 worker_hung (not 500 or daemon hang).
                    st1, body1, dt1 = call()
                    self.assertEqual(st1, 503)
                    self.assertEqual(body1["error"]["type"], "upstream_timeout")
                    self.assertEqual(body1["error"]["code"], "worker_hung")
                    self.assertLess(dt1, 1.5)

                    st2, body2, dt2 = call()
                    self.assertEqual(st2, 503)
                    self.assertEqual(body2["error"]["code"], "worker_hung")
                    self.assertLess(dt2, 1.5)
                    hits_after_trip = hits["count"]

                    # Third call is isolated by circuit breaker IMMEDIATELY without touching upstream!
                    st3, body3, dt3 = call()
                    self.assertEqual(st3, 503)
                    self.assertEqual(body3["error"]["type"], "upstream_timeout")
                    self.assertEqual(body3["error"]["code"], "worker_hung")
                    self.assertLess(dt3, 0.15)
                    self.assertEqual(hits["count"], hits_after_trip)

                    # Wait for cooldown, restore upstream, verify half-open recovery -> 200.
                    mode["behavior"] = "ok"
                    release.set()
                    time.sleep(0.4)
                    st4, body4, _ = call()
                    self.assertEqual(st4, 200)
                    self.assertEqual(body4["choices"][0]["message"]["content"], "ok")
                    self.assertEqual(ctrl.metrics_snapshot()["requests_active"], 0)
            finally:
                release.set()
                upstream.shutdown()
                up_thread.join(3)

    def test_mid_stream_stall_trips_hang_tracker(self):
        release = threading.Event()

        class StallStreamUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
                self.wfile.flush()
                release.wait(5.0)

        with ThreadingHTTPServer(("127.0.0.1", 0), StallStreamUpstream) as upstream:
            up_thread = threading.Thread(target=upstream.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            up_thread.start()
            try:
                proxy_port, _ctrl = self._make_daemon(upstream.server_port)
                env_patch = {
                    "B70_PROXY_FIRST_BYTE_TIMEOUT_S": "1.0",
                    "B70_PROXY_STREAM_IDLE_TIMEOUT_S": "0.2",
                    "B70_PROXY_HANG_TRIP_COUNT": "1",
                    "B70_PROXY_HANG_COOLDOWN_S": "5.0",
                }
                with mock.patch.dict(os.environ, env_patch, clear=False):
                    with contextlib.closing(http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=3)) as conn:
                        conn.request(
                            "POST",
                            "/v1/chat/completions",
                            body=b'{"model":"mock","stream":true,"messages":[{"role":"user","content":"hi"}]}',
                            headers={"Content-Type": "application/json"},
                        )
                        with conn.getresponse() as resp:
                            self.assertEqual(resp.status, 200)
                            _ = resp.read()  # Ends promptly when daemon aborts stalled upstream socket.

                    # Give finally block a brief moment to record hang state
                    time.sleep(0.05)
                    with contextlib.closing(http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=2)) as conn:
                        conn.request(
                            "POST",
                            "/v1/chat/completions",
                            body=b'{"model":"mock","messages":[{"role":"user","content":"hi"}]}',
                            headers={"Content-Type": "application/json"},
                        )
                        with conn.getresponse() as resp:
                            self.assertEqual(resp.status, 503)
                            err = json.loads(resp.read().decode("utf-8"))
                            self.assertEqual(err["error"]["code"], "worker_hung")
            finally:
                release.set()
                upstream.shutdown()
                up_thread.join(3)

    def test_unreachable_upstream_remains_502(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            closed_port = s.getsockname()[1]
        proxy_port, _ctrl = self._make_daemon(closed_port)
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=3)) as conn:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=b'{"model":"mock","messages":[{"role":"user","content":"hi"}]}',
                headers={"Content-Type": "application/json"},
            )
            with conn.getresponse() as resp:
                self.assertEqual(resp.status, 502)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["error"]["type"], "bad_gateway")


class TestDoctorV2Win11CompactionAndWhea(unittest.TestCase):
    def test_ze_loader_and_driver_exports_compacted_unless_verbose(self):
        rep = _dummy_report()
        full_exports = list(doctor.REQUIRED_L0_EXPORTS) + [f"zeExtra_{i}" for i in range(50)]
        compact = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep,
                environ={},
                is_windows=True,
                driver_probe=lambda: {
                    "drivers": [{"desc": "Intel Arc Pro B70", "matching_device_id": "PCI\\VEN_8086&DEV_E223", "version": "32.0.101.9261"}],
                    "binaries": {"ze_loader": {"version": "1.34.0.0", "sha256": "abc", "exports": full_exports}},
                },
                ze_loader_probe=lambda: {
                    "system32": {"version": "1.34.0.0", "sha256": "abc", "exports": full_exports},
                    "bundled": None,
                },
                verbose=False,
            )
        )
        ze = compact["ze_loader_conflict"]["details"]
        self.assertEqual(ze["export_count"], len(full_exports))
        self.assertEqual(ze["required_exports_present"], list(doctor.REQUIRED_L0_EXPORTS))
        self.assertEqual(ze["missing_required_exports"], [])
        self.assertNotIn("exports", ze["system32"])
        drv_bin = compact["win11_b70_driver"]["details"]["binaries"]["ze_loader"]
        self.assertEqual(drv_bin["export_count"], len(full_exports))
        self.assertNotIn("exports", drv_bin)

        verbose = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(
                rep,
                environ={},
                is_windows=True,
                driver_probe=lambda: {
                    "drivers": [{"desc": "Intel Arc Pro B70", "matching_device_id": "PCI\\VEN_8086&DEV_E223", "version": "32.0.101.9261"}],
                    "binaries": {"ze_loader": {"version": "1.34.0.0", "sha256": "abc", "exports": full_exports}},
                },
                ze_loader_probe=lambda: {
                    "system32": {"version": "1.34.0.0", "sha256": "abc", "exports": full_exports},
                    "bundled": None,
                },
                verbose=True,
            )
        )
        self.assertEqual(verbose["ze_loader_conflict"]["details"]["system32"]["exports"], full_exports)
        self.assertEqual(verbose["win11_b70_driver"]["details"]["binaries"]["ze_loader"]["exports"], full_exports)

    def test_whea_17_queries_microsoft_provider_and_reports_window(self):
        calls = []

        def fake_run(cmd, **_kwargs):
            calls.append(cmd)
            if "timediff" in cmd[3]:
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            return SimpleNamespace(
                returncode=0,
                stdout=(
                    "Event[0]:\n  Date: 2026-12-20T18:45:12.1234567Z\n  ID: 17\n"
                    "Event[1]:\n  Date: 2026-12-18T09:00:00.0000000Z\n  ID: 17\n"
                ),
                stderr="",
            )

        with (
            mock.patch.object(doctor.sys, "platform", "win32"),
            mock.patch.object(doctor.subprocess, "run", side_effect=fake_run),
        ):
            res = doctor._read_whea_17_events(force_refresh=True, window_days=7)
        self.assertFalse(res["skipped"])
        self.assertEqual(res["recent_count"], 0)
        self.assertEqual(res["total_sample_count"], 2)
        self.assertEqual(res["window_days"], 7)
        self.assertEqual(res["newest_event_utc"], "2026-12-20T18:45:12.123456Z")
        self.assertTrue(any("Microsoft-Windows-WHEA-Logger" in c[3] for c in calls))

        rep = _dummy_report()
        chk = _checks_by_id(
            doctor.evaluate_doctor_v2_checks(rep, environ={}, is_windows=True, whea_probe=lambda: res)
        )["whea_17_cold_ramp"]
        self.assertEqual(chk["status"], "pass")
        self.assertIn("last 7 day(s)", chk["summary"])
        self.assertIn("2 older event(s)", chk["summary"])
        self.assertIn("2026-12-20T18:45:12.123456Z", chk["summary"])
        self.assertEqual(chk["details"]["window_days"], 7)
        self.assertEqual(chk["details"]["total_sample_count"], 2)
        self.assertEqual(chk["details"]["newest_event_utc"], "2026-12-20T18:45:12.123456Z")

        # Mocked subprocess.run / ctypes.windll objects must never crash doctor probes.
        with (
            mock.patch.object(doctor.sys, "platform", "win32"),
            mock.patch.object(doctor.subprocess, "run", return_value=mock.Mock(returncode=0)),
        ):
            self.assertTrue(doctor._read_whea_17_events(force_refresh=True)["skipped"])
            self.assertTrue(doctor._read_win11_pcie_aspm_ac(force_refresh=True)["skipped"])
        with tempfile.TemporaryDirectory() as tmp:
            fake_dll = Path(tmp) / "ze_loader.dll"
            fake_dll.write_bytes(b"")
            with (
                mock.patch.object(doctor.sys, "platform", "win32"),
                mock.patch.object(doctor.ctypes, "windll", mock.Mock(), create=True),
            ):
                self.assertIsNone(doctor._win_file_version(fake_dll))

    def test_wevt_newest_timestamp_converts_local_time_to_utc(self):
        from datetime import timedelta, timezone

        est = timezone(timedelta(hours=-5))
        # Naive local time from `wevtutil qe System ... /f:text` (Dell T2 R10 regression)
        self.assertEqual(
            doctor._parse_wevt_newest_timestamp(
                "Event[0]:\n  Date: 2027-01-01T22:30:34.1230000\n  ID: 17\n",
                local_tz=est,
            ),
            "2027-01-02T03:30:34.123000Z",
        )
        # Naive local time without fractional seconds
        self.assertEqual(
            doctor._parse_wevt_newest_timestamp(
                "Event[0]:\n  Date: 2027-01-01T22:30:34\n  ID: 17\n",
                local_tz=est,
            ),
            "2027-01-02T03:30:34Z",
        )
        # Explicit UTC ('Z' and '+00:00') stays unchanged regardless of local_tz
        for suffix in ("Z", "+00:00", "+0000"):
            with self.subTest(suffix=suffix):
                self.assertEqual(
                    doctor._parse_wevt_newest_timestamp(
                        f"Event[0]:\n  Date: 2027-01-01T22:30:34.1230000{suffix}\n  ID: 17\n",
                        local_tz=est,
                    ),
                    "2027-01-01T22:30:34.123000Z",
                )
        # Explicit non-UTC offset converts directly to UTC
        for suffix in ("-05:00", "-0500"):
            with self.subTest(offset=suffix):
                self.assertEqual(
                    doctor._parse_wevt_newest_timestamp(
                        f"Event[0]:\n  Date: 2027-01-01T22:30:34.1230000{suffix}\n  ID: 17\n",
                        local_tz=timezone(timedelta(hours=9)),
                    ),
                    "2027-01-02T03:30:34.123000Z",
                )
        # End-to-end through _read_whea_17_events with injected local_tz
        with (
            mock.patch.object(doctor.sys, "platform", "win32"),
            mock.patch.object(
                doctor.subprocess,
                "run",
                return_value=SimpleNamespace(
                    returncode=0,
                    stdout="Event[0]:\n  Date: 2027-01-01T22:30:34.1230000\n  ID: 17\n",
                    stderr="",
                ),
            ),
        ):
            res = doctor._read_whea_17_events(force_refresh=True, local_tz=est)
        self.assertEqual(res["newest_event_utc"], "2027-01-02T03:30:34.123000Z")

        # Verify wevtutil is invoked with /f:xml (true UTC SystemTime) and XML events are parsed accurately.
        xml_out = (
            "<Event xmlns='http://schemas.microsoft.com/win/2004/08/events/event'>"
            "<System><Provider Name='Microsoft-Windows-WHEA-Logger'/><EventID>17</EventID>"
            "<TimeCreated SystemTime='2027-01-02T10:06:51.5369130Z'/><EventRecordID>14026</EventRecordID></System></Event>\n"
            "<Event xmlns='http://schemas.microsoft.com/win/2004/08/events/event'>"
            "<System><Provider Name='Microsoft-Windows-WHEA-Logger'/><EventID>17</EventID>"
            "<TimeCreated SystemTime='2027-01-02T09:00:00.0000000Z'/><EventRecordID>14025</EventRecordID></System></Event>\n"
        )
        seen_cmds: list[list[str]] = []

        def _fake_run(cmd, **kwargs):
            seen_cmds.append(list(cmd))
            return SimpleNamespace(returncode=0, stdout=xml_out, stderr="")

        with (
            mock.patch.object(doctor.sys, "platform", "win32"),
            mock.patch.object(doctor.subprocess, "run", side_effect=_fake_run),
        ):
            res_xml = doctor._read_whea_17_events(force_refresh=True, local_tz=est)
        self.assertTrue(seen_cmds and "/f:xml" in seen_cmds[0])
        self.assertEqual(res_xml["count"], 2)
        self.assertEqual(res_xml["newest_event_utc"], "2027-01-02T10:06:51.536913Z")

    def test_windows_registry_fallback_detects_b70_and_driverstore_icd(self):
        fake_adapter = {
            "subkey": "0006",
            "matching_device_id": r"PCI\VEN_8086&DEV_E223&SUBSYS_17018086",
            "desc": "Intel(R) Arc(TM) Pro B70 Graphics",
            "version": "32.0.101.9261",
            "opencl_driver": None,
            "level_zero_driver": None,
            "vulkan_driver": None,
            "user_mode_driver": None,
        }
        with tempfile.TemporaryDirectory() as tmp:
            icd = Path(tmp) / "ze_intel_gpu64.dll"
            icd.write_bytes(b"")
            fake_adapter["opencl_driver"] = str(Path(tmp) / "igdrcl64.dll")
            with (
                mock.patch.object(hardware, "WINDOWS", True),
                mock.patch.object(hardware, "_windows_sycl_gpus", return_value=[]),
                mock.patch.object(hardware, "_windows_display_devices", return_value=[]),
                mock.patch.object(hardware, "_windows_registry_intel_adapters", return_value=[fake_adapter]),
                mock.patch.object(hardware, "_windows_dll", return_value=None),
            ):
                gpus = hardware.detect_intel_gpus()
                self.assertEqual(len(gpus), 1)
                self.assertTrue(gpus[0].is_b70)
                self.assertEqual(hardware._windows_ze_intel_gpu(), str(icd))

    def test_windows_glibc_null_swap_gib_and_helper_metadata(self):
        with mock.patch.object(hardware, "WINDOWS", True):
            self.assertEqual(hardware.parse_glibc_version(), ("n/a", None))

        def fake_mem(pointer):
            status = pointer._obj
            status.total = 64 << 30
            status.available = 32 << 30
            status.remaining[0] = 86 << 30  # ullTotalPageFile
            status.remaining[1] = 48 << 30  # ullAvailPageFile
            return 1

        fake_windll = mock.Mock()
        fake_windll.kernel32.GlobalMemoryStatusEx.side_effect = fake_mem
        with (
            mock.patch.object(hardware, "WINDOWS", True),
            mock.patch.object(hardware.sys, "platform", "win32"),
            mock.patch("ctypes.windll", fake_windll, create=True),
        ):
            mem = hardware._read_meminfo_gib()
        self.assertEqual(mem["SwapTotal"], 22.0)
        self.assertEqual(mem["SwapFree"], 16.0)

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            serve = bundle / "serve"
            serve.mkdir()
            (serve / "audio_helper_server.py").touch()
            (serve / "tts_helper_server.py").touch()
            with (
                mock.patch.object(hardware, "WINDOWS", True),
                mock.patch.object(hardware.shutil, "which", side_effect=lambda p: p),
                mock.patch.object(
                    hardware.subprocess,
                    "run",
                    return_value=SimpleNamespace(stdout="torch\n", returncode=0),
                ),
            ):
                asr = hardware.check_asr_helper(bundle)
                tts = hardware.check_tts_helper(bundle)
            self.assertTrue(asr["script_present"])
            self.assertTrue(asr["deps_checked"])
            self.assertFalse(asr["ok"])
            self.assertTrue(tts["script_present"])
            self.assertFalse(tts["deps_checked"])
            self.assertTrue(tts["ok"])
            self.assertIn("unchecked", tts["detail"])

    def test_fit_system_managed_pagefile_warns_instead_of_no_fit(self):
        # Dell T2 R9D scenario: Venus/Agnes fits in 32 GiB GPU VRAM, commit_limit
        # is initially 18,770 MiB, and Windows pagefile is system-managed (auto-grow).
        res_autogrow = doctor.evaluate_hardware_fit(
            vram_mb=23529,
            gpu_vram_mb=32768,
            commit_status={
                "commit_limit_mb": 18770,
                "commit_avail_mb": 15000,
                "phys_total_mb": 16384,
                "pagefile_system_managed": True,
            },
        )
        self.assertEqual(res_autogrow["fit"], "warn")
        self.assertTrue(res_autogrow["pagefile_system_managed"])
        self.assertTrue(any("auto-grow" in w for w in res_autogrow["warnings"]))

        # Fixed pagefile (pagefile_system_managed=False) still returns hard no_fit.
        res_fixed = doctor.evaluate_hardware_fit(
            vram_mb=23529,
            gpu_vram_mb=32768,
            commit_status={
                "commit_limit_mb": 18770,
                "commit_avail_mb": 15000,
                "phys_total_mb": 16384,
                "pagefile_system_managed": False,
            },
        )
        self.assertEqual(res_fixed["fit"], "no_fit")

        # VRAM overflow remains hard no_fit even when pagefile is system-managed.
        res_vram_oom = doctor.evaluate_hardware_fit(
            vram_mb=35000,
            gpu_vram_mb=32768,
            commit_status={
                "commit_limit_mb": 18770,
                "commit_avail_mb": 15000,
                "phys_total_mb": 16384,
                "pagefile_system_managed": True,
            },
        )
        self.assertEqual(res_vram_oom["fit"], "no_fit")


if __name__ == "__main__":
    unittest.main()
