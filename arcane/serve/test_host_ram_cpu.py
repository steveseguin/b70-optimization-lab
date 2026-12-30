"""CPU-only tests for Wave-H1A host RAM integrity, swap, budget planning and residency wiring.

Stdlib unittest only; no third-party packages, no sleeps, no GPU or mmap access.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

# Ensure sibling imports work whether invoked as a script, by file path or as a package module.
_SERVE_DIR = str(Path(__file__).resolve().parent)
if _SERVE_DIR not in sys.path:
    sys.path.insert(0, _SERVE_DIR)

if __package__:
    from . import host_ram as hr
    from . import residency as res
else:
    import residency as res
    hr = res.host_ram  # use the same sibling module as standalone residency


BLOCK_SIZE_HEX = "80000000"  # 2 GiB per memory block
ONLINE_INDICES = list(range(53)) + [55, 58]
OFFLINE_INDICES = [53, 54, 56, 57]


def write_b70s_sysfs(root: Path, block_hex: str = BLOCK_SIZE_HEX,
                     online=ONLINE_INDICES, offline=OFFLINE_INDICES) -> Path:
    mem_root = root / "memory"
    mem_root.mkdir(parents=True, exist_ok=True)
    (mem_root / "block_size_bytes").write_text(block_hex + "\n", encoding="ascii")
    for idx in online:
        d = mem_root / f"memory{idx}"
        d.mkdir(exist_ok=True)
        (d / "state").write_text("online\n", encoding="ascii")
    for idx in offline:
        d = mem_root / f"memory{idx}"
        d.mkdir(exist_ok=True)
        (d / "state").write_text("offline\n", encoding="ascii")
    return mem_root


def write_cmdline(root: Path, text: str) -> Path:
    p = root / "cmdline"
    p.write_text(text + "\n", encoding="ascii")
    return p


class HostRamIntegrityTests(unittest.TestCase):
    def test_steves_b70s_offline_blocks_without_persistence_warns(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mem_root = write_b70s_sysfs(root)
            cmdline = write_cmdline(root, "BOOT_IMAGE=/vmlinuz-7.0.0-56 root=/dev/nvme0n1p2 quiet splash")
            edac = root / "edac"  # Non-existent EDAC root: non-ECC host.
            report = hr.probe_host_ram_integrity(str(mem_root), str(cmdline), str(edac))

            self.assertTrue(report.available, report.error)
            self.assertEqual(report.block_size_bytes, 0x80000000)
            self.assertEqual(report.online_blocks, 55)
            self.assertEqual(report.offline_blocks, [53, 54, 56, 57])
            self.assertEqual(report.offline_mib, 8192)
            self.assertFalse(report.cmdline_has_badram_persistence)
            self.assertEqual(report.edac_mc_count, 0)
            self.assertFalse(report.ecc_detected)
            self.assertIsInstance(report.warnings, tuple)
            self.assertTrue(any("memmap=" in w and "badram=" in w for w in report.warnings),
                            report.warnings)
            self.assertTrue(any("non-ECC" in w or "ECC" in w for w in report.warnings), report.warnings)

            d = report.to_dict()
            self.assertIsInstance(d["offline_blocks"], list)
            self.assertEqual(d["offline_blocks"], [53, 54, 56, 57])
            self.assertEqual(d["offline_mib"], 8192)
            json.dumps(d)

    def test_persistence_tokens_badram_and_memmap_suppress_warning(self):
        for token in ("memmap=8G$0x1a80000000", "memmap=2G\\$0x1b00000000",
                      "badram=0x1a80000000,0x40000000", "badram=0x1000,0x2000"):
            with self.subTest(token=token), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                mem_root = write_b70s_sysfs(root)
                cmdline = write_cmdline(root, f"quiet BOOT_IMAGE=/boot/vmlinuz {token} console=tty0")
                report = hr.probe_host_ram_integrity(str(mem_root), str(cmdline), str(root / "no_edac"))
                self.assertTrue(report.available, report.error)
                self.assertTrue(report.cmdline_has_badram_persistence)
                self.assertEqual(report.offline_blocks, OFFLINE_INDICES)
                self.assertFalse(any("persistence" in w or "memmap=" in w for w in report.warnings),
                                 report.warnings)

    def test_numeric_block_index_sorting_and_0x_hex_block_size(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mem_root = write_b70s_sysfs(root, block_hex="0x40000000",
                                        online=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                                        offline=[10, 11, 12])
            cmdline = write_cmdline(root, "memmap=3G$0x280000000")
            edac = root / "edac"
            (edac / "mc0").mkdir(parents=True)
            report = hr.probe_host_ram_integrity(str(mem_root), str(cmdline), str(edac))
            self.assertTrue(report.available, report.error)
            self.assertEqual(report.block_size_bytes, 0x40000000)
            self.assertEqual(report.offline_blocks, [10, 11, 12])
            self.assertEqual(report.offline_mib, 3 * 1024)
            self.assertEqual(report.warnings, ())

    def test_non_ecc_warning_only_and_edac_ecc_detection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mem_root = write_b70s_sysfs(root, online=[0, 1], offline=[])
            cmdline = write_cmdline(root, "quiet")

            non_ecc = hr.probe_host_ram_integrity(str(mem_root), str(cmdline), str(root / "edac"))
            self.assertFalse(non_ecc.ecc_detected)
            self.assertEqual(non_ecc.edac_mc_count, 0)
            self.assertEqual(len(non_ecc.warnings), 1)
            self.assertIn("ECC", non_ecc.warnings[0])
            self.assertEqual(non_ecc.offline_mib, 0)

            edac = root / "edac"
            (edac / "mc1").mkdir(parents=True)
            (edac / "mc0").mkdir()
            (edac / "mcfoo").mkdir()  # Not an mc<N> directory.
            (edac / "power").write_text("", encoding="ascii")
            ecc = hr.probe_host_ram_integrity(str(mem_root), str(cmdline), str(edac))
            self.assertTrue(ecc.available)
            self.assertTrue(ecc.ecc_detected)
            self.assertEqual(ecc.edac_mc_count, 2)
            self.assertEqual(ecc.warnings, ())

    def test_missing_corrupt_sysfs_and_non_linux_fail_safely(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cmdline = write_cmdline(root, "quiet")  # Unreadable/missing cmdline handled separately too.
            missing = hr.probe_host_ram_integrity(str(root / "does-not-exist"), str(cmdline), str(root / "e"))
            self.assertFalse(missing.available)
            self.assertEqual(missing.offline_blocks, [])

            # Missing block_size_bytes.
            m1 = root / "m1"
            (m1 / "memory0").mkdir(parents=True)
            (m1 / "memory0" / "state").write_text("online\n", encoding="ascii")
            r1 = hr.probe_host_ram_integrity(str(m1), str(cmdline), str(root / "e"))
            self.assertFalse(r1.available)

            # Corrupt block_size_bytes values (non-hex, zero, negative).
            for i, bad_hex in enumerate(("not-a-hex", "zz", "0", "-80000000", "")):
                m2 = root / f"m_bad_{i}"
                mem2 = write_b70s_sysfs(m2, block_hex=bad_hex, online=[0], offline=[1])
                r2 = hr.probe_host_ram_integrity(str(mem2), str(cmdline), str(root / "e"))
                self.assertFalse(r2.available, f"expected failure for {bad_hex!r}")
                self.assertEqual(r2.offline_blocks, [])

            # Corrupt state and missing state files.
            m3 = root / "m3"
            mem3 = write_b70s_sysfs(m3, online=[0, 1], offline=[2])
            (mem3 / "memory1" / "state").write_text("bogus-state\n", encoding="ascii")
            self.assertFalse(hr.probe_host_ram_integrity(str(mem3), str(cmdline)).available)
            (mem3 / "memory1" / "state").unlink()
            self.assertFalse(hr.probe_host_ram_integrity(str(mem3), str(cmdline)).available)
            (mem3 / "memory2" / "state").unlink()
            self.assertFalse(hr.probe_host_ram_integrity(str(mem3), str(cmdline)).available)

            # Missing cmdline must not crash or pretend persistence is present.
            m4 = root / "m4"
            mem4 = write_b70s_sysfs(m4, online=[0], offline=[5])
            r4 = hr.probe_host_ram_integrity(str(mem4), str(root / "no-cmdline"), str(root / "e"))
            self.assertTrue(r4.available)
            self.assertFalse(r4.cmdline_has_badram_persistence)
            self.assertTrue(any("memmap=" in w for w in r4.warnings))

            # Non-Linux platform fails safely even with a valid synthetic tree.
            with mock.patch.object(hr.sys, "platform", "darwin"):
                rn = hr.probe_host_ram_integrity(str(mem4), str(cmdline))
            self.assertFalse(rn.available)
            json.dumps(rn.to_dict())

    def test_live_host_probe_runs_without_exception(self):
        report = hr.probe_host_ram_integrity()
        self.assertIsInstance(report.available, bool)
        self.assertIsInstance(report.offline_blocks, list)
        json.dumps(report.to_dict())

    def test_going_offline_and_zero_padded_dirs_and_underscore_hex_and_offline_ceiling(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 16 MiB + 1 byte block size proves ceiling (not floor) MiB rounding; memory00 tests real dirname use.
            mem_root = write_b70s_sysfs(root, block_hex="1000001", online=[0], offline=[2])
            (mem_root / "memory0").rename(mem_root / "memory00")
            (mem_root / "memory1").mkdir()
            (mem_root / "memory1" / "state").write_text("going-offline\n", encoding="ascii")
            cmdline = write_cmdline(root, "quiet")
            report = hr.probe_host_ram_integrity(str(mem_root), str(cmdline), str(root / "no_edac"))
            self.assertTrue(report.available, report.error)
            self.assertEqual(report.online_blocks, 1)
            self.assertEqual(report.offline_blocks, [2])
            self.assertEqual(report.offline_mib, (0x1000001 + 1024 * 1024 - 1) // (1024 * 1024))
            self.assertTrue(any("going-offline" in w for w in report.warnings), report.warnings)

            for i, bad_hex in enumerate(("8_000_0000", "0x8000_0000")):
                m = write_b70s_sysfs(root / f"u{i}", block_hex=bad_hex, online=[0], offline=[])
                r = hr.probe_host_ram_integrity(str(m), str(cmdline), str(root / "e"))
                self.assertFalse(r.available)

    def test_cmdline_persistence_rejects_malformed_fencing_tokens(self):
        bad_tokens = (
            "memmap=", "memmap=exactmap", "memmap=exactmap$0x1000", "memmap=4G@0x1000",
            "memmap=4G$", "memmap=$0x1000", "nomemmap=4G$0x1000", "memmap=4G@0x1000,bad",
            "badram=", "nobadram=0x1000", "badram=nothex", "badram=0x", "badram=1234",
            "badram=0x1000", "badram=0x1000,0x2000,0x3000", "badram=0x1000,0x2000,",
            "badram=,0x1000,0x2000", "badram=0x1000,,0x2000",
        )
        for token in bad_tokens:
            with self.subTest(token=token), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                mem_root = write_b70s_sysfs(root)
                cmdline = write_cmdline(root, f"quiet {token} splash")
                report = hr.probe_host_ram_integrity(str(mem_root), str(cmdline), str(root / "no_edac"))
                self.assertTrue(report.available, report.error)
                self.assertFalse(report.cmdline_has_badram_persistence, token)

    def test_cmdline_persistence_accepts_even_hex_pairs_only(self):
        for token in ("badram=0x1000,0x2000", "badram=0x1000,0x2000,0x3000,0x4000",
                      "badram=0X1A,0x2b,0x3C,0X4d"):
            with self.subTest(token=token), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                mem_root = write_b70s_sysfs(root)
                cmdline = write_cmdline(root, f"quiet {token} splash")
                report = hr.probe_host_ram_integrity(str(mem_root), str(cmdline), str(root / "no_edac"))
                self.assertTrue(report.available, report.error)
                self.assertTrue(report.cmdline_has_badram_persistence, token)
                self.assertFalse(any("memmap=" in w for w in report.warnings), report.warnings)


class SwapUsageTests(unittest.TestCase):
    def test_swap_usage_normal_missing_total_and_corrupt(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "meminfo"
            p.write_text("MemAvailable: 104857600 kB\nSwapTotal: 8388608 kB\nSwapFree: 6291456 kB\n",
                         encoding="ascii")
            self.assertEqual(hr.read_swap_usage_mib(str(p)), 2048)

            p.write_text("SwapFree: 6291456 kB\n", encoding="ascii")
            self.assertEqual(hr.read_swap_usage_mib(str(p)), 0)

            p.write_text("SwapTotal: 0 kB\nSwapFree: 0 kB\n", encoding="ascii")
            self.assertEqual(hr.read_swap_usage_mib(str(p)), 0)

            p.write_text("SwapTotal: 1024 kB\nSwapFree: 2048 kB\n", encoding="ascii")
            with self.assertRaises(RuntimeError):
                hr.read_swap_usage_mib(str(p))

            p.write_text("SwapTotal: garbage kB\nSwapFree: 0 kB\n", encoding="ascii")
            with self.assertRaises(RuntimeError):
                hr.read_swap_usage_mib(str(p))

            with self.assertRaises(RuntimeError):
                hr.read_swap_usage_mib(str(Path(td) / "missing-meminfo"))

    def test_swap_usage_rejects_bad_fields_and_ceilings_sub_mib(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "meminfo"
            bad_bodies = (
                "SwapTotal: -1024 kB\nSwapFree: 0 kB\n",
                "SwapTotal: 1024 kB\nSwapFree: -1 kB\n",
                "SwapTotal: 1024 kB\n",  # Missing SwapFree while SwapTotal present.
                "SwapTotal: 0 kB\nSwapFree: 1 kB\n",  # SwapFree > SwapTotal checked before zero total.
                "SwapTotal: 1_024 kB\nSwapFree: 0 kB\n",
                "SwapTotal: 1024 kB\nSwapFree: 1_024 kB\n",
                "SwapTotal: 1024 MB\nSwapFree: 0 kB\n",
                "SwapTotal: 1024\nSwapFree: 0 kB\n",
            )
            for body in bad_bodies:
                with self.subTest(body=body):
                    p.write_text(body, encoding="ascii")
                    with self.assertRaises(RuntimeError):
                        hr.read_swap_usage_mib(str(p))

            p.write_text("SwapTotal: 1024 kB\nSwapFree: 1023 kB\n", encoding="ascii")
            self.assertEqual(hr.read_swap_usage_mib(str(p)), 1)  # 1 KiB used -> 1 MiB ceiling, not 0.
            p.write_text("SwapTotal: 4096 kB\nSwapFree: 3071 kB\n", encoding="ascii")
            self.assertEqual(hr.read_swap_usage_mib(str(p)), 2)  # 1025 KiB used -> 2 MiB ceiling.


class HostRamPlanTests(unittest.TestCase):
    def test_fits_and_env_overrides(self):
        plan = hr.compute_host_ram_plan(
            mem_available_mib=32768, floor_mib=8192, warm_ram_budget_mib=1024,
            prewarm_ram_mib=2048, host_kv_cache_mib=4096,
        )
        self.assertEqual(plan.usable_mib, 24576)
        self.assertEqual(plan.requested_mib, 7168)
        self.assertTrue(plan.fits)
        self.assertTrue(plan.swap_ok)
        self.assertEqual(plan.recommended_host_cache_mib, 4096)
        self.assertEqual(plan.env_overrides(), {"B70_HOST_CACHE_MB": "4096"})
        json.dumps(plan.to_dict())

    def test_over_budget_room_and_floor_clamps(self):
        plan = hr.compute_host_ram_plan(
            mem_available_mib=20000, floor_mib=8192, warm_ram_budget_mib=1024,
            prewarm_ram_mib=2048, host_kv_cache_mib=8192, existing_reserved_mib=4096,
        )
        self.assertEqual(plan.usable_mib, 11808)
        self.assertFalse(plan.fits)
        # Room after prewarm (2048) + warm budget (1024) + existing reserved (4096).
        self.assertEqual(plan.recommended_host_cache_mib, 11808 - 7168)
        self.assertEqual(plan.env_overrides(), {"B70_HOST_CACHE_MB": str(11808 - 7168)})

        squeezed = hr.compute_host_ram_plan(
            mem_available_mib=5000, floor_mib=8192, warm_ram_budget_mib=0,
            prewarm_ram_mib=4096, host_kv_cache_mib=4096,
        )
        self.assertEqual(squeezed.usable_mib, 0)
        self.assertFalse(squeezed.fits)
        self.assertEqual(squeezed.recommended_host_cache_mib, 0)
        self.assertEqual(squeezed.env_overrides(), {"B70_HOST_CACHE_MB": "0"})

        no_cache = hr.compute_host_ram_plan(
            mem_available_mib=32768, floor_mib=8192, warm_ram_budget_mib=0,
            prewarm_ram_mib=0, host_kv_cache_mib=0,
        )
        self.assertEqual(no_cache.env_overrides(), {})

    def test_swap_growth_alarm(self):
        alarm = hr.compute_host_ram_plan(
            mem_available_mib=32768, floor_mib=8192, warm_ram_budget_mib=0,
            prewarm_ram_mib=0, host_kv_cache_mib=1024,
            swap_used_mib=1500, baseline_swap_mib=1000, max_swap_growth_mib=256,
        )
        self.assertEqual(alarm.swap_growth_mib, 500)
        self.assertFalse(alarm.swap_ok)
        self.assertFalse(alarm.fits)
        self.assertEqual(alarm.recommended_host_cache_mib, 0)
        self.assertEqual(alarm.env_overrides(), {"B70_HOST_CACHE_MB": "0"})
        json.dumps(alarm.to_dict())

        ok = hr.compute_host_ram_plan(
            mem_available_mib=32768, floor_mib=8192, warm_ram_budget_mib=0,
            prewarm_ram_mib=0, host_kv_cache_mib=1024,
            swap_used_mib=1500, baseline_swap_mib=1000, max_swap_growth_mib=500,
        )
        self.assertTrue(ok.swap_ok)
        self.assertTrue(ok.fits)

        below = hr.compute_host_ram_plan(
            mem_available_mib=32768, floor_mib=8192, warm_ram_budget_mib=0,
            prewarm_ram_mib=0, host_kv_cache_mib=1024,
            swap_used_mib=500, baseline_swap_mib=1000, max_swap_growth_mib=0,
        )
        self.assertEqual(below.swap_growth_mib, 0)
        self.assertTrue(below.fits)

    def test_host_ram_est_param_and_negative_inputs_rejected(self):
        plan = hr.compute_host_ram_plan(
            mem_available_mib=32768, floor_mib=8192, warm_ram_budget_mib=1024,
            prewarm_ram_mib=2048, host_kv_cache_mib=4096, host_ram_est_mib=10000,
        )
        self.assertEqual(plan.requested_mib, 10000 + 1024)
        self.assertEqual(plan.host_ram_est_mib, 10000)
        self.assertIn("host_ram_est_mib", plan.to_dict())

        kwargs = dict(mem_available_mib=32768, floor_mib=8192, warm_ram_budget_mib=1024,
                      prewarm_ram_mib=2048, host_kv_cache_mib=4096, swap_used_mib=100,
                      baseline_swap_mib=100, max_swap_growth_mib=0, existing_reserved_mib=0,
                      host_ram_est_mib=0)
        for key in kwargs:
            bad = dict(kwargs, **{key: -1})
            with self.subTest(param=key):
                with self.assertRaises(ValueError):
                    hr.compute_host_ram_plan(**bad)
                with self.assertRaises(ValueError):
                    hr.HostRamPlan(**bad)


class _DummyPool:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True

    def all_retired(self):
        return False

    def health_summary(self):
        return {"ready": not self.closed, "replicas": 1}


class ResidencyHostRamWiringTests(unittest.TestCase):
    def _payload(self) -> dict:
        return {
            "version": 1,
            "budget": {
                "card_total_mib": 32656,
                "vram_reserve_mib": 1024,
                "mem_available_floor_mib": 8192,
                "warm_ram_budget_mib": 2048,
                "max_swap_growth_mib": 128,
                "ram_integrity_strict": False,
            },
            "models": [{
                "id": "m1",
                "kind": "llm",
                "vram_est_mib": 4000,
                "host_ram_est_mib": 1024,
                "prewarm_ram_mib": 4096,
                "host_kv_cache_mib": 2048,
            }],
        }

    def _write_config(self, root: Path, payload: dict) -> Path:
        p = root / "studio.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    def _registry(self, cfg, *, mem_available, swap_box=None, spawn_log=None, integrity_report=None,
                  **extra):
        def spawn(spec):
            if spawn_log is not None:
                spawn_log.append(spec.id)
            return {"pool": _DummyPool(), "measured_vram_mib": spec.vram_est_mib}

        kwargs = {}
        if swap_box is not None:
            kwargs["swap_used_mib_fn"] = lambda: swap_box[0]
        if integrity_report is not None:
            kwargs["ram_integrity_fn"] = lambda: integrity_report
        kwargs.update(extra)
        return res.ModelRegistry(cfg, spawn, mem_available_mib_fn=lambda: mem_available, **kwargs)

    def test_model_spec_and_budget_config_parsing_and_backcompat(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = res.load_studio_config(self._write_config(root, self._payload()))
            spec = cfg.models[0]
            self.assertEqual(spec.host_kv_cache_mib, 2048)
            self.assertEqual(spec.prewarm_ram_mib, 4096)
            self.assertEqual(spec.host_ram_est_mib, 1024)
            self.assertEqual(spec.effective_host_ram_mib(), 6144)
            self.assertEqual(cfg.budget.warm_ram_budget_mib, 2048)
            self.assertEqual(cfg.budget.max_swap_growth_mib, 128)
            self.assertFalse(cfg.budget.ram_integrity_strict)

            # Defaults without the new keys, plus strict=True and smaller prewarm+cache than host_ram_est.
            legacy = self._payload()
            legacy["budget"].pop("warm_ram_budget_mib")
            legacy["budget"].pop("max_swap_growth_mib")
            legacy["budget"].pop("ram_integrity_strict")
            del legacy["models"][0]["prewarm_ram_mib"]
            del legacy["models"][0]["host_kv_cache_mib"]
            legacy["models"][0]["host_ram_est_mib"] = 7000
            lcfg = res.load_studio_config(self._write_config(root, legacy))
            self.assertEqual(lcfg.models[0].effective_host_ram_mib(), 7000)
            self.assertEqual(lcfg.budget.warm_ram_budget_mib, 0)
            self.assertEqual(lcfg.budget.max_swap_growth_mib, 0)
            self.assertFalse(lcfg.budget.ram_integrity_strict)

            strict_payload = self._payload()
            strict_payload["budget"]["ram_integrity_strict"] = True
            scfg = res.load_studio_config(self._write_config(root, strict_payload))
            self.assertTrue(scfg.budget.ram_integrity_strict)

            # Invalid negative numbers and non-boolean strict flag rejected.
            for key, bad in (("host_kv_cache_mib", -1), ("host_kv_cache_mib", True),
                             ("host_kv_cache_mib", "2048"), ("prewarm_ram_mib", -5)):
                bad_p = self._payload()
                bad_p["models"][0][key] = bad
                with self.subTest(key=key, bad=bad), self.assertRaises(res.StudioConfigError):
                    res.load_studio_config(self._write_config(root, bad_p))

            for key, bad in (("warm_ram_budget_mib", -1), ("max_swap_growth_mib", -1),
                             ("ram_integrity_strict", "yes"), ("ram_integrity_strict", 1)):
                bad_p = self._payload()
                bad_p["budget"][key] = bad
                with self.subTest(bkey=key, bad=bad), self.assertRaises(res.StudioConfigError):
                    res.load_studio_config(self._write_config(root, bad_p))

            # Existing repository example remains valid with new defaults.
            example = Path(__file__).resolve().parent / "examples" / "arcane-studio.example.json"
            ecfg = res.load_studio_config(example)
            self.assertFalse(ecfg.budget.ram_integrity_strict)
            self.assertEqual(ecfg.budget.warm_ram_budget_mib, 0)

    def test_registry_reservation_uses_prewarm_plus_host_kv_cache_and_status_snapshot(self):
        with tempfile.TemporaryDirectory() as td:
            payload = self._payload()
            payload["models"].append({
                "id": "m2", "kind": "llm", "vram_est_mib": 4000, "host_ram_est_mib": 1024,
                "prewarm_ram_mib": 4096, "host_kv_cache_mib": 2048, "card": "1",
            })
            cfg = res.load_studio_config(self._write_config(Path(td), payload))
            mem_box = [16383]
            swap_box = [100]
            spawned: list[str] = []
            report = hr.HostRamIntegrityReport(
                available=True, block_size_bytes=0x80000000, online_blocks=55,
                offline_blocks=[53], offline_mib=2048, ecc_detected=False,
            )
            def spawn(spec):
                spawned.append(spec.id)
                return {"pool": _DummyPool(), "measured_vram_mib": spec.vram_est_mib}

            reg = res.ModelRegistry(cfg, spawn, mem_available_mib_fn=lambda: mem_box[0],
                                    swap_used_mib_fn=lambda: swap_box[0],
                                    ram_integrity_fn=lambda: report)
            self.addCleanup(reg.close)
            self.assertEqual(reg._baseline_swap_mib, 100)

            # Warm budget enforced: floor 8192 + warm 2048 + effective 6144 = 16384 fits, 16383 fails.
            entry = reg.resolve("m1")
            short = reg._shortfall(entry)
            self.assertIsNotNone(short)
            self.assertEqual(short[0], "insufficient_host_ram")
            with self.assertRaises(res.BudgetExceededError) as ctx:
                reg.ensure_loaded(entry)
            self.assertEqual(ctx.exception.reason, "insufficient_host_ram")
            self.assertEqual(spawned, [])

            mem_box[0] = 8192 + 2048 + 6144
            entry = reg.ensure_loaded(reg.resolve("m1"))
            self.assertEqual(entry.state, "ready")
            self.assertEqual(spawned, ["m1"])

            summary = reg.health_summary()
            json.dumps(summary)  # Must be strictly JSON serializable for /health.
            self.assertIn("host_ram_integrity", summary)
            self.assertEqual(summary["host_ram_integrity"]["offline_blocks"], [53])
            hb = summary["host_ram_budget"]
            self.assertEqual(hb["mem_available_mib"], 16384)
            self.assertEqual(hb["floor_mib"], 8192)
            self.assertEqual(hb["warm_ram_budget_mib"], 2048)
            self.assertEqual(hb["swap_used_mib"], 100)
            self.assertEqual(hb["baseline_swap_mib"], 100)
            self.assertEqual(hb["swap_growth_mib"], 0)
            self.assertEqual(hb["resident_host_ram_mib"], 6144)

            # Second model (card 1) needs 6144 above floor+warm: 16383 leaves 16383-6144-6144 = 4095 < 10240.
            entry2 = reg.resolve("m2")
            mem_box[0] = 16383
            short = reg._shortfall(entry2)
            self.assertIsNotNone(short)
            self.assertEqual(short[0], "insufficient_host_ram")
            with self.assertRaises(res.BudgetExceededError) as ctx:
                reg.ensure_loaded(entry2)
            self.assertEqual(ctx.exception.reason, "insufficient_host_ram")
            self.assertEqual(spawned, ["m1"])
            self.assertNotEqual(entry2.state, "ready")

    def test_memfree_high_but_memavailable_low_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            meminfo = root / "meminfo"
            # MemFree = 64 GiB, MemAvailable = 9 GiB; floor = 8 GiB -> only 1 GiB usable.
            meminfo.write_text(
                "MemTotal:       134217728 kB\n"
                "MemFree:         67108864 kB\n"
                "MemAvailable:     9437184 kB\n",
                encoding="ascii",
            )
            payload = self._payload()
            payload["budget"]["max_swap_growth_mib"] = 0
            cfg = res.load_studio_config(self._write_config(root, payload))
            spawned: list[str] = []

            def spawn(spec):
                spawned.append(spec.id)
                return {"pool": _DummyPool()}

            reg = res.ModelRegistry(
                cfg, spawn,
                mem_available_mib_fn=lambda: res.read_mem_available_mib(meminfo_path=str(meminfo)),
                swap_used_mib_fn=lambda: 0,
            )
            self.addCleanup(reg.close)
            with self.assertRaises(res.BudgetExceededError) as ctx:
                reg.ensure_loaded(reg.resolve("m1"))
            self.assertEqual(ctx.exception.reason, "insufficient_host_ram")
            self.assertEqual(spawned, [])

            # MemFree alone without MemAvailable raises RuntimeError (never falls back).
            meminfo.write_text("MemFree: 134217728 kB\n", encoding="ascii")
            with self.assertRaises(RuntimeError):
                res.read_mem_available_mib(meminfo_path=str(meminfo))

    def test_swap_growth_checked_at_spawn_and_strict_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            payload = self._payload()
            payload["budget"]["max_swap_growth_mib"] = 32
            payload["models"].append({
                "id": "m2", "kind": "llm", "vram_est_mib": 4000, "host_ram_est_mib": 1024,
                "prewarm_ram_mib": 4096, "host_kv_cache_mib": 2048, "card": "0",
            })
            cfg = res.load_studio_config(self._write_config(root, payload))
            swap_box = [500]
            spawned: list[str] = []
            reg = self._registry(cfg, mem_available=200_000, swap_box=swap_box, spawn_log=spawned)
            self.addCleanup(reg.close)
            self.assertEqual(reg._baseline_swap_mib, 500)

            # Load healthy idle m1 at baseline swap usage first.
            m1 = reg.ensure_loaded(reg.resolve("m1"))
            self.assertEqual(m1.state, "ready")
            self.assertEqual(spawned, ["m1"])

            swap_box[0] = 533  # +33 MiB growth > 32 MiB allowance.
            with self.assertRaises(res.BudgetExceededError) as ctx:
                reg.ensure_loaded(reg.resolve("m2"))
            self.assertEqual(ctx.exception.reason, "swap_growth_exceeded")
            self.assertEqual(spawned, ["m1"])  # m2 never spawned; m1 from setup only.
            self.assertEqual(reg.resolve("m2").state, "cold")
            self.assertEqual(m1.state, "ready")
            self.assertFalse(m1.pool.closed)  # Idle resident model NOT evicted on swap_growth_exceeded.
            hb = reg.health_summary()["host_ram_budget"]
            self.assertEqual(hb["swap_used_mib"], 533)
            self.assertEqual(hb["swap_growth_mib"], 33)

            swap_box[0] = 532  # +32 MiB growth <= 32 MiB allowance: allowed.
            entry = reg.ensure_loaded(reg.resolve("m2"))
            self.assertEqual(entry.state, "ready")
            self.assertEqual(spawned, ["m1", "m2"])

            # Strict integrity refuses unpersisted offline blocks cleanly; default allows them.
            unpersisted = hr.HostRamIntegrityReport(
                available=True, block_size_bytes=0x80000000, online_blocks=10,
                offline_blocks=[3, 4], offline_mib=4096, cmdline_has_badram_persistence=False,
                warnings=("offline without persistence",),
            )
            strict_cfg = res.StudioConfig(
                budget=res.BudgetConfig(max_swap_growth_mib=0, ram_integrity_strict=True),
                models=(res.ModelSpec(id="m1", kind="llm", vram_est_mib=4000, host_ram_est_mib=1024),),
            )
            reg_strict = self._registry(strict_cfg, mem_available=200_000,
                                        integrity_report=unpersisted)
            self.addCleanup(reg_strict.close)
            with self.assertRaises(res.BudgetExceededError) as ctx:
                reg_strict.ensure_loaded(reg_strict.resolve("m1"))
            self.assertEqual(ctx.exception.reason, "host_ram_integrity")

            # Strict integrity also refuses unavailable probes (sysfs failure / corrupt) and logs error.
            unavailable = hr.HostRamIntegrityReport(available=False, error="sysfs block_size corrupt")
            reg_unavail = self._registry(strict_cfg, mem_available=200_000, integrity_report=unavailable)
            self.addCleanup(reg_unavail.close)
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                with self.assertRaises(res.BudgetExceededError) as ctx2:
                    reg_unavail.ensure_loaded(reg_unavail.resolve("m1"))
            self.assertEqual(ctx2.exception.reason, "host_ram_integrity")
            self.assertIn("sysfs block_size corrupt", err_buf.getvalue())

            # Non-empty report.error is logged in warning logs even when available with online-only blocks.
            warn_report = hr.HostRamIntegrityReport(
                available=True, block_size_bytes=0x80000000, online_blocks=10, error="partial read warning")
            reg_warn = self._registry(strict_cfg, mem_available=200_000, integrity_report=warn_report)
            self.addCleanup(reg_warn.close)
            err_buf2 = io.StringIO()
            with contextlib.redirect_stderr(err_buf2):
                reg_warn.ensure_loaded(reg_warn.resolve("m1"))
            self.assertIn("partial read warning", err_buf2.getvalue())

            lax_cfg = res.StudioConfig(
                budget=res.BudgetConfig(ram_integrity_strict=False),
                models=(res.ModelSpec(id="m1", kind="llm", vram_est_mib=4000, host_ram_est_mib=1024),),
            )
            reg_lax = self._registry(lax_cfg, mem_available=200_000, integrity_report=unpersisted)
            self.addCleanup(reg_lax.close)
            self.assertEqual(reg_lax.ensure_loaded(reg_lax.resolve("m1")).state, "ready")

    def test_malformed_badram_only_with_offline_blocks_strict_refuses_non_strict_warns(self):
        malformed = (
            "badram=0x1000",
            "badram=0x1000,0x2000,0x3000",
            "badram=0x1000,0x2000,",
            "badram=nothex",
        )
        for token in malformed:
            for strict in (True, False):
                with self.subTest(token=token, strict=strict), tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    mem_root = write_b70s_sysfs(root)
                    cmdline = write_cmdline(root, f"BOOT_IMAGE=/boot/vmlinuz quiet {token}")
                    report = hr.probe_host_ram_integrity(str(mem_root), str(cmdline), str(root / "no_edac"))
                    self.assertTrue(report.available, report.error)
                    self.assertEqual(report.offline_blocks, OFFLINE_INDICES)
                    self.assertFalse(report.cmdline_has_badram_persistence)
                    self.assertTrue(report.warnings)
                    self.assertTrue(any("memmap=" in w and "badram=" in w for w in report.warnings),
                                    report.warnings)

                    payload = self._payload()
                    payload["budget"]["ram_integrity_strict"] = strict
                    payload["budget"]["max_swap_growth_mib"] = 0
                    cfg = res.load_studio_config(self._write_config(root, payload))
                    spawned: list[str] = []
                    err_buf = io.StringIO()
                    with contextlib.redirect_stderr(err_buf):
                        reg = self._registry(cfg, mem_available=200_000, swap_box=[100],
                                             spawn_log=spawned, integrity_report=report)
                        self.addCleanup(reg.close)
                        if strict:
                            with self.assertRaises(res.BudgetExceededError) as ctx:
                                reg.ensure_loaded(reg.resolve("m1"))
                            self.assertEqual(ctx.exception.reason, "host_ram_integrity")
                            self.assertEqual(spawned, [])
                            self.assertEqual(reg.resolve("m1").state, "cold")
                        else:
                            # Non-strict keeps existing warning-only admission: load proceeds, warnings surfaced.
                            entry = reg.ensure_loaded(reg.resolve("m1"))
                            self.assertEqual(entry.state, "ready")
                            self.assertEqual(spawned, ["m1"])
                            surfaced = reg.health_summary()["host_ram_integrity"]["warnings"]
                            self.assertTrue(any("memmap=" in w and "badram=" in w for w in surfaced), surfaced)

    def test_health_single_swap_read_integrity_cache_ttl_and_probe_exception(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = res.load_studio_config(self._write_config(Path(td), self._payload()))
            swap_box = [200]
            swap_calls = []
            def swap_fn():
                swap_calls.append(1)
                return swap_box[0]

            report = hr.HostRamIntegrityReport(available=True, online_blocks=10)
            probe_calls = []
            def probe_fn():
                probe_calls.append(1)
                return report

            clock_box = [1000.0]
            reg = self._registry(cfg, mem_available=200_000, clock_fn=lambda: clock_box[0],
                                 swap_used_mib_fn=swap_fn, ram_integrity_fn=probe_fn)
            self.addCleanup(reg.close)

            before = len(swap_calls)
            s1 = reg.health_summary()
            self.assertEqual(len(swap_calls) - before, 1)  # Exactly one swap read per health_summary.
            self.assertEqual(s1["host_ram_budget"]["swap_used_mib"], 200)
            self.assertEqual(s1["host_ram_budget"]["swap_growth_mib"], 0)

            swap_box[0] = 250
            before = len(swap_calls)
            s2 = reg.health_summary()
            self.assertEqual(len(swap_calls) - before, 1)
            self.assertEqual(s2["host_ram_budget"]["swap_used_mib"], 250)
            self.assertEqual(s2["host_ram_budget"]["swap_growth_mib"], 50)

            # Integrity probe cached within 30s TTL; advancing clock past TTL refreshes.
            self.assertEqual(len(probe_calls), 1)
            reg.health_summary()
            self.assertEqual(len(probe_calls), 1)
            clock_box[0] += 31.0
            reg.health_summary()
            self.assertEqual(len(probe_calls), 2)

            # Strict integrity load check bypasses the TTL cache.
            strict_cfg = res.StudioConfig(
                budget=res.BudgetConfig(ram_integrity_strict=True),
                models=cfg.models,
            )
            reg_strict = self._registry(strict_cfg, mem_available=200_000,
                                        clock_fn=lambda: clock_box[0], ram_integrity_fn=probe_fn)
            self.addCleanup(reg_strict.close)
            self.assertEqual(len(probe_calls), 2)  # Init does not probe integrity.
            reg_strict._check_ram_integrity_strict(cfg.models[0])
            self.assertEqual(len(probe_calls), 3)

            def broken_probe():
                raise RuntimeError("sysfs exploded")
            reg._ram_integrity_fn = broken_probe
            clock_box[0] += 31.0
            summary = reg.health_summary()
            self.assertFalse(summary["host_ram_integrity"]["available"])
            self.assertIn("sysfs exploded", summary["host_ram_integrity"]["error"])
            json.dumps(summary)

    def test_lazy_swap_baseline_and_rejects_negative_or_typeerror_custom_fn(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = res.load_studio_config(self._write_config(Path(td), self._payload()))
            # Fresh registry whose init probe fails leaves baseline None, then lazily captures on first good read.
            state = {"v": None}
            reg2 = res.ModelRegistry(cfg, lambda spec: {"pool": _DummyPool()},
                                     mem_available_mib_fn=lambda: 200_000,
                                     swap_used_mib_fn=lambda: state["v"])
            self.addCleanup(reg2.close)
            self.assertIsNone(reg2._baseline_swap_mib)
            s = reg2.health_summary()["host_ram_budget"]
            self.assertIsNone(s["baseline_swap_mib"])
            state["v"] = -10  # Negative values rejected: baseline still not latched to garbage.
            self.assertIsNone(reg2._safe_swap_used_mib())
            s = reg2.health_summary()["host_ram_budget"]
            self.assertIsNone(s["baseline_swap_mib"])

            state["v"] = 120
            s = reg2.health_summary()["host_ram_budget"]
            self.assertEqual(reg2._baseline_swap_mib, 120)
            self.assertEqual(s["baseline_swap_mib"], 120)
            self.assertEqual(s["swap_growth_mib"], 0)
            state["v"] = 135
            s = reg2.health_summary()["host_ram_budget"]
            self.assertEqual(s["swap_growth_mib"], 15)
            state["v"] = -5  # Negative after baseline is rejected too (does not fake 0 growth via clamp).
            self.assertIsNone(reg2._safe_swap_used_mib())
            state["v"] = "bad-str"  # Non-int rejected.
            self.assertIsNone(reg2._safe_swap_used_mib())
            def raise_typeerror():
                raise TypeError("int(None)")
            reg2._swap_used = raise_typeerror
            self.assertIsNone(reg2._safe_swap_used_mib())

    def test_sibling_host_ram_import_ignores_sys_path_and_foreign_host_ram(self):
        import types
        fake = types.ModuleType("host_ram")
        fake.marker = "impostor"
        res_path = Path(res.__file__).resolve()
        path_snapshot = list(sys.path)
        with mock.patch.dict(sys.modules, {"host_ram": fake}):
            spec = importlib.util.spec_from_file_location("_isolated_res_hygiene", res_path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            try:
                spec.loader.exec_module(mod)
            finally:
                sys.modules.pop("_isolated_res_hygiene", None)
            self.assertEqual(Path(mod.__file__).resolve(), res_path)
            self.assertTrue(getattr(mod.host_ram, "__file__", "").endswith("host_ram.py"))
            self.assertNotEqual(getattr(mod.host_ram, "marker", None), "impostor")
            self.assertEqual(Path(mod.host_ram.__file__).resolve().name, "host_ram.py")
            self.assertEqual(Path(mod.host_ram.__file__).resolve().parent, res_path.parent)
        self.assertEqual(sys.path, path_snapshot)


if __name__ == "__main__":
    unittest.main()
