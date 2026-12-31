"""CPU-only tests for #804: multi-replica host KV cache budgeting, warnings, and admission.

Stdlib unittest only; cross-platform (Win11 & WSL/Linux), zero sleeps, no GPU or real OOM.
"""
from __future__ import annotations

import ast
import concurrent.futures
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SERVE_DIR = str(_REPO_ROOT / "arcane" / "serve")
_CLI_DIR = str(_REPO_ROOT / "cli")
for _d in (_SERVE_DIR, _CLI_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import host_ram as hr  # noqa: E402
import universal_server as us  # noqa: E402
from b70_cli import daemon as b70_daemon  # noqa: E402
from b70_cli import planner as b70_planner  # noqa: E402


class MultiReplicaHostCachePlanTests(unittest.TestCase):
    """Offline simulations for #804 acceptance scenarios."""

    def test_6x1024_on_4282_mib_turind8_warns_without_silently_overriding(self) -> None:
        env = {"B70_HOST_CACHE_MB": "1024"}
        plan = hr.plan_multi_replica_host_cache(
            num_replicas=6,
            environ=env,
            mem_available_mib=4282,
            mem_total_mib=15360,
            floor_mib=1024,
        )
        self.assertEqual(plan.num_replicas, 6)
        self.assertEqual(plan.per_replica_cap_mib, 1024)
        self.assertEqual(plan.aggregate_cap_mib, 6144)
        self.assertTrue(plan.explicit_override)
        self.assertEqual(plan.usable_mib, 3258)
        self.assertEqual(plan.headroom_after_cap_mib, 4282 - 1024 - 6144)
        self.assertFalse(plan.fits)
        self.assertTrue(plan.unsafe)
        self.assertEqual(plan.status, "unsafe")
        self.assertEqual(plan.recommended_aggregate_cache_mib, 3258)
        self.assertEqual(plan.recommended_per_replica_cap_mib, 3258 // 6)
        self.assertIsNotNone(plan.warning)
        self.assertIn("6 replica(s) x 1024 MiB = 6144 MiB", plan.warning)
        self.assertIn("not silently overridden", plan.warning)
        # Input env must remain untouched (never silently mutated).
        self.assertEqual(env["B70_HOST_CACHE_MB"], "1024")
        json.dumps(plan.to_dict(), allow_nan=False)

    def test_6x960_varied_headroom_and_worker_overhead(self) -> None:
        env = {"B70_HOST_CACHE_MB": "960"}
        # Low headroom (4,282 MiB): unsafe.
        low = hr.plan_multi_replica_host_cache(
            6, env, mem_available_mib=4282, mem_total_mib=15360, floor_mib=1024,
        )
        self.assertEqual(low.aggregate_cap_mib, 5760)
        self.assertTrue(low.unsafe)
        self.assertFalse(low.fits)

        # Replay headroom (6,901 MiB, 0 extra overhead): fits tightly (117 MiB headroom).
        tight = hr.plan_multi_replica_host_cache(
            6, env, mem_available_mib=6901, mem_total_mib=15360, floor_mib=1024,
        )
        self.assertTrue(tight.fits)
        self.assertFalse(tight.unsafe)
        self.assertEqual(tight.headroom_after_cap_mib, 6901 - 1024 - 5760)
        self.assertIsNone(tight.warning)

        # Same 6,901 MiB with 100 MiB/replica uncommitted worker overhead (600 MiB total): unsafe!
        with_overhead = hr.plan_multi_replica_host_cache(
            6, env, mem_available_mib=6901, mem_total_mib=15360, floor_mib=1024,
            per_replica_worker_overhead_mib=100,
        )
        self.assertFalse(with_overhead.fits)
        self.assertTrue(with_overhead.unsafe)
        self.assertEqual(with_overhead.recommended_aggregate_cache_mib, 6901 - 1024 - 600)
        self.assertEqual(with_overhead.recommended_per_replica_cap_mib, (6901 - 1024 - 600) // 6)

        # Ample headroom (12,000 MiB): cleanly ok.
        ample = hr.plan_multi_replica_host_cache(
            6, env, mem_available_mib=12000, mem_total_mib=32768, floor_mib=1024,
        )
        self.assertTrue(ample.fits)
        self.assertEqual(ample.status, "ok")
        self.assertIsNone(ample.warning)

    def test_1_2_4_6_replicas_unset_defaults_and_override_precedence(self) -> None:
        # <32 GiB host (15,360 MiB): single worker keeps 1024 MiB default; >=2 scales like _multi_replica_default_env.
        expected_unset = {1: 1024, 2: 448, 4: 448, 6: 448}
        for n_rep, exp_per in expected_unset.items():
            with self.subTest(replicas=n_rep):
                p = hr.plan_multi_replica_host_cache(
                    n_rep, {}, mem_available_mib=10000, mem_total_mib=15360, floor_mib=1024,
                )
                self.assertFalse(p.explicit_override)
                self.assertEqual(p.per_replica_cap_mib, exp_per)
                self.assertEqual(p.aggregate_cap_mib, n_rep * exp_per)
                self.assertTrue(p.fits)
                self.assertIsNone(p.warning)

        # Explicit override beats low-RAM default on 2/4/6 replicas.
        for n_rep in (1, 2, 4, 6):
            p = hr.plan_multi_replica_host_cache(
                n_rep, {"B70_HOST_CACHE_MB": "512"}, mem_available_mib=10000, mem_total_mib=15360,
            )
            self.assertTrue(p.explicit_override)
            self.assertEqual(p.per_replica_cap_mib, 512)
            self.assertEqual(p.aggregate_cap_mib, 512 * n_rep)

    def test_explicit_zero_invalid_inputs_and_unknown_mem_available(self) -> None:
        # Explicit 0 / negative via B70_HOST_CACHE_MB<=0 or B70_HOST_CACHE=0/false/off -> disabled cleanly
        # (matching native xe2_host_cache.hpp:parse_host_cache_env() `if (mb <= 0 || !want_enable)`).
        for env in (
            {"B70_HOST_CACHE_MB": "0"},
            {"B70_HOST_CACHE_MB": "-1"},
            {"B70_HOST_CACHE": "0", "B70_HOST_CACHE_MB": "2048"},
            {"B70_HOST_CACHE": "off"},
            {"B70_HOST_CACHE": "false"},
        ):
            with self.subTest(env=env):
                p = hr.plan_multi_replica_host_cache(6, env, mem_available_mib=2048, mem_total_mib=15360)
                self.assertEqual(p.status, "disabled")
                self.assertEqual(p.aggregate_cap_mib, 0)
                self.assertFalse(p.unsafe)
                self.assertIsNone(p.warning)

        # Malformed or 64-bit-overflowing B70_HOST_CACHE_MB values flagged as invalid_config (1024 MiB fallback).
        for bad in ("abc", "1_024", "1024.5", "1024M", "9223372036854775808", "-9223372036854775809"):
            with self.subTest(bad=bad):
                p = hr.plan_multi_replica_host_cache(
                    6, {"B70_HOST_CACHE_MB": bad}, mem_available_mib=4282, mem_total_mib=15360,
                )
                self.assertEqual(p.status, "invalid_config")
                self.assertTrue(p.unsafe)
                self.assertIsNotNone(p.invalid_env_error)
                self.assertEqual(p.per_replica_cap_mib, hr.DEFAULT_HOST_CACHE_MIB)
                self.assertEqual(p.aggregate_cap_mib, 6 * hr.DEFAULT_HOST_CACHE_MIB)

        # Invalid numeric API arguments raise ValueError.
        for bad_kwargs in (
            {"num_replicas": 0},
            {"num_replicas": -2},
            {"num_replicas": True},
            {"floor_mib": -1},
            {"mem_available_mib": -5},
            {"resident_cache_mib": -1},
        ):
            base = dict(num_replicas=2, environ={}, mem_available_mib=4096)
            base.update(bad_kwargs)
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaises(ValueError):
                    hr.plan_multi_replica_host_cache(**base)

        # Unknown MemAvailable: honest None fields; unset stays quiet, explicit multi-replica warns.
        unk_unset = hr.plan_multi_replica_host_cache(6, {}, mem_available_mib=None, mem_total_mib=None)
        self.assertEqual(unk_unset.status, "unknown_headroom")
        self.assertIsNone(unk_unset.usable_mib)
        self.assertIsNone(unk_unset.fits)
        self.assertIsNone(unk_unset.recommended_per_replica_cap_mib)
        self.assertIsNone(unk_unset.warning)

        unk_explicit = hr.plan_multi_replica_host_cache(
            6, {"B70_HOST_CACHE_MB": "1024"}, mem_available_mib=None, mem_total_mib=None,
        )
        self.assertEqual(unk_explicit.status, "unknown_headroom")
        self.assertIsNotNone(unk_explicit.warning)
        self.assertIn("MemAvailable is unknown", unk_explicit.warning)

    def test_resident_cache_not_double_counted_and_swap_alarm(self) -> None:
        # Aggregate cap 4096 MiB, 2000 MiB ALREADY resident (already deducted from MemAvailable=3200).
        # Uncommitted growth is only 2096 MiB <= usable (3200 - 1024 = 2176) -> fits!
        p = hr.plan_multi_replica_host_cache(
            4,
            {"B70_HOST_CACHE_MB": "1024"},
            mem_available_mib=3200,
            floor_mib=1024,
            resident_cache_mib=2000,
        )
        self.assertEqual(p.aggregate_cap_mib, 4096)
        self.assertEqual(p.uncommitted_cache_mib, 2096)
        self.assertTrue(p.fits)
        self.assertFalse(p.unsafe)

        # Swap growth alarm forces fits=False and recommended=0 even when MemAvailable looks large.
        swap_bad = hr.plan_multi_replica_host_cache(
            4,
            {"B70_HOST_CACHE_MB": "1024"},
            mem_available_mib=16384,
            floor_mib=1024,
            swap_used_mib=1600,
            baseline_swap_mib=1000,
            max_swap_growth_mib=256,
        )
        self.assertFalse(swap_bad.swap_ok)
        self.assertFalse(swap_bad.fits)
        self.assertTrue(swap_bad.unsafe)
        self.assertEqual(swap_bad.recommended_aggregate_cache_mib, 0)
        self.assertEqual(swap_bad.recommended_per_replica_cap_mib, 0)

    def test_model_specific_snapshot_bytes_exact_and_unknown_honest(self) -> None:
        # Exact SWA + full-attention F16 and Q8_0 calculations.
        geom = hr.KvSnapshotGeometry(n_full_layers=14, kv_dim=1024, n_swa_layers=34, swa_window=1024)
        b_f16 = hr.estimate_kv_snapshot_bytes(geom, "f16", 8192)
        expected_f16 = (14 * 8192 * 1024 + 34 * 1024 * 1024) * 4
        self.assertEqual(b_f16, expected_f16)

        b_q8 = hr.estimate_kv_snapshot_bytes(geom, "q8_0", 8192)
        elems = 14 * 8192 * 1024 + 34 * 1024 * 1024
        self.assertEqual(b_q8, ((elems + 31) // 32) * 34 * 2)

        # Unknown geometry or unknown KV layout returns None honestly.
        self.assertIsNone(hr.estimate_kv_snapshot_bytes(None, "f16", 8192))
        self.assertIsNone(hr.estimate_kv_snapshot_bytes(geom, "unknown_kv", 8192))
        self.assertIsNone(hr.estimate_kv_snapshot_bytes(geom, "f16", 0))


class HostCacheAdmissionTrackerTests(unittest.TestCase):
    """Parallel save, copy-on-write replacement, lifecycle release, and serve-cold pressure guard."""

    def test_parallel_saves_bound_admission_and_serve_cold_under_pressure(self) -> None:
        mib = 1024 * 1024
        tracker = hr.HostCacheAdmissionTracker(
            per_replica_cap_bytes=1024 * mib,
            aggregate_cap_bytes=6144 * mib,
            floor_mib=1024,
        )
        # MemAvailable=3072 -> usable=2048 MiB -> at most 3 concurrent 600 MiB saves fit (1800 <= 2048 < 2400).
        def _attempt(i: int) -> hr.CacheAdmissionDecision:
            return tracker.try_admit_save(f"r{i}", 600 * mib, mem_available_mib=3072)

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            decisions = list(ex.map(_attempt, range(6)))

        admitted = [d for d in decisions if d.admitted]
        rejected = [d for d in decisions if not d.admitted]
        self.assertEqual(len(admitted), 3)
        self.assertEqual(len(rejected), 3)
        self.assertTrue(all(d.reason == "insufficient_mem_available" for d in rejected))
        snap = tracker.snapshot()
        self.assertEqual(snap["uncommitted_bytes"], 3 * 600 * mib)
        self.assertEqual(snap["resident_bytes"], 0)

        # Commit 2 saves, abort 1 save -> uncommitted drops to 0, resident=1200 MiB.
        tracker.commit_save(admitted[0].reservation_id, 600 * mib)
        tracker.commit_save(admitted[1].reservation_id, 600 * mib)
        tracker.release_save(admitted[2].reservation_id)
        snap2 = tracker.snapshot()
        self.assertEqual(snap2["uncommitted_bytes"], 0)
        self.assertEqual(snap2["resident_bytes"], 1200 * mib)

        # Copy-on-write replacement on admitted[0]'s replica: 700 MiB replacing 600 MiB stays under 1024 MiB cap
        # (post-replica = 700 MiB), while checking transient 700 MiB growth against live MemAvailable.
        rep_id = admitted[0].replica_id
        d_rep = tracker.try_admit_save(
            rep_id, 700 * mib, replace_existing_bytes=600 * mib, copy_on_write=True, mem_available_mib=2048,
        )
        self.assertTrue(d_rep.admitted)
        tracker.commit_save(d_rep.reservation_id, 700 * mib, replaced_bytes=600 * mib)
        self.assertEqual(tracker.snapshot()["resident_by_replica"][rep_id], 700 * mib)

        # Replica lifecycle release clears resident and any pending reservations cleanly.
        d_pend = tracker.try_admit_save(rep_id, 200 * mib, mem_available_mib=4096)
        self.assertTrue(d_pend.admitted)
        tracker.release_replica(rep_id)
        snap3 = tracker.snapshot()
        self.assertNotIn(rep_id, snap3["resident_by_replica"])
        self.assertEqual(snap3["uncommitted_bytes"], 0)
        self.assertEqual(snap3["resident_bytes"], 600 * mib)

        # Unknown MemAvailable or swap alarm fails closed (serve cold rather than OOM).
        self.assertFalse(tracker.try_admit_save("r9", 64 * mib, mem_available_mib=None).admitted)
        d_swap = tracker.try_admit_save(
            "r9", 64 * mib, mem_available_mib=8192,
            swap_used_mib=1024, baseline_swap_mib=0, max_swap_growth_mib=128,
        )
        self.assertFalse(d_swap.admitted)
        self.assertEqual(d_swap.reason, "swap_growth_exceeded")

    def test_wave_ep_commit_overrun_unknown_id_and_victim_overbooking_fail_closed(self) -> None:
        # Auditor #804 contract: cap=100, reserve(1), commit(101) MUST fail closed and release exactly once!
        tracker = hr.HostCacheAdmissionTracker(
            per_replica_cap_bytes=100,
            aggregate_cap_bytes=100,
            floor_mib=0,
        )
        d1 = tracker.try_admit_save("r0", 1, mem_available_mib=4096)
        self.assertTrue(d1.admitted)
        self.assertEqual(tracker.snapshot()["uncommitted_bytes"], 1)
        self.assertFalse(tracker.commit_save(d1.reservation_id, 101))
        snap = tracker.snapshot()
        self.assertEqual(snap["resident_bytes"], 0)
        self.assertEqual(snap["uncommitted_bytes"], 0)
        self.assertEqual(snap["pending_saves"], 0)
        # Releasing or committing the same reservation a second time is a safe no-op (released exactly once).
        self.assertFalse(tracker.release_save(d1.reservation_id))
        self.assertFalse(tracker.commit_save(d1.reservation_id, 1))
        self.assertFalse(tracker.commit_save("nonexistent:999", 1))

        # Tracked named entries + exclusive victim ownership: prevent overbooking the same victim!
        d_seed0 = tracker.try_admit_save("r0", 60, mem_available_mib=4096)
        self.assertTrue(d_seed0.admitted)
        self.assertTrue(tracker.commit_save(d_seed0.reservation_id, 60, entry_id="snap_r0_a"))
        d_seed1 = tracker.try_admit_save("r1", 30, mem_available_mib=4096)
        self.assertTrue(d_seed1.admitted)
        self.assertTrue(tracker.commit_save(d_seed1.reservation_id, 30, entry_id="snap_r1_a"))

        # Victim owned by another replica is rejected.
        d_wrong_owner = tracker.try_admit_save("r0", 40, victim_ids=["snap_r1_a"], mem_available_mib=4096)
        self.assertFalse(d_wrong_owner.admitted)
        self.assertEqual(d_wrong_owner.reason, "victim_owner_mismatch")

        # Unknown or duplicate victim IDs are rejected.
        self.assertEqual(
            tracker.try_admit_save("r0", 40, victim_ids=["missing_snap"], mem_available_mib=4096).reason,
            "unknown_victim",
        )
        self.assertEqual(
            tracker.try_admit_save("r0", 40, victim_ids=["snap_r0_a", "snap_r0_a"], mem_available_mib=4096).reason,
            "invalid_victim_ids",
        )

        # Exclusive lock: first reservation locks snap_r0_a; concurrent reservation targeting snap_r0_a is rejected!
        d_lock = tracker.try_admit_save("r0", 65, victim_ids=["snap_r0_a"], mem_available_mib=4096)
        self.assertTrue(d_lock.admitted)
        self.assertEqual(d_lock.victim_ids, ("snap_r0_a",))
        self.assertEqual(d_lock.reserved_replaced_bytes, 60)
        self.assertEqual(tracker.snapshot()["locked_victims"], {"snap_r0_a": d_lock.reservation_id})

        d_double = tracker.try_admit_save("r0", 50, victim_ids=["snap_r0_a"], mem_available_mib=4096)
        self.assertFalse(d_double.admitted)
        self.assertEqual(d_double.reason, "victim_already_reserved")

        # Mismatched commit (wrong victim_ids or actual > reserved) fails closed and releases lock exactly once!
        self.assertFalse(tracker.commit_save(d_lock.reservation_id, 65, victim_ids=["snap_r1_a"]))
        self.assertEqual(tracker.snapshot()["locked_victims"], {})
        self.assertEqual(tracker.snapshot()["resident_by_replica"]["r0"], 60)
        self.assertFalse(tracker.release_save(d_lock.reservation_id))

        # After mismatch released the lock, a clean replacement commits and evicts snap_r0_a cleanly.
        d_clean = tracker.try_admit_save("r0", 65, victim_ids=["snap_r0_a"], mem_available_mib=4096)
        self.assertTrue(d_clean.admitted)
        self.assertTrue(tracker.commit_save(d_clean.reservation_id, 65, entry_id="snap_r0_b"))
        self.assertEqual(tracker.snapshot()["resident_by_replica"]["r0"], 65)
        self.assertEqual(tracker.snapshot()["locked_victims"], {})

        # Anonymous replace_existing_bytes cannot overbook the same resident bytes across concurrent saves!
        t_anon = hr.HostCacheAdmissionTracker(per_replica_cap_bytes=100, aggregate_cap_bytes=100, floor_mib=0)
        ds = t_anon.try_admit_save("r0", 80, mem_available_mib=4096)
        self.assertTrue(t_anon.commit_save(ds.reservation_id, 80))
        a1 = t_anon.try_admit_save("r0", 80, replace_existing_bytes=80, mem_available_mib=4096)
        self.assertTrue(a1.admitted)
        self.assertEqual(a1.reserved_replaced_bytes, 80)
        # Second concurrent anonymous replacement sees 0 remaining replaceable bytes -> post=160 > cap 100 -> rejected!
        a2 = t_anon.try_admit_save("r0", 80, replace_existing_bytes=80, mem_available_mib=4096)
        self.assertFalse(a2.admitted)
        self.assertEqual(a2.reason, "exceeds_per_replica_cap")
        # Releasing a1 frees its anonymous reservation exactly once.
        self.assertTrue(t_anon.release_save(a1.reservation_id))
        self.assertFalse(t_anon.release_save(a1.reservation_id))

    def test_wave_et_disjoint_named_and_anonymous_pools_prevent_double_booking_and_stale_entries(self) -> None:
        # Auditor #804 comment #5 counterexample:
        # Seed named A=80 in cap=100; anonymous replace_existing_bytes=80 MUST NOT consume unlocked named entry A!
        t = hr.HostCacheAdmissionTracker(per_replica_cap_bytes=100, aggregate_cap_bytes=100, floor_mib=0)
        d_a = t.try_admit_save("r0", 80, mem_available_mib=4096)
        self.assertTrue(d_a.admitted)
        self.assertTrue(t.commit_save(d_a.reservation_id, 80, entry_id="A"))
        snap = t.snapshot()
        self.assertEqual(snap["resident_bytes"], 80)
        self.assertEqual(snap["named_resident_bytes"], 80)
        self.assertEqual(snap["anonymous_resident_bytes"], 0)

        # Anonymous replacement of 80 bytes sees 0 anonymous bytes -> effective_replaced=0 -> post=160 > 100 -> rejected!
        d_anon_bad = t.try_admit_save("r0", 80, replace_existing_bytes=80, mem_available_mib=4096)
        self.assertFalse(d_anon_bad.admitted)
        self.assertEqual(d_anon_bad.reason, "exceeds_per_replica_cap")
        self.assertEqual(d_anon_bad.reserved_replaced_bytes, 0)

        # Even when new_bytes fits without replacement (new=20 -> 80+20=100), anonymous commit CANNOT subtract A's bytes!
        d_anon_fit = t.try_admit_save("r0", 20, replace_existing_bytes=80, mem_available_mib=4096)
        self.assertTrue(d_anon_fit.admitted)
        self.assertEqual(d_anon_fit.reserved_replaced_bytes, 0)
        self.assertFalse(t.commit_save(d_anon_fit.reservation_id, 20, replaced_bytes=80))
        self.assertEqual(t.snapshot()["resident_bytes"], 80)
        self.assertEqual(t.snapshot()["named_resident_bytes"], 80)
        self.assertEqual(t.snapshot()["tracked_entries"], 1)

        # Mixing victim_ids and non-zero replace_existing_bytes is rejected cleanly.
        d_mixed = t.try_admit_save("r0", 50, replace_existing_bytes=20, victim_ids=["A"], mem_available_mib=4096)
        self.assertFalse(d_mixed.admitted)
        self.assertEqual(d_mixed.reason, "mixed_victim_and_anonymous_replace")

        # Valid disjoint pools on the same replica: named A=60 + anonymous 30 = 90 resident in cap=100.
        t2 = hr.HostCacheAdmissionTracker(per_replica_cap_bytes=100, aggregate_cap_bytes=100, floor_mib=0)
        s_named = t2.try_admit_save("r0", 60, mem_available_mib=4096)
        self.assertTrue(t2.commit_save(s_named.reservation_id, 60, entry_id="A"))
        s_anon = t2.try_admit_save("r0", 30, mem_available_mib=4096)
        self.assertTrue(t2.commit_save(s_anon.reservation_id, 30))
        snap2 = t2.snapshot()
        self.assertEqual(snap2["resident_bytes"], 90)
        self.assertEqual(snap2["named_resident_bytes"], 60)
        self.assertEqual(snap2["anonymous_resident_bytes"], 30)

        # Concurrent disjoint reservations: anonymous replaces <=30 AND named replaces A(60) simultaneously!
        r_anon = t2.try_admit_save("r0", 35, replace_existing_bytes=50, mem_available_mib=4096)
        self.assertTrue(r_anon.admitted)
        # Capped strictly to anonymous pool (30), never dipping into named A(60)!
        self.assertEqual(r_anon.reserved_replaced_bytes, 30)
        r_named = t2.try_admit_save("r0", 65, victim_ids=["A"], mem_available_mib=4096)
        self.assertTrue(r_named.admitted)
        self.assertEqual(r_named.reserved_replaced_bytes, 60)

        # Both commit cleanly: total = 90 - 30 + 35 - 60 + 65 = 100 <= cap=100, named=65 (B), anon=35, A evicted!
        self.assertTrue(t2.commit_save(r_anon.reservation_id, 35, replaced_bytes=30))
        self.assertTrue(t2.commit_save(r_named.reservation_id, 65, entry_id="B"))
        snap3 = t2.snapshot()
        self.assertEqual(snap3["resident_bytes"], 100)
        self.assertEqual(snap3["named_resident_bytes"], 65)
        self.assertEqual(snap3["anonymous_resident_bytes"], 35)
        self.assertEqual(snap3["tracked_entries"], 1)
        self.assertEqual(snap3["locked_victims"], {})
        # A is truly gone (no stale metadata).
        self.assertEqual(
            t2.try_admit_save("r0", 10, victim_ids=["A"], mem_available_mib=4096).reason,
            "unknown_victim",
        )


class ServerAndCliWiringTests(unittest.TestCase):
    """Verify universal_server.py, cli/planner.py, and cli/daemon.py expose aggregate budget & warnings."""

    def test_universal_server_spawn_replicas_warns_preserves_override_and_exposes_health(self) -> None:
        captured_envs: list[dict[str, str]] = []

        class _FakeEngine:
            def __init__(self, *args, **kwargs):
                self.arch = "muse-glimmer"
                self.slots = 1
                self.capabilities = {"host_cache": "1"}
                self.ready = True
                self.broken = False
                self.proc = None
                self.observed_kv_layout = "f16"
                self.observed_kv_scale = None
                env_ov = kwargs.get("env_override") or {}
                extra = kwargs.get("extra_env") or {}
                merged = {**extra, **env_ov}
                captured_envs.append(merged)

            def close(self):
                pass

        stderr_buf = io.StringIO()
        with (
            mock.patch.object(us, "EngineWorker", _FakeEngine),
            mock.patch.object(us, "_read_mem_available_mib", return_value=4282),
            mock.patch.object(us, "_read_mem_total_mib", return_value=15360),
            mock.patch.object(us, "_replica_load_workers", return_value=1),
            contextlib.redirect_stderr(stderr_buf),
        ):
            pool = us._spawn_replicas(
                engine_bin="b70_engine",
                on_card=None,
                card_groups=["0", "1", "2", "3", "4", "5"],
                gguf="muse.gguf",
                ctx=32768,
                kv="f16",
                mtp=0,
                slots=1,
                ple="",
                mtp_adaptive=False,
                mtp_tau=None,
                mtp_tau_cum=None,
                env_override={"B70_HOST_CACHE_MB": "1024"},
            )

        # Explicit cap preserved verbatim on all 6 replicas (not silently reduced).
        self.assertEqual(len(captured_envs), 6)
        self.assertTrue(all(e.get("B70_HOST_CACHE_MB") == "1024" for e in captured_envs))
        # Clear warning emitted to stderr.
        err_text = stderr_buf.getvalue()
        self.assertIn("WARNING:", err_text)
        self.assertIn("6 replica(s) x 1024 MiB = 6144 MiB", err_text)
        # /health summary exposes structured host_cache_budget.
        hs = pool.health_summary()
        self.assertIn("host_cache_budget", hs)
        hcb = hs["host_cache_budget"]
        self.assertEqual(hcb["num_replicas"], 6)
        self.assertEqual(hcb["per_replica_cap_mib"], 1024)
        self.assertEqual(hcb["aggregate_cap_mib"], 6144)
        self.assertTrue(hcb["unsafe"])
        self.assertEqual(hcb["recommended_per_replica_cap_mib"], 543)

    def test_cli_planner_and_daemon_override_surface_aggregate_budget_and_warning(self) -> None:
        plan = b70_planner.LaunchPlan(
            model_id="muse-glimmer-1.5-30b",
            model_path="muse.gguf",
            backend="b70-universal",
            tier=1,
            effective_quality="balanced",
            requested_quality="balanced",
            fidelity_badge="BALANCED",
            quality_warning=None,
            profile="concurrent",
            cards=[0, 1, 2, 3, 4, 5],
            topology_label="6xB70 DP replicas",
            ctx=32768,
            concurrency=6,
            host="127.0.0.1",
            port=8001,
            command=["python3", "universal_server.py", "--kv", "f16", "--replicas", "6", "--replica-cards", "0;1;2;3;4;5"],
            env={},
            cwd=".",
        )
        # Simulate 15 GiB host with ~4,282 MiB available (4.18164 GiB) + explicit dashboard host_cache_mb=1024.
        with mock.patch.object(b70_planner, "read_mem_gib", return_value=(15.0, 4282.0 / 1024.0)):
            b70_daemon._configure_dashboard_launch(plan, {"host_cache_mb": 1024}, "muse-glimmer")

        self.assertEqual(plan.env["B70_HOST_CACHE_MB"], "1024")
        self.assertIsNotNone(plan.host_cache_budget)
        self.assertEqual(plan.host_cache_budget["aggregate_cap_mib"], 6144)
        self.assertTrue(plan.host_cache_budget["unsafe"])
        self.assertIsNotNone(plan.quality_warning)
        self.assertIn("6 replica(s) x 1024 MiB = 6144 MiB", plan.quality_warning)

        # Explicit 0 override clears risk on a fresh plan.
        plan0 = b70_planner.LaunchPlan(**{**plan.__dict__, "env": {}, "quality_warning": None, "host_cache_budget": None})
        with mock.patch.object(b70_planner, "read_mem_gib", return_value=(15.0, 4282.0 / 1024.0)):
            b70_daemon._configure_dashboard_launch(plan0, {"host_cache_mb": 0}, "muse-glimmer")
        self.assertEqual(plan0.env["B70_HOST_CACHE_MB"], "0")
        self.assertEqual(plan0.host_cache_budget["status"], "disabled")
        self.assertIsNone(plan0.quality_warning)

    def test_wave_em_prefill_stall_timeout_scaling_and_daemon_parity(self) -> None:
        # Standard contexts (<= 128K) keep 300s default so real hangs fail promptly.
        for ctx in (8192, 32768, 65536, 131072):
            self.assertEqual(us.default_prefill_stall_timeout(ctx), 300.0)
        # Ultra-long contexts scale cleanly: 256K -> 600s, >=512K (512K/1M/2M) -> 1200s.
        self.assertEqual(us.default_prefill_stall_timeout(262144), 600.0)
        self.assertEqual(us.default_prefill_stall_timeout(393216), 600.0)
        for ctx in (524288, 1048576, 2097152):
            self.assertEqual(us.default_prefill_stall_timeout(ctx), 1200.0)
        # Tight explicit stall_timeout (<300s, e.g. unit tests) is preserved verbatim.
        self.assertEqual(us.default_prefill_stall_timeout(1048576, 0.15), 0.15)
        self.assertIsNone(us.default_prefill_stall_timeout(1048576, None))

        # EngineWorker._effective_prefill_stall_timeout uses context scaling when unset, explicit when set.
        worker = object.__new__(us.EngineWorker)
        worker.ctx = 1048576
        worker._stall_timeout = 300.0
        worker._prefill_stall_timeout = None
        self.assertEqual(worker._effective_prefill_stall_timeout(), 1200.0)
        worker._prefill_stall_timeout = 1800.0
        self.assertEqual(worker._effective_prefill_stall_timeout(), 1800.0)
        worker.ctx = 65536
        worker._prefill_stall_timeout = None
        self.assertEqual(worker._effective_prefill_stall_timeout(), 300.0)

        # b70d upstream read timeout stays 600s for <512K, >=1260s for >=512K, and honors explicit env override + 60s.
        base_plan = b70_planner.LaunchPlan(
            model_id="deepseek-v4.1-flash", model_path="dsv41.gguf", backend="b70-universal",
            tier=1, effective_quality="balanced", requested_quality="balanced", fidelity_badge="BALANCED",
            quality_warning=None, profile="single", cards=[0, 1, 2, 3, 4, 5], topology_label="6xB70 EP=6",
            ctx=131072, concurrency=1, host="127.0.0.1", port=8001, command=["python3", "universal_server.py"],
            env={}, cwd=".",
        )
        self.assertEqual(b70_daemon._upstream_read_timeout(base_plan, environ={}), 600.0)
        plan_1m = b70_planner.LaunchPlan(**{**base_plan.__dict__, "ctx": 1048576, "env": {}})
        self.assertGreaterEqual(b70_daemon._upstream_read_timeout(plan_1m, environ={}), 1260.0)
        plan_override = b70_planner.LaunchPlan(**{**base_plan.__dict__, "ctx": 1048576, "env": {"B70_PREFILL_STALL_TIMEOUT": "1800"}})
        self.assertEqual(b70_daemon._upstream_read_timeout(plan_override, environ={}), 1860.0)
        self.assertEqual(
            b70_daemon._upstream_read_timeout(base_plan, environ={"B70_PREFILL_STALL_TIMEOUT": "900"}),
            960.0,
        )

    def test_wave_ep_deepseek41_1m_fp4_advisory_only_and_lower_bound_geometry(self) -> None:
        # Compressed-row lower-bound estimates (including explicit dynamic mirror_ranks geometry).
        self.assertEqual(hr.estimate_deepseek41_kv_snapshot_bytes("fp4", 503808, ep_ranks=6), 503808 * 1602)
        self.assertEqual(hr.estimate_deepseek41_kv_snapshot_bytes("fp4", 998945, ep_ranks=6), 998945 * 1602)
        self.assertEqual(hr.estimate_deepseek41_kv_snapshot_bytes("fp4", 1048576, ep_ranks=6), 1048576 * 1602)
        self.assertEqual(hr.estimate_deepseek41_kv_snapshot_bytes("f16", 1048576, ep_ranks=6), 1048576 * 5760)
        self.assertEqual(hr.estimate_deepseek41_kv_snapshot_bytes("fp4", 1048576, ep_ranks=4), 1048576 * 890)
        # Dynamic mirror_ranks override reflects placement mirror mask rather than EP count alone.
        self.assertEqual(hr.estimate_deepseek41_kv_snapshot_bytes("fp4", 1000, ep_ranks=6, mirror_ranks=0), 1000 * 890)
        self.assertEqual(hr.estimate_deepseek41_kv_snapshot_bytes("fp4", 1000, ep_ranks=6, mirror_ranks=1), 1000 * 1246)
        self.assertEqual(hr.estimate_deepseek41_kv_snapshot_bytes("fp4", 1000, ep_ranks=6, mirror_ranks=3), 1000 * 1958)
        self.assertIsNone(hr.estimate_deepseek41_kv_snapshot_bytes("fp4", 1000, ep_ranks=6, mirror_ranks=-1))
        self.assertIsNone(hr.estimate_deepseek41_kv_snapshot_bytes("fp4", 1000, ep_ranks=6, mirror_ranks=True))
        self.assertIsNone(hr.estimate_deepseek41_kv_snapshot_bytes("q8_0", 1048576, ep_ranks=6))
        self.assertIsNone(hr.estimate_deepseek41_kv_snapshot_bytes("fp4", 0, ep_ranks=6))

        # Advisory-only even when pre-launch MemAvailable looks ample (5,941 MiB or 3,072 MiB before worker startup):
        # MUST NOT silently auto-raise B70_HOST_CACHE_MB=2048!
        for avail in (5941, 3072, 2500, None):
            with self.subTest(mem_available_mib=avail):
                plan, auto_env = hr.plan_deepseek41_host_cache_sizing(
                    {}, ctx_tokens=1048576, kv="fp4", ep_ranks=6, mem_available_mib=avail, mem_total_mib=15360,
                )
                self.assertEqual(auto_env, {}, "1M FP4 sizing must remain strictly advisory-only")
                self.assertEqual(plan.per_replica_cap_mib, 1024)
                self.assertEqual(plan.aggregate_cap_mib, 1024)
                self.assertEqual(plan.estimated_snapshot_bytes_per_replica, 1048576 * 1602)
                self.assertEqual(plan.estimated_snapshot_basis, "compressed_row_lower_bound")
                self.assertTrue(plan.estimated_snapshot_is_lower_bound)
                self.assertIsNotNone(plan.warning)
                self.assertIn("compressed-row lower bound", plan.warning)
                self.assertIn("B70_HOST_CACHE_MB=2048", plan.warning)
                self.assertIn("oversize-skip", plan.warning)
                d = plan.to_dict()
                self.assertEqual(d["estimated_snapshot_basis"], "compressed_row_lower_bound")
                self.assertTrue(d["estimated_snapshot_is_lower_bound"])

        # Worker prewarm/startup overhead consumption reduces usable headroom cleanly.
        plan_prewarm, auto_prewarm = hr.plan_deepseek41_host_cache_sizing(
            {"B70_HOST_CACHE_MB": "2048"},
            ctx_tokens=1048576,
            kv="fp4",
            ep_ranks=6,
            mem_available_mib=5941,
            mem_total_mib=15360,
            per_replica_worker_overhead_mib=3625,
        )
        self.assertEqual(auto_prewarm, {})
        self.assertFalse(plan_prewarm.fits)
        self.assertTrue(plan_prewarm.unsafe)
        self.assertEqual(plan_prewarm.usable_mib, 5941 - 1024)
        self.assertEqual(plan_prewarm.recommended_aggregate_cache_mib, 5941 - 1024 - 3625)
        self.assertEqual(plan_prewarm.headroom_after_cap_mib, 5941 - 1024 - 3625 - 2048)

        # Invalid B70_HOST_CACHE_MB override stays invalid_config and never auto-raises.
        plan_bad, auto_bad = hr.plan_deepseek41_host_cache_sizing(
            {"B70_HOST_CACHE_MB": "bad_val"}, ctx_tokens=1048576, kv="fp4", ep_ranks=6, mem_available_mib=8192,
        )
        self.assertEqual(auto_bad, {})
        self.assertEqual(plan_bad.status, "invalid_config")
        self.assertTrue(plan_bad.unsafe)
        self.assertIsNotNone(plan_bad.invalid_env_error)

        # Explicit user override (0) is preserved verbatim with no advisory warning.
        plan_zero, auto_zero = hr.plan_deepseek41_host_cache_sizing(
            {"B70_HOST_CACHE_MB": "0"}, ctx_tokens=1048576, kv="fp4", ep_ranks=6, mem_available_mib=8192,
        )
        self.assertEqual(auto_zero, {})
        self.assertEqual(plan_zero.status, "disabled")
        self.assertIsNone(plan_zero.warning)

        # End-to-end _spawn_replicas keeps B70_HOST_CACHE_MB unset (advisory-only) and logs warning to stderr.
        captured_envs: list[dict[str, str]] = []
        stderr_buf = io.StringIO()

        class _FakeDsv41Engine:
            def __init__(self, *args, **kwargs):
                self.arch = "deepseek41"
                self.slots = 1
                self.capabilities = {"host_cache": "1"}
                self.ready = True
                self.broken = False
                self.proc = None
                self.observed_kv_layout = "fp4"
                self.observed_kv_scale = None
                captured_envs.append({**(kwargs.get("extra_env") or {}), **(kwargs.get("env_override") or {})})

            def close(self):
                pass

        with (
            mock.patch.object(us, "EngineWorker", _FakeDsv41Engine),
            mock.patch.object(us, "_read_mem_available_mib", return_value=5941),
            mock.patch.object(us, "_read_mem_total_mib", return_value=15360),
            mock.patch.dict(us.os.environ, {}, clear=False),
            contextlib.redirect_stderr(stderr_buf),
        ):
            us.os.environ.pop("B70_HOST_CACHE_MB", None)
            us.os.environ.pop("B70_HOST_CACHE", None)
            pool = us._spawn_replicas(
                engine_bin="b70_engine",
                on_card=None,
                card_groups=["0,1,2,3,4,5"],
                gguf="dsv41.gguf",
                ctx=1048576,
                kv="fp4",
                mtp=0,
                slots=1,
                ple="",
                mtp_adaptive=False,
                mtp_tau=None,
                mtp_tau_cum=None,
                expected_arch="deepseek41",
            )
        self.assertNotIn("B70_HOST_CACHE_MB", captured_envs[0])
        hcb = pool.health_summary()["host_cache_budget"]
        self.assertEqual(hcb["per_replica_cap_mib"], 1024)
        self.assertEqual(hcb["estimated_snapshot_basis"], "compressed_row_lower_bound")
        self.assertTrue(hcb["estimated_snapshot_is_lower_bound"])
        self.assertIn("WARNING: Advisory:", stderr_buf.getvalue())
        self.assertIn("B70_HOST_CACHE_MB=2048", stderr_buf.getvalue())

    def test_wave_eq_health_explicit_override_distinction_and_prefill_stall_timeout_loopback(self) -> None:
        from http.server import ThreadingHTTPServer
        import threading
        import urllib.request

        # 1) Planner/default-injected B70_HOST_CACHE_MB with B70_HOST_CACHE_SOURCE=planner_auto -> explicit_override=False.
        for src in ("planner_auto", "default_auto", "auto"):
            with self.subTest(source=src):
                p_auto = hr.plan_multi_replica_host_cache(
                    6,
                    {"B70_HOST_CACHE_MB": "448", "B70_HOST_CACHE_SOURCE": src},
                    mem_available_mib=6000,
                    mem_total_mib=15360,
                )
                self.assertEqual(p_auto.per_replica_cap_mib, 448)
                self.assertFalse(p_auto.explicit_override)
                self.assertEqual(p_auto.status, "ok")

        # User-explicit B70_HOST_CACHE_MB (no source marker, or source=user) -> explicit_override=True.
        for env in ({"B70_HOST_CACHE_MB": "448"}, {"B70_HOST_CACHE_MB": "448", "B70_HOST_CACHE_SOURCE": "user"}):
            p_user = hr.plan_multi_replica_host_cache(6, env, mem_available_mib=6000, mem_total_mib=15360)
            self.assertEqual(p_user.per_replica_cap_mib, 448)
            self.assertTrue(p_user.explicit_override)

        # Dashboard explicit override clears any planner_auto source marker so explicit_override=True.
        dash_plan = b70_planner.LaunchPlan(
            model_id="muse-glimmer-1.5-30b", model_path="muse.gguf", backend="b70-universal",
            tier=1, effective_quality="balanced", requested_quality="balanced", fidelity_badge="BALANCED",
            quality_warning=None, profile="concurrent", cards=[0, 1, 2, 3, 4, 5],
            topology_label="6xB70 DP replicas", ctx=32768, concurrency=6,
            host="127.0.0.1", port=8001,
            command=["python3", "universal_server.py", "--kv", "f16", "--replicas", "6", "--replica-cards", "0;1;2;3;4;5"],
            env={"B70_HOST_CACHE_MB": "448", "B70_HOST_CACHE_SOURCE": "planner_auto"},
            cwd=".",
        )
        with mock.patch.object(b70_planner, "read_mem_gib", return_value=(15.0, 6.0)):
            b70_daemon._configure_dashboard_launch(dash_plan, {"host_cache_mb": 512}, "muse-glimmer")
        self.assertEqual(dash_plan.env.get("B70_HOST_CACHE_SOURCE"), "user_explicit")
        self.assertTrue(dash_plan.host_cache_budget["explicit_override"])

        # 2) _spawn_replicas with UNSET B70_HOST_CACHE_MB on 6x <32 GiB host reports explicit_override=False in /health!
        class _FakeAutoEngine:
            def __init__(self, *args, **kwargs):
                self.arch = "muse-glimmer"
                self.mode = "lossless"
                self.kv = "f16"
                self.requested_kv = "f16"
                self.ctx = int(args[5]) if len(args) > 5 else 8192
                self.tp = 1
                self.p2p = None
                self.mtp = 0
                self.mtp_adaptive = False
                self.mtp_tau = None
                self.mtp_tau_cum = None
                self.spec_kind = "none"
                self.dflash_spec = 0
                self.draft = ""
                self.vision = ""
                self.audio = ""
                self.tts = ""
                self.token2wav = ""
                self.observed_spec_kind = "none"
                self.observed_spec_depth = 0
                self.slots = 1
                self.capabilities = {"host_cache": "1"}
                self.ready = True
                self.broken = False
                self.proc = None
                self.observed_kv_layout = "f16"
                self.observed_kv_scale = None
                self._stall_timeout = kwargs.get("stall_timeout", us._DEFAULT_STALL_TIMEOUT)
                self._prefill_stall_timeout = kwargs.get("prefill_stall_timeout", None)

            def _effective_prefill_stall_timeout(self):
                if self._prefill_stall_timeout is not None:
                    return self._prefill_stall_timeout
                return us.default_prefill_stall_timeout(self.ctx, self._stall_timeout)

            def close(self):
                pass

        with (
            mock.patch.object(us, "EngineWorker", _FakeAutoEngine),
            mock.patch.object(us, "_read_mem_available_mib", return_value=5500),
            mock.patch.object(us, "_read_mem_total_mib", return_value=15360),
            mock.patch.object(us, "_replica_load_workers", return_value=1),
            mock.patch.dict(us.os.environ, {}, clear=False),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            us.os.environ.pop("B70_HOST_CACHE_MB", None)
            us.os.environ.pop("B70_HOST_CACHE", None)
            us.os.environ.pop("B70_HOST_CACHE_SOURCE", None)
            pool_auto = us._spawn_replicas(
                engine_bin="b70_engine", on_card=None, card_groups=["0", "1", "2", "3", "4", "5"],
                gguf="muse.gguf", ctx=8192, kv="f16", mtp=0, slots=1, ple="",
                mtp_adaptive=False, mtp_tau=None, mtp_tau_cum=None,
            )
        hs_auto = pool_auto.health_summary()
        self.assertEqual(hs_auto["host_cache_budget"]["per_replica_cap_mib"], 448)
        self.assertFalse(hs_auto["host_cache_budget"]["explicit_override"])
        self.assertEqual(hs_auto["prefill_stall_timeout_s"], 300.0)

        # 3) Real loopback HTTP GET /health exposes top-level prefill_stall_timeout_s for 8K, 256K, 1M & explicit override!
        for ctx_val, override_val, expected_timeout in (
            (8192, None, 300.0),
            (262144, None, 600.0),
            (1048576, None, 1200.0),
            (1048576, 1800.0, 1800.0),
        ):
            with self.subTest(ctx=ctx_val, override=override_val):
                eng = _FakeAutoEngine(
                    "b70_engine", None, 0, "0", "m.gguf", ctx_val, "f16",
                    prefill_stall_timeout=override_val,
                )
                pool = us.ReplicaPool([us.ReplicaWorker(index=0, card_spec="0", engine=eng, scheduler=None)])
                pool.host_cache_budget = hr.plan_multi_replica_host_cache(
                    1, {"B70_HOST_CACHE_MB": "1024", "B70_HOST_CACHE_SOURCE": "planner_auto"},
                    mem_available_mib=8192, mem_total_mib=15360,
                )
                handler_cls = us.make_http_handler(
                    pool, tok=None, tok_mode="native", model_name="test-model",
                    card_groups=["0"], default_card=0,
                )
                srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(body["prefill_stall_timeout_s"], expected_timeout)
                    self.assertFalse(body["host_cache_budget"]["explicit_override"])
                finally:
                    srv.shutdown()
                    srv.server_close()
                    th.join(timeout=2)

    def test_wave_er_startup_plan_scope_cap_source_and_live_mem_available_separation(self) -> None:
        from http.server import ThreadingHTTPServer
        import re
        import threading
        import urllib.request

        iso_utc_re = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

        # 1) cap_source classification: default vs planner_auto vs user_explicit (incl. disabled & invalid).
        p_default = hr.plan_multi_replica_host_cache(6, {}, mem_available_mib=6000, mem_total_mib=15360)
        self.assertEqual(p_default.budget_scope, "startup_plan")
        self.assertRegex(p_default.evaluated_at_utc, iso_utc_re)
        self.assertEqual(p_default.cap_source, "default")
        self.assertFalse(p_default.explicit_override)

        p_auto = hr.plan_multi_replica_host_cache(
            6, {"B70_HOST_CACHE_MB": "448", "B70_HOST_CACHE_SOURCE": "planner_auto"},
            mem_available_mib=6000, mem_total_mib=15360,
        )
        self.assertEqual(p_auto.budget_scope, "startup_plan")
        self.assertRegex(p_auto.evaluated_at_utc, iso_utc_re)
        self.assertEqual(p_auto.cap_source, "planner_auto")
        self.assertFalse(p_auto.explicit_override)

        for user_env in (
            {"B70_HOST_CACHE_MB": "1024"},
            {"B70_HOST_CACHE_MB": "0"},
            {"B70_HOST_CACHE": "0"},
            {"B70_HOST_CACHE_MB": "bad"},
        ):
            with self.subTest(user_env=user_env):
                p_user = hr.plan_multi_replica_host_cache(6, user_env, mem_available_mib=6000, mem_total_mib=15360)
                self.assertEqual(p_user.budget_scope, "startup_plan")
                self.assertRegex(p_user.evaluated_at_utc, iso_utc_re)
                self.assertEqual(p_user.cap_source, "user_explicit")
                self.assertTrue(p_user.explicit_override)

        # DeepSeek-V4.1 1M advisory plan preserves startup_plan scope, timestamp, and cap_source='default'.
        p_dsv, _ = hr.plan_deepseek41_host_cache_sizing(
            {}, ctx_tokens=1048576, kv="fp4", ep_ranks=6, mem_available_mib=5941, mem_total_mib=15360,
        )
        d_dsv = p_dsv.to_dict()
        self.assertEqual(d_dsv["budget_scope"], "startup_plan")
        self.assertRegex(d_dsv["evaluated_at_utc"], iso_utc_re)
        self.assertEqual(d_dsv["cap_source"], "default")

        # 2) Loopback HTTP GET /health preserves startup_plan mem_available_mib while refreshing live_mem_available_mib.
        class _FakeHealthEngine:
            arch = "deepseek41"
            mode = "balanced"
            kv = "fp4"
            requested_kv = "fp4"
            ctx = 1048576
            tp = 1
            p2p = None
            ep_p2p = "auto"
            mtp = 0
            mtp_adaptive = False
            mtp_tau = None
            mtp_tau_cum = None
            spec_kind = "none"
            dflash_spec = 0
            draft = ""
            vision = ""
            audio = ""
            tts = ""
            token2wav = ""
            observed_spec_kind = "none"
            observed_spec_depth = 0
            slots = 1
            capabilities = {"host_cache": "1"}
            ready = True
            broken = False
            proc = None
            observed_kv_layout = "fp4"
            observed_kv_scale = None
            _stall_timeout = 300.0
            _prefill_stall_timeout = None

            def _effective_prefill_stall_timeout(self):
                return us.default_prefill_stall_timeout(self.ctx, self._stall_timeout)

        pool = us.ReplicaPool([us.ReplicaWorker(index=0, card_spec="0,1,2,3,4,5", engine=_FakeHealthEngine(), scheduler=None)])
        pool.host_cache_budget = p_dsv
        handler_cls = us.make_http_handler(
            pool, tok=None, tok_mode="native", model_name="dsv41",
            card_groups=["0,1,2,3,4,5"], default_card=0,
        )
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            for live_sample in (2385, 1202, None):
                with mock.patch.object(us, "_read_mem_available_mib", return_value=live_sample):
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["live_mem_available_mib"], live_sample)
                hcb = body["host_cache_budget"]
                self.assertEqual(hcb["budget_scope"], "startup_plan")
                self.assertEqual(hcb["evaluated_at_utc"], p_dsv.evaluated_at_utc)
                self.assertEqual(hcb["cap_source"], "default")
                self.assertEqual(hcb["mem_available_mib"], 5941)
                self.assertEqual(hcb["live_mem_available_mib"], live_sample)
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2)

    def test_wave_ev_dashboard_explicit_override_beats_inherited_planner_auto_source(self) -> None:
        # Auditor #804 comment #6: when outer os.environ carries B70_HOST_CACHE_SOURCE=planner_auto,
        # dashboard explicit host_cache_mb override MUST set B70_HOST_CACHE_SOURCE=user_explicit
        # (not pop it) so planner.py's os.environ overlay never revives planner_auto!
        self.assertEqual(
            hr.detect_host_cache_cap_source({"B70_HOST_CACHE_MB": "512", "B70_HOST_CACHE_SOURCE": "user_explicit"}),
            "user_explicit",
        )
        self.assertEqual(
            hr.parse_host_cache_env_mib({"B70_HOST_CACHE_MB": "512", "B70_HOST_CACHE_SOURCE": "user_explicit"}),
            (512, True, None),
        )
        cli_root = str(_REPO_ROOT / "cli")
        if cli_root not in sys.path:
            sys.path.insert(0, cli_root)
        import os
        from types import SimpleNamespace
        from b70_cli import daemon as b70_daemon
        from b70_cli import planner as b70_planner

        plan = SimpleNamespace(
            backend="b70-universal",
            effective_quality="balanced",
            command=["python3", "universal_server.py", "--replicas", "2", "--kv", "f16"],
            env={"B70_HOST_CACHE_MB": "448", "B70_HOST_CACHE_SOURCE": "planner_auto"},
            ctx=8192,
            cards=[0, 1],
            host_cache_budget=None,
            quality_warning=None,
        )
        inherited = {"B70_HOST_CACHE_MB": "448", "B70_HOST_CACHE_SOURCE": "planner_auto"}
        with mock.patch.dict(os.environ, inherited, clear=False), \
                mock.patch.object(b70_planner, "read_mem_gib", return_value=(16.0, 6.0)):
            b70_daemon._configure_dashboard_launch(plan, {"host_cache_mb": 512}, "muse-glimmer")

        self.assertEqual(plan.env["B70_HOST_CACHE_MB"], "512")
        self.assertEqual(plan.env["B70_HOST_CACHE_SOURCE"], "user_explicit")
        self.assertIsNotNone(plan.host_cache_budget)
        self.assertEqual(plan.host_cache_budget["cap_source"], "user_explicit")
        self.assertTrue(plan.host_cache_budget["explicit_override"])
        self.assertEqual(plan.host_cache_budget["per_replica_cap_mib"], 512)
        self.assertEqual(plan.host_cache_budget["aggregate_cap_mib"], 1024)

    def test_wave_ew_auto_cap_clamps_to_prelaunch_headroom_while_preserving_explicit_overrides(self) -> None:
        # Auditor #804 comment #7 exact TurinD8 6eacd73122 fixture:
        # 6 replicas, <32 GiB host (legacy default 448), B70_HOST_CACHE_MB unset, startup MemAvailable=3543 MiB.
        # usable = 3543 - 1024 = 2519 MiB -> floor(2519 / 6) = 419 MiB/rep -> agg = 2514 MiB, headroom = +5 >= 0.
        self.assertEqual(
            hr.default_multi_replica_host_cache_mib(6, 15360, mem_available_mib=3543, floor_mib=1024),
            419,
        )
        p_clamped = hr.plan_multi_replica_host_cache(
            6, {}, mem_available_mib=3543, mem_total_mib=15360, floor_mib=1024,
        )
        self.assertEqual(p_clamped.per_replica_cap_mib, 419)
        self.assertEqual(p_clamped.aggregate_cap_mib, 2514)
        self.assertEqual(p_clamped.usable_mib, 2519)
        self.assertEqual(p_clamped.headroom_after_cap_mib, 5)
        self.assertEqual(p_clamped.status, "ok")
        self.assertFalse(p_clamped.unsafe)
        self.assertTrue(p_clamped.fits)
        self.assertEqual(p_clamped.cap_source, "planner_auto")
        self.assertFalse(p_clamped.explicit_override)
        self.assertIsNone(p_clamped.warning)

        # Accounting for post-load worker overhead (e.g. 196 MiB/rep = 1176 MiB across 6 replicas -> ready ~2367 MiB):
        # remaining = 3543 - 1024 - 1176 = 1343 -> floor(1343 / 6) = 223 MiB/rep.
        p_overhead = hr.plan_multi_replica_host_cache(
            6, {}, mem_available_mib=3543, mem_total_mib=15360, floor_mib=1024,
            per_replica_worker_overhead_mib=196,
        )
        self.assertEqual(p_overhead.per_replica_cap_mib, 223)
        self.assertEqual(p_overhead.aggregate_cap_mib, 1338)
        self.assertEqual(p_overhead.headroom_after_cap_mib, 5)
        self.assertEqual(p_overhead.status, "ok")
        self.assertEqual(p_overhead.cap_source, "planner_auto")

        # Unknown headroom (mem_available_mib=None): falls back cleanly to legacy default 448 without crashing.
        p_unknown = hr.plan_multi_replica_host_cache(
            6, {}, mem_available_mib=None, mem_total_mib=15360, floor_mib=1024,
        )
        self.assertEqual(p_unknown.per_replica_cap_mib, 448)
        self.assertEqual(p_unknown.status, "unknown_headroom")
        self.assertEqual(p_unknown.cap_source, "default")
        self.assertFalse(p_unknown.explicit_override)

        # Floor at or above MemAvailable (zero or negative remaining headroom): automatic cap clamps cleanly to 0!
        for low_avail in (1024, 900, 0):
            with self.subTest(low_avail=low_avail):
                p_zero = hr.plan_multi_replica_host_cache(
                    6, {}, mem_available_mib=low_avail, mem_total_mib=15360, floor_mib=1024,
                )
                self.assertEqual(p_zero.per_replica_cap_mib, 0)
                self.assertEqual(p_zero.aggregate_cap_mib, 0)
                self.assertEqual(p_zero.status, "disabled")
                self.assertFalse(p_zero.unsafe)
                self.assertEqual(p_zero.cap_source, "planner_auto")
                self.assertFalse(p_zero.explicit_override)

        # Single-worker N=1 edge case with tight available RAM (1500 MiB): clamps from 1024 -> 476 MiB.
        p_n1 = hr.plan_multi_replica_host_cache(
            1, {}, mem_available_mib=1500, mem_total_mib=15360, floor_mib=1024,
        )
        self.assertEqual(p_n1.per_replica_cap_mib, 476)
        self.assertEqual(p_n1.headroom_after_cap_mib, 0)
        self.assertEqual(p_n1.status, "ok")
        self.assertEqual(p_n1.cap_source, "planner_auto")

        # Explicit user override (B70_HOST_CACHE_MB=448) stays 100% invariant with user_explicit + unsafe warning!
        p_explicit = hr.plan_multi_replica_host_cache(
            6, {"B70_HOST_CACHE_MB": "448"}, mem_available_mib=3543, mem_total_mib=15360, floor_mib=1024,
        )
        self.assertEqual(p_explicit.per_replica_cap_mib, 448)
        self.assertEqual(p_explicit.aggregate_cap_mib, 2688)
        self.assertEqual(p_explicit.headroom_after_cap_mib, -169)
        self.assertEqual(p_explicit.status, "unsafe")
        self.assertTrue(p_explicit.unsafe)
        self.assertEqual(p_explicit.cap_source, "user_explicit")
        self.assertTrue(p_explicit.explicit_override)
        self.assertIn("recommended B70_HOST_CACHE_MB<=419", p_explicit.warning or "")

        # DeepSeek-V4.1 1M FP4 remains strictly advisory-only (zero auto-rise above 1024 MiB even with huge RAM!).
        p_1m, auto_env_1m = hr.plan_deepseek41_host_cache_sizing(
            {}, ctx_tokens=1048576, kv="fp4", ep_ranks=6, mem_available_mib=65536, mem_total_mib=131072,
        )
        self.assertEqual(auto_env_1m, {})
        self.assertEqual(p_1m.per_replica_cap_mib, 1024)
        self.assertEqual(p_1m.cap_source, "default")
        self.assertIn("Advisory", p_1m.warning or "")

        # End-to-end _spawn_replicas wiring on TurinD8 3543/6/448: worker receives B70_HOST_CACHE_MB=419 and /health
        # reports status=ok, headroom=+5, cap_source=planner_auto, explicit_override=False.
        captured_extra_envs: list[dict[str, str]] = []

        class _CaptureEngine:
            def __init__(self, *args, **kwargs):
                captured_extra_envs.append(dict(kwargs.get("extra_env") or {}))
                self.arch = "muse-glimmer"
                self.mode = "lossless"
                self.kv = "f16"
                self.requested_kv = "f16"
                self.ctx = 8192
                self.tp = 1
                self.p2p = None
                self.mtp = 0
                self.mtp_adaptive = False
                self.mtp_tau = None
                self.mtp_tau_cum = None
                self.spec_kind = "none"
                self.dflash_spec = 0
                self.draft = ""
                self.vision = ""
                self.audio = ""
                self.tts = ""
                self.token2wav = ""
                self.observed_spec_kind = "none"
                self.observed_spec_depth = 0
                self.slots = 1
                self.capabilities = {"host_cache": "1"}
                self.ready = True
                self.broken = False
                self.proc = None
                self.observed_kv_layout = "f16"
                self.observed_kv_scale = None
                self._stall_timeout = us._DEFAULT_STALL_TIMEOUT
                self._prefill_stall_timeout = None

            def close(self):
                pass

        with (
            mock.patch.object(us, "EngineWorker", _CaptureEngine),
            mock.patch.object(us, "_read_mem_available_mib", return_value=3543),
            mock.patch.object(us, "_read_mem_total_mib", return_value=15360),
            mock.patch.object(us, "_replica_load_workers", return_value=1),
            mock.patch.dict(us.os.environ, {}, clear=False),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            us.os.environ.pop("B70_HOST_CACHE_MB", None)
            us.os.environ.pop("B70_HOST_CACHE", None)
            us.os.environ.pop("B70_HOST_CACHE_SOURCE", None)
            pool_turin = us._spawn_replicas(
                engine_bin="b70_engine", on_card=None, card_groups=["0", "1", "2", "3", "4", "5"],
                gguf="muse.gguf", ctx=8192, kv="f16", mtp=0, slots=1, ple="",
                mtp_adaptive=False, mtp_tau=None, mtp_tau_cum=None,
            )
        self.assertEqual(len(captured_extra_envs), 6)
        self.assertTrue(all(e.get("B70_HOST_CACHE_MB") == "419" for e in captured_extra_envs))
        hs = pool_turin.health_summary()["host_cache_budget"]
        self.assertEqual(hs["per_replica_cap_mib"], 419)
        self.assertEqual(hs["aggregate_cap_mib"], 2514)
        self.assertEqual(hs["headroom_after_cap_mib"], 5)
        self.assertEqual(hs["status"], "ok")
        self.assertEqual(hs["cap_source"], "planner_auto")
        self.assertFalse(hs["explicit_override"])

        # Explicit B70_HOST_CACHE_MB=448 in _spawn_replicas stays invariant (not clamped to 419)!
        captured_extra_envs.clear()
        with (
            mock.patch.object(us, "EngineWorker", _CaptureEngine),
            mock.patch.object(us, "_read_mem_available_mib", return_value=3543),
            mock.patch.object(us, "_read_mem_total_mib", return_value=15360),
            mock.patch.object(us, "_replica_load_workers", return_value=1),
            mock.patch.dict(us.os.environ, {"B70_HOST_CACHE_MB": "448"}, clear=False),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            us.os.environ.pop("B70_HOST_CACHE", None)
            us.os.environ.pop("B70_HOST_CACHE_SOURCE", None)
            pool_explicit = us._spawn_replicas(
                engine_bin="b70_engine", on_card=None, card_groups=["0", "1", "2", "3", "4", "5"],
                gguf="muse.gguf", ctx=8192, kv="f16", mtp=0, slots=1, ple="",
                mtp_adaptive=False, mtp_tau=None, mtp_tau_cum=None,
            )
        self.assertTrue(all("B70_HOST_CACHE_MB" not in e for e in captured_extra_envs))
        hs_exp = pool_explicit.health_summary()["host_cache_budget"]
        self.assertEqual(hs_exp["per_replica_cap_mib"], 448)
        self.assertEqual(hs_exp["headroom_after_cap_mib"], -169)
        self.assertEqual(hs_exp["status"], "unsafe")
        self.assertEqual(hs_exp["cap_source"], "user_explicit")
        self.assertTrue(hs_exp["explicit_override"])

    def test_wave_ez_4b_env_only_override_over_inherited_planner_auto_resolves_user_explicit(self) -> None:
        # Seal TurinD8 4b edge case from 1abdc4857311:
        # 1) Inherited planner_auto + B70_HOST_CACHE_PLANNER_MB=448 with user env B70_HOST_CACHE_MB=256 -> user_explicit!
        env_mismatch = {
            "B70_HOST_CACHE_MB": "256",
            "B70_HOST_CACHE_SOURCE": "planner_auto",
            "B70_HOST_CACHE_PLANNER_MB": "448",
        }
        self.assertEqual(hr.detect_host_cache_cap_source(env_mismatch), "user_explicit")
        self.assertEqual(hr.parse_host_cache_env_mib(env_mismatch), (256, True, None))
        p_mismatch = hr.plan_multi_replica_host_cache(
            6, env_mismatch, mem_available_mib=6000, mem_total_mib=15360,
        )
        self.assertEqual(p_mismatch.per_replica_cap_mib, 256)
        self.assertEqual(p_mismatch.cap_source, "user_explicit")
        self.assertTrue(p_mismatch.explicit_override)

        # Even if the user overrides B70_HOST_CACHE_MB back to 448 over planner's clamped 419 -> user_explicit!
        env_raise = {
            "B70_HOST_CACHE_MB": "448",
            "B70_HOST_CACHE_SOURCE": "planner_auto",
            "B70_HOST_CACHE_PLANNER_MB": "419",
        }
        p_raise = hr.plan_multi_replica_host_cache(
            6, env_raise, mem_available_mib=3543, mem_total_mib=15360,
        )
        self.assertEqual(p_raise.cap_source, "user_explicit")
        self.assertTrue(p_raise.explicit_override)
        self.assertEqual(p_raise.status, "unsafe")

        # 2) Unchanged planner_auto child (B70_HOST_CACHE_MB == B70_HOST_CACHE_PLANNER_MB) stays planner_auto,
        #    even if MemAvailable drifted since launch!
        env_unchanged = {
            "B70_HOST_CACHE_MB": "419",
            "B70_HOST_CACHE_SOURCE": "planner_auto",
            "B70_HOST_CACHE_PLANNER_MB": "419",
        }
        self.assertEqual(hr.detect_host_cache_cap_source(env_unchanged), "planner_auto")
        self.assertEqual(hr.parse_host_cache_env_mib(env_unchanged), (419, False, None))
        p_unchanged = hr.plan_multi_replica_host_cache(
            6, env_unchanged, mem_available_mib=6000, mem_total_mib=15360,
        )
        self.assertEqual(p_unchanged.per_replica_cap_mib, 419)
        self.assertEqual(p_unchanged.cap_source, "planner_auto")
        self.assertFalse(p_unchanged.explicit_override)

        # Malformed B70_HOST_CACHE_PLANNER_MB fails safe to user_explicit!
        env_bad_tag = {
            "B70_HOST_CACHE_MB": "448",
            "B70_HOST_CACHE_SOURCE": "planner_auto",
            "B70_HOST_CACHE_PLANNER_MB": "not-an-int",
        }
        self.assertEqual(hr.detect_host_cache_cap_source(env_bad_tag), "user_explicit")
        self.assertEqual(hr.parse_host_cache_env_mib(env_bad_tag), (448, True, None))

        # 3) Exact TurinD8 4b repro (bare inherited B70_HOST_CACHE_SOURCE=planner_auto WITHOUT B70_HOST_CACHE_PLANNER_MB
        #    and env B70_HOST_CACHE_MB=256 on 1-replica Card 4 where automatic default is 1024) -> user_explicit!
        env_4b_bare = {
            "B70_HOST_CACHE_MB": "256",
            "B70_HOST_CACHE_SOURCE": "planner_auto",
        }
        p_4b = hr.plan_multi_replica_host_cache(
            1, env_4b_bare, mem_available_mib=3911, mem_total_mib=15360,
        )
        self.assertEqual(p_4b.per_replica_cap_mib, 256)
        self.assertEqual(p_4b.cap_source, "user_explicit")
        self.assertTrue(p_4b.explicit_override)

        # DeepSeek-V4.1 1M FP4 advisory uses the exact same classification (no advisory when user explicitly set 256).
        p_dsv_4b, _ = hr.plan_deepseek41_host_cache_sizing(
            env_4b_bare, ctx_tokens=1048576, kv="fp4", ep_ranks=6, mem_available_mib=6000, mem_total_mib=15360,
        )
        self.assertEqual(p_dsv_4b.cap_source, "user_explicit")
        self.assertTrue(p_dsv_4b.explicit_override)
        self.assertNotIn("Advisory", p_dsv_4b.warning or "")

        # 4) End-to-end _spawn_replicas records B70_HOST_CACHE_PLANNER_MB alongside planner_auto AND
        #    detects env-only 4b override on direct universal_server launch!
        captured_envs: list[dict[str, str]] = []

        class _CapEngine4b:
            def __init__(self, *args, **kwargs):
                captured_envs.append(dict(kwargs.get("extra_env") or {}))
                self.arch = "muse-glimmer"
                self.mode = "lossless"
                self.kv = "f16"
                self.requested_kv = "f16"
                self.ctx = 8192
                self.tp = 1
                self.p2p = None
                self.mtp = 0
                self.mtp_adaptive = False
                self.mtp_tau = None
                self.mtp_tau_cum = None
                self.spec_kind = "none"
                self.dflash_spec = 0
                self.draft = ""
                self.vision = ""
                self.audio = ""
                self.tts = ""
                self.token2wav = ""
                self.observed_spec_kind = "none"
                self.observed_spec_depth = 0
                self.slots = 1
                self.capabilities = {"host_cache": "1"}
                self.ready = True
                self.broken = False
                self.proc = None
                self.observed_kv_layout = "f16"
                self.observed_kv_scale = None
                self._stall_timeout = us._DEFAULT_STALL_TIMEOUT
                self._prefill_stall_timeout = None

            def close(self):
                pass

        # 4a: Auto-clamped spawn stamps B70_HOST_CACHE_PLANNER_MB="419" alongside planner_auto.
        with (
            mock.patch.object(us, "EngineWorker", _CapEngine4b),
            mock.patch.object(us, "_read_mem_available_mib", return_value=3543),
            mock.patch.object(us, "_read_mem_total_mib", return_value=15360),
            mock.patch.object(us, "_replica_load_workers", return_value=1),
            mock.patch.dict(us.os.environ, {}, clear=False),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            for k in ("B70_HOST_CACHE_MB", "B70_HOST_CACHE", "B70_HOST_CACHE_SOURCE", "B70_HOST_CACHE_PLANNER_MB"):
                us.os.environ.pop(k, None)
            pool_auto = us._spawn_replicas(
                engine_bin="b70_engine", on_card=None, card_groups=["0", "1", "2", "3", "4", "5"],
                gguf="muse.gguf", ctx=8192, kv="f16", mtp=0, slots=1, ple="",
                mtp_adaptive=False, mtp_tau=None, mtp_tau_cum=None,
            )
        self.assertTrue(all(e.get("B70_HOST_CACHE_MB") == "419" for e in captured_envs))
        self.assertTrue(all(e.get("B70_HOST_CACHE_SOURCE") == "planner_auto" for e in captured_envs))
        self.assertTrue(all(e.get("B70_HOST_CACHE_PLANNER_MB") == "419" for e in captured_envs))
        self.assertEqual(pool_auto.health_summary()["host_cache_budget"]["cap_source"], "planner_auto")

        # 4b: Direct universal_server with env B70_HOST_CACHE_MB=256 + inherited B70_HOST_CACHE_SOURCE=planner_auto -> user_explicit!
        for inherited_case in (env_4b_bare, env_mismatch):
            with (
                self.subTest(inherited_case=inherited_case),
                mock.patch.object(us, "EngineWorker", _CapEngine4b),
                mock.patch.object(us, "_read_mem_available_mib", return_value=3911),
                mock.patch.object(us, "_read_mem_total_mib", return_value=15360),
                mock.patch.object(us, "_replica_load_workers", return_value=1),
                mock.patch.dict(us.os.environ, inherited_case, clear=False),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                us.os.environ.pop("B70_HOST_CACHE", None)
                if "B70_HOST_CACHE_PLANNER_MB" not in inherited_case:
                    us.os.environ.pop("B70_HOST_CACHE_PLANNER_MB", None)
                pool_4b = us._spawn_replicas(
                    engine_bin="b70_engine", on_card=None, card_groups=["4"],
                    gguf="muse.gguf", ctx=8192, kv="f16", mtp=0, slots=1, ple="",
                    mtp_adaptive=False, mtp_tau=None, mtp_tau_cum=None,
                )
            hs_4b = pool_4b.health_summary()["host_cache_budget"]
            self.assertEqual(hs_4b["per_replica_cap_mib"], 256)
            self.assertEqual(hs_4b["cap_source"], "user_explicit")
            self.assertTrue(hs_4b["explicit_override"])

    def test_wave_fd_804_comment10_native_parser_parity_and_atomic_child_proc_env(self) -> None:
        """#804 comments #9/#10: native C++ parser parity (empty/spaces/no/off/trailing) + atomic child proc_env."""
        # 1) Native xe2_host_cache.hpp parser parity:
        #    - B70_HOST_CACHE disables ONLY on exact lowercased 0 / false / off (NOT "no", NOT "off ").
        for dis_val in ("0", "false", "FALSE", "off", "Off"):
            with self.subTest(disable_flag=dis_val):
                self.assertTrue(hr.is_host_cache_disabled({"B70_HOST_CACHE": dis_val}))
                self.assertEqual(hr.parse_host_cache_env_mib({"B70_HOST_CACHE": dis_val}), (0, True, None))
                p = hr.plan_multi_replica_host_cache(6, {"B70_HOST_CACHE": dis_val}, mem_available_mib=3543, mem_total_mib=15360)
                self.assertEqual(p.status, "disabled")
                self.assertEqual(p.per_replica_cap_mib, 0)
        for non_dis_val in ("no", "NO", "off ", " 0", "false ", "auto", "1", ""):
            with self.subTest(non_disable_flag=non_dis_val):
                self.assertFalse(hr.is_host_cache_disabled({"B70_HOST_CACHE": non_dis_val}))
                p = hr.plan_multi_replica_host_cache(6, {"B70_HOST_CACHE": non_dis_val}, mem_available_mib=3543, mem_total_mib=15360)
                self.assertEqual(p.per_replica_cap_mib, 419)
                self.assertEqual(p.cap_source, "planner_auto")

        #    - B70_HOST_CACHE_MB exact empty "" == unset; whitespace-only "   " & trailing space "448 " == invalid (1024 fallback).
        self.assertEqual(hr.parse_host_cache_env_mib({"B70_HOST_CACHE_MB": ""}), (None, False, None))
        self.assertEqual(hr.detect_host_cache_cap_source({"B70_HOST_CACHE_MB": ""}), "default")
        for bad_ws in ("   ", "448 ", "448\t", "448\n", "\u00a0448"):
            with self.subTest(bad_ws=bad_ws):
                val, is_exp, err = hr.parse_host_cache_env_mib({"B70_HOST_CACHE_MB": bad_ws})
                self.assertIsNone(val)
                self.assertTrue(is_exp)
                self.assertIsNotNone(err)
                p_bad = hr.plan_multi_replica_host_cache(
                    6, {"B70_HOST_CACHE_MB": bad_ws}, mem_available_mib=3543, mem_total_mib=15360,
                )
                self.assertEqual(p_bad.status, "invalid_config")
                self.assertEqual(p_bad.per_replica_cap_mib, hr.DEFAULT_HOST_CACHE_MIB)
                self.assertTrue(p_bad.unsafe)

        # 2) Direct _build_worker_proc_env atomic normalization across stale inherited markers & env_override.
        #    Case A: MB absent + stale inherited user_explicit/other + auto clamp 419 -> all 3 overwritten atomically!
        pe_auto = us._build_worker_proc_env(
            {"B70_HOST_CACHE_SOURCE": "user_explicit", "B70_HOST_CACHE_PLANNER_MB": "other"},
            extra_env={"B70_HOST_CACHE_MB": "419", "B70_HOST_CACHE_SOURCE": "planner_auto", "B70_HOST_CACHE_PLANNER_MB": "419"},
        )
        self.assertEqual(pe_auto["B70_HOST_CACHE_MB"], "419")
        self.assertEqual(pe_auto["B70_HOST_CACHE_SOURCE"], "planner_auto")
        self.assertEqual(pe_auto["B70_HOST_CACHE_PLANNER_MB"], "419")

        #    Case B: MB absent + stale inherited user_explicit/other + NO auto clamp -> all 3 scrubbed cleanly!
        pe_clean = us._build_worker_proc_env(
            {"B70_HOST_CACHE_SOURCE": "user_explicit", "B70_HOST_CACHE_PLANNER_MB": "other"},
            extra_env={},
        )
        for k in hr.HOST_CACHE_ENV_KEYS:
            self.assertNotIn(k, pe_clean)

        #    Case C: MB="" + auto clamp 419 -> overwritten atomically (never left as "")!
        pe_empty = us._build_worker_proc_env(
            {"B70_HOST_CACHE_MB": "", "B70_HOST_CACHE_SOURCE": "user_explicit", "B70_HOST_CACHE_PLANNER_MB": "999"},
            extra_env={"B70_HOST_CACHE_MB": "419", "B70_HOST_CACHE_SOURCE": "planner_auto", "B70_HOST_CACHE_PLANNER_MB": "419"},
        )
        self.assertEqual(pe_empty["B70_HOST_CACHE_MB"], "419")
        self.assertEqual(pe_empty["B70_HOST_CACHE_SOURCE"], "planner_auto")
        self.assertEqual(pe_empty["B70_HOST_CACHE_PLANNER_MB"], "419")

        #    Case D: env_override explicit 512 over inherited planner_auto/419 -> explicit 512 & stale tags scrubbed!
        pe_ov = us._build_worker_proc_env(
            {"B70_HOST_CACHE_SOURCE": "planner_auto", "B70_HOST_CACHE_PLANNER_MB": "419"},
            extra_env={},
            env_override={"B70_HOST_CACHE_MB": "512"},
        )
        self.assertEqual(pe_ov["B70_HOST_CACHE_MB"], "512")
        self.assertNotIn("B70_HOST_CACHE_SOURCE", pe_ov)
        self.assertNotIn("B70_HOST_CACHE_PLANNER_MB", pe_ov)

        # 3) Actual 6-worker spawn lockstep test via real EngineWorker.__init__ -> mocked subprocess.Popen!
        #    Verifies the EXACT env dict handed to every spawned child process matches /health 100%.
        def _spawn_and_capture_real_child_envs(
            card_groups: list[str],
            *,
            os_env_patch: dict[str, str],
            env_override: dict[str, str] | None = None,
            mem_avail: int = 3543,
            mem_total: int = 15360,
        ) -> tuple[list[dict[str, str]], dict]:
            spawned_envs: list[dict[str, str]] = []

            class _FakeStream:
                def fileno(self) -> int:
                    return 0

                def close(self) -> None:
                    pass

            class _FakeProc:
                def __init__(self, cmd, **kwargs):
                    spawned_envs.append(dict(kwargs.get("env") or {}))
                    self.pid = 7000 + len(spawned_envs)
                    self.stdin = _FakeStream()
                    self.stdout = _FakeStream()
                    self.stderr = _FakeStream()

                def poll(self):
                    return None

                def terminate(self):
                    pass

                def kill(self):
                    pass

                def wait(self, timeout=None):
                    return 0

            def _fake_read_ready(self):
                self.arch = "muse-glimmer"
                self.mode = "lossless"
                self.kv = "f16"
                self.requested_kv = "f16"
                self.ctx = 8192
                self.tp = 1
                self.p2p = None
                self.mtp = 0
                self.mtp_adaptive = False
                self.mtp_tau = None
                self.mtp_tau_cum = None
                self.spec_kind = "none"
                self.dflash_spec = 0
                self.draft = ""
                self.vision = ""
                self.audio = ""
                self.tts = ""
                self.token2wav = ""
                self.observed_spec_kind = "none"
                self.observed_spec_depth = 0
                self.slots = 1
                self.capabilities = {"host_cache": "1"}
                self.ready = True
                self.broken = False
                self.observed_kv_layout = "f16"
                self.observed_kv_scale = None

            clean_base = {
                k: v for k, v in us.os.environ.items()
                if k not in ("B70_HOST_CACHE", "B70_HOST_CACHE_MB", "B70_HOST_CACHE_SOURCE", "B70_HOST_CACHE_PLANNER_MB")
            }
            clean_base.update(os_env_patch)
            with (
                mock.patch.dict(us.os.environ, clean_base, clear=True),
                mock.patch.object(us, "gguf_architecture", return_value="muse-glimmer"),
                mock.patch.object(us.subprocess, "Popen", side_effect=_FakeProc),
                mock.patch.object(us.EngineWorker, "_wait_until_ready", _fake_read_ready),
                mock.patch.object(us.EngineWorker, "_open_abort_pipe", lambda self: None),
                mock.patch.object(us, "_PipeWriter", lambda fd: mock.Mock()),
                mock.patch.object(us, "_read_mem_available_mib", return_value=mem_avail),
                mock.patch.object(us, "_read_mem_total_mib", return_value=mem_total),
                mock.patch.object(us, "_replica_load_workers", return_value=1),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                pool = us._spawn_replicas(
                    engine_bin="b70_engine",
                    on_card=None,
                    card_groups=card_groups,
                    gguf="muse.gguf",
                    ctx=8192,
                    kv="f16",
                    mtp=0,
                    slots=1,
                    ple="",
                    mtp_adaptive=False,
                    mtp_tau=None,
                    mtp_tau_cum=None,
                    env_override=env_override,
                )
            return spawned_envs, pool.health_summary()["host_cache_budget"]

        # 3a: 6x replicas, B70_HOST_CACHE_MB="" + stale user_explicit/other, MemAvailable=3543 -> ALL 6 children get 419/planner_auto/419!
        envs_empty, hcb_empty = _spawn_and_capture_real_child_envs(
            ["0", "1", "2", "3", "4", "5"],
            os_env_patch={
                "B70_HOST_CACHE_MB": "",
                "B70_HOST_CACHE_SOURCE": "user_explicit",
                "B70_HOST_CACHE_PLANNER_MB": "other",
            },
        )
        self.assertEqual(len(envs_empty), 6)
        self.assertEqual(hcb_empty["per_replica_cap_mib"], 419)
        self.assertEqual(hcb_empty["cap_source"], "planner_auto")
        for ce in envs_empty:
            self.assertEqual(ce.get("B70_HOST_CACHE_MB"), "419")
            self.assertEqual(ce.get("B70_HOST_CACHE_SOURCE"), "planner_auto")
            self.assertEqual(ce.get("B70_HOST_CACHE_PLANNER_MB"), "419")

        # 3b: 1x replica, MB absent + stale user_explicit/other, ample RAM -> child has ALL 3 keys scrubbed!
        envs_single, hcb_single = _spawn_and_capture_real_child_envs(
            ["0"],
            os_env_patch={
                "B70_HOST_CACHE_SOURCE": "user_explicit",
                "B70_HOST_CACHE_PLANNER_MB": "other",
            },
            mem_avail=8192,
            mem_total=15360,
        )
        self.assertEqual(len(envs_single), 1)
        self.assertEqual(hcb_single["per_replica_cap_mib"], 1024)
        self.assertEqual(hcb_single["cap_source"], "default")
        for k in hr.HOST_CACHE_ENV_KEYS:
            self.assertNotIn(k, envs_single[0])

        # 3c: 6x replicas, B70_HOST_CACHE="no" (or "off ") + MB unset -> NOT disabled -> ALL 6 children get 419!
        for flag in ("no", "off "):
            with self.subTest(spawn_non_disable_flag=flag):
                envs_nd, hcb_nd = _spawn_and_capture_real_child_envs(
                    ["0", "1", "2", "3", "4", "5"],
                    os_env_patch={"B70_HOST_CACHE": flag},
                )
                self.assertEqual(hcb_nd["per_replica_cap_mib"], 419)
                self.assertTrue(all(ce.get("B70_HOST_CACHE_MB") == "419" for ce in envs_nd))

        # 3d: 6x replicas, B70_HOST_CACHE="off" -> disabled -> NO auto-injection on any child!
        envs_off, hcb_off = _spawn_and_capture_real_child_envs(
            ["0", "1", "2", "3", "4", "5"],
            os_env_patch={"B70_HOST_CACHE": "off", "B70_HOST_CACHE_SOURCE": "planner_auto", "B70_HOST_CACHE_PLANNER_MB": "419"},
        )
        self.assertEqual(hcb_off["status"], "disabled")
        self.assertTrue(all("B70_HOST_CACHE_MB" not in ce for ce in envs_off))
        self.assertTrue(all("B70_HOST_CACHE_PLANNER_MB" not in ce for ce in envs_off))

        # 3e: 6x replicas, trailing space B70_HOST_CACHE_MB="448 " -> invalid_config, NOT auto-overwritten, /health=1024!
        envs_trail, hcb_trail = _spawn_and_capture_real_child_envs(
            ["0", "1", "2", "3", "4", "5"],
            os_env_patch={"B70_HOST_CACHE_MB": "448 "},
        )
        self.assertEqual(hcb_trail["status"], "invalid_config")
        self.assertEqual(hcb_trail["per_replica_cap_mib"], 1024)
        self.assertTrue(all(ce.get("B70_HOST_CACHE_MB") == "448 " for ce in envs_trail))

        # 3f: 6x replicas, env_override={"B70_HOST_CACHE_MB": ""} overrides os.environ="512" -> auto-clamped to 419!
        envs_ov_empty, hcb_ov_empty = _spawn_and_capture_real_child_envs(
            ["0", "1", "2", "3", "4", "5"],
            os_env_patch={"B70_HOST_CACHE_MB": "512", "B70_HOST_CACHE_SOURCE": "user_explicit"},
            env_override={"B70_HOST_CACHE_MB": ""},
        )
        self.assertEqual(hcb_ov_empty["per_replica_cap_mib"], 419)
        self.assertEqual(hcb_ov_empty["cap_source"], "planner_auto")
        self.assertTrue(all(ce.get("B70_HOST_CACHE_MB") == "419" and ce.get("B70_HOST_CACHE_SOURCE") == "planner_auto" for ce in envs_ov_empty))

        # 3g (#804 comment #11): Single canonical effective env mapping shared between /health and worker spawn!
        # Bare inherited B70_HOST_CACHE_SOURCE=planner_auto (NO B70_HOST_CACHE_PLANNER_MB) + B70_HOST_CACHE_MB=256
        # on 1-replica launch (default=1024) MUST yield cap_source=="user_explicit" in /health AND scrub
        # B70_HOST_CACHE_SOURCE from the spawned child env so child env lockstep also classifies user_explicit!
        envs_4b_lock, hcb_4b_lock = _spawn_and_capture_real_child_envs(
            ["4"],
            os_env_patch={
                "B70_HOST_CACHE_MB": "256",
                "B70_HOST_CACHE_SOURCE": "planner_auto",
            },
            mem_avail=3911,
            mem_total=15360,
        )
        self.assertEqual(len(envs_4b_lock), 1)
        self.assertEqual(hcb_4b_lock["per_replica_cap_mib"], 256)
        self.assertEqual(hcb_4b_lock["cap_source"], "user_explicit")
        self.assertTrue(hcb_4b_lock["explicit_override"])
        self.assertEqual(envs_4b_lock[0].get("B70_HOST_CACHE_MB"), "256")
        self.assertNotIn("B70_HOST_CACHE_SOURCE", envs_4b_lock[0])
        self.assertNotIn("B70_HOST_CACHE_PLANNER_MB", envs_4b_lock[0])
        self.assertEqual(hr.detect_host_cache_cap_source(envs_4b_lock[0]), "user_explicit")

        # 3h (#804 comment #11): Leading-whitespace/+448, negative -1, and LLONG overflow lockstep through spawn!
        envs_plus, hcb_plus = _spawn_and_capture_real_child_envs(
            ["0"],
            os_env_patch={"B70_HOST_CACHE_MB": " +448", "B70_HOST_CACHE_SOURCE": "planner_auto"},
            mem_avail=8192,
            mem_total=15360,
        )
        self.assertEqual(hcb_plus["per_replica_cap_mib"], 448)
        self.assertEqual(hcb_plus["cap_source"], "user_explicit")
        self.assertEqual(hcb_plus["status"], "ok")
        self.assertEqual(envs_plus[0].get("B70_HOST_CACHE_MB"), " +448")
        self.assertNotIn("B70_HOST_CACHE_SOURCE", envs_plus[0])

        envs_neg, hcb_neg = _spawn_and_capture_real_child_envs(
            ["0"],
            os_env_patch={"B70_HOST_CACHE_MB": "-1", "B70_HOST_CACHE_SOURCE": "planner_auto"},
            mem_avail=8192,
            mem_total=15360,
        )
        self.assertEqual(hcb_neg["status"], "disabled")
        self.assertEqual(hcb_neg["per_replica_cap_mib"], 0)
        self.assertEqual(hcb_neg["cap_source"], "user_explicit")
        self.assertEqual(envs_neg[0].get("B70_HOST_CACHE_MB"), "-1")
        self.assertNotIn("B70_HOST_CACHE_SOURCE", envs_neg[0])

        envs_ovf, hcb_ovf = _spawn_and_capture_real_child_envs(
            ["0"],
            os_env_patch={"B70_HOST_CACHE_MB": "9223372036854775808"},
            mem_avail=8192,
            mem_total=15360,
        )
        self.assertEqual(hcb_ovf["status"], "invalid_config")
        self.assertEqual(hcb_ovf["per_replica_cap_mib"], 1024)
        self.assertEqual(envs_ovf[0].get("B70_HOST_CACHE_MB"), "9223372036854775808")

    def test_wave_fg_804_comment11_exact_cpp_strtoll_parity(self) -> None:
        """#804 comment #11: verbatim parity with compiled C++ xe2_host_cache.hpp:parse_host_cache_env()."""
        # (flag, mb, expect_enabled, expect_mib_or_none_if_unset, expect_invalid_mb)
        cases: list[tuple[str | None, str | None, bool, int | None, bool]] = [
            (None, None, True, None, False),
            (None, "", True, None, False),
            (None, "448", True, 448, False),
            (None, " 448", True, 448, False),
            (None, "\t448", True, 448, False),
            (None, "\n\x0b\x0c\r +448", True, 448, False),
            (None, "+448", True, 448, False),
            (None, "00448", True, 448, False),
            (None, "0" * 5000 + "448", True, 448, False),
            (None, "0", False, 0, False),
            (None, "+0", False, 0, False),
            (None, "-0", False, 0, False),
            (None, " 0", False, 0, False),
            (None, "-1", False, 0, False),
            (None, " -1", False, 0, False),
            (None, "-9223372036854775808", False, 0, False),  # LLONG_MIN disables cleanly
            (None, "9223372036854775807", True, 9223372036854775807, False),  # LLONG_MAX valid positive
            (None, "9223372036854775808", True, 1024, True),  # LLONG_MAX + 1 -> ERANGE -> 1024
            (None, "-9223372036854775809", True, 1024, True),  # LLONG_MIN - 1 -> ERANGE -> 1024
            (None, "99999999999999999999", True, 1024, True),  # overflow -> 1024
            (None, "9" * 5000, True, 1024, True),  # huge overflow without int_max_str_digits crash
            (None, "   ", True, 1024, True),
            (None, "448 ", True, 1024, True),
            (None, "448\n", True, 1024, True),
            (None, "+", True, 1024, True),
            (None, "-", True, 1024, True),
            (None, "+ 448", True, 1024, True),
            (None, "abc", True, 1024, True),
            (None, "1_024", True, 1024, True),
            (None, "1024.5", True, 1024, True),
            (None, "1024M", True, 1024, True),
            (None, "0x10", True, 1024, True),
            ("0", "448", False, 0, False),
            ("false", "448", False, 0, False),
            ("off", "448", False, 0, False),
            ("no", "448", True, 448, False),
            ("off ", "448", True, 448, False),
            (" 0", "448", True, 448, False),
        ]

        # 1) Python parser assertions across all cases (including Unicode NBSP not valid in C locale).
        for flag, mb, exp_enabled, exp_mib, exp_invalid in cases:
            env: dict[str, str] = {}
            if flag is not None:
                env["B70_HOST_CACHE"] = flag
            if mb is not None:
                env["B70_HOST_CACHE_MB"] = mb
            with self.subTest(py_flag=flag, py_mb=(mb[:24] if mb else mb)):
                parsed_mib, _, invalid_err = hr.parse_host_cache_env_mib(env)
                plan = hr.plan_multi_replica_host_cache(1, env, mem_available_mib=8192, mem_total_mib=15360)
                if exp_invalid:
                    self.assertIsNone(parsed_mib)
                    self.assertIsNotNone(invalid_err)
                    self.assertEqual(plan.status, "invalid_config")
                    self.assertEqual(plan.per_replica_cap_mib, 1024)
                elif not exp_enabled:
                    self.assertIsNone(invalid_err)
                    self.assertEqual(parsed_mib, 0)
                    self.assertEqual(plan.status, "disabled")
                    self.assertEqual(plan.per_replica_cap_mib, 0)
                elif exp_mib is None:
                    self.assertIsNone(invalid_err)
                    self.assertIsNone(parsed_mib)
                    self.assertEqual(plan.per_replica_cap_mib, 1024)
                else:
                    self.assertIsNone(invalid_err)
                    self.assertEqual(parsed_mib, exp_mib)
                    self.assertEqual(plan.per_replica_cap_mib, exp_mib)
                    self.assertNotEqual(plan.status, "invalid_config")
                    self.assertNotEqual(plan.status, "disabled")

        # Non-ASCII whitespace (\u00a0) is NOT C-locale isspace -> invalid_config.
        self.assertIsNotNone(hr.parse_host_cache_env_mib({"B70_HOST_CACHE_MB": "\u00a0448"})[2])

        # 2) Live compiled C++ parity check directly against xe2_host_cache.hpp:parse_host_cache_env()!
        cxx = shutil.which("g++") or shutil.which("clang++")
        header = _REPO_ROOT / "arcane" / "include" / "runtime" / "xe2_host_cache.hpp"
        if cxx and header.is_file():
            harness = (
                "#include <cstdint>\n"
                "#include <iostream>\n"
                "#include <limits>\n"
                '#include "runtime/xe2_host_cache.hpp"\n'
                "int main() {\n"
                "  auto cfg = b70::parse_host_cache_env(1, true);\n"
                '  std::cout << (cfg.enabled ? 1 : 0) << " " << cfg.max_bytes << " "'
                " << (cfg.invalid_mb_flag ? 1 : 0) << '\\n';\n"
                "  return 0;\n"
                "}\n"
            )
            with tempfile.TemporaryDirectory() as td:
                src = Path(td) / "probe.cpp"
                exe = Path(td) / ("probe.exe" if sys.platform == "win32" else "probe")
                src.write_text(harness, encoding="utf-8")
                comp = subprocess.run(
                    [cxx, "-std=c++20", "-I", str(_REPO_ROOT / "arcane" / "include"), str(src), "-o", str(exe)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(comp.returncode, 0, f"C++ probe compile failed:\n{comp.stderr}")
                size_t_max = (1 << 64) - 1
                mib_bytes = 1024 * 1024
                for flag, mb, exp_enabled, exp_mib, exp_invalid in cases:
                    run_env = {k: v for k, v in us.os.environ.items() if not k.startswith("B70_HOST_CACHE")}
                    if flag is not None:
                        run_env["B70_HOST_CACHE"] = flag
                    if mb is not None:
                        run_env["B70_HOST_CACHE_MB"] = mb
                    proc = subprocess.run([str(exe)], env=run_env, capture_output=True, text=True, check=True)
                    c_en_s, c_bytes_s, c_inv_s = proc.stdout.strip().split()
                    c_en, c_bytes, c_inv = bool(int(c_en_s)), int(c_bytes_s), bool(int(c_inv_s))
                    py_env: dict[str, str] = {}
                    if flag is not None:
                        py_env["B70_HOST_CACHE"] = flag
                    if mb is not None:
                        py_env["B70_HOST_CACHE_MB"] = mb
                    plan = hr.plan_multi_replica_host_cache(1, py_env, mem_available_mib=8192, mem_total_mib=15360)
                    py_enabled = plan.status != "disabled"
                    py_invalid = plan.status == "invalid_config"
                    py_bytes = 0 if not py_enabled else min(size_t_max, plan.per_replica_cap_mib * mib_bytes)
                    with self.subTest(cpp_flag=flag, cpp_mb=(mb[:24] if mb else mb)):
                        self.assertEqual(c_en, py_enabled)
                        self.assertEqual(c_inv, py_invalid)
                        self.assertEqual(c_bytes, py_bytes)
                        self.assertEqual(c_en, exp_enabled)
                        self.assertEqual(c_inv, exp_invalid)

    def test_static_zero_sleep_hygiene(self) -> None:
        for path in (
            _REPO_ROOT / "arcane" / "serve" / "host_ram.py",
            Path(__file__).resolve(),
        ):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "sleep":
                    self.fail(f"{path.name}: forbidden .sleep() call at line {node.lineno}")


class InklingSnapMaxMbForwardingTests(unittest.TestCase):
    """Wave GE: forward #804 B70_HOST_CACHE_MB budget into INK_SNAP_MAX_MB / INK_SNAP=0 for Inkling only."""

    def test_explicit_b70_host_cache_mb_forwards_to_ink_snap_max_mb_on_inkling(self) -> None:
        for arch in ("inkling2", "inkling2_loop", "INKLING2"):
            with self.subTest(arch=arch):
                fwd, info = hr.resolve_model_snapshot_env_forwarding(
                    {"B70_HOST_CACHE_MB": "2560"}, arch=arch,
                )
                self.assertEqual(fwd, {"INK_SNAP_MAX_MB": "2560"})
                self.assertIsNotNone(info)
                assert info is not None
                self.assertEqual(info["effective_env_var"], "INK_SNAP_MAX_MB")
                self.assertEqual(info["effective_cap_mib"], 2560)
                self.assertTrue(info["enabled"])
                self.assertTrue(info["forwarded"])
                self.assertEqual(info["source"], "forwarded_from_b70_host_cache_mb")

                proc_env = us._build_worker_proc_env(
                    {"B70_HOST_CACHE_MB": "2560"}, expected_arch=arch,
                )
                self.assertEqual(proc_env.get("B70_HOST_CACHE_MB"), "2560")
                self.assertEqual(proc_env.get("INK_SNAP_MAX_MB"), "2560")
                self.assertNotIn("INK_SNAP", proc_env)

    def test_non_inkling_arches_never_receive_ink_snap_env(self) -> None:
        for arch in ("", "qwen4exp", "gemma4", "deepseek41", "muse-glimmer", "llama"):
            with self.subTest(arch=arch):
                fwd, info = hr.resolve_model_snapshot_env_forwarding(
                    {"B70_HOST_CACHE_MB": "2560"}, arch=arch,
                )
                self.assertEqual(fwd, {})
                self.assertIsNone(info)
                proc_env = us._build_worker_proc_env(
                    {"B70_HOST_CACHE_MB": "2560"}, expected_arch=arch,
                )
                self.assertNotIn("INK_SNAP_MAX_MB", proc_env)
                self.assertNotIn("INK_SNAP", proc_env)

    def test_explicit_ink_snap_overrides_never_clobbered(self) -> None:
        # 1. Explicit INK_SNAP_MAX_MB wins over B70_HOST_CACHE_MB and over #804 planner auto-clamp.
        fwd, info = hr.resolve_model_snapshot_env_forwarding(
            {"B70_HOST_CACHE_MB": "2560", "INK_SNAP_MAX_MB": "1536"},
            arch="inkling2",
            resolved_per_replica_mib=448,
            cap_source="planner_auto",
        )
        self.assertEqual(fwd, {})
        assert info is not None
        self.assertEqual(info["effective_cap_mib"], 1536)
        self.assertEqual(info["source"], "explicit_ink_snap_max_mb")
        self.assertFalse(info["forwarded"])

        proc_env = us._build_worker_proc_env(
            {"B70_HOST_CACHE_MB": "2560", "INK_SNAP_MAX_MB": "1536"},
            expected_arch="inkling2",
        )
        self.assertEqual(proc_env.get("INK_SNAP_MAX_MB"), "1536")

        # 2. Explicit INK_SNAP_MAX_MB also wins over B70_HOST_CACHE=0 (never silently injects INK_SNAP=0).
        fwd_keep, info_keep = hr.resolve_model_snapshot_env_forwarding(
            {"B70_HOST_CACHE": "0", "INK_SNAP_MAX_MB": "2560"},
            arch="inkling2",
        )
        self.assertEqual(fwd_keep, {})
        assert info_keep is not None
        self.assertTrue(info_keep["enabled"])
        self.assertEqual(info_keep["effective_cap_mib"], 2560)

        # 3. Explicit INK_SNAP=0 disables snapshots even when B70_HOST_CACHE_MB=2560 is set.
        fwd_dis, info_dis = hr.resolve_model_snapshot_env_forwarding(
            {"B70_HOST_CACHE_MB": "2560", "INK_SNAP": "0"},
            arch="inkling2",
        )
        self.assertEqual(fwd_dis, {})
        assert info_dis is not None
        self.assertFalse(info_dis["enabled"])
        self.assertEqual(info_dis["effective_cap_mib"], 0)
        self.assertEqual(info_dis["source"], "explicit_ink_snap_disabled")

        # 4. Explicit INK_SNAP=1 is not clobbered with INK_SNAP=0 when B70_HOST_CACHE_MB=0.
        fwd_en, info_en = hr.resolve_model_snapshot_env_forwarding(
            {"B70_HOST_CACHE_MB": "0", "INK_SNAP": "1"},
            arch="inkling2",
        )
        self.assertEqual(fwd_en, {})
        assert info_en is not None
        self.assertTrue(info_en["enabled"])
        self.assertEqual(info_en["source"], "explicit_ink_snap_enabled")

    def test_disabled_or_zero_budget_forwards_ink_snap_zero_not_max_mb_zero(self) -> None:
        # C++ inkling2_tu.cpp clamps INK_SNAP_MAX_MB with std::max(1, ...), so 0 budget MUST emit INK_SNAP=0!
        for env in (
            {"B70_HOST_CACHE_MB": "0"},
            {"B70_HOST_CACHE": "0"},
            {"B70_HOST_CACHE": "false"},
            {"B70_HOST_CACHE": "off"},
        ):
            with self.subTest(env=env):
                fwd, info = hr.resolve_model_snapshot_env_forwarding(env, arch="inkling2")
                self.assertEqual(fwd, {"INK_SNAP": "0"})
                assert info is not None
                self.assertFalse(info["enabled"])
                self.assertEqual(info["effective_cap_mib"], 0)
                self.assertTrue(info["forwarded"])

                proc_env = us._build_worker_proc_env(env, expected_arch="inkling2")
                self.assertEqual(proc_env.get("INK_SNAP"), "0")
                self.assertNotIn("INK_SNAP_MAX_MB", proc_env)

    def test_804_multi_replica_auto_clamp_forwards_clamped_cap_and_zero_on_oom_pressure(self) -> None:
        # 1. Single replica with ample RAM and unset B70_HOST_CACHE_MB -> {} forwarded (never raises default!).
        plan_1x = hr.plan_multi_replica_host_cache(
            1, {}, mem_available_mib=8192, mem_total_mib=15360, arch="inkling2",
        )
        self.assertEqual(plan_1x.per_replica_cap_mib, 1024)
        self.assertIsNotNone(plan_1x.model_snapshot_budget)
        assert plan_1x.model_snapshot_budget is not None
        self.assertFalse(plan_1x.model_snapshot_budget["forwarded"])
        fwd_1x, _ = hr.resolve_model_snapshot_env_forwarding(
            {}, arch="inkling2", resolved_per_replica_mib=plan_1x.per_replica_cap_mib,
            host_cache_disabled=(plan_1x.status == "disabled"), cap_source=plan_1x.cap_source,
        )
        self.assertEqual(fwd_1x, {})

        # 2. 4x replicas on 15 GiB host -> #804 clamps to 448 MiB -> forwards INK_SNAP_MAX_MB=448!
        plan_4x = hr.plan_multi_replica_host_cache(
            4, {}, mem_available_mib=6000, mem_total_mib=15360, arch="inkling2",
        )
        self.assertEqual(plan_4x.per_replica_cap_mib, 448)
        fwd_4x, info_4x = hr.resolve_model_snapshot_env_forwarding(
            {}, arch="inkling2", resolved_per_replica_mib=plan_4x.per_replica_cap_mib,
            host_cache_disabled=(plan_4x.status == "disabled"), cap_source=plan_4x.cap_source,
        )
        self.assertEqual(fwd_4x, {"INK_SNAP_MAX_MB": "448"})
        assert info_4x is not None
        self.assertTrue(info_4x["forwarded"])

        # 3. 6x replicas under extreme RAM pressure (MemAvailable=1000 <= floor 1024) -> #804 clamps to 0 -> INK_SNAP=0!
        plan_6x_oom = hr.plan_multi_replica_host_cache(
            6, {}, mem_available_mib=1000, mem_total_mib=15360, arch="inkling2",
        )
        self.assertEqual(plan_6x_oom.per_replica_cap_mib, 0)
        self.assertEqual(plan_6x_oom.status, "disabled")
        fwd_6x_oom, info_6x_oom = hr.resolve_model_snapshot_env_forwarding(
            {}, arch="inkling2", resolved_per_replica_mib=plan_6x_oom.per_replica_cap_mib,
            host_cache_disabled=(plan_6x_oom.status == "disabled"), cap_source=plan_6x_oom.cap_source,
        )
        self.assertEqual(fwd_6x_oom, {"INK_SNAP": "0"})
        assert info_6x_oom is not None
        self.assertEqual(info_6x_oom["source"], "forwarded_from_planner_auto_zero")

        # 4. #815 observability: explicit INK_SNAP_MAX_MB=2560 on 6x replicas with 4282 MiB RAM warns loudly!
        plan_6x_warn = hr.plan_multi_replica_host_cache(
            6, {"INK_SNAP_MAX_MB": "2560"}, mem_available_mib=4282, mem_total_mib=15360, arch="inkling2",
        )
        self.assertTrue(plan_6x_warn.unsafe)
        self.assertEqual(plan_6x_warn.per_replica_cap_mib, 2560)
        self.assertEqual(plan_6x_warn.aggregate_cap_mib, 15360)
        self.assertIsNotNone(plan_6x_warn.warning)
        assert plan_6x_warn.warning is not None
        self.assertIn("INK_SNAP_MAX_MB=2560", plan_6x_warn.warning)
        self.assertIn("INK_SNAP=0", plan_6x_warn.warning)

    def test_spawn_replicas_planner_and_daemon_forward_ink_snap_max_mb(self) -> None:
        # 1. universal_server._spawn_replicas passes forwarded INK_SNAP_MAX_MB to EngineWorker canonical_env.
        captured_envs: list[dict[str, str]] = []

        class _StubWorker:
            def __init__(self, *args, **kwargs) -> None:
                self.arch = "inkling2"
                self.slots = 1
                captured_envs.append(dict(kwargs.get("canonical_env") or {}))

            def close(self) -> None:
                pass

        with mock.patch.object(us, "EngineWorker", _StubWorker), \
             mock.patch.object(us, "_read_mem_available_mib", return_value=4282), \
             mock.patch.object(us, "_read_mem_total_mib", return_value=15360):
            # Case A: 4x replicas, unset env -> #804 auto-clamps to 448 MiB -> INK_SNAP_MAX_MB=448!
            captured_envs.clear()
            pool_auto = us._spawn_replicas(
                engine_bin="/fake/b70_engine",
                on_card=None,
                card_groups=["0", "1", "2", "3"],
                gguf="/fake/inkling.gguf",
                ctx=32768,
                kv="f16",
                mtp=0,
                slots=1,
                ple="",
                mtp_adaptive=False,
                mtp_tau=None,
                mtp_tau_cum=None,
                expected_arch="inkling2",
                env_override={"B70_HOST_CACHE_MB": "", "INK_SNAP_MAX_MB": "", "INK_SNAP": ""},
            )
            self.assertEqual(len(captured_envs), 4)
            for cenv in captured_envs:
                self.assertEqual(cenv.get("B70_HOST_CACHE_MB"), "448")
                self.assertEqual(cenv.get("INK_SNAP_MAX_MB"), "448")
            self.assertIsNotNone(pool_auto.host_cache_budget)

            # Case B: explicit B70_HOST_CACHE_MB=2560, unset INK_SNAP_MAX_MB -> INK_SNAP_MAX_MB=2560!
            captured_envs.clear()
            us._spawn_replicas(
                engine_bin="/fake/b70_engine",
                on_card=None,
                card_groups=["0"],
                gguf="/fake/inkling.gguf",
                ctx=65536,
                kv="f16",
                mtp=0,
                slots=1,
                ple="",
                mtp_adaptive=False,
                mtp_tau=None,
                mtp_tau_cum=None,
                expected_arch="inkling2",
                env_override={"B70_HOST_CACHE_MB": "2560", "INK_SNAP_MAX_MB": "", "INK_SNAP": ""},
            )
            self.assertEqual(len(captured_envs), 1)
            self.assertEqual(captured_envs[0].get("INK_SNAP_MAX_MB"), "2560")

            # Case C: explicit INK_SNAP_MAX_MB=1536 preserved verbatim!
            captured_envs.clear()
            us._spawn_replicas(
                engine_bin="/fake/b70_engine",
                on_card=None,
                card_groups=["0"],
                gguf="/fake/inkling.gguf",
                ctx=65536,
                kv="f16",
                mtp=0,
                slots=1,
                ple="",
                mtp_adaptive=False,
                mtp_tau=None,
                mtp_tau_cum=None,
                expected_arch="inkling2",
                env_override={"B70_HOST_CACHE_MB": "2560", "INK_SNAP_MAX_MB": "1536", "INK_SNAP": ""},
            )
            self.assertEqual(captured_envs[0].get("INK_SNAP_MAX_MB"), "1536")

        # 2. cli planner.evaluate_plan_host_cache_budget forwards INK_SNAP_MAX_MB for inkling2 only.
        with mock.patch.object(b70_planner, "read_mem_gib", return_value=(15.0, 8.0)):
            b_ink, _, snap_ink = b70_planner.evaluate_plan_host_cache_budget(
                1, {"B70_HOST_CACHE_MB": "2560"}, arch="inkling2", kv="f16", ctx=65536, environ={},
            )
            self.assertIsNotNone(b_ink)
            self.assertEqual(snap_ink, {"INK_SNAP_MAX_MB": "2560"})

            _, _, snap_q4 = b70_planner.evaluate_plan_host_cache_budget(
                1, {"B70_HOST_CACHE_MB": "2560"}, arch="qwen4exp", kv="f16", ctx=65536, environ={},
            )
            self.assertEqual(snap_q4, {})

        # 3. cli daemon._configure_dashboard_launch forwards dashboard host_cache_mb to INK_SNAP_MAX_MB / INK_SNAP=0.
        plan = b70_planner.LaunchPlan(
            model_id="inkling-2-mini",
            model_path="/fake/inkling.gguf",
            backend="inkling2",
            tier=1,
            effective_quality="balanced",
            requested_quality="balanced",
            fidelity_badge="BALANCED",
            quality_warning=None,
            profile="single",
            cards=[0],
            topology_label="1xB70",
            ctx=65536,
            concurrency=1,
            host="127.0.0.1",
            port=8001,
            command=["python3", "universal_server.py", "--kv", "f16"],
            env={},
            cwd=".",
        )
        with mock.patch.dict("os.environ", {"INK_SNAP_MAX_MB": "", "INK_SNAP": ""}, clear=False), \
             mock.patch.object(b70_planner, "read_mem_gib", return_value=(15.0, 8.0)):
            b70_daemon._configure_dashboard_launch(plan, {"host_cache_mb": 2560}, "inkling2")
            self.assertEqual(plan.env.get("B70_HOST_CACHE_MB"), "2560")
            self.assertEqual(plan.env.get("INK_SNAP_MAX_MB"), "2560")
            self.assertNotIn("INK_SNAP", plan.env)

            # Switching dashboard host_cache_mb to 0 clears planner-forwarded INK_SNAP_MAX_MB and sets INK_SNAP=0!
            b70_daemon._configure_dashboard_launch(plan, {"host_cache_mb": 0}, "inkling2")
            self.assertEqual(plan.env.get("B70_HOST_CACHE_MB"), "0")
            self.assertNotIn("INK_SNAP_MAX_MB", plan.env)
            self.assertEqual(plan.env.get("INK_SNAP"), "0")

            # Explicit process env INK_SNAP_MAX_MB=1536 is never overwritten by dashboard host_cache_mb!
            plan_keep = b70_planner.LaunchPlan(
                model_id="inkling-2-mini",
                model_path="/fake/inkling.gguf",
                backend="inkling2",
                tier=1,
                effective_quality="balanced",
                requested_quality="balanced",
                fidelity_badge="BALANCED",
                quality_warning=None,
                profile="single",
                cards=[0],
                topology_label="1xB70",
                ctx=65536,
                concurrency=1,
                host="127.0.0.1",
                port=8001,
                command=["python3", "universal_server.py", "--kv", "f16"],
                env={"INK_SNAP_MAX_MB": "1536"},
                cwd=".",
            )
            with mock.patch.dict("os.environ", {"INK_SNAP_MAX_MB": "1536"}, clear=False):
                b70_daemon._configure_dashboard_launch(plan_keep, {"host_cache_mb": 2560}, "inkling2")
                self.assertEqual(plan_keep.env.get("INK_SNAP_MAX_MB"), "1536")


class InklingSnapshotBudget815Tests(unittest.TestCase):
    """Wave GF (#815): Inkling snapshot budget estimator, cap/skip reasons, conservative opt-in RAM refusal & doctor."""

    def test_reference_estimator_matches_turind8_receipts(self) -> None:
        # TurinD8 047e5d5ee9 / d5f7063d7c empirical captures: 31680->1229.0, 63740->2231.0, 119600->3976 MiB.
        for tok, exp_mib in ((31680, 1229.0), (63740, 2231.0), (119600, 3976.5)):
            est_b = hr.estimate_inkling_snapshot_bytes(tok, kv="f16")
            self.assertIsNotNone(est_b)
            assert est_b is not None
            self.assertAlmostEqual(est_b / (1024.0 * 1024.0), exp_mib, delta=1.0)
        self.assertIsNone(hr.estimate_inkling_snapshot_bytes(0, kv="f16"))
        self.assertIsNone(hr.estimate_inkling_snapshot_bytes(32768, kv="fp4"))

    def test_model_snapshot_budget_exposes_cap_skip_reason_and_held_bytes(self) -> None:
        # Default 1024 MiB at 32K -> would_exceed_cap=True, cap_skip_reason=estimated_candidate_exceeds_ink_snap_max_mb.
        p_def = hr.plan_multi_replica_host_cache(
            1, {}, mem_available_mib=8192, mem_total_mib=15360, kv="f16", ctx_tokens=31680, arch="inkling2",
        )
        msb_def = p_def.model_snapshot_budget
        self.assertIsNotNone(msb_def)
        assert msb_def is not None
        self.assertEqual(msb_def["effective_env_var"], "INK_SNAP_MAX_MB")
        self.assertEqual(msb_def["effective_cap_mib"], 1024)
        self.assertTrue(msb_def["would_exceed_cap"])
        self.assertEqual(msb_def["cap_skip_reason"], "estimated_candidate_exceeds_ink_snap_max_mb")
        self.assertTrue(msb_def["estimated_candidate_is_lower_bound"])

        # Explicit opt-in 2560 MiB at 64K fits (2231 <= 2560), unless a 500 MiB held file pushes it over!
        p_64k_ok = hr.plan_multi_replica_host_cache(
            1, {"INK_SNAP_MAX_MB": "2560"}, mem_available_mib=8192, mem_total_mib=15360,
            kv="f16", ctx_tokens=63740, arch="inkling2",
        )
        assert p_64k_ok.model_snapshot_budget is not None
        self.assertFalse(p_64k_ok.model_snapshot_budget["would_exceed_cap"])
        self.assertIsNone(p_64k_ok.model_snapshot_budget["cap_skip_reason"])

        p_64k_held = hr.plan_multi_replica_host_cache(
            1, {"INK_SNAP_MAX_MB": "2560"}, mem_available_mib=8192, mem_total_mib=15360,
            kv="f16", ctx_tokens=63740, arch="inkling2",
            held_snapshot_bytes_per_replica=500 * 1024 * 1024,
        )
        assert p_64k_held.model_snapshot_budget is not None
        self.assertTrue(p_64k_held.model_snapshot_budget["would_exceed_cap"])
        self.assertEqual(
            p_64k_held.model_snapshot_budget["cap_skip_reason"],
            "estimated_candidate_plus_held_exceeds_ink_snap_max_mb",
        )

    def test_opt_in_admission_across_1_2_4_6_replicas_and_low_ram_refusal(self) -> None:
        # 1. Single replica 32K opt-in 1536 MiB on ample RAM (6,000 MiB avail): admitted cleanly.
        ok_1x = hr.plan_inkling_opt_in_snapshot_budget(
            1, 31680, {}, mem_available_mib=6000, mem_total_mib=15360,
            requested_opt_in_cap_mib=1536,
        )
        self.assertTrue(ok_1x["admitted"])
        self.assertIsNone(ok_1x["refusal_reason"])
        self.assertTrue(ok_1x["opt_in_applied"])
        self.assertEqual(ok_1x["transient_copy_mib"], 1229)

        # 2. Same 1x 32K opt-in 1536 MiB on tight RAM (3,000 MiB avail; 1536 + 1229 transient + 1024 floor = 3789 > 3000): REFUSED!
        low_1x = hr.plan_inkling_opt_in_snapshot_budget(
            1, 31680, {}, mem_available_mib=3000, mem_total_mib=15360,
            requested_opt_in_cap_mib=1536,
        )
        self.assertFalse(low_1x["admitted"])
        self.assertEqual(low_1x["refusal_reason"], "insufficient_host_ram_headroom")

        # 3. 2/4/6 replicas with 1536 MiB opt-in on 8,192 MiB RAM: 2x fits (3072+1229+1024=5325 <= 8192),
        #    4x & 6x REFUSED (7373+1024=8397 > 8192; 10445+1024=11469 > 8192)!
        for n_rep, exp_admit in ((2, True), (4, False), (6, False)):
            with self.subTest(replicas=n_rep):
                res = hr.plan_inkling_opt_in_snapshot_budget(
                    n_rep, 31680, {}, mem_available_mib=8192, mem_total_mib=15360,
                    requested_opt_in_cap_mib=1536,
                )
                self.assertEqual(res["admitted"], exp_admit)
                if not exp_admit:
                    self.assertEqual(res["refusal_reason"], "insufficient_host_ram_headroom")

        # 4. Respect explicit INK_SNAP=0 (never silently raise or enable!)
        dis = hr.plan_inkling_opt_in_snapshot_budget(
            1, 31680, {"INK_SNAP": "0"}, mem_available_mib=16384, mem_total_mib=32768,
            requested_opt_in_cap_mib=2560,
        )
        self.assertFalse(dis["admitted"])
        self.assertFalse(dis["opt_in_applied"])
        self.assertEqual(dis["refusal_reason"], "snapshots_disabled")

        # 5. No requested_opt_in_cap_mib -> never silently raises default 1024 MiB!
        no_opt = hr.plan_inkling_opt_in_snapshot_budget(
            1, 31680, {}, mem_available_mib=16384, mem_total_mib=32768,
        )
        self.assertFalse(no_opt["admitted"])
        self.assertEqual(no_opt["effective_per_replica_cap_mib"], 1024)
        self.assertEqual(no_opt["refusal_reason"], "estimated_candidate_exceeds_ink_snap_max_mb")

    def test_parse_all_five_inkling_cpp_snapshot_log_formats(self) -> None:
        held = hr.parse_inkling_snapshot_log_line(
            "[b70_engine] cache: 31680 positions held from /tmp/prefix.ink (1229.0 MiB; 0.412 s) "
            "held_bytes=1288700000 auto_enabled=1 auto_limit_bytes=2684354560 auto_remaining_bytes=1395654560"
        )
        assert held is not None
        self.assertEqual(held["event"], "held_file")
        self.assertEqual(held["held_bytes"], 1288700000)
        self.assertTrue(held["auto_enabled"])
        self.assertEqual(held["auto_remaining_bytes"], 1395654560)

        kept = hr.parse_inkling_snapshot_log_line(
            "[b70_engine] snapshot: 63740 positions kept (2231.0 MiB, 0.545 s)"
        )
        assert kept is not None
        self.assertEqual(kept["event"], "kept")
        self.assertEqual(kept["positions"], 63740)
        self.assertAlmostEqual(kept["candidate_mib"], 2231.0)

        rest = hr.parse_inkling_snapshot_log_line(
            "[b70_engine] snapshot: 63740 of 64003 prompt positions restored in 0.249 s"
        )
        assert rest is not None
        self.assertEqual(rest["event"], "restored")
        self.assertEqual(rest["restored_positions"], 63740)
        self.assertEqual(rest["prompt_positions"], 64003)

        skip_cap = hr.parse_inkling_snapshot_log_line(
            "[b70_engine] snapshot: 31680 positions not kept (1229.0 MiB exceeds INK_SNAP_MAX_MB)"
        )
        assert skip_cap is not None
        self.assertEqual(skip_cap["skip_reason"], "exceeds_ink_snap_max_mb")
        self.assertFalse(skip_cap["with_held_file"])

        skip_held = hr.parse_inkling_snapshot_log_line(
            "[b70_engine] snapshot: 63740 positions not kept (2231.0 MiB with the held cache file exceeds INK_SNAP_MAX_MB)"
        )
        assert skip_held is not None
        self.assertEqual(skip_held["skip_reason"], "exceeds_ink_snap_max_mb_with_held_file")
        self.assertTrue(skip_held["with_held_file"])

        skip_res = hr.parse_inkling_snapshot_log_line(
            "[b70_engine] snapshot: skipped (31680 positions, host reservation failed)"
        )
        assert skip_res is not None
        self.assertEqual(skip_res["skip_reason"], "host_reservation_failed")

    def test_doctor_host_cache_env_summary_clarifies_knob(self) -> None:
        from b70_cli import hardware as b70_hw

        s_def = b70_hw.read_host_cache_env_summary({})
        self.assertEqual(s_def["inkling_effective_knob"], "INK_SNAP_MAX_MB")
        self.assertIn("1024 MiB default", s_def["inkling_effective_summary"])

        s_fwd = b70_hw.read_host_cache_env_summary({"B70_HOST_CACHE_MB": "2560"})
        self.assertIn("2560 MiB (forwarded from B70_HOST_CACHE_MB)", s_fwd["inkling_effective_summary"])

        s_exp = b70_hw.read_host_cache_env_summary({"B70_HOST_CACHE_MB": "2560", "INK_SNAP_MAX_MB": "1536"})
        self.assertIn("1536 MiB (explicit INK_SNAP_MAX_MB)", s_exp["inkling_effective_summary"])

        s_dis = b70_hw.read_host_cache_env_summary({"INK_SNAP": "0"})
        self.assertEqual(s_dis["inkling_effective_knob"], "INK_SNAP")
        self.assertIn("disabled", s_dis["inkling_effective_summary"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
