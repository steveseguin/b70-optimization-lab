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
import sys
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
        # Explicit 0 via B70_HOST_CACHE_MB=0 or B70_HOST_CACHE=0/false/off/no -> disabled cleanly.
        for env in (
            {"B70_HOST_CACHE_MB": "0"},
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

        # Malformed B70_HOST_CACHE_MB values flagged as invalid_config and conservatively budgeted at 1024 MiB.
        for bad in ("-1", "abc", "1_024", "1024.5", "1024M"):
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

        #    - B70_HOST_CACHE_MB exact empty "" == unset; whitespace-only "   " & trailing/leading space "448 "/" 448" == invalid (1024 fallback).
        self.assertEqual(hr.parse_host_cache_env_mib({"B70_HOST_CACHE_MB": ""}), (None, False, None))
        self.assertEqual(hr.detect_host_cache_cap_source({"B70_HOST_CACHE_MB": ""}), "default")
        for bad_ws in ("   ", "448 ", " 448", "\t448"):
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

    def test_static_zero_sleep_hygiene(self) -> None:
        for path in (
            _REPO_ROOT / "arcane" / "serve" / "host_ram.py",
            Path(__file__).resolve(),
        ):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "sleep":
                    self.fail(f"{path.name}: forbidden .sleep() call at line {node.lineno}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
