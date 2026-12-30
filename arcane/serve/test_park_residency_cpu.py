"""CPU-only tests for Wave-H1B warm anonymous-RAM PARK/UNPARK residency and worker wire framing."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
import sys
import threading
import unittest

_SERVE_DIR = str(Path(__file__).resolve().parent)
if _SERVE_DIR not in sys.path:
    sys.path.insert(0, _SERVE_DIR)

if __package__:
    from . import residency as res
    from . import universal_server as server
else:
    import residency as res
    import universal_server as server

MIB = 1024 * 1024


class _Report:
    available = True
    offline_blocks: list[int] = []
    cmdline_has_badram_persistence = True
    warnings: list[str] = []
    error = ""

    def to_dict(self) -> dict:
        return {"available": True}


class FakeParkPool:
    def __init__(self, spec: res.ModelSpec, *, mem_box: list[int] | None = None,
                 ram_reclaimed_mib: int = 0, park_bytes: int | None = None) -> None:
        self.spec = spec
        self.mem_box = mem_box
        self.ram_reclaimed_mib = ram_reclaimed_mib
        self.park_bytes = spec.effective_host_ram_mib() * MIB if park_bytes is None else park_bytes
        self.park_capable = True
        self.park_error: Exception | None = None
        self.unpark_error: Exception | None = None
        self.parked = False
        self.closed = False
        self.retired = False
        self.last_unpark_was_retired: bool | None = None
        self.park_calls = 0
        self.unpark_calls = 0
        self.close_calls = 0
        self.primary = SimpleNamespace(engine=SimpleNamespace(slots=1))
        self.replicas = [self.primary]

    def supports_park(self) -> bool:
        return self.park_capable

    def park(self, timeout_s: float = 30.0) -> tuple[int, float]:
        self.park_calls += 1
        if self.park_error is not None:
            raise self.park_error
        self.parked = True
        return self.park_bytes, 3.5

    def unpark(self, timeout_s: float = 30.0) -> float:
        self.unpark_calls += 1
        if self.unpark_error is not None:
            was_retired = self.all_retired()
            self.last_unpark_was_retired = was_retired
            self.close()
            raise self.unpark_error
        self.last_unpark_was_retired = None
        self.parked = False
        return 4.5

    def close(self) -> None:
        if not self.closed and self.mem_box is not None:
            self.mem_box[0] += self.ram_reclaimed_mib
        self.closed = True
        self.parked = False
        self.close_calls += 1

    def all_retired(self) -> bool:
        return self.retired

    def acquire(self, *args, **kwargs):
        return self.primary

    def release(self, replica, gen_tokens=None) -> None:
        return None

    def health_summary(self) -> dict:
        return {}


class Harness:
    def __init__(self, specs: tuple[res.ModelSpec, ...], budget: res.BudgetConfig,
                 mem_mib: int = 32768, swap_mib: int = 100) -> None:
        self.mem_box = [mem_mib]
        self.swap_box = [swap_mib]
        self.pools: dict[str, list[FakeParkPool]] = {s.id: [] for s in specs}
        self.ram_reclaim: dict[str, int] = {}
        self.spawn_calls: list[str] = []

        def spawn(spec: res.ModelSpec):
            self.spawn_calls.append(spec.id)
            pool = FakeParkPool(spec, mem_box=self.mem_box,
                                ram_reclaimed_mib=self.ram_reclaim.get(spec.id, 0))
            self.pools[spec.id].append(pool)
            return {"pool": pool, "measured_vram_mib": spec.vram_est_mib}

        cfg = res.StudioConfig(models=specs, budget=budget)
        self.reg = res.ModelRegistry(
            cfg, spawn,
            mem_available_mib_fn=lambda: self.mem_box[0],
            swap_used_mib_fn=lambda: self.swap_box[0],
            ram_integrity_fn=lambda: _Report(),
        )

    def close(self) -> None:
        self.reg.close()


def _spec(mid: str, *, card: str = "0", vram: int = 20000, host: int = 4096, pin: bool = False) -> res.ModelSpec:
    return res.ModelSpec(id=mid, kind="llm", card=card, vram_est_mib=vram, host_ram_est_mib=host, pin=pin)


class ParkResidencyTests(unittest.TestCase):
    def _harness(self, specs, budget: res.BudgetConfig, mem_mib: int = 32768, swap_mib: int = 100) -> Harness:
        h = Harness(tuple(specs), budget, mem_mib=mem_mib, swap_mib=swap_mib)
        self.addCleanup(h.close)
        return h

    def test_idle_ready_model_parks_and_releases_vram_accounting(self):
        budget = res.BudgetConfig(card_total_mib=32768, warm_ram_budget_mib=16384)
        h = self._harness([_spec("a", vram=20000, host=4096), _spec("b", vram=20000, host=4096)],
                          budget, mem_mib=65536)
        ea = h.reg.ensure_loaded(h.reg.resolve("a"))
        pool_a = h.pools["a"][0]
        self.assertEqual(ea.state, "ready")
        self.assertGreater(h.reg.health_summary()["models"]["a"]["vram_mib"], 0)

        # Loading b on the same card requires VRAM: a parks instead of dying.
        eb = h.reg.ensure_loaded(h.reg.resolve("b"))
        self.assertEqual(eb.state, "ready")
        self.assertEqual(ea.state, "parked")
        self.assertFalse(pool_a.closed)
        self.assertTrue(pool_a.parked)
        self.assertEqual(pool_a.park_calls, 1)
        self.assertEqual(ea.parked_bytes, 4096 * MIB)

        summary = h.reg.health_summary()
        self.assertEqual(summary["models"]["a"]["state"], "parked")
        self.assertEqual(summary["models"]["a"]["vram_mib"], 0)
        self.assertEqual(summary["models"]["a"]["parked_bytes"], 4096 * MIB)
        self.assertEqual(summary["host_ram_budget"]["parked_ram_mib"], 4096)
        self.assertFalse(h.reg._resident(ea))
        self.assertIs(ea.pool, pool_a)
        self.assertIsNone(h.reg._shortfall(eb))

    def test_acquire_parked_model_unparks_without_cold_respawn(self):
        budget = res.BudgetConfig(card_total_mib=32768, warm_ram_budget_mib=16384)
        h = self._harness([_spec("a", vram=20000, host=4096), _spec("b", vram=20000, host=4096)],
                          budget, mem_mib=65536)
        h.reg.ensure_loaded(h.reg.resolve("a"))
        h.reg.ensure_loaded(h.reg.resolve("b"))
        ea = h.reg.resolve("a")
        self.assertEqual(ea.state, "parked")
        pool_a = h.pools["a"][0]
        spawn_count_before = list(h.spawn_calls)

        lease = h.reg.acquire("a")
        try:
            self.assertIs(lease[0], ea)
            self.assertEqual(ea.state, "ready")
            self.assertEqual(ea.parked_bytes, 0)
            self.assertEqual(ea.pool, pool_a)
            self.assertEqual(pool_a.unpark_calls, 1)
            self.assertFalse(pool_a.closed)
            self.assertEqual(h.spawn_calls, spawn_count_before)
            summary = h.reg.health_summary()
            self.assertEqual(summary["models"]["a"]["parked_bytes"], 0)
            # Unparking a into the same VRAM frees b by parking b; parked_ram_mib tracks whichever is parked.
            expected_parked_mib = 4096 if h.reg.resolve("b").state == "parked" else 0
            self.assertEqual(summary["host_ram_budget"]["parked_ram_mib"], expected_parked_mib)
        finally:
            h.reg.release(lease[0], lease[1], handle=lease.handle)
        self.assertEqual(h.reg._vram_mib(ea), 20000)

    def test_warm_ram_budget_double_count_fix_and_ceiling(self):
        budget = res.BudgetConfig(
            card_total_mib=131072, mem_available_floor_mib=8192, warm_ram_budget_mib=4096)
        specs = [_spec("p", card="0", vram=4096, host=4096), _spec("m", card="1", vram=4096, host=4096)]
        h = self._harness(specs, budget, mem_mib=32768)
        ep = h.reg.ensure_loaded(h.reg.resolve("p"))
        pool_p = h.pools["p"][0]
        # Simulate exact reported anonymous bytes that round up to 3000 MiB (ceiling MiB).
        pool_p.park_bytes = 2999 * MIB + 1
        with h.reg._lock:
            ep.state = "draining"
        h.reg._maybe_park(ep)
        self.assertEqual(ep.state, "parked")
        self.assertEqual(h.reg._parked_ram_mib(), 3000)

        em = h.reg.resolve("m")
        # Remaining warm headroom = max(0, 4096 - 3000) = 1096 MiB, NOT the full 4096 MiB.
        boundary = 8192 + 1096 + 4096
        h.mem_box[0] = boundary - 1
        short = h.reg._shortfall(em)
        self.assertIsNotNone(short)
        self.assertEqual(short[0], "insufficient_host_ram")
        h.mem_box[0] = boundary
        self.assertIsNone(h.reg._shortfall(em))
        summary = h.reg.health_summary()
        self.assertEqual(summary["host_ram_budget"]["parked_ram_mib"], 3000)
        self.assertEqual(summary["host_ram_budget"]["warm_ram_budget_mib"], 4096)

        # Over-subscribed warm slabs clamp remaining headroom at zero.
        pool_p.parked = False
        ep.parked_bytes = 6000 * MIB
        h.mem_box[0] = 8192 + 4096
        self.assertIsNone(h.reg._shortfall(em))
        h.mem_box[0] -= 1
        self.assertIsNotNone(h.reg._shortfall(em))

    def test_tight_host_ram_evicts_parked_before_killing_ready(self):
        budget = res.BudgetConfig(
            card_total_mib=32768, warm_ram_budget_mib=8192, mem_available_floor_mib=4096)
        specs = [
            _spec("p", card="0", vram=20000, host=4096),
            _spec("v", card="0", vram=20000, host=4096),  # forces p to park on card 0
            _spec("r", card="1", vram=20000, host=4096),  # stays live and ready on card 1
            _spec("h", card="2", vram=20000, host=6144),  # needs host RAM on fresh card 2
        ]
        h = self._harness(specs, budget, mem_mib=65536)
        h.ram_reclaim["p"] = 8192  # freeing p's slabs returns 8192 MiB to MemAvailable
        ep = h.reg.ensure_loaded(h.reg.resolve("p"))
        pool_p = h.pools["p"][0]
        h.reg.ensure_loaded(h.reg.resolve("r"))
        h.reg.ensure_loaded(h.reg.resolve("v"))
        self.assertEqual(ep.state, "parked")
        pool_r = h.reg.resolve("r").pool
        pool_v = h.reg.resolve("v").pool

        # h needs 6144 above floor 4096 + remaining warm (8192 - 4096 = 4096) -> needs available >= 14336.
        # Set available so evicting p (+8192 -> 16384) fits h, but without evicting p it fails.
        h.mem_box[0] = 14000
        eh = h.reg.ensure_loaded(h.reg.resolve("h"))
        self.assertEqual(eh.state, "ready")
        self.assertTrue(pool_p.closed)
        self.assertIsNone(ep.pool)
        self.assertEqual(ep.state, "cold")
        self.assertEqual(ep.parked_bytes, 0)
        self.assertFalse(pool_r.closed)
        self.assertFalse(pool_v.closed)
        self.assertEqual(h.reg.resolve("r").state, "ready")
        self.assertEqual(h.reg.resolve("v").state, "ready")

    def test_park_failure_closes_pool_cleanly(self):
        budget = res.BudgetConfig(card_total_mib=32768, warm_ram_budget_mib=16384)
        h = self._harness([_spec("a", vram=20000, host=4096), _spec("b", vram=20000, host=4096)],
                          budget, mem_mib=65536)
        ea = h.reg.ensure_loaded(h.reg.resolve("a"))
        pool_a = h.pools["a"][0]
        pool_a.park_error = RuntimeError("simulated PARK failure")

        eb = h.reg.ensure_loaded(h.reg.resolve("b"))
        self.assertEqual(eb.state, "ready")
        self.assertEqual(pool_a.park_calls, 1)
        self.assertTrue(pool_a.closed)
        self.assertGreaterEqual(pool_a.close_calls, 1)
        self.assertIsNone(ea.pool)
        self.assertEqual(ea.state, "cold")
        self.assertEqual(ea.parked_bytes, 0)
        self.assertEqual(h.reg.health_summary()["models"]["a"]["vram_mib"], 0)
        self.assertNotEqual(ea.state, "parked")

    def test_unpark_failure_closes_broken_pool_and_cold_spawns(self):
        budget = res.BudgetConfig(card_total_mib=32768, warm_ram_budget_mib=16384)
        h = self._harness([_spec("a", vram=20000, host=4096), _spec("b", vram=20000, host=4096)],
                          budget, mem_mib=65536)
        h.reg.ensure_loaded(h.reg.resolve("a"))
        h.reg.ensure_loaded(h.reg.resolve("b"))
        ea = h.reg.resolve("a")
        self.assertEqual(ea.state, "parked")
        broken_pool = h.pools["a"][0]
        broken_pool.unpark_error = RuntimeError("@@ERR checksum_mismatch")
        # ReplicaPool closes on UNPARK failure; closing may make all_retired() report True even when the
        # workers were live before close. last_unpark_was_retired=False recorded before close() disambiguates.
        orig_close = broken_pool.close

        def close_marks_retired():
            orig_close()
            broken_pool.retired = True

        broken_pool.close = close_marks_retired

        make_room_calls = []
        orig_make_room = h.reg._make_room

        def tracking_make_room(entry, cancel_event=None):
            make_room_calls.append(entry.spec.id)
            return orig_make_room(entry, cancel_event)

        h.reg._make_room = tracking_make_room
        room_calls_before = len(make_room_calls)

        lease = h.reg.acquire("a")
        try:
            self.assertEqual(ea.state, "ready")
            self.assertTrue(broken_pool.closed)
            self.assertGreaterEqual(broken_pool.close_calls, 1)
            self.assertIs(broken_pool.last_unpark_was_retired, False)
            self.assertEqual(ea.parked_bytes, 0)
            self.assertEqual(len(h.pools["a"]), 2)
            self.assertIsNot(ea.pool, broken_pool)
            self.assertFalse(h.pools["a"][1].closed)
            self.assertEqual(h.spawn_calls, ["a", "b", "a"])
            # P1-2: cold fallback after failed unpark must re-run _make_room (not skip straight to _spawn).
            self.assertGreater(len(make_room_calls), room_calls_before)
        finally:
            h.reg.release(lease[0], lease[1], handle=lease.handle)

    def test_unpark_retired_pool_raises_unavailable_without_cold_spawn(self):
        budget = res.BudgetConfig(card_total_mib=32768, warm_ram_budget_mib=16384)
        h = self._harness([_spec("a", vram=20000, host=4096)], budget, mem_mib=65536)
        h.reg.ensure_loaded(h.reg.resolve("a"))
        ea = h.reg.resolve("a")
        with h.reg._lock:
            ea.state = "draining"
        h.reg._maybe_park(ea)
        self.assertEqual(ea.state, "parked")
        pool_a = h.pools["a"][0]

        def retiring_unpark(timeout_s: float = 30.0):
            pool_a.unpark_calls += 1
            pool_a.retired = True
            pool_a.last_unpark_was_retired = pool_a.all_retired()
            pool_a.close()
            raise RuntimeError("engine exited during unpark")

        pool_a.unpark = retiring_unpark
        with self.assertRaises(res.ModelUnavailableError):
            h.reg.ensure_loaded(ea)
        self.assertIs(pool_a.last_unpark_was_retired, True)
        self.assertEqual(ea.state, "error")
        self.assertEqual(ea.error, res._RETIRED)
        self.assertEqual(ea.parked_bytes, 0)
        self.assertEqual(h.spawn_calls, ["a"])

    def test_unpark_cold_fallback_preserves_error_and_checks_cancel_and_mem(self):
        budget = res.BudgetConfig(card_total_mib=32768, warm_ram_budget_mib=16384)

        def parked_harness():
            h = self._harness([_spec("a", vram=20000, host=4096)], budget, mem_mib=65536)
            h.reg.ensure_loaded(h.reg.resolve("a"))
            ea = h.reg.resolve("a")
            with h.reg._lock:
                ea.state = "draining"
            h.reg._maybe_park(ea)
            self.assertEqual(ea.state, "parked")
            pool_a = h.pools["a"][0]
            pool_a.unpark_error = RuntimeError("@@ERR checksum_mismatch")
            return h, ea, pool_a

        # _make_room must re-check memory after the failed unpark: host RAM drops while unpark runs.
        h, ea, pool_a = parked_harness()
        orig_failing_unpark = pool_a.unpark

        def drop_ram_then_fail(timeout_s: float = 30.0):
            try:
                orig_failing_unpark(timeout_s)
            finally:
                h.mem_box[0] = 2000

        pool_a.unpark = drop_ram_then_fail
        with self.assertRaises(res.BudgetExceededError):
            h.reg.ensure_loaded(ea)
        self.assertEqual(pool_a.unpark_calls, 1)
        self.assertEqual(ea.state, "cold")
        self.assertEqual(h.spawn_calls, ["a"])

        # Cancellation after unpark failure is honored before cold spawn.
        h2, ea2, pool_a2 = parked_harness()
        cancel = threading.Event()

        def cancel_then_fail(timeout_s: float = 30.0):
            cancel.set()
            return orig_failing_unpark.__get__(pool_a2, type(pool_a2))(timeout_s)

        pool_a2.unpark = cancel_then_fail
        with self.assertRaises(res.RequestCancelledError):
            h2.reg.ensure_loaded(ea2, cancel_event=cancel)
        self.assertEqual(h2.spawn_calls, ["a"])

        # If _unload leaves the entry in state == "error" (e.g. cleanup failure), _RETIRED is never overwritten.
        h3, ea3, pool_a3 = parked_harness()
        orig_unload = h3.reg._unload

        def failing_unload(entry, state="cold", **kwargs):
            orig_unload(entry, state, **kwargs)
            with h3.reg._lock:
                entry.state = "error"
                entry.error = res._RETIRED

        h3.reg._unload = failing_unload
        with self.assertRaises(res.ModelUnavailableError):
            h3.reg.ensure_loaded(ea3)
        self.assertEqual(ea3.state, "error")
        self.assertEqual(ea3.error, res._RETIRED)
        self.assertEqual(h3.spawn_calls, ["a"])

    def test_unpark_base_exception_unloads_pool_and_clears_parked_bytes(self):
        budget = res.BudgetConfig(card_total_mib=32768, warm_ram_budget_mib=16384)
        h = self._harness([_spec("a", vram=20000, host=4096)], budget, mem_mib=65536)
        h.reg.ensure_loaded(h.reg.resolve("a"))
        ea = h.reg.resolve("a")
        with h.reg._lock:
            ea.state = "draining"
        h.reg._maybe_park(ea)
        self.assertEqual(ea.state, "parked")
        pool_a = h.pools["a"][0]

        def interrupt_unpark(timeout_s: float = 30.0):
            raise KeyboardInterrupt()

        pool_a.unpark = interrupt_unpark
        with self.assertRaises(KeyboardInterrupt):
            h.reg.ensure_loaded(ea)
        self.assertTrue(pool_a.closed)
        self.assertEqual(ea.parked_bytes, 0)
        self.assertEqual(ea.state, "cold")
        self.assertEqual(h.spawn_calls, ["a"])

    def test_swap_growth_exceeded_never_parks_or_evicts(self):
        budget = res.BudgetConfig(
            card_total_mib=32768, warm_ram_budget_mib=32768, max_swap_growth_mib=0)
        h = self._harness([_spec("a", vram=20000, host=4096), _spec("b", vram=20000, host=4096)],
                          budget, mem_mib=65536, swap_mib=100)
        ea = h.reg.ensure_loaded(h.reg.resolve("a"))
        pool_a = h.pools["a"][0]
        h.swap_box[0] = 100 + 512  # growth of 512 MiB above baseline 100

        with self.assertRaises(res.BudgetExceededError) as ctx:
            h.reg.ensure_loaded(h.reg.resolve("b"))
        self.assertEqual(ctx.exception.reason, "swap_growth_exceeded")
        self.assertEqual(ea.state, "ready")
        self.assertEqual(pool_a.park_calls, 0)
        self.assertFalse(pool_a.closed)
        self.assertIs(ea.pool, pool_a)
        self.assertEqual(h.pools["b"], [])

    def test_park_disabled_when_warm_budget_zero(self):
        budget = res.BudgetConfig(card_total_mib=32768, warm_ram_budget_mib=0)
        h = self._harness([_spec("a", vram=20000, host=4096), _spec("b", vram=20000, host=4096)],
                          budget, mem_mib=65536)
        ea = h.reg.ensure_loaded(h.reg.resolve("a"))
        pool_a = h.pools["a"][0]
        h.reg.ensure_loaded(h.reg.resolve("b"))
        self.assertEqual(pool_a.park_calls, 0)
        self.assertTrue(pool_a.closed)
        self.assertEqual(ea.state, "cold")


    def test_simultaneous_vram_and_host_ram_shortfall_unloads_never_parks(self):
        budget = res.BudgetConfig(
            card_total_mib=32768, mem_available_floor_mib=8192, warm_ram_budget_mib=16384)
        specs = [_spec("a", vram=20000, host=4096), _spec("b", vram=20000, host=4096)]
        h = self._harness(specs, budget, mem_mib=65536)
        ea = h.reg.ensure_loaded(h.reg.resolve("a"))
        pool_a = h.pools["a"][0]
        pool_a.ram_reclaimed_mib = 12000
        # Both VRAM (card 0 has only 20000 MiB model a) and host RAM (need 24576 + 4096) are short.
        h.mem_box[0] = 20000
        short = h.reg._shortfall(h.reg.resolve("b"))
        self.assertIsNotNone(short)
        self.assertEqual(short[0], "insufficient_host_ram")

        eb = h.reg.ensure_loaded(h.reg.resolve("b"))
        self.assertEqual(eb.state, "ready")
        self.assertEqual(pool_a.park_calls, 0)
        self.assertFalse(pool_a.parked)
        self.assertTrue(pool_a.closed)
        self.assertEqual(ea.state, "cold")
        self.assertEqual(ea.parked_bytes, 0)

        # Direct _maybe_park host-RAM headroom re-check also refuses to park into a short host.
        h2 = self._harness([_spec("x", vram=20000, host=4096)], budget, mem_mib=65536)
        ex = h2.reg.ensure_loaded(h2.reg.resolve("x"))
        pool_x = h2.pools["x"][0]
        with h2.reg._lock:
            ex.state = "draining"
        h2.mem_box[0] = 20000
        h2.reg._maybe_park(ex)
        self.assertEqual(pool_x.park_calls, 0)
        self.assertEqual(ex.state, "draining")

    def test_unpark_does_not_double_count_own_host_ram(self):
        budget = res.BudgetConfig(
            card_total_mib=32768, mem_available_floor_mib=8192, warm_ram_budget_mib=16384)
        specs = [_spec("a", vram=20000, host=4096), _spec("b", card="1", vram=20000, host=4096)]
        h = self._harness(specs, budget, mem_mib=65536)
        h.reg.ensure_loaded(h.reg.resolve("a"))
        # Park a directly so b stays on card 1 and card 0 VRAM is free for a's unpark.
        ea = h.reg.resolve("a")
        with h.reg._lock:
            ea.state = "draining"
        h.reg._maybe_park(ea)
        self.assertEqual(ea.state, "parked")
        pool_a = h.pools["a"][0]

        # a's 4096 MiB of slabs are already deducted from MemAvailable. A cold load would need
        # 8192 + 16384 + 4096 = 28672 MiB; unparking a only needs the 8192 MiB floor.
        h.mem_box[0] = 10000
        self.assertIsNone(h.reg._shortfall(ea))
        h.mem_box[0] = 8191
        short = h.reg._shortfall(ea)
        self.assertIsNotNone(short)
        self.assertEqual(short[0], "insufficient_host_ram")
        h.mem_box[0] = 10000

        spawn_before = list(h.spawn_calls)
        h.reg.ensure_loaded(ea)
        self.assertEqual(ea.state, "ready")
        self.assertEqual(pool_a.unpark_calls, 1)
        self.assertFalse(pool_a.closed)
        self.assertEqual(ea.parked_bytes, 0)
        self.assertEqual(h.spawn_calls, spawn_before)

    def test_dead_parked_all_retired_and_unpark_death(self):
        budget = res.BudgetConfig(card_total_mib=32768, warm_ram_budget_mib=16384)
        h = self._harness([_spec("a", vram=20000, host=4096)], budget, mem_mib=65536)
        ea = h.reg.ensure_loaded(h.reg.resolve("a"))
        pool_a = h.pools["a"][0]
        ea.last_used_s = h.reg._clock()
        # Park directly so no second model is needed.
        with h.reg._lock:
            ea.state = "draining"
        h.reg._maybe_park(ea)
        self.assertEqual(ea.state, "parked")

        pool_a.retired = True
        summary = h.reg.health_summary()
        self.assertEqual(summary["status"], "error")
        self.assertEqual(h.reg.all_retired(), ["a"])
        with self.assertRaises(res.ModelUnavailableError):
            h.reg.ensure_loaded(ea)
        self.assertEqual(ea.state, "error")
        self.assertEqual(ea.error, res._RETIRED)
        self.assertTrue(pool_a.closed)
        self.assertEqual(ea.parked_bytes, 0)
        self.assertIsNone(ea.pool)
        self.assertEqual(h.spawn_calls, ["a"])

        # Dying mid-unpark (all_retired only after unpark raises) also surfaces retired error, no respawn.
        h2 = self._harness([_spec("b", vram=20000, host=4096)], budget, mem_mib=65536)
        eb = h2.reg.ensure_loaded(h2.reg.resolve("b"))
        pool_b = h2.pools["b"][0]
        with h2.reg._lock:
            eb.state = "draining"
        h2.reg._maybe_park(eb)
        self.assertEqual(eb.state, "parked")

        def die_during_unpark(timeout_s: float = 30.0):
            pool_b.retired = True
            raise RuntimeError("engine exited during unpark")

        pool_b.unpark = die_during_unpark
        with self.assertRaises(res.ModelUnavailableError):
            h2.reg.ensure_loaded(eb)
        self.assertEqual(eb.state, "error")
        self.assertEqual(eb.error, res._RETIRED)
        self.assertTrue(pool_b.closed)
        self.assertEqual(eb.parked_bytes, 0)
        self.assertEqual(h2.spawn_calls, ["b"])

        # A live unpark failure on a dead pool found by _drop_retired also stays retired error.
        h3 = self._harness([_spec("c", vram=20000, host=4096)], budget, mem_mib=65536)
        ec = h3.reg.ensure_loaded(h3.reg.resolve("c"))
        pool_c = h3.pools["c"][0]
        with h3.reg._lock:
            ec.state = "draining"
        h3.reg._maybe_park(ec)
        pool_c.retired = True
        self.assertEqual(h3.reg._drop_retired(), ["c"])
        self.assertEqual(ec.state, "error")
        self.assertTrue(pool_c.closed)
        self.assertEqual(ec.parked_bytes, 0)

    def test_reg_close_and_reap_idle_free_parked_pools(self):
        budget = res.BudgetConfig(card_total_mib=32768, warm_ram_budget_mib=16384)
        spec_a = res.ModelSpec(id="a", kind="llm", card="0", vram_est_mib=20000, host_ram_est_mib=4096,
                              idle_ttl_s=10.0)
        spec_b = res.ModelSpec(id="b", kind="llm", card="0", vram_est_mib=20000, host_ram_est_mib=4096,
                              idle_ttl_s=10.0)
        h = self._harness([spec_a, spec_b], budget, mem_mib=65536)
        h.reg.ensure_loaded(h.reg.resolve("a"))
        h.reg.ensure_loaded(h.reg.resolve("b"))
        ea = h.reg.resolve("a")
        self.assertEqual(ea.state, "parked")
        pool_a = h.pools["a"][0]
        self.assertFalse(pool_a.closed)

        # Parked model past idle_ttl_s is unloaded (freeing anonymous RAM), not kept forever.
        eb = h.reg.resolve("b")
        ea.last_used_s -= 100.0
        reaped = h.reg.reap_idle()
        self.assertEqual(reaped, ["a"])
        self.assertTrue(pool_a.closed)
        self.assertEqual(ea.state, "cold")
        self.assertEqual(ea.parked_bytes, 0)
        self.assertEqual(eb.state, "ready")

        # Park b again and close the whole registry: parked pool must close.
        pool_b = eb.pool
        h2 = self._harness([_spec("x", vram=20000, host=4096), _spec("y", vram=20000, host=4096)],
                           budget, mem_mib=65536)
        h2.reg.ensure_loaded(h2.reg.resolve("x"))
        h2.reg.ensure_loaded(h2.reg.resolve("y"))
        ex = h2.reg.resolve("x")
        pool_x = h2.pools["x"][0]
        self.assertEqual(ex.state, "parked")
        h2.reg.close()
        self.assertTrue(pool_x.closed)
        self.assertEqual(ex.state, "cold")
        self.assertEqual(ex.parked_bytes, 0)
        self.assertIsNone(ex.pool)
        self.assertFalse(pool_b.closed)  # other registry unaffected

    def test_park_base_exception_and_unload_failure_clear_parked_bytes(self):
        budget = res.BudgetConfig(card_total_mib=32768, warm_ram_budget_mib=16384)
        h = self._harness([_spec("a", vram=20000, host=4096)], budget, mem_mib=65536)
        ea = h.reg.ensure_loaded(h.reg.resolve("a"))
        pool_a = h.pools["a"][0]
        pool_a.park_error = KeyboardInterrupt()
        with h.reg._lock:
            ea.state = "draining"
        with self.assertRaises(KeyboardInterrupt):
            h.reg._maybe_park(ea)
        self.assertTrue(pool_a.closed)
        self.assertEqual(ea.parked_bytes, 0)
        self.assertEqual(ea.state, "cold")

        # _unload failure still clears stale parked_bytes.
        eb_h = self._harness([_spec("b", vram=20000, host=4096)], budget, mem_mib=65536)
        eb = eb_h.reg.ensure_loaded(eb_h.reg.resolve("b"))
        pool_b = eb_h.pools["b"][0]
        eb.parked_bytes = 4096 * MIB

        def bad_close():
            raise RuntimeError("close failed")

        pool_b.close = bad_close
        with self.assertRaises(RuntimeError):
            eb_h.reg._unload(eb)
        self.assertEqual(eb.parked_bytes, 0)
        self.assertEqual(eb.state, "error")

    def test_maybe_park_mem_available_failure_keeps_draining_until_unloaded(self):
        budget = res.BudgetConfig(card_total_mib=32768, warm_ram_budget_mib=16384)
        for exc in (RuntimeError("meminfo missing"), OSError("procfs read error")):
            h = self._harness([_spec("a", vram=20000, host=4096)], budget, mem_mib=65536)
            ea = h.reg.ensure_loaded(h.reg.resolve("a"))
            pool_a = h.pools["a"][0]
            with h.reg._lock:
                ea.state = "draining"

            def raise_mem(_exc=exc):
                raise _exc

            h.reg._mem_available = raise_mem
            h.reg._maybe_park(ea)
            # Keep "draining" so a concurrent acquire() cannot grab a lease before _make_room() unloads it.
            self.assertEqual(ea.state, "draining")
            self.assertIs(ea.pool, pool_a)
            self.assertEqual(pool_a.park_calls, 0)
            self.assertFalse(pool_a.closed)

        # Full _make_room() path when _mem_available() succeeds in _shortfall() then fails inside _maybe_park()
        # unloads cleanly without stranding or leaking.
        h_full = self._harness([_spec("a", vram=20000, host=4096), _spec("b", vram=20000, host=4096)],
                               budget, mem_mib=65536)
        ea_full = h_full.reg.ensure_loaded(h_full.reg.resolve("a"))
        pool_full = h_full.pools["a"][0]
        calls = []

        def flaky_mem() -> int:
            calls.append(1)
            if len(calls) == 2:
                raise OSError("procfs read error")
            return 65536

        h_full.reg._mem_available = flaky_mem
        h_full.reg._make_room(h_full.reg.entries["b"])
        self.assertTrue(pool_full.closed)
        self.assertEqual(ea_full.state, "cold")
        self.assertEqual(pool_full.park_calls, 0)

        # BaseException (e.g. KeyboardInterrupt) from _mem_available unloads cleanly.
        h2 = self._harness([_spec("b", vram=20000, host=4096)], budget, mem_mib=65536)
        eb = h2.reg.ensure_loaded(h2.reg.resolve("b"))
        pool_b = h2.pools["b"][0]
        with h2.reg._lock:
            eb.state = "draining"

        def raise_interrupt():
            raise KeyboardInterrupt()

        h2.reg._mem_available = raise_interrupt
        with self.assertRaises(KeyboardInterrupt):
            h2.reg._maybe_park(eb)
        self.assertTrue(pool_b.closed)
        self.assertEqual(eb.state, "cold")

    def test_swap_growth_race_inside_maybe_park_raises_swap_reason(self):
        budget = res.BudgetConfig(
            card_total_mib=32768, warm_ram_budget_mib=32768, max_swap_growth_mib=0)
        h = self._harness([_spec("a", vram=20000, host=4096), _spec("b", vram=20000, host=4096)],
                          budget, mem_mib=65536, swap_mib=100)
        ea = h.reg.ensure_loaded(h.reg.resolve("a"))
        pool_a = h.pools["a"][0]

        # Swap stays flat during _shortfall, then grows once _maybe_park re-checks it.
        calls = []

        def flaky_swap() -> int:
            calls.append(1)
            return 100 if len(calls) < 2 else 700

        h.reg._swap_used = flaky_swap
        with self.assertRaises(res.BudgetExceededError) as ctx:
            h.reg.ensure_loaded(h.reg.resolve("b"))
        self.assertEqual(ctx.exception.reason, "swap_growth_exceeded")
        self.assertEqual(pool_a.park_calls, 0)
        self.assertFalse(pool_a.closed)
        self.assertEqual(ea.state, "ready")

class _WireWorker:
    """Duck-typed EngineWorker instance with scripted writes and replies (no OS pipes)."""

    def __init__(self, lines: list[bytes]) -> None:
        self.w = server.EngineWorker.__new__(server.EngineWorker)
        self.w._rx_buf = bytearray()
        self.w.lock = threading.Lock()
        self.w._drain_deadline = None
        self.w._reply_deadline = None
        self.w._stall_timeout = None
        self.w._stdin_closed = False
        self.w.broken = False
        self.w.ready = True
        self.w.proc = SimpleNamespace(poll=lambda: None)
        self.w.arch = "llama"
        self.w.slots = 1
        self.w.mtp = 0
        self.w.dflash = ""
        self.w.native_text_chat = ""
        self.w.observed_spec_kind = None
        self.w.observed_spec_depth = None
        self.w.wide_mtp = False
        self.w.has_native_ctx = True
        self.w._parked = False
        self.w._retired = False
        self.w._supports_park = True
        self.written: list[bytes] = []
        self._lines = list(lines)
        self.w._write_all = self._write
        self.w._readline_bytes = self._read

    def _write(self, data: bytes) -> None:
        self.written.append(data)

    def _read(self) -> bytes:
        if not self._lines:
            raise TimeoutError("Engine drain timed out")
        item = self._lines.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def push(self, line: bytes) -> None:
        self._lines.append(line)


class ParkWireTests(unittest.TestCase):
    def _worker(self, lines: list[bytes]) -> _WireWorker:
        return _WireWorker(lines)

    def test_ready_and_cap_park_flag(self):
        for cap_line, ready_line, expected in (
            (b"@@CAP sampling=1 park=1\n", b"@@READY arch=qwen4 slots=1\n", True),
            (b"@@CAP sampling=1\n", b"@@READY arch=qwen4 slots=1 park=1\n", True),
            (b"@@CAP sampling=1 park=1\n", b"@@READY arch=qwen4 slots=1 park=0\n", False),
            (b"@@CAP sampling=1\n", b"@@READY arch=qwen4 slots=1\n", False),
        ):
            with self.subTest(cap=cap_line, ready=ready_line):
                hw = self._worker([cap_line, ready_line])
                server.EngineWorker._wait_until_ready(hw.w)
                self.assertTrue(hw.w.ready)
                self.assertEqual(hw.w.supports_park(), expected)
                self.assertEqual(hw.w._supports_park, expected)
        bare = server.EngineWorker.__new__(server.EngineWorker)
        self.assertFalse(bare.supports_park())

    def test_park_and_unpark_ok_parsing(self):
        hw = self._worker([b"@@PARKOK 1073741824 12.5\n", b"@@UNPARKOK 8.25\n"])
        hw.w._supports_park = True
        nbytes, ms = hw.w.park()
        self.assertEqual(nbytes, 1073741824)
        self.assertAlmostEqual(ms, 12.5)
        self.assertEqual(hw.written, [b"PARK\n"])
        unpark_ms = hw.w.unpark()
        self.assertAlmostEqual(unpark_ms, 8.25)
        self.assertEqual(hw.written, [b"PARK\n", b"UNPARK\n"])
        self.assertIsNone(hw.w._drain_deadline)

    def test_err_malformed_eof_and_timeout_raise_runtime_error(self):
        bad_park_lines = [
            b"@@ERR parked no_mem\n",
            b"@@PARKOK notbytes 12\n",
            b"@@PARKOK 1024\n",
            b"@@PARKOK 1024 nan\n",
            b"@@WRONG 1024 12\n",
            b"",
        ]
        for reply in bad_park_lines:
            with self.subTest(park_reply=reply):
                hw = self._worker([reply])
                with self.assertRaises(RuntimeError):
                    hw.w.park(timeout_s=0.05)

        # Exhausted script simulates no reply arriving before the deadline.
        hw_empty = self._worker([])
        with self.assertRaises(RuntimeError):
            hw_empty.w.unpark(timeout_s=0.05)

        bad_unpark = [b"@@ERR checksum_mismatch\n", b"@@PARKOK 10 1\n", b"@@UNPARKOK bad\n", b""]
        for reply in bad_unpark:
            with self.subTest(unpark_reply=reply):
                hw = self._worker([reply])
                hw.w._parked = True
                hw.w.ready = False
                with self.assertRaises(RuntimeError):
                    hw.w.unpark(timeout_s=0.05)
        self.assertIsNone(hw.w._drain_deadline)

    def test_replica_pool_park_support_and_busy_rejection(self):
        hw = self._worker([])
        hw.w._supports_park = True
        hw.w.ready = True
        rep = SimpleNamespace(engine=hw.w, in_flight=0, prefixes={})
        pool = server.ReplicaPool.__new__(server.ReplicaPool)
        pool.replicas = [rep]
        pool.lock = threading.Lock()
        self.assertTrue(pool.supports_park())

        hw.w.park = lambda timeout_s=30.0: (4096, 1.25)
        hw.w.unpark = lambda timeout_s=30.0: 2.5
        self.assertEqual(pool.park(), (4096, 1.25))
        self.assertEqual(pool.unpark(), 2.5)

        rep.in_flight = 1
        with self.assertRaises(RuntimeError):
            pool.park()
        rep.in_flight = 0
        hw.w._supports_park = False
        self.assertFalse(pool.supports_park())

    def test_timeout_validation_rejects_inf_nan_and_negative(self):
        for bad in (math.inf, -math.inf, math.nan, -1, -0.25, True, False, 1e308, 86401.0):
            with self.subTest(bad=bad):
                hw = self._worker([b"@@PARKOK 4096 1.0\n", b"@@UNPARKOK 1.0\n"])
                with self.assertRaises(ValueError):
                    hw.w.park(timeout_s=bad)
                with self.assertRaises(ValueError):
                    hw.w.unpark(timeout_s=bad)
                self.assertFalse(hw.w.broken)
                self.assertEqual(hw.written, [])
                pool = server.ReplicaPool.__new__(server.ReplicaPool)
                pool.replicas = []
                pool.lock = threading.Lock()
                with self.assertRaises(ValueError):
                    pool.park(timeout_s=bad)
                with self.assertRaises(ValueError):
                    pool.unpark(timeout_s=bad)

    def test_double_park_and_unpark_when_not_parked_rejected(self):
        hw = self._worker([b"@@PARKOK 1024 1.0\n", b"@@UNPARKOK 1.0\n"])
        with self.assertRaises(RuntimeError):
            hw.w.unpark(timeout_s=1.0)
        self.assertEqual(hw.written, [])
        self.assertFalse(hw.w.broken)

        hw.w.park(timeout_s=1.0)
        self.assertTrue(hw.w._parked)
        self.assertFalse(hw.w.ready)
        with self.assertRaises(RuntimeError):
            hw.w.park(timeout_s=1.0)
        self.assertEqual(hw.written, [b"PARK\n"])
        self.assertTrue(hw.w._parked)

        hw.w.unpark(timeout_s=1.0)
        self.assertFalse(hw.w._parked)
        self.assertTrue(hw.w.ready)
        self.assertEqual(hw.written, [b"PARK\n", b"UNPARK\n"])
        self.assertFalse(hw.w.broken)

    def test_strict_parkok_and_unparkok_replies(self):
        bad_park = [
            b"@@PARKOK -5 1.0\n",
            b"@@PARKOK 0 1.0\n",
            b"@@PARKOK 100 inf\n",
            b"@@PARKOK 100 -inf\n",
            b"@@PARKOK 100 nan\n",
            b"@@PARKOK 100 1.0 extra\n",
            b"@@PARKOK 100 1.0",
            b"@@PARKOK 100 -0.0\n",
            b"@@PARKOK 100 1_0\n",
            b"@@PARKOK 100 +1.0\n",
            b"@@PARKOK 100 .5\n",
        ]
        for reply in bad_park:
            with self.subTest(park_reply=reply):
                hw = self._worker([reply])
                with self.assertRaises(RuntimeError):
                    hw.w.park(timeout_s=1.0)
                self.assertTrue(hw.w.broken)

        bad_unpark = [
            b"@@UNPARKOK -0.0\n",
            b"@@UNPARKOK -1\n",
            b"@@UNPARKOK inf\n",
            b"@@UNPARKOK nan\n",
            b"@@UNPARKOK 1.0 extra\n",
            b"@@UNPARKOK 1.0",
            b"@@UNPARKOK 1_000\n",
        ]
        for reply in bad_unpark:
            with self.subTest(unpark_reply=reply):
                hw = self._worker([reply])
                hw.w._parked = True
                hw.w.ready = False
                with self.assertRaises(RuntimeError):
                    hw.w.unpark(timeout_s=1.0)
                self.assertTrue(hw.w.broken)

        # Valid boundary values still accepted (ms=0 and integer ms).
        ok_hw = self._worker([b"@@PARKOK 1024 0\n", b"@@UNPARKOK 0.0\n"])
        self.assertEqual(ok_hw.w.park(), (1024, 0.0))
        self.assertTrue(ok_hw.w._parked)
        self.assertFalse(ok_hw.w.ready)
        self.assertEqual(ok_hw.w.unpark(), 0.0)
        self.assertFalse(ok_hw.w._parked)
        self.assertTrue(ok_hw.w.ready)

    def test_prewrite_timeout_leaves_worker_healthy_and_unbroken(self):
        for timeout_s in (0.0, 1e-9):
            with self.subTest(timeout_s=timeout_s):
                hw = self._worker([b"@@PARKOK 4096 1.0\n"])
                # Saturate the deadline before _write_all by holding the lock until budget expires.
                hw.w.lock.acquire()
                try:
                    with self.assertRaises(TimeoutError):
                        hw.w.park(timeout_s=timeout_s)
                finally:
                    hw.w.lock.release()
                self.assertFalse(hw.w.broken)
                self.assertTrue(hw.w.ready)
                self.assertEqual(hw.written, [])

        # Direct pre-write deadline expiry with an uncontended lock and timeout_s=0.
        hw0 = self._worker([b"@@PARKOK 4096 1.0\n"])
        with self.assertRaises(TimeoutError):
            hw0.w.park(timeout_s=0.0)
        self.assertFalse(hw0.w.broken)
        self.assertTrue(hw0.w.ready)
        self.assertEqual(hw0.written, [])


class ParkPoolMultiReplicaTests(unittest.TestCase):
    def _replica(self, idx: int, *, park_impl=None, unpark_impl=None):
        state = {"closed": 0, "parked": False, "proc_exit": None}
        engine = server.EngineWorker.__new__(server.EngineWorker)
        engine._supports_park = True
        engine._parked = False
        engine._retired = False
        engine.ready = True
        engine.broken = False
        engine.slots = 1
        engine.proc = SimpleNamespace(poll=lambda: state["proc_exit"])

        def do_park(timeout_s: float = 30.0):
            if park_impl is not None:
                return park_impl(idx)
            return 4096, 1.0

        def do_unpark(timeout_s: float = 30.0):
            if unpark_impl is not None:
                return unpark_impl(idx)
            return 1.0

        engine.park = do_park
        engine.unpark = do_unpark
        rep = SimpleNamespace(
            index=idx, engine=engine, in_flight=0, prefixes={}, requests_total=0,
            tokens_generated=0, card_spec="0", scheduler=None,
            close=lambda: state.__setitem__("closed", state["closed"] + 1),
        )
        rep._state = state
        return rep

    def test_supports_park_requires_every_replica_healthy(self):
        reps = [self._replica(0), self._replica(1)]
        pool = server.ReplicaPool(reps)
        self.assertTrue(pool.supports_park())

        # Partial retired sibling (broken=True) still holding VRAM disqualifies the pool.
        reps[1].engine.broken = True
        self.assertFalse(pool.supports_park())
        with self.assertRaises(RuntimeError):
            pool.park()
        self.assertEqual(reps[1]._state["closed"], 0)  # rejected pre-flight, pool untouched

        # Exited process (proc.poll() -> 0) likewise.
        reps[1].engine.broken = False
        reps[1]._state["proc_exit"] = 0
        self.assertFalse(pool.supports_park())

        # Non-capable sibling also disqualifies.
        reps[1]._state["proc_exit"] = None
        reps[1].engine._supports_park = False
        self.assertFalse(pool.supports_park())
        empty = server.ReplicaPool.__new__(server.ReplicaPool)
        empty.replicas = []
        empty.lock = threading.Lock()
        self.assertFalse(empty.supports_park())

    def test_partial_park_and_unpark_failure_close_pool_and_raise_runtime_error(self):
        def fail_second(idx: int):
            if idx == 1:
                raise RuntimeError("worker 1 OOM during park")
            return 4096, 2.0

        reps = [self._replica(0), self._replica(1, park_impl=fail_second)]
        pool = server.ReplicaPool(reps)
        with self.assertRaises(RuntimeError):
            pool.park()
        self.assertGreaterEqual(reps[0]._state["closed"], 1)
        self.assertGreaterEqual(reps[1]._state["closed"], 1)
        self.assertFalse(getattr(pool, "_parking", True))

        def fail_second_unpark(idx: int):
            if idx == 1:
                raise RuntimeError("worker 1 checksum mismatch during unpark")
            return 2.0

        reps2 = [self._replica(0), self._replica(1, unpark_impl=fail_second_unpark)]
        pool2 = server.ReplicaPool(reps2)
        with self.assertRaises(RuntimeError):
            pool2.unpark()
        self.assertGreaterEqual(reps2[0]._state["closed"], 1)
        self.assertGreaterEqual(reps2[1]._state["closed"], 1)
        self.assertFalse(getattr(pool2, "_parking", True))

        # While _parking, new acquire() is rejected.
        pool3 = server.ReplicaPool([self._replica(0)])
        pool3._parking = True
        with self.assertRaises(RuntimeError):
            pool3.acquire()

    def test_pool_timeout_validation_rejects_inf_nan_negative(self):
        pool = server.ReplicaPool([self._replica(0)])
        for bad in (math.inf, -math.inf, math.nan, -1.0, -0.5, True, False, 1e308, 86401.0):
            for fn in (pool.park, pool.unpark):
                with self.subTest(fn=fn.__name__, bad=bad):
                    with self.assertRaises(ValueError):
                        fn(timeout_s=bad)
        # Pool untouched and still healthy.
        self.assertTrue(pool.supports_park())

    def test_replica_pool_unpark_last_was_retired_and_busy_or_subset_checks(self):
        # Live UNPARK @@ERR: last_unpark_was_retired False recorded before close(), even if close marks broken.
        def live_err_unpark(timeout_s: float = 30.0):
            raise RuntimeError("@@ERR checksum_mismatch")

        reps_live = [self._replica(0, unpark_impl=live_err_unpark)]
        pool_live = server.ReplicaPool(reps_live)
        with self.assertRaises(RuntimeError):
            pool_live.unpark()
        self.assertIs(pool_live.last_unpark_was_retired, False)

        # Engine death during UNPARK: last_unpark_was_retired True recorded before close().
        def dead_unpark(timeout_s: float = 30.0):
            raise RuntimeError("pipe closed")

        reps_dead = [self._replica(0, unpark_impl=dead_unpark)]
        reps_dead[0].engine.proc = SimpleNamespace(poll=lambda: 1)
        # Process exited before unpark -> preflight rejects without touching last_unpark_was_retired.
        pool_dead = server.ReplicaPool(reps_dead)
        with self.assertRaises(RuntimeError):
            pool_dead.unpark()
        self.assertIsNone(pool_dead.last_unpark_was_retired)

        # Died mid-unpark: live at preflight, exited when unpark raises.
        def die_mid_unpark(timeout_s: float = 30.0):
            reps_dying[0]._state["proc_exit"] = 1
            raise RuntimeError("pipe closed")

        reps_dying = [self._replica(0, unpark_impl=die_mid_unpark)]
        pool_dying = server.ReplicaPool(reps_dying)
        with self.assertRaises(RuntimeError):
            pool_dying.unpark()
        self.assertIs(pool_dying.last_unpark_was_retired, True)

        # Busy pool unpark rejected.
        reps_busy = [self._replica(0), self._replica(1)]
        pool_busy = server.ReplicaPool(reps_busy)
        reps_busy[0].in_flight = 1
        with self.assertRaisesRegex(RuntimeError, "in-flight"):
            pool_busy.unpark()
        self.assertEqual(reps_busy[0]._state["closed"], 0)

        # Subset retired error message reports exact counts.
        reps_busy[0].in_flight = 0
        reps_busy[1].engine.broken = True
        with self.assertRaisesRegex(RuntimeError, "1 of 2 replicas are retired"):
            pool_busy.unpark()
        self.assertEqual(reps_busy[0]._state["closed"], 0)

    def test_r3_timeout_overflow_direct_unpark_guard_and_no_double_evict_log(self):
        import io
        from contextlib import redirect_stderr

        # Huge int timeout triggers OverflowError in math.isfinite() -> clean ValueError.
        with self.assertRaises(ValueError):
            server._validated_park_timeout(10 ** 400)

        # Direct UNPARK rejects broken / _retired parked worker.
        w = object.__new__(server.EngineWorker)
        w.lock = threading.Lock()
        w._drain_deadline = None
        w._reply_deadline = None
        w._parked = True
        w.ready = True
        w.broken = True
        w._retired = False
        with self.assertRaisesRegex(RuntimeError, "not ready"):
            w._park_rpc(b"UNPARK\n", b"@@UNPARKOK", 2, 1.0)
        w.broken = False
        w._retired = True
        with self.assertRaisesRegex(RuntimeError, "not ready"):
            w._park_rpc(b"UNPARK\n", b"@@UNPARKOK", 2, 1.0)

        # When _maybe_park() fails and unloads victim, _make_room() must not emit a duplicate "evicting idle model" log.
        budget = res.BudgetConfig(card_total_mib=32768, warm_ram_budget_mib=16384)
        rt = ParkResidencyTests()
        h = rt._harness([_spec("a", vram=20000, host=4096), _spec("b", vram=20000, host=4096)],
                        budget, mem_mib=65536)
        ea = h.reg.ensure_loaded(h.reg.resolve("a"))
        h.pools["a"][0].park_error = RuntimeError("simulated PARK failure")
        buf = io.StringIO()
        with redirect_stderr(buf):
            h.reg._make_room(h.reg.entries["b"])
        self.assertEqual(ea.state, "cold")
        self.assertNotIn("evicting idle model a", buf.getvalue())

        # ReplicaPool.unpark() preflight rejection must not overwrite last_unpark_was_retired.
        reps = [self._replica(0)]
        pool = server.ReplicaPool(reps)
        pool.last_unpark_was_retired = False
        reps[0].in_flight = 1
        with self.assertRaisesRegex(RuntimeError, "in-flight"):
            pool.unpark()
        self.assertIs(pool.last_unpark_was_retired, False)

        # BaseException during unpark passes pool_stopped_by_unpark=(last_unpark_was_retired is False).
        h2 = rt._harness([_spec("x", vram=20000, host=4096)], budget, mem_mib=65536)
        ex = h2.reg.ensure_loaded(h2.reg.resolve("x"))
        pool_x = h2.pools["x"][0]
        seen = []
        orig_unload = h2.reg._unload

        def spy_unload(entry, state="cold", *, pool_stopped_by_unpark=False):
            seen.append(pool_stopped_by_unpark)
            return orig_unload(entry, state, pool_stopped_by_unpark=pool_stopped_by_unpark)

        def boom_unpark():
            pool_x.last_unpark_was_retired = False
            raise KeyboardInterrupt()

        h2.reg._unload = spy_unload
        with h2.reg._lock:
            ex.state = "parked"
            ex.parked_bytes = 4096 * 1024 * 1024
        pool_x.unpark = boom_unpark
        with self.assertRaises(KeyboardInterrupt):
            h2.reg.ensure_loaded(h2.reg.resolve("x"))
        self.assertEqual(seen, [True])

        # Unpark error with dead-before-unpark (was_retired=None) must NOT claim pool_stopped_by_unpark=True,
        # and error message raised to callers must be sanitized (no raw entry.error leak).
        h3 = rt._harness([_spec("y", vram=20000, host=4096)], budget, mem_mib=65536)
        ey = h3.reg.ensure_loaded(h3.reg.resolve("y"))
        pool_y = h3.pools["y"][0]
        pool_y.last_unpark_was_retired = None
        seen_y = []
        orig_unload_y = h3.reg._unload

        def spy_unload_y(entry, state="cold", *, pool_stopped_by_unpark=False):
            seen_y.append(pool_stopped_by_unpark)
            with h3.reg._lock:
                entry.state = "error"
                entry.error = "INTERNAL_SECRET_DIAGNOSTIC"
            return orig_unload_y(entry, state, pool_stopped_by_unpark=pool_stopped_by_unpark)

        h3.reg._unload = spy_unload_y
        with h3.reg._lock:
            ey.state = "parked"
            ey.parked_bytes = 4096 * 1024 * 1024
        pool_y.unpark = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
        with self.assertRaises(res.ModelUnavailableError) as cm:
            h3.reg.ensure_loaded(h3.reg.resolve("y"))
        self.assertEqual(seen_y, [False])
        self.assertNotIn("INTERNAL_SECRET_DIAGNOSTIC", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
