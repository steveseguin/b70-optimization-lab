#!/usr/bin/env python3
"""Unit + loopback mock-engine tests for Wave HP-7 WCB multi-slot prompt-chunk batching in universal_server.py."""
from __future__ import annotations

import concurrent.futures
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

SERVE_DIR = Path(__file__).resolve().parents[1] / "serve"
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

import universal_server as srv  # noqa: E402


class _FakeWcbWorker:
    """In-memory worker verifying exact WC vs WCB wire usage, distinct slots, sum(M_i)<=256, and want=0/-1."""

    def __init__(
        self,
        *,
        slots: int = 8,
        ctx: int = 4096,
        wc_batch: bool = True,
        wide_cache: bool = False,
        fail_wcb: bool = False,
    ) -> None:
        self.slots = slots
        self.ctx = ctx
        self.arch = "gemma4"
        self.card_spec = "0"
        self.capabilities = {
            "slot_chunk": "1",
            "wide_mask": "1",
            **({"wc_batch": "1"} if wc_batch else {}),
            **({"wide_cache": "1"} if wide_cache else {}),
        }
        self.supports_wc_batch = wc_batch
        self.wide_mtp = False
        self.mtp = 0
        self.ready = True
        self.broken = False
        self._sampling_active = False
        self._json_active = False
        self.fail_wcb = fail_wcb
        self.wc_calls: list[tuple[int, int, int, bool]] = []
        self.wcb_calls: list[list[tuple[int, int, int, bool]]] = []
        self.wr_calls: list[tuple[int, int, int]] = []
        self.w_calls: int = 0
        self.resets: int = 0
        self._slot_seen: dict[int, list[int]] = {}
        self.lock = threading.Lock()

    def reset(self) -> None:
        self.resets += 1
        self._slot_seen.clear()

    def wide_restore_prefix(self, slot: int, tokens: list[int], lcp_hint: int = 0) -> tuple[int, int]:
        self.wr_calls.append((slot, len(tokens), lcp_hint))
        return 0, lcp_hint

    def wide_chunk_step(self, slot: int, pos0: int, tokens: list[int], need: bool, future_tokens: int = 0) -> int:
        self.wc_calls.append((slot, pos0, len(tokens), bool(need)))
        buf = self._slot_seen.setdefault(slot, [])
        if pos0 == 0:
            buf.clear()
        assert len(buf) == pos0, f"WC non-contiguous pos0={pos0} vs len={len(buf)} on slot {slot}"
        buf.extend(tokens)
        return (1000 + slot * 10 + (tokens[-1] % 10)) if need else -1

    def wide_chunk_batch_step(self, items: list[tuple[int, int, list[int], bool]]) -> list[int]:
        if self.fail_wcb:
            raise srv.WorkerError("Unexpected slot-chunk-batch reply: '@@ERR no_wcb'")
        assert len(items) >= 2, "WCB must only be called for >=2 slots (S=1 stays on WC)"
        slots_seen = set()
        total_rows = 0
        summary = []
        out = []
        for slot, pos0, tokens, need in items:
            assert slot not in slots_seen, f"Duplicate slot {slot} in WCB"
            slots_seen.add(slot)
            total_rows += len(tokens)
            assert len(tokens) >= 1
            buf = self._slot_seen.setdefault(slot, [])
            if pos0 == 0:
                buf.clear()
            assert len(buf) == pos0, f"WCB non-contiguous pos0={pos0} vs len={len(buf)} on slot {slot}"
            buf.extend(tokens)
            summary.append((slot, pos0, len(tokens), bool(need)))
            out.append((2000 + slot * 10 + (tokens[-1] % 10)) if need else -1)
        assert total_rows <= 256, f"WCB exceeded 256 rows: {total_rows}"
        self.wcb_calls.append(summary)
        return out

    def wide_step_masked(self, entries: list[tuple[int, int, int, int]]) -> list[int]:
        self.w_calls += 1
        return [(3000 + slot + pos) if need else -1 for slot, pos, _tok, need in entries]

    def wide_step(self, slot_pos_toks: list[tuple[int, int, int]]) -> list[int]:
        self.w_calls += 1
        return [3000 + slot + pos for slot, pos, _tok in slot_pos_toks]


class TestWcbBatchPrefill(unittest.TestCase):
    def test_water_filling_row_allocator_is_fair_and_bounded(self) -> None:
        alloc = srv.ContinuousBatchScheduler._allocate_wcb_rows([10, 100, 100, 100], 256)
        self.assertEqual(alloc[0], 10)  # Short prompt finishes completely
        self.assertEqual(sum(alloc), 256)
        self.assertTrue(all(a >= 80 for a in alloc[1:]))

        # 12 slots x 40 tokens = 480 > 256 -> balanced 21/22 per slot, no slot starved
        alloc12 = srv.ContinuousBatchScheduler._allocate_wcb_rows([40] * 12, 256)
        self.assertEqual(len(alloc12), 12)
        self.assertEqual(sum(alloc12), 256)
        self.assertEqual(min(alloc12), 21)
        self.assertEqual(max(alloc12), 22)

        # 12 slots x 18 tokens = 216 <= 256 -> all 12 complete in 1 batch!
        alloc_fit = srv.ContinuousBatchScheduler._allocate_wcb_rows([18] * 12, 256)
        self.assertEqual(alloc_fit, [18] * 12)

    def test_single_slot_stays_on_wc_while_multi_slot_uses_wcb(self) -> None:
        worker = _FakeWcbWorker(slots=6, wc_batch=True)
        sched = srv.ContinuousBatchScheduler(worker)
        try:
            # 1) Solo request -> S=1 MUST stay on WC (zero WCB calls!)
            toks_solo: list[int] = []
            gen_n, reason = sched.generate_with_reason(list(range(1, 31)), 2, [], toks_solo.append)
            self.assertEqual(gen_n, 2)
            self.assertEqual(reason, "length")
            self.assertGreaterEqual(len(worker.wc_calls), 1)
            self.assertEqual(len(worker.wcb_calls), 0)

            # 2) 4 simultaneous multi-token prompts (total 400 tokens -> 2 WCB passes: want=0 then want=1!)
            worker.wc_calls.clear()
            prompts = [[100 * i + t for t in range(1, 101)] for i in range(4)]

            # Submit all 4 atomically under sched._cond (same pattern as test_wide_telemetry.py)
            # so the scheduler admits all 4 together on one tick instead of finishing instant mock calls serially.
            with sched._cond:
                reqs = [sched.submit(p, 2, []) for p in prompts]

            res = []
            for req in reqs:
                out = []
                while True:
                    kind, val = req.out_queue.get(timeout=5)
                    if kind == "tok":
                        out.append(val)
                    elif kind == "done":
                        rsn, n = val
                        res.append((n, rsn, out))
                        break
                    elif kind == "err":
                        raise val

            for n, rsn, out in res:
                self.assertEqual(n, 2)
                self.assertEqual(rsn, "length")
                self.assertEqual(len(out), 2)
            self.assertGreaterEqual(len(worker.wcb_calls), 1)
            # Verify want=0 (intermediate) was exercised across a multi-chunk WCB batch
            saw_want0 = any(not need for call in worker.wcb_calls for (_, _, _, need) in call)
            saw_want1 = any(need for call in worker.wcb_calls for (_, _, _, need) in call)
            self.assertTrue(saw_want0, f"Expected want=0 in multi-chunk WCB: {worker.wcb_calls}")
            self.assertTrue(saw_want1, f"Expected want=1 in final WCB: {worker.wcb_calls}")
            st = sched.stats()
            self.assertTrue(st["wide_wcb"])
            self.assertGreaterEqual(st["wide_wcb_steps"], 1)
            self.assertGreaterEqual(st["wide_wcb_tokens"], 200)
        finally:
            sched.close()

    def test_wide_cache_with_wcb_probes_wr_then_batches_unique_prompts(self) -> None:
        """When wide_cache=1 and prompts have no shared prefix, WR probes miss cleanly and WCB still batches."""
        worker = _FakeWcbWorker(slots=6, wc_batch=True, wide_cache=True)
        sched = srv.ContinuousBatchScheduler(worker)
        try:
            prompts = [[1000 * (i + 1) + t for t in range(1, 51)] for i in range(4)]
            with sched._cond:
                reqs = [sched.submit(p, 2, []) for p in prompts]
            for req in reqs:
                toks = []
                while True:
                    kind, val = req.out_queue.get(timeout=5)
                    if kind == "tok":
                        toks.append(val)
                    elif kind == "done":
                        self.assertEqual(val, ("length", 2))
                        self.assertEqual(len(toks), 2)
                        break
                    elif kind == "err":
                        raise val
            self.assertEqual(len(worker.wr_calls), 4)
            self.assertEqual(len(worker.wc_calls), 0)
            self.assertEqual(len(worker.wcb_calls), 1)
            self.assertEqual(len(worker.wcb_calls[0]), 4)
        finally:
            sched.close()

    def test_long_prompt_full_chunks_use_wc_and_final_tails_batch_in_wcb(self) -> None:
        """Long prompts (>=256 rem) stay on WC to keep M=256 XMX flash-attn, then pack <256 tails into WCB."""
        worker = _FakeWcbWorker(slots=4, wc_batch=True)
        sched = srv.ContinuousBatchScheduler(worker)
        try:
            # 3 slots x 300 tokens -> each slot runs one full 256-row WC chunk, leaving 44-token tails (<256)
            # which then finish together in ONE WCB batch (3 x 44 = 132 <= 256 rows, want=1)!
            prompts = [[1000 * (i + 1) + t for t in range(1, 301)] for i in range(3)]
            with sched._cond:
                reqs = [sched.submit(p, 2, []) for p in prompts]
            for req in reqs:
                toks = []
                while True:
                    kind, val = req.out_queue.get(timeout=5)
                    if kind == "tok":
                        toks.append(val)
                    elif kind == "done":
                        self.assertEqual(val, ("length", 2))
                        self.assertEqual(len(toks), 2)
                        break
                    elif kind == "err":
                        raise val
            # 3 full 256-token WC calls (want=False) + 1 WCB call finishing all 3 44-token tails (want=True)
            self.assertEqual(len(worker.wc_calls), 3)
            self.assertTrue(all(n == 256 and not need for (_sl, _p0, n, need) in worker.wc_calls))
            self.assertEqual(len(worker.wcb_calls), 1)
            self.assertEqual(len(worker.wcb_calls[0]), 3)
            self.assertTrue(all(n == 44 and need for (_sl, _p0, n, need) in worker.wcb_calls[0]))
        finally:
            sched.close()

    def test_wc_batch_zero_or_env_off_falls_back_cleanly_to_wc(self) -> None:
        # 1) Engine without wc_batch=1 -> zero WCB calls
        worker0 = _FakeWcbWorker(slots=4, wc_batch=False)
        sched0 = srv.ContinuousBatchScheduler(worker0)
        try:
            with sched0._cond:
                reqs = [sched0.submit(list(range(1, 50)), 2, []) for _ in range(3)]
            for req in reqs:
                while True:
                    kind, val = req.out_queue.get(timeout=5)
                    if kind == "done":
                        self.assertEqual(val, ("length", 2))
                        break
                    elif kind == "err":
                        raise val
            self.assertEqual(len(worker0.wcb_calls), 0)
            self.assertGreaterEqual(len(worker0.wc_calls), 3)
            self.assertFalse(sched0.stats()["wide_wcb"])
        finally:
            sched0.close()

        # 2) B70_WIDE_WCB=0 forces WC fallback even when engine advertises wc_batch=1
        with mock.patch.dict(os.environ, {"B70_WIDE_WCB": "0"}):
            worker_off = _FakeWcbWorker(slots=4, wc_batch=True)
            sched_off = srv.ContinuousBatchScheduler(worker_off)
            try:
                self.assertFalse(sched_off.stats()["wide_wcb"])
            finally:
                sched_off.close()

    def test_wcb_error_recovers_worker_cleanly(self) -> None:
        worker = _FakeWcbWorker(slots=4, wc_batch=True, fail_wcb=True)
        sched = srv.ContinuousBatchScheduler(worker)
        try:
            with sched._cond:
                reqs = [sched.submit(list(range(1, 40)), 2, []) for _ in range(2)]
            errs = []
            for req in reqs:
                kind, val = req.out_queue.get(timeout=5)
                if kind == "err":
                    errs.append(val)
            self.assertEqual(len(errs), 2)
            self.assertGreaterEqual(worker.resets, 1)
        finally:
            sched.close()

    def test_real_subprocess_mock_engine_wcb_wire_protocol_and_validation(self) -> None:
        """End-to-end EngineWorker pipe test speaking exact @@CAP wc_batch=1 / WCB / @@WCBOK wire format."""
        with tempfile.TemporaryDirectory() as td:
            mock_eng = Path(td) / "mock_wcb_engine.py"
            mock_eng.write_text(
                "import sys\n"
                "sys.stdout.write('@@CAP slot_chunk=1 wide_mask=1 wc_batch=1\\n')\n"
                "sys.stdout.write('@@READY arch=gemma4 ctx=4096 kv=q8_0 slots=4 eos=1\\n')\n"
                "sys.stdout.flush()\n"
                "for raw in sys.stdin:\n"
                "    line = raw.strip()\n"
                "    if not line or line == 'Q': break\n"
                "    parts = line.split()\n"
                "    if parts[0] == 'WCB':\n"
                "        s = int(parts[1])\n"
                "        if s == 99:\n"
                "            sys.stdout.write('@@ERR bad_wide_args bogus\\n')\n"
                "        else:\n"
                "            outs = []\n"
                "            for spec in parts[2:]:\n"
                "                sl, pos0, want, toks = spec.split(':')\n"
                "                tlist = [int(x) for x in toks.split(',')]\n"
                "                outs.append(str(500 + int(sl) + tlist[-1]) if want == '1' else '-1')\n"
                "            sys.stdout.write(f'@@WCBOK {\",\".join(outs)} 1.25\\n')\n"
                "    elif parts[0] == 'R':\n"
                "        sys.stdout.write('@@OK\\n')\n"
                "    sys.stdout.flush()\n",
                encoding="utf-8",
            )
            stub_model = Path(td) / "stub.gguf"
            stub_model.write_bytes(b"stub")
            real_popen = srv.subprocess.Popen

            def _spawn(cmd, **kwargs):
                return real_popen([sys.executable, "-u", str(mock_eng)], **kwargs)

            with mock.patch.object(srv.subprocess, "Popen", side_effect=_spawn):
                w = srv.EngineWorker(
                    engine_bin="fake_b70_engine",
                    gguf=str(stub_model),
                    card=0,
                    cards="",
                    ctx=4096,
                    kv="q8_0",
                    slots=4,
                    on_card="",
                )
            try:
                self.assertTrue(w.supports_wc_batch)
                res = w.wide_chunk_batch_step([
                    (0, 0, [10, 11, 12], False),
                    (1, 0, [20, 21], True),
                ])
                self.assertEqual(res, [-1, 522])

                # Validation guards before wire send
                with self.assertRaises(ValueError):
                    w.wide_chunk_batch_step([(0, 0, [1], True), (0, 1, [2], True)])  # duplicate slot
                with self.assertRaises(ValueError):
                    w.wide_chunk_batch_step([(0, 0, [1] * 200, False), (1, 0, [2] * 57, False)])  # >256 rows
            finally:
                w.close()


if __name__ == "__main__":
    unittest.main()
