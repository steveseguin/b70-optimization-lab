#!/usr/bin/env python3
"""Focused ReplicaPool prefix/session-sticky DP routing & saturation fallback tests."""

from __future__ import annotations

import json
import sys
import threading
import types
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

SERVE_DIR = Path(__file__).resolve().parent
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

import universal_server as us  # noqa: E402


def _make_wide_replica(index: int, *, slots: int = 8) -> us.ReplicaWorker:
    eng = types.SimpleNamespace(
        arch="muse-glimmer",
        mode="balanced",
        kv="f16",
        requested_kv="f16",
        observed_kv="f16",
        observed_kv_layout="f16",
        observed_kv_scale=None,
        ctx=65536,
        tp=1,
        p2p="auto",
        mtp=0,
        mtp_adaptive=False,
        mtp_tau=None,
        mtp_tau_cum=None,
        spec_kind="none",
        dflash_spec=None,
        draft="",
        model_path=f"/tmp/muse_r{index}.gguf",
        vision="",
        vision_framing="",
        observed_spec_kind="none",
        observed_spec_depth=0,
        slots=slots,
        eos_id=2,
        eot_id=2,
        ready=True,
        broken=False,
        proc=None,
        supports_vision=False,
        supports_json_schema=False,
        supports_prefix_ckpt=False,
        supports_shm_ring=False,
        capabilities={},
    )
    return us.ReplicaWorker(index=index, card_spec=str(index), engine=eng, scheduler=None)


class TestReplicaStickyDpRouting(unittest.TestCase):
    """Verify prefix/session-sticky DP routing and clean saturation fallback."""

    def test_extract_dp_affinity_key_headers_chat_and_completions(self):
        # 1. All 4 unified session headers + arcane_session body field produce identical deterministic keys.
        for hdr in ("X-Arcane-Session", "X-Arcane-Session-Id", "X-Session-Id", "X-OpenAI-Session-Id"):
            k_hdr = us._extract_dp_affinity_key(
                {hdr: "sess-alpha-42"},
                {"messages": [{"role": "user", "content": "hi"}]},
                is_chat=True,
            )
            self.assertEqual(k_hdr, "hdr:sess-alpha-42", hdr)
        k_body = us._extract_dp_affinity_key(
            {},
            {"arcane_session": "sess-alpha-42", "messages": [{"role": "user", "content": "hi"}]},
            is_chat=True,
        )
        self.assertEqual(k_body, "hdr:sess-alpha-42")
        # Precedence matches _SESSION_HEADERS (X-Arcane-Session first).
        k_prec = us._extract_dp_affinity_key(
            {"X-Arcane-Session": "primary-id", "X-OpenAI-Session-Id": "secondary-id"},
            {"messages": [{"role": "user", "content": "hi"}]},
            is_chat=True,
        )
        self.assertEqual(k_prec, "hdr:primary-id")

        # _extract_request_session_id validates all 4 headers, accepts agreement, rejects disagreement & bad IDs.
        for hdr in us._SESSION_HEADERS:
            self.assertEqual(us._extract_request_session_id({hdr: "thread.1"}, {}), "thread.1")
            with self.assertRaises(us.ChatRequestError):
                us._extract_request_session_id({hdr: "../escape"}, {})
            with self.assertRaises(us.ChatRequestError):
                us._extract_request_session_id({hdr: "bad.lock"}, {})
        self.assertEqual(
            us._extract_request_session_id(
                {"X-Arcane-Session": "thread.1", "X-Arcane-Session-Id": "thread.1"},
                {"arcane_session": "thread.1"},
            ),
            "thread.1",
        )
        with self.assertRaises(us.ChatRequestError):
            us._extract_request_session_id({"X-Arcane-Session": "a", "X-Session-Id": "b"}, {})
        with self.assertRaises(us.ChatRequestError):
            us._extract_request_session_id({"X-Session-Id": "a"}, {"arcane_session": "b"})

        # 2. Multi-turn chat without headers hashes [system, first_user] identically across T1/T2/T3.
        sys_msg = {"role": "system", "content": "You are a helpful coding assistant with 10 tools."}
        u1 = {"role": "user", "content": "Refactor module alpha_7 and keep tests green."}
        t1 = {"messages": [sys_msg, u1]}
        t2 = {"messages": [sys_msg, u1, {"role": "assistant", "content": "Done!"}, {"role": "user", "content": "Now add benchmarks."}]}
        t3 = {"messages": [sys_msg, u1, {"role": "assistant", "content": "Done!"}, {"role": "user", "content": "Now add benchmarks."},
                           {"role": "assistant", "content": "Added."}, {"role": "user", "content": "Create ticket."}]}
        k1 = us._extract_dp_affinity_key({}, t1, is_chat=True)
        k2 = us._extract_dp_affinity_key({}, t2, is_chat=True)
        k3 = us._extract_dp_affinity_key({}, t3, is_chat=True)
        self.assertIsNotNone(k1)
        self.assertEqual(k1, k2)
        self.assertEqual(k2, k3)

        # 3. Distinct user sharing the exact same system prompt gets a DISTINCT affinity key!
        other_t1 = {"messages": [sys_msg, {"role": "user", "content": "Refactor module beta_9 instead."}]}
        k_other = us._extract_dp_affinity_key({}, other_t1, is_chat=True)
        self.assertNotEqual(k1, k_other)

        # 4. Raw /v1/completions hashes leading prompt prefix.
        kc1 = us._extract_dp_affinity_key({}, {"prompt": "def fib(n):\n    return n"}, is_chat=False)
        kc2 = us._extract_dp_affinity_key({}, {"prompt": "def fib(n):\n    return n"}, is_chat=False)
        kc3 = us._extract_dp_affinity_key({}, {"prompt": "def fact(n):\n    return n"}, is_chat=False)
        self.assertEqual(kc1, kc2)
        self.assertNotEqual(kc1, kc3)

    def test_6x_b70_muse_12x3_multiturn_sticks_100pct_to_turn1_replica(self):
        """12 concurrent 3-turn sessions across 6x 8-slot replicas spread 2/card on T1 and hit 100% same card on T2/T3."""
        pool = us.ReplicaPool([_make_wide_replica(i, slots=8) for i in range(6)])
        sys_msg = {"role": "system", "content": "Shared system+tools prompt (1,715 tokens)."}
        turn1_home: dict[int, int] = {}

        # Turn 1: 12 distinct sessions arrive concurrently -> must spread 2 per card across all 6 replicas!
        active_t1: list[tuple[int, us.ReplicaWorker, str]] = []
        for u in range(12):
            req = {"messages": [sys_msg, {"role": "user", "content": f"User {u} unique Turn-1 task."}]}
            akey = us._extract_dp_affinity_key({}, req, is_chat=True)
            r = pool.acquire(affinity_key=akey)
            # Simulate second post-tokenization acquire(current=r) call — must NOT double-count sticky stats!
            r = pool.acquire([100 + u, 200 + u], current=r, affinity_key=akey)
            turn1_home[u] = r.index
            active_t1.append((u, r, akey))
        counts = [sum(1 for idx in turn1_home.values() if idx == i) for i in range(6)]
        self.assertEqual(counts, [2, 2, 2, 2, 2, 2])
        for u, r, _ in active_t1:
            pool.remember_prompt(r, [1, 2, 3, 100 + u])
            pool.release(r, gen_tokens=32)

        # Turn 2 & Turn 3: all 12 sessions arrive concurrently -> 100% stick to their exact Turn-1 card!
        for turn in (2, 3):
            active: list[us.ReplicaWorker] = []
            for u in range(12):
                req = {
                    "messages": [
                        sys_msg,
                        {"role": "user", "content": f"User {u} unique Turn-1 task."},
                        {"role": "assistant", "content": f"Reply {turn - 1}"},
                        {"role": "user", "content": f"Follow-up turn {turn}"},
                    ]
                }
                akey = us._extract_dp_affinity_key({}, req, is_chat=True)
                r = pool.acquire(affinity_key=akey)
                r = pool.acquire([1, 2, 3, 100 + u, 500 + turn], current=r, affinity_key=akey)
                self.assertEqual(r.index, turn1_home[u])
                active.append(r)
            for r in active:
                pool.release(r, gen_tokens=32)

        hs = pool.health_summary()
        self.assertEqual(hs["sticky_hits"], 24)
        self.assertEqual(hs["sticky_fallbacks"], 0)

    def test_48_slot_burst_saturation_falls_back_cleanly_zero_hol_blocking(self):
        """Under 48-slot burst saturation on 6x 8-slot replicas, hot key spills cleanly across all 6 replicas."""
        pool = us.ReplicaPool([_make_wide_replica(i, slots=8) for i in range(6)])
        hot_key = "hdr:hot-team-session"

        # Seed hot_key on replica 0.
        r0 = pool.acquire(affinity_key=hot_key)
        self.assertEqual(r0.index, 0)
        pool.release(r0)

        # Fire 48 concurrent requests with the SAME affinity_key -> first 8 stick to replica 0, next 40 spill 8/card!
        leased: list[us.ReplicaWorker] = []
        for _ in range(48):
            leased.append(pool.acquire(affinity_key=hot_key))
        per_card = [sum(1 for r in leased if r.index == i) for i in range(6)]
        self.assertEqual(per_card, [8, 8, 8, 8, 8, 8])

        hs = pool.health_summary()
        self.assertEqual(hs["sticky_hits"], 8)
        self.assertEqual(hs["sticky_fallbacks"], 40)

        for r in leased:
            pool.release(r)

        # Once load clears, the hot key STILL returns to its warm home replica 0!
        r_after = pool.acquire(affinity_key=hot_key)
        self.assertEqual(r_after.index, 0)
        pool.release(r_after)
        self.assertEqual(pool.health_summary()["sticky_hits"], 9)

    def test_retired_replica_rebinds_and_single_slot_non_blocking_preserved(self):
        # 1. Retired preferred replica triggers fallback AND rebinds affinity to the healthy replacement.
        pool = us.ReplicaPool([_make_wide_replica(i, slots=8) for i in range(3)])
        r0 = pool.acquire(affinity_key="hdr:s1")
        self.assertEqual(r0.index, 0)
        pool.release(r0)

        pool.replicas[0].engine.broken = True
        r1 = pool.acquire(affinity_key="hdr:s1")
        self.assertNotEqual(r1.index, 0)
        pool.release(r1)
        self.assertEqual(pool.health_summary()["sticky_fallbacks"], 1)

        # Next turn sticks to the rebound healthy replica!
        r2 = pool.acquire(affinity_key="hdr:s1")
        self.assertEqual(r2.index, r1.index)
        pool.release(r2)
        self.assertEqual(pool.health_summary()["sticky_hits"], 1)

        # 2. Single-slot (slots=1) never queues behind a busy warm replica!
        sp = us.ReplicaPool([_make_wide_replica(0, slots=1), _make_wide_replica(1, slots=1)])
        a = sp.acquire(affinity_key="hdr:solo")
        self.assertEqual(a.index, 0)
        # While replica 0 is busy (in_flight=1 == slots=1), a second call with same key MUST spill to idle replica 1!
        b = sp.acquire(affinity_key="hdr:solo")
        self.assertEqual(b.index, 1)
        sp.release(a)
        sp.release(b)

    def test_health_endpoint_exposes_sticky_counters(self):
        pool = us.ReplicaPool([_make_wide_replica(0, slots=8), _make_wide_replica(1, slots=8)])
        r = pool.acquire(affinity_key="hdr:h1")
        pool.release(r)
        r = pool.acquire(affinity_key="hdr:h1")
        pool.release(r)

        handler_cls = us.make_http_handler(
            pool=pool,
            tok=mock.Mock(on_cpu_helper=False),
            tok_mode="native",
            model_name="muse-glimmer-1.5-30b",
            card_groups=["0", "1"],
            default_card=0,
        )
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5.0) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)

        self.assertEqual(health["sticky_hits"], 1)
        self.assertEqual(health["sticky_fallbacks"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
