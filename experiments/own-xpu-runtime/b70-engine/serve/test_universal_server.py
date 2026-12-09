"""CPU-only tests for parallel Arcane replica startup."""
import concurrent.futures
import contextlib
import http.client
import io
import json
import os
import threading
import unittest
from unittest.mock import Mock, patch

import universal_server as server


def spawn(groups, slots=1):
    return server._spawn_replicas(
        engine_bin="fake", on_card=None, card_groups=groups, gguf="fake.gguf",
        ctx=8192, kv="f16", mtp=0, slots=slots, ple="", mtp_adaptive=False,
        mtp_tau=None, mtp_tau_cum=None,
    )


class FakeEngine:
    def __init__(self, slots=1, fail_on_close=False):
        self.slots = slots
        self.close_count = 0
        self.fail_on_close = fail_on_close

    def close(self):
        self.close_count += 1
        if self.fail_on_close:
            raise RuntimeError("synthetic shutdown error")


class ReplicaStartupTest(unittest.TestCase):
    def test_closes_workers_that_finish_after_a_failure(self):
        early = FakeEngine(fail_on_close=True)
        late = FakeEngine()
        failure = RuntimeError("synthetic load error")
        allow_late_success = threading.Event()

        class Executor(concurrent.futures.ThreadPoolExecutor):
            def __exit__(self, *args):
                allow_late_success.set()
                return super().__exit__(*args)

        def engine(_bin, _on_card, _card, card_spec, *_args, **_kwargs):
            if card_spec == "0":
                return early
            if card_spec == "1":
                raise failure
            self.assertTrue(allow_late_success.wait(timeout=3))
            return late

        # Consume a success before the failure, with another worker still loading.
        def order(futures):
            return iter(futures)

        stderr = io.StringIO()
        with (patch.object(server, "EngineWorker", side_effect=engine),
              patch.object(server.concurrent.futures, "ThreadPoolExecutor", Executor),
              patch.object(server.concurrent.futures, "as_completed", side_effect=order),
              contextlib.redirect_stderr(stderr)):
            with self.assertRaises(RuntimeError) as received:
                spawn(["0", "1", "2"])
        self.assertIs(received.exception, failure)
        self.assertEqual((early.close_count, late.close_count), (1, 1))
        self.assertIn("synthetic shutdown error", stderr.getvalue())

    def test_closes_accepted_worker_if_a_later_submission_fails(self):
        first = FakeEngine()
        failure = RuntimeError("synthetic submit failure")

        class Executor(concurrent.futures.ThreadPoolExecutor):
            def submit(self, fn, idx, group):
                if idx == 1:
                    raise failure
                return super().submit(fn, idx, group)

        with (patch.object(server, "EngineWorker", return_value=first),
              patch.object(server.concurrent.futures, "ThreadPoolExecutor", Executor)):
            with self.assertRaises(RuntimeError) as received:
                spawn(["0", "1"])
        self.assertIs(received.exception, failure)
        self.assertEqual(first.close_count, 1)

    def test_successful_pool_keeps_configured_order(self):
        engines = {s: FakeEngine() for s in ("0,1", "2,3", "4,5")}

        def engine(_bin, _on_card, _card, card_spec, *_args, **_kwargs):
            return engines[card_spec]

        with (patch.object(server, "EngineWorker", side_effect=engine),
              patch.object(server.concurrent.futures, "as_completed", side_effect=lambda fs: reversed(list(fs)))):
            pool = spawn(["0,1", "2,3", "4,5"])
        self.assertEqual([r.card_spec for r in pool.replicas], ["0,1", "2,3", "4,5"])
        self.assertEqual([e.close_count for e in engines.values()], [0, 0, 0])
        pool.close()
        self.assertEqual([e.close_count for e in engines.values()], [1, 1, 1])

    def test_closes_engine_when_scheduler_construction_fails(self):
        for groups in (["0"], ["0", "1"]):
            with self.subTest(groups=groups):
                failed = FakeEngine(slots=2, fail_on_close=True)
                healthy = FakeEngine(slots=2)
                failure = RuntimeError("synthetic scheduler startup error")

                def engine(_bin, _on_card, _card, card_spec, *_args, **_kwargs):
                    return failed if card_spec == "0" else healthy

                def scheduler(eng):
                    if eng is failed:
                        raise failure
                    return healthy_scheduler

                stderr = io.StringIO()
                with (patch.object(server, "EngineWorker", side_effect=engine),
                      patch.object(server, "ContinuousBatchScheduler", side_effect=scheduler) as create_scheduler,
                      contextlib.redirect_stderr(stderr)):
                    healthy_scheduler = Mock()
                    with self.assertRaises(RuntimeError) as received:
                        spawn(groups, slots=2)
                self.assertIs(received.exception, failure)
                self.assertEqual(failed.close_count, 1)
                self.assertIn("synthetic shutdown error", stderr.getvalue())
                self.assertEqual(create_scheduler.call_count, len(groups))
                self.assertEqual(healthy.close_count, len(groups) - 1)
                self.assertEqual(healthy_scheduler.close.call_count, len(groups) - 1)

    def test_closes_engine_when_wide_thread_cannot_start(self):
        engine = FakeEngine(slots=2)
        engine.card_spec = "0"
        failure = RuntimeError("can't start new thread")
        with (patch.object(server, "EngineWorker", return_value=engine),
              patch.object(server.threading.Thread, "start", side_effect=failure)):
            with self.assertRaises(RuntimeError) as received:
                spawn(["0"], slots=2)
        self.assertIs(received.exception, failure)
        self.assertEqual(engine.close_count, 1)

    def test_single_replica_remains_synchronous(self):
        engine = FakeEngine()
        with (patch.object(server, "EngineWorker", return_value=engine),
              patch.object(server.concurrent.futures, "ThreadPoolExecutor", side_effect=AssertionError)):
            pool = spawn(["0"])
        self.assertIs(pool.primary.engine, engine)
        pool.close()
        self.assertEqual(engine.close_count, 1)


class P2pArgTest(unittest.TestCase):
    def test_health_p2p_policy_uses_native_integer_prefix(self):
        cases = (
            (None, "auto"),
            ("", "auto"),
            (" ", "off"),
            ("0", "off"),
            ("00", "off"),
            ("1", "auto"),
            (" -002tail", "auto"),
            ("+000tail", "off"),
            ("yes", "off"),
            ("off", "off"),
            ("1e2", "auto"),
            ("+ 1", "off"),
            ("٠١", "off"),
        )
        eng = server.EngineWorker.__new__(server.EngineWorker)
        eng.__dict__.update(
            ready=True, arch="qwen4exp", mode="lossless", kv="f16", ctx=4096,
            tp=2, p2p=None, mtp=0, mtp_adaptive=False, mtp_tau=None, mtp_tau_cum=None,
            spec_kind="none", dflash_spec=0, observed_spec_kind=None,
            observed_spec_depth=None, slots=1, card_spec="0,1",
        )
        replica = server.ReplicaWorker(index=0, engine=eng, scheduler=None, card_spec="0,1")
        handler = server.make_http_handler(server.ReplicaPool([replica]), None, "mock", "qwen4", ["0,1"], 0)

        def get_mode():
            with contextlib.closing(http.client.HTTPConnection(*httpd.server_address, timeout=2)) as conn:
                conn.request("GET", "/health")
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                return json.load(response)["p2p"]

        with server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as httpd:
            thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01})
            thread.start()
            try:
                for raw, expected in cases:
                    with self.subTest(raw=raw), patch.dict(os.environ):
                        if raw is None:
                            os.environ.pop("B70_TP_P2P", None)
                        else:
                            os.environ["B70_TP_P2P"] = raw
                        self.assertEqual(get_mode(), expected)
                for explicit, raw in (("auto", "0"), ("off", "1")):
                    with self.subTest(explicit=explicit), patch.dict(os.environ, {"B70_TP_P2P": raw}):
                        eng.p2p = explicit
                        self.assertEqual(get_mode(), explicit)
            finally:
                httpd.shutdown()
                thread.join()

    def test_validate_and_parse_p2p_flags(self):
        server.validate_p2p_mode(None)
        server.validate_p2p_mode("auto")
        server.validate_p2p_mode("off")
        with self.assertRaises(ValueError):
            server.validate_p2p_mode("bogus")

        ap = server.build_arg_parser()
        base = ["--engine-bin", "/bin/true", "--model", "/tmp/m.gguf"]
        self.assertIsNone(ap.parse_args(base).p2p)
        self.assertEqual(ap.parse_args(base + ["--no-p2p"]).p2p, "off")
        self.assertEqual(ap.parse_args(base + ["--p2p", "off"]).p2p, "off")
        self.assertEqual(ap.parse_args(base + ["--p2p", "auto"]).p2p, "auto")
        self.assertEqual(ap.parse_args(base + ["--no-p2p", "--p2p", "auto"]).p2p, "auto")

    def test_engine_worker_forwards_p2p_flag_and_env(self):
        captured = {}

        class FakeProc:
            def __init__(self, cmd, **kwargs):
                captured["cmd"] = list(cmd)
                captured["env"] = dict(kwargs.get("env") or {})
                self.stdin = Mock(fileno=lambda: 0)
                self.stdout = Mock(fileno=lambda: 1)

            def poll(self):
                return None

        with (patch.object(server.subprocess, "Popen", side_effect=FakeProc),
              patch.object(server.EngineWorker, "_wait_until_ready", return_value=None)):
            w = server.EngineWorker("/bin/b70_engine", None, 0, "0,1", "/tmp/m.gguf", 4096, "f16", p2p="off")
        self.assertIn("--p2p", captured["cmd"])
        self.assertEqual(captured["cmd"][captured["cmd"].index("--p2p") + 1], "off")
        self.assertEqual(captured["env"].get("B70_TP_P2P"), "0")
        self.assertEqual(w.p2p, "off")


if __name__ == "__main__":
    unittest.main()
