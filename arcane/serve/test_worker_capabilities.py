"""CPU-only coverage of the engine startup handshake and its HTTP report."""
import unittest
from unittest.mock import Mock, patch

import universal_server as server


def worker_with_handshake(*lines):
    with (patch.object(server.subprocess, "Popen"),
          patch.object(server.EngineWorker, "_readline_bytes",
                       side_effect=[*lines, b"@@READY slots=1\n"])):
        return server.EngineWorker("fake", None, 0, "", "fake.gguf", 4096, "f16")


class WorkerCapabilitiesTest(unittest.TestCase):
    def test_absent_and_legacy_advertisements(self):
        for lines, raw, g2 in [
            ([], {}, False),
            ([b"@@CAP g2=1\n"], {"g2": "1"}, True),
        ]:
            with self.subTest(lines=lines):
                worker = worker_with_handshake(*lines)
                self.assertEqual(worker.capabilities, raw)
                self.assertIs(worker.supports_g2, g2)
                self.assertIs(worker.has_g2, g2)
                self.assertFalse(worker.supports_sampling)
                self.assertFalse(worker.supports_vision)
                self.assertFalse(worker.supports_host_cache)

    def test_multi_key_and_multi_line_advertisements(self):
        worker = worker_with_handshake(
            b"@@CAP g2=1 sampling=1 vision=1\n",
            b"@@CAP\thost_cache=1 transport=pipe=v2 no_value =ignored\n",
            b"@@CAPTION transport=ignored\n",
        )
        self.assertEqual(worker.capabilities, {
            "g2": "1", "sampling": "1", "vision": "1", "host_cache": "1",
            "transport": "pipe=v2",
        })
        self.assertTrue(worker.supports_g2)
        self.assertTrue(worker.supports_sampling)
        self.assertTrue(worker.supports_vision)
        self.assertTrue(worker.supports_host_cache)

    def test_health_reports_pool_and_replica_capabilities(self):
        workers = [
            worker_with_handshake(b"@@CAP g2=1 sampling=1 mode=v1 wire=ab\n"),
            worker_with_handshake(b"@@CAP g2=1 sampling=0 vision=true mode=v1 wire=cd\n"),
        ]
        replicas = [server.ReplicaWorker(i, str(i), worker, None)
                    for i, worker in enumerate(workers)]
        handler_type = server.make_http_handler(server.ReplicaPool(replicas), None, "mock",
                                                "model", ["0", "1"], 0)
        request = handler_type.__new__(handler_type)
        request.path = "/health"
        request._json = Mock()
        request.do_GET()
        status, health = request._json.call_args.args
        self.assertEqual(status, 200)
        shared = {"g2": True, "sampling": False, "vision": False, "host_cache": False,
                  "mode": "v1"}
        self.assertEqual(health["capabilities"], shared)
        self.assertEqual(health["replica_status"][0]["capabilities"],
                         {**shared, "sampling": True, "wire": "ab"})
        self.assertEqual(health["replica_status"][1]["capabilities"], {**shared, "wire": "cd"})
