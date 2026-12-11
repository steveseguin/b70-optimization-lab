"""Wave-15O: /ui capability badges, launch-time labeling and no silent llama-server no-ops."""
from types import SimpleNamespace
import unittest
from unittest import mock

from b70_cli import daemon
from b70_cli.dashboard import DASHBOARD_HTML
from test_b70_daemon_stream import serve
from test_dashboard import Controls, request


class DashboardCapabilityTests(unittest.TestCase):
    def test_health_badges_cover_spec_topology_and_version(self):
        for needle in ("function specLabel(health)", "health.observed_spec_depth", "health.dflash_spec",
                       "['Spec', health && specLabel(health)]", "['TP', health?.tp]",
                       "['Replicas', health?.replicas]", "['Engine', health?.version]"):
            self.assertIn(needle, DASHBOARD_HTML)

    def test_launch_time_and_per_request_controls_are_labeled(self):
        with serve(daemon.make_handler(mock.Mock())) as port:
            status, _, raw = request(port, "GET", "/ui")
        self.assertEqual(status, 200)
        html = raw.decode()
        controls = Controls()
        controls.feed(html)
        self.assertIn("launch-note", controls.elements)
        self.assertIn("Engine settings (launch-time)", html)
        self.assertIn("Sampling (per request, no reload)", html)


class LlamaServerFallbackTests(unittest.TestCase):
    def plan(self, backend):
        return SimpleNamespace(backend=backend, command=["llama-server", "-ctk", "f16"], env={},
                               effective_quality="lossless")

    def test_arcane_only_settings_are_rejected_not_ignored(self):
        for fields in ({"p2p": "off"}, {"host_cache_mb": 0}, {"p2p": "auto", "host_cache_mb": 64}):
            with self.subTest(fields=fields):
                plan = self.plan("llama-server")
                with self.assertRaisesRegex(ValueError, "native Arcane engine"):
                    daemon._configure_dashboard_launch(plan, fields, "llama")
                self.assertEqual(plan.env, {})

    def test_supported_llama_server_settings_still_apply(self):
        plan = self.plan("llama-server")
        daemon._configure_dashboard_launch(plan, {"kv": "f16", "p2p": None}, "llama")
        self.assertEqual(plan.env, {})
        daemon._configure_dashboard_launch(self.plan("llama-server"), {"p2p": "auto"}, "llama")
        with self.assertRaisesRegex(ValueError, "uses f16 KV"):
            daemon._configure_dashboard_launch(self.plan("llama-server"), {"kv": "q8_0"}, "llama")
        native = self.plan("inkling2")
        daemon._configure_dashboard_launch(native, {"host_cache_mb": 32}, "inkling2")
        self.assertEqual(native.env["B70_HOST_CACHE_MB"], "32")


if __name__ == "__main__":
    unittest.main()
