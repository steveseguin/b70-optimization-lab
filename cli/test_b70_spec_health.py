"""Test that /health separates native readiness from requested speculation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import urllib.request
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
SERVE = ROOT / "experiments" / "own-xpu-runtime" / "b70-engine" / "serve"
sys.path.insert(0, str(SERVE))
from universal_server import EngineWorker, ThreadingHTTPServer, make_http_handler


READY_STUB = """#!/usr/bin/env python3
import os
import sys
print(os.environ["MOCK_SPEC_READY"], flush=True)
for line in sys.stdin:
    if line.strip() == "Q":
        break
"""


@unittest.skipUnless(os.name == "posix", "native worker uses the POSIX bundle entry point")
class TestNativeSpecHealth(unittest.TestCase):
    def test_observed_metadata_does_not_fall_back_to_request(self):
        cases = (
            # (native READY fields, DFlash request, old fields, new fields)
            ("spec=dflash2 mtp=7", True, ("dflash2", 7, 7), ("dflash2", 7)),
            ("spec=dflash2 mtp=3", True, ("dflash2", 3, 7), ("dflash2", 3)),
            ("spec=mtp mtp=5", True, ("mtp", 5, 7), ("mtp", 5)),
            ("mtp=7", True, ("dflash2", 7, 7), (None, 7)),
            ("spec=dflash2", True, ("dflash2", 0, 7), ("dflash2", None)),
            ("", True, ("dflash2", 0, 7), (None, None)),
            ("spec=mtp mtp=5", False, ("mtp", 5, 0), ("mtp", 5)),
            ("spec=none mtp=0", False, ("none", 0, 0), ("none", 0)),
        )
        with tempfile.TemporaryDirectory() as td:
            stub = Path(td) / "mock_engine"
            stub.write_text(READY_STUB, encoding="utf-8")
            stub.chmod(0o755)
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for suffix, use_dflash, expected_old, expected_observed in cases:
                with self.subTest(suffix=suffix, use_dflash=use_dflash):
                    ready = "@@READY arch=qwen4exp ctx=4096 kv=f16 eos=7 tp=1 slots=1 tok=1 " + suffix
                    with patch.dict(os.environ, {"MOCK_SPEC_READY": ready}):
                        worker = EngineWorker(
                            str(stub), None, 0, "", "fixture-model", 4096, "f16",
                            mtp=0 if use_dflash or suffix.startswith("spec=none") else 5,
                            dflash="fixture-draft" if use_dflash else "", dflash_spec=7,
                        )
                    try:
                        replica = SimpleNamespace(engine=worker)
                        pool = SimpleNamespace(primary=replica, replicas=[replica], health_summary=lambda: {})
                        handler = make_http_handler(pool, None, "native", "fixture-model", ["0"], 0)
                        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
                            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
                            thread.start()
                            try:
                                with opener.open(f"http://127.0.0.1:{server.server_port}/health", timeout=5) as resp:
                                    health = json.load(resp)
                            finally:
                                server.shutdown()
                                thread.join()
                    finally:
                        worker.close()
                    self.assertEqual(health["status"], "ready")
                    self.assertEqual(tuple(health[k] for k in ("spec", "mtp", "dflash_spec")), expected_old)
                    self.assertEqual(
                        (health["observed_spec_kind"], health["observed_spec_depth"]), expected_observed
                    )
