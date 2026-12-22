"""Windows-only scratch probe; no model or GPU. Finite child sleep bounds the reproduction."""
import contextlib
import os
import subprocess
import sys
import time
from unittest.mock import patch

import test_universal_server as fixtures
import universal_server as server

assert os.name == "nt"
child = subprocess.Popen([sys.executable, "-u", "-c", """
import time
print("@@CAP g2=1", flush=True)
print("@@READY ctx=65536 slots=1", flush=True)
# Deliberately keep stdin open without consuming any bytes.
time.sleep(5)
"""], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
with child, patch.object(server.subprocess, "Popen", return_value=child):
    pool = fixtures.spawn(["0"], stall_timeout=0.15)
    engine = pool.primary.engine
    with contextlib.closing(pool):
        start = time.monotonic()
        try:
            engine.generate([12345] * 50000, 2, [], lambda _: None)
        except server.WorkerPipeError as error:
            elapsed = time.monotonic() - start
            print(f"STALL_LIMIT_S=0.15 ELAPSED_S={elapsed:.3f} ERROR={error}")
            assert elapsed >= 3, "Expected unbounded Windows write to wait for child exit"
            assert "stdin write failed" in str(error) or "stdin closed" in str(error), error
            assert engine.broken and not engine.ready
            print("WINDOWS_STDIN_DEADLINE_GAP_REPRODUCED")
        else:
            raise AssertionError("unexpected success")
