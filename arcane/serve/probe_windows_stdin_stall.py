"""CPU-only Windows protocol timing; not model throughput."""
import contextlib
import os
import subprocess
import sys
import time
from unittest.mock import patch

import test_universal_server as fixtures
import universal_server as server

assert os.name == "nt"
# Exact #571 reproduction, with the bounded implementation.
child = subprocess.Popen([sys.executable, "-u", "-c", """
import time
print("@@CAP g2=1", flush=True)
print("@@READY ctx=65536 slots=1", flush=True)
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
            assert elapsed < 1.5 and "stdin write timed out" in str(error), error
            assert engine.broken and not engine.ready
            assert not engine._pipe_writer._thread.is_alive()
        else:
            raise AssertionError("unexpected success")

# Same direct child, same frame, same read path; only sender changes.
child = subprocess.Popen([sys.executable, "-u", "-c", """
import sys
print("@@READY ctx=65536 slots=1")
for line in sys.stdin:
    if line.strip() == "Q":
        break
    print("@@OK")
"""], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
with child, patch.object(server.subprocess, "Popen", return_value=child):
    pool = fixtures.spawn(["0"], stall_timeout=3)
    engine = pool.primary.engine
    writer = engine._pipe_writer
    with contextlib.closing(pool), engine.lock:
        # The transaction lock and reply validation are identical across arms.
        try:
            for label in ("direct", "threaded", "threaded", "direct"):
                engine._pipe_writer = writer if label == "threaded" else None
                start = time.perf_counter()
                for _ in range(1000):
                    engine._write_all(b"E 1234\n")
                    assert engine._readline_bytes().strip() == b"@@OK"
                print(f"PROTOCOL_ARM={label} command_reply_us={(time.perf_counter()-start)*1000:.2f}")
        finally:
            engine._pipe_writer = writer
