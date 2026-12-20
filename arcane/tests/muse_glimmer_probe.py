"""Shared inputs and fault checks for standalone Glimmer GPU probes."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from arcane_probe import check_health, check_idle, sha_ids


def probe_env(**flags):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("B70_", "ONEAPI_DEVICE_SELECTOR"))}
    return dict(env, ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", ZES_ENABLE_SYSMAN="1", B70_HOST_CACHE="0",
                B70_MUSE_UNIFORM_Q4K="1", B70_VERIFY_CHUNK="8", **flags)


def require_ready(line: str, tp: int, depth: int, *, adaptive: bool = False):
    """Check individual READY fields. A depth like mtp=2 cannot establish tp=2."""
    expected = dict(arch="muse-glimmer", tp=str(tp), mtp=str(depth), spec="dflash2" if depth else "none",
                    mtp_adaptive=str(int(adaptive)), slots="1", kv="f16", mode="lossless", ctx="12288")
    fields = line.split()
    if not fields or fields[0] != "@@READY":
        raise ValueError(line)
    for key, value in expected.items():
        if [f for f in fields[1:] if f.startswith(key + "=")] != [key + "=" + value]:
            raise ValueError(f"Expected {key}={value} in {line}")


def serial_ids(folder: Path, tag: str):
    """Read a complete serial transcript with independent CPU and GPU checks."""
    record = json.loads((folder / "comparisons.json").read_text())[tag]
    source = folder / f"{tag}.input"
    n, m, *ids = map(int, source.read_text().split())
    if (n + m != len(ids) or not 1 <= n <= 256 or m != 256 or record["reference_top1"] != m
            or record["prompt_ids_sha256"] != sha_ids(ids[:n]) or record["generated_ids_sha256"] != sha_ids(ids[n:])):
        raise ValueError(f"Unexpected serial reference for {tag}")
    return source, record["generated_ids_sha256"]


def run_probe(cmd, env, source: Path, path: Path, cursor, timeout=900):
    check_idle()
    check_health(cursor)
    with source.open("rb") as src, path.open("xb") as log:
        p = subprocess.Popen(cmd, stdin=src, stdout=log, stderr=subprocess.STDOUT, env=env)
        deadline = time.monotonic() + timeout
        try:
            while p.poll() is None:
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    check_health(cursor)
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"Probe timed out, see {path}")
        finally:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
                p.wait(timeout=60)
        check_health(cursor)
        check_idle()
        if p.returncode:
            raise RuntimeError(f"GPU probe exited {p.returncode}, see {path}")
        log.write(b"MUSE_GPU_OK faults=0\n")
