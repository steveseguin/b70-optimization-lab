"""Utilities for opt-in Linux Arcane GPU experiments using the single-slot worker protocol."""
import hashlib
import math
import os
from pathlib import Path
import re
import select
import subprocess
import time

FAULT = re.compile(r"Fault response|CAT error|engine reset|job timed out|GPU HANG|GPU coredump|GuC.*reset|"
                   r"catastrophic error|Engine error|XE_EXEC_QUEUE|DRM_IOCTL|\bpage fault\b", re.I)
PROMPTS = {
    "code": ("Write a Python function that parses an ISO-8601 date string without using the datetime module, "
             "validates month and day ranges including leap years, and returns a (year, month, day) tuple. "
             "Include docstrings and unit tests."),
    "math": ("A tank holds 1200 litres. Pipe A fills it in 6 hours, pipe B fills it in 4 hours, "
             "and a drain empties it in 12 hours. If all three are opened at once on an empty tank, "
             "how long until it is full? Show every step of the working."),
    "prose": ("Write a short essay explaining to a general reader why a city might choose to replace "
              "street parking with protected bike lanes, covering the costs, the benefits, and the "
              "objections local shop owners usually raise."),
}


def sha_ids(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def journal(*args):
    return subprocess.check_output(["journalctl", "-k", "-b", "-o", "cat", "--no-pager", *args],
                                   text=True, timeout=15)


def journal_cursor():
    cursor = journal("-n", "1", "--show-cursor").partition("-- cursor: ")[2].strip()
    if not cursor:
        raise RuntimeError("Kernel journal cursor unavailable")
    return cursor


def check_health(cursor):
    entries = journal("--after-cursor=" + cursor)
    hits = [line for line in entries.splitlines() if FAULT.search(line)]
    if hits:
        raise RuntimeError("GPU fault\n" + "\n".join(hits))


def check_idle():
    for child in Path("/proc").iterdir():
        if not child.name.isdigit():
            continue
        try:
            name = (child / "comm").read_text().strip()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if name in ("b70_engine", "arcane", "llama-server"):
            raise RuntimeError(f"Competing worker {name} pid={child.name}")


def tokenize(engine, model, prompt, env, effort=None):
    cmd = [engine, "--model", model, "--tokenize-only"]
    if effort is not None:
        cmd += ["--reasoning-effort", effort]
    result = subprocess.run([*cmd, "--chat", prompt], text=True, capture_output=True, env=env, timeout=45)
    match = re.search(r"^TOKENS ([0-9,]+)$", result.stdout, re.M)
    if result.returncode or not match:
        raise RuntimeError(f"Tokenization failed: {result.stderr[-1000:]}")
    return list(map(int, match[1].split(",")))


class Worker:
    """Run an uncached arm, poll the journal throughout startup and drain Q before exiting."""

    def __init__(self, cmd, env, log, cursor):
        self.cmd, self.env, self.log, self.cursor = cmd, env, log, cursor
        self.buffer = bytearray()

    def __enter__(self):
        check_idle()
        check_health(self.cursor)
        self.last_check = start = time.monotonic()
        with self.log.open("xb") as stderr:
            self.proc = subprocess.Popen([*self.cmd, "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=stderr, bufsize=0, env=self.env)
        try:
            while True:
                line = self.receive(start + 360)
                if line.startswith("@@READY "):
                    self.ready = line
                    break
            self.load_s = round(time.monotonic() - start, 3)
            if "kv=f16" not in line or "slots=1 " not in line:
                raise RuntimeError(f"Worker configuration mismatch: {line}")
            return self
        except BaseException:
            self.close()
            raise

    def poll_health(self, now):
        if now - self.last_check >= 3:
            check_health(self.cursor)
            self.last_check = now

    def receive(self, deadline):
        while True:
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError(f"Worker timed out, see {self.log}")
            self.poll_health(now)
            if b"\n" in self.buffer:
                line, _, self.buffer = self.buffer.partition(b"\n")
                text = line.decode().strip()
                if text.startswith("@@ERR"):
                    raise RuntimeError(text)
                return text
            fd = self.proc.stdout.fileno()
            if select.select([fd], [], [], min(3., deadline - now))[0]:
                raw = os.read(fd, 8192)
                self.arrival_ns = time.monotonic_ns()  # Every complete line in the same read arrived together.
                if not raw:
                    raise RuntimeError(f"Worker exited unexpectedly, see {self.log}")
                self.buffer.extend(raw)

    def send(self, s):
        self.proc.stdin.write((s + "\n").encode())
        self.proc.stdin.flush()

    def command(self, cmd, prefix="@@OK", timeout=120):
        self.send(cmd)
        reply = self.receive(time.monotonic() + timeout)
        if not reply.startswith(prefix):
            raise RuntimeError(f"Command {cmd[:18]} failed: {reply[:250]}")
        return reply

    def generate(self, ids, count, *, prefill_timeout=300):
        self.command("R")
        fed = self.command("F " + " ".join(map(str, ids)), "@@FED ", timeout=prefill_timeout)
        words = fed.split()
        elapsed = float(words[3])
        fields = dict(s.split("=", 1) for s in words[4:] if "=" in s)
        if (int(words[1]) != len(ids) or int(fields.get("restored", -1)) != 0
                or int(fields.get("eval", -1)) != len(ids) or not math.isfinite(elapsed) or elapsed <= 0):
            raise RuntimeError(f"Cached or invalid prefill: {fed}")
        reply = self.generate_after_feed(int(words[2]), count)
        return dict(prompt_tokens=len(ids), prefill_ms=elapsed, prefill_tok_s=round(1000 * len(ids) / elapsed, 3),
                    **reply)

    def generate_after_feed(self, first, count):
        """Read all output IDs following a separately validated F command."""
        self.send(f"G {count}")
        generated = []
        eos = False
        deadline = time.monotonic() + 480
        while True:
            msg = self.receive(deadline)
            if msg.startswith("@@DONE "):
                break
            if eos or not msg.startswith(("@@TOK ", "@@EOS ")):
                raise RuntimeError(f"Unexpected worker response: {msg[:180]}")
            generated.append(int(msg.split()[1]))
            eos = msg.startswith("@@EOS ")
        n, ms = int(msg.split()[1]), float(msg.split()[2])
        if not (0 < n <= count and n + int(eos) == len(generated) and (n == count or eos)
                and len(generated) <= count and generated[0] == first and min(generated) >= 0
                and ms > 0 and math.isfinite(ms)):
            raise RuntimeError(f"Invalid generation count or timing: {msg}")
        return dict(decode_ms=ms, n=n, eos=eos, decode_tok_s=round(1000 * n / ms, 3), sha256=sha_ids(generated))

    def close(self):
        try:
            if self.proc.poll() is None:
                try:
                    self.send("Q")
                except BrokenPipeError:
                    pass
                try:
                    self.proc.communicate(timeout=60)
                except subprocess.TimeoutExpired:
                    self.proc.terminate()
                    self.proc.communicate(timeout=30)
        finally:
            self.proc.stdin.close()
            self.proc.stdout.close()
            check_health(self.cursor)
            check_idle()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        if exc_type is None and self.proc.returncode:
            raise RuntimeError(f"Worker exit {self.proc.returncode}, see {self.log}")
