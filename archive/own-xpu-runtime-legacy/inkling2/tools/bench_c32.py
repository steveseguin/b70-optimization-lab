#!/usr/bin/env python3
"""Frozen-C1 oracle and unprofiled Phase 1A wide-decode benchmark driver.

The frozen ink_run and candidate ink_run_multi execute sequentially. Golden FP32 rows live in
headerless INK_SAVE_GEN files; the candidate streams one row at a time over its binary protocol.
Only the current row is resident in the Python comparator. No GPU work is done by --help or py_compile.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import select
import subprocess
import sys
import time
from dataclasses import dataclass, field

DEFAULT_WIDTHS = (1, 4, 8, 9, 15, 16, 17, 31, 32)
BENCH_WIDTHS = (1, 4, 8, 16, 32)
SPLIT_DEFAULT_WIDTHS = tuple(w for w in DEFAULT_WIDTHS if w >= 2)
SPLIT_BENCH_WIDTHS = tuple(w for w in BENCH_WIDTHS if w >= 2)
FROZEN_C1_SHA256 = "c0d0c3269b4a8be85c61411420a7033ed6d028f79a45a2ff0fc6edcb12f8c427"


class Failure(RuntimeError):
    pass


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    seed: int = 0

    def command(self) -> str:
        return f"{self.temperature:.9g} {self.top_p:.9g} {self.top_k} {self.min_p:.9g} {self.seed}"

    def golden_value(self) -> str:
        return f"{self.temperature:.9g} {self.top_p:.9g} {self.top_k} {self.min_p:.9g} {self.seed}"


@dataclass
class Request:
    rid: int
    prompt: list[int]
    prompt_path: Path
    max_new: int
    sampling: Sampling
    golden_path: Path | None = None
    golden_ids: list[int] = field(default_factory=list)
    observed: int = 0
    done: bool = False
    slot: int = -1
    decode_s: float = 0.0
    end_reason: str = ""
    reused: bool = False


def read_ids(path: Path, vocab: int) -> list[int]:
    values = [int(x) for x in path.read_text().split()]
    if not values:
        raise Failure(f"empty token file: {path}")
    for index, token in enumerate(values):
        if token < 0 or token >= vocab:
            raise Failure(f"{path}: token {index} has ID {token}, outside logical vocabulary [0,{vocab})")
    return values


def write_prompts(base: list[int], count: int, directory: Path, args, vary: bool) -> list[list[int]]:
    directory.mkdir(parents=True, exist_ok=True)
    max_prompt = args.ctx - args.n_gen - 8
    if max_prompt < 1:
        raise Failure("ctx must leave n_gen + 8 positions")
    prompts = []
    for rid in range(count):
        if args.prompt_tokens:
            target = args.prompt_tokens
            if vary:
                target = max(1, target - (rid % 4) * max(1, target // 16))
        else:
            target = 1 + (rid * 37) % len(base) if vary else len(base)
        if target > max_prompt:
            raise Failure(f"request {rid}: prompt {target} exceeds safe limit {max_prompt}")
        rotation = (rid * 131) % len(base)
        source = base[rotation:] + base[:rotation]
        prompt = (source * ((target + len(source) - 1) // len(source)))[:target]
        prompts.append(prompt)
    if count > 1 and len({tuple(p) for p in prompts}) < 2:
        raise Failure("prompt corpus is not heterogeneous; supply richer --tokens or --prompts")
    return prompts


def load_prompts(paths: list[Path], count: int, vocab: int) -> list[list[int]]:
    if len(paths) < count:
        raise Failure(f"need at least {count} --prompts files, got {len(paths)}")
    return [read_ids(p, vocab) for p in paths[:count]]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clean_env(args) -> dict[str, str]:
    env = os.environ.copy()
    # The oracle is always frozen single-card; MultiProcess reapplies only the selected candidate topology afterward.
    for key in list(env):
        if key.startswith("INK_SPLIT"):
            env.pop(key, None)
    for key in (
        "INK_DRAFT", "INK_TURNS", "INK_SERVE", "INK_SEQS", "INK_SAMPLE", "INK_SAVE_GEN",
        "INK_SAVE_LOGITS", "INK_LOAD_CACHE", "INK_SAVE_CACHE", "INK_SHARD",
        "INK_MULTI_LOGITS", "INK_MULTI_FIXED", "INK_PROF", "INK_ROUTE_STATS", "INK_DUMP",
        "INK_DUMP_ONLY", "INK_HOST_ARGMAX",
    ):
        env.pop(key, None)
    env["INK_SPEC"] = "0"
    env["INK_UBATCH"] = str(args.ubatch)
    env.setdefault("ZES_ENABLE_SYSMAN", "1")
    return env


def generate_golden(req: Request, args, base_env: dict[str, str], log_dir: Path) -> None:
    req.golden_path = req.prompt_path.with_suffix(".golden.f32")
    env = base_env.copy()
    env["INK_SAVE_GEN"] = str(req.golden_path)
    if req.sampling.temperature > 0:
        env["INK_SAMPLE"] = req.sampling.golden_value()
    cmd = [str(args.ink_run), str(args.model), str(args.card), str(req.prompt_path), str(req.max_new), str(args.ctx)]
    log_path = log_dir / f"request-{req.rid}.golden.stderr"
    with log_path.open("w") as err:
        try:
            p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=err,
                               timeout=args.timeout or None, check=False)
        except subprocess.TimeoutExpired as e:
            raise Failure(f"golden timeout for request {req.rid}") from e
    if p.returncode:
        raise Failure(f"golden request {req.rid} exited {p.returncode}; see {log_path}")
    lines = [line for line in p.stdout.decode("ascii").splitlines() if line.startswith("ids:")]
    if len(lines) != 1:
        raise Failure(f"golden request {req.rid}: expected one ids line, got {len(lines)}")
    req.golden_ids = [int(x) for x in lines[0][4:].split()]
    expected_size = len(req.golden_ids) * args.vocab * 4
    actual_size = req.golden_path.stat().st_size
    if actual_size != expected_size:
        raise Failure(f"golden request {req.rid}: {actual_size} bytes, expected {expected_size}")


def first_word_mismatch(expected: bytes, observed: bytes) -> tuple[int, int, int]:
    expected_words = memoryview(expected).cast("I")
    observed_words = memoryview(observed).cast("I")
    for i, (a, b) in enumerate(zip(expected_words, observed_words)):
        if a != b:
            return i, a, b
    raise AssertionError("different rows have no differing word")


class Oracle:
    def __init__(self, requests: list[Request], vocab: int, directory: Path, keep: bool, require_eos: bool):
        self.requests = {r.rid: r for r in requests}
        self.vocab = vocab
        self.row_bytes = vocab * 4
        self.eos = None
        self.keep = keep
        self.require_eos = require_eos
        self.handles = {}
        self.completed = set()
        self.digest_file = (directory / "row-digests.jsonl").open("w")

    def set_eos(self, eos: int) -> None:
        self.eos = eos
        if self.require_eos and not any(r.golden_ids and r.golden_ids[-1] == eos for r in self.requests.values()):
            self.digest_file.close()
            raise Failure(f"EOS {eos} was not exercised; provide an EOS-producing prompt or explicitly use --allow-no-eos")

    def start(self, req: Request) -> None:
        self.handles[req.rid] = req.golden_path.open("rb")

    def token(self, req: Request, gen: int, token: int, position: int, payload: bytes) -> None:
        if req.done or gen != req.observed:
            raise Failure(f"request {req.rid}: generation index {gen}, expected {req.observed}")
        if gen >= len(req.golden_ids):
            raise Failure(f"request {req.rid}: candidate generated past golden length {len(req.golden_ids)}")
        expected_id = req.golden_ids[gen]
        if token != expected_id:
            raise Failure(f"first ID mismatch: request={req.rid} step={gen} position={position} expected={expected_id} observed={token}")
        expected_position = len(req.prompt) + gen
        if position != expected_position:
            raise Failure(f"request {req.rid} step {gen}: position {position}, expected {expected_position}")
        if len(payload) != self.row_bytes:
            raise Failure(f"request {req.rid} step {gen}: payload {len(payload)} bytes, expected {self.row_bytes}")
        golden = self.handles[req.rid].read(self.row_bytes)
        if len(golden) != self.row_bytes:
            raise Failure(f"request {req.rid} step {gen}: short golden row")
        digest = hashlib.sha256(golden).hexdigest()
        observed_digest = hashlib.sha256(payload).hexdigest()
        self.digest_file.write(json.dumps({"request": req.rid, "step": gen, "position": position,
                                           "token": token, "sha256": digest}) + "\n")
        if golden != payload:
            index, expected_bits, observed_bits = first_word_mismatch(golden, payload)
            raise Failure(
                f"first FP32 word mismatch: request={req.rid} step={gen} absolute_position={position} "
                f"logit_index={index} expected_bits=0x{expected_bits:08x} observed_bits=0x{observed_bits:08x} "
                f"expected_sha256={digest} observed_sha256={observed_digest}"
            )
        req.observed += 1

    def finish(self, req: Request, reason: str, generated: int) -> None:
        expected_reason = "eos" if req.golden_ids and req.golden_ids[-1] == self.eos else "max"
        if reason != expected_reason or generated != len(req.golden_ids) or req.observed != len(req.golden_ids):
            raise Failure(f"request {req.rid}: completion reason={reason} generated={generated} observed={req.observed} "
                          f"golden={len(req.golden_ids)} expected_reason={expected_reason}")
        req.done = True
        req.end_reason = reason
        self.completed.add(req.rid)
        self.handles.pop(req.rid).close()
        if not self.keep:
            req.golden_path.unlink()

    def close(self) -> None:
        self.digest_file.close()
        missing = set(self.requests) - self.completed
        if missing:
            raise Failure(f"requests not completed: {sorted(missing)}")
        if self.handles:
            raise Failure(f"golden files still open: {sorted(self.handles)}")


class MultiProcess:
    def __init__(self, args, width: int, directory: Path, fixed: bool, oracle: Oracle | None):
        self.args = args
        self.width = width
        self.fixed = fixed
        self.oracle = oracle
        self.logits = oracle is not None
        self.split_pipe = bool(getattr(args, "split_pipe", False))
        self.requests = {}
        self.slot_request = {}
        self.used_slots = set()
        self.batches = []  # physical decode batches, whether retired by B or P
        self.logical_waves = []
        self.pipeline_decode_s = 0.0
        self.pipeline_batches = 0
        self.pipeline_tokens = 0
        self.stats = None
        self._stdout_buf = bytearray()
        env = clean_env(args)
        if args.split is not None:
            env["INK_SPLIT"] = str(args.split)
            env["INK_SPLIT_CARDS"] = str(args.split_cards)
        if self.split_pipe:
            # Candidate-only opt-in: clean_env removed every inherited INK_SPLIT* setting.
            env["INK_SPLIT_PIPE"] = "1"
        if fixed:
            env["INK_MULTI_FIXED"] = "1"
        if self.logits:
            env["INK_MULTI_LOGITS"] = "1"
        if args.profile:
            env["INK_PROF"] = "1"
        if args.route_stats:
            env["INK_ROUTE_STATS"] = "1"
        self.log_path = directory / f"multi-c{width}-{'fixed' if fixed else 'drain'}.stderr"
        self.log = self.log_path.open("w")
        cmd = [str(args.ink_run_multi), "-multi-bench", str(width), str(args.n_gen), str(args.ctx),
               str(args.model), str(args.card), "/dev/null"]
        self.p = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.log, bufsize=0)
        try:
            os.set_blocking(self.p.stdin.fileno(), False)
            os.set_blocking(self.p.stdout.fileno(), False)
            line = self._line()
            fields = line.split()
            if len(fields) != 8 or fields[0] != "@@READY":
                raise Failure(f"multi ready record malformed: {line!r}")
            _, ctx, slots, vocab, padded, eos, dec_cap, mr_batch = fields
            if int(ctx) != args.ctx or int(slots) != width or int(vocab) != args.vocab:
                raise Failure(f"multi ready mismatch: {line!r}")
            self.padded_vocab = int(padded)
            self.eos = int(eos)
            self.dec_cap = int(dec_cap)
            self.mr_batch = bool(int(mr_batch))
            if self.split_pipe:
                ack = self._line()
                if ack != "@@SPLIT_PIPE 1":
                    raise Failure(f"multi split-pipe capability ack mismatch: {ack!r}")
        except Exception:
            self.abort()
            raise

    def _deadline(self) -> float | None:
        return time.monotonic() + self.args.timeout if self.args.timeout > 0 else None

    @staticmethod
    def _remaining(deadline: float | None) -> float | None:
        if deadline is None:
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise Failure("multi protocol I/O timed out")
        return remaining

    def _wait_io(self, fd: int, events: int, deadline: float | None) -> None:
        poller = select.poll()
        poller.register(fd, events)
        while True:
            remaining = self._remaining(deadline)
            timeout_ms = None if remaining is None else max(1, int(remaining * 1000 + 0.999))
            if poller.poll(timeout_ms):
                return

    def _fill(self, deadline: float | None) -> bool:
        self._wait_io(self.p.stdout.fileno(), select.POLLIN, deadline)
        try:
            block = os.read(self.p.stdout.fileno(), 65536)
        except BlockingIOError:
            return True
        if not block:
            return False
        self._stdout_buf.extend(block)
        return True

    def _line(self) -> str:
        deadline = self._deadline()
        while True:
            newline = self._stdout_buf.find(b"\n")
            if newline >= 0:
                raw = bytes(self._stdout_buf[:newline + 1])
                del self._stdout_buf[:newline + 1]
                try:
                    return raw.decode("ascii").rstrip("\n")
                except UnicodeDecodeError as e:
                    raise Failure("non-ASCII protocol header") from e
            if not self._fill(deadline):
                rc = self.p.poll()
                raise Failure(f"multi stdout EOF (exit {rc}); see {self.log_path}")

    def _send(self, line: str, deadline: float | None = None) -> None:
        if deadline is None:
            deadline = self._deadline()
        data = memoryview(line.encode("ascii") + b"\n")
        try:
            while len(data):
                self._wait_io(self.p.stdin.fileno(), select.POLLOUT, deadline)
                try:
                    written = os.write(self.p.stdin.fileno(), data)
                except BlockingIOError:
                    continue
                data = data[written:]
        except BrokenPipeError as e:
            raise Failure(f"multi stdin closed; see {self.log_path}") from e

    def _read_exact(self, size: int) -> bytes:
        deadline = self._deadline()
        while len(self._stdout_buf) < size:
            if not self._fill(deadline):
                raise Failure(f"short binary logits row, {size - len(self._stdout_buf)} bytes missing")
        result = bytes(self._stdout_buf[:size])
        del self._stdout_buf[:size]
        return result

    def _token(self, expected_rid: int, expected_slot: int) -> bool:
        fields = self._line().split()
        if len(fields) != 6 or fields[0] != "@@T":
            raise Failure(f"expected @@T, got {fields}")
        _, rid, slot, gen, token, position = fields
        rid, slot, gen, token, position = map(int, (rid, slot, gen, token, position))
        if rid != expected_rid or slot != expected_slot:
            raise Failure(f"row map mismatch: got request={rid} slot={slot}, expected {expected_rid}/{expected_slot}")
        req = self.requests[rid]
        payload = self._read_exact(self.args.vocab * 4) if self.logits else b""
        if self.oracle:
            self.oracle.token(req, gen, token, position, payload)
        else:
            if gen != req.observed or position != len(req.prompt) + gen:
                raise Failure(f"request {rid}: bad generation index or position")
            req.observed += 1
        terminal = req.observed == req.max_new or (token == self.eos and not self.fixed)
        if not terminal:
            return False
        done = self._line().split()
        if len(done) != 6 or done[0] != "@@D":
            raise Failure(f"expected @@D, got {done}")
        _, drid, dslot, reason, generated, decode_s = done
        if int(drid) != rid or int(dslot) != slot:
            raise Failure("completion row map mismatch")
        req.decode_s = float(decode_s)
        req.done = True
        req.end_reason = reason
        if self.oracle:
            self.oracle.finish(req, reason, int(generated))
        elif int(generated) != req.observed:
            raise Failure(f"request {rid}: generated count mismatch")
        self.slot_request.pop(slot, None)
        return True

    def start(self, req: Request, slot: int) -> None:
        if slot in self.slot_request:
            raise Failure(f"driver attempted to reuse busy slot {slot}")
        self.requests[req.rid] = req
        self.slot_request[slot] = req.rid
        req.slot = slot
        req.reused = slot in self.used_slots
        self.used_slots.add(slot)
        if self.oracle:
            self.oracle.start(req)
        ids = " ".join(map(str, req.prompt))
        self._send(f"G {req.rid} {slot} {req.max_new} {req.sampling.command()} {len(req.prompt)} {ids}")
        self._token(req.rid, slot)

    def batch(self, rows: list[int]) -> None:
        if not rows:
            return
        batch_requests = []
        positions = []
        for slot in rows:
            rid = self.slot_request.get(slot)
            if rid is None:
                raise Failure(f"slot {slot} inactive before B")
            req = self.requests[rid]
            batch_requests.append(req)
            # step_rows sees the position before this B; @@T reports the position after it.
            positions.append(len(req.prompt) + req.observed - 1)
        self._send("B " + str(len(rows)) + " " + " ".join(map(str, rows)))
        for slot, req in zip(rows, batch_requests):
            self._token(req.rid, slot)
        sampled_reuse = any(r.reused and r.sampling.temperature > 0 for r in batch_requests)
        greedy = any(r.sampling.temperature == 0 for r in batch_requests)
        self.batches.append({"rows": tuple(rows), "max_position": max(positions),
                             "mixed_after_reuse": sampled_reuse and greedy,
                             "reuse_with_survivors": any(r.reused for r in batch_requests) and
                                                     any(not r.reused for r in batch_requests)})

    def pipe(self, rows: list[int], round_limit: int | None = None) -> None:
        """Drain one logical writer wave with P, checking the exact scheduled cohort order and serial fallback."""
        if not self.split_pipe:
            raise Failure("driver attempted P without --split-pipe")
        if not rows:
            return
        if round_limit is not None and round_limit < 1:
            raise Failure("driver attempted P with a non-positive round limit")
        wave = tuple(rows)
        if len(set(wave)) != len(wave):
            raise Failure("driver attempted P with duplicate slots")
        remaining = {}
        for slot in wave:
            rid = self.slot_request.get(slot)
            if rid is None:
                raise Failure(f"slot {slot} inactive before P")
            req = self.requests[rid]
            quota = req.max_new - req.observed
            if quota < 1 or req.done:
                raise Failure(f"request {rid} has no remaining P quota")
            if round_limit is not None:
                quota = min(quota, round_limit)
            remaining[slot] = quota
        rounds = max(remaining.values())
        wave_record = {
            "rows": wave, "rounds": rounds, "second_feedback": set(), "eos_batches": 0, "pipeline_eos_batches": 0,
            "reuse_with_survivors": False,
            "features": {c: {"sampled": False, "greedy": False} for c in ("A", "B")},
        }
        self.logical_waves.append(wave_record)
        started = time.monotonic()
        self._send(f"P {rounds} {len(wave)} " + " ".join(map(str, wave)))
        # These are accepted tail batches, not merely live-set guesses. A retirement appends its surviving rows to the
        # same cohort only while the whole wave still has >16 live rows, exactly like split_pipe_run.
        scheduled = [("A", wave[:16]), ("B", wave[16:])] if len(wave) > 16 else []
        next_scheduled = 0
        cohort_rounds = {"A": 0, "B": 0}
        physical_batches = 0
        decode_tokens = 0
        while True:
            fields = self._line().split()
            if fields and fields[0] == "@@PD":
                break
            if len(fields) < 2 or fields[0] != "@@M":
                raise Failure(f"expected @@M or @@PD, got {fields}")
            try:
                n = int(fields[1])
                slots = tuple(int(x) for x in fields[2:])
            except ValueError as e:
                raise Failure(f"malformed @@M record: {fields}") from e
            if n < 1 or n > 16 or len(fields) != n + 2:
                raise Failure(f"illegal physical batch shape: {fields}")
            if len(set(slots)) != n or any(slot not in remaining for slot in slots):
                raise Failure(f"duplicate, stale or extra slot in @@M: {fields}")
            wave_indices = [wave.index(slot) for slot in slots]
            if wave_indices != sorted(wave_indices) or len(set(wave_indices)) != n:
                raise Failure(f"physical batch changed caller order: {slots} within {wave}")

            if next_scheduled < len(scheduled):
                cohort, expected = scheduled[next_scheduled]
                next_scheduled += 1
                if slots != expected:
                    raise Failure(f"pipelined {cohort} cohort {slots} does not match scheduled {expected}; "
                                  "initial retirement order is A before B")
                second_feedback = cohort_rounds[cohort] > 0
                cohort_rounds[cohort] += 1
            else:
                cohort = None
                second_feedback = False
                expected = tuple(slot for slot in wave if slot in self.slot_request and remaining[slot] > 0)
                if slots != expected:
                    raise Failure(f"serial fallback must retire the full surviving batch {expected}, got {slots}")

            batch_requests = []
            positions = []
            for slot in slots:
                req = self.requests[self.slot_request[slot]]
                batch_requests.append(req)
                positions.append(len(req.prompt) + req.observed - 1)
            for slot, req in zip(slots, batch_requests):
                self._token(req.rid, slot)
                remaining[slot] -= 1
            physical_batches += 1
            decode_tokens += n
            sampled = any(r.sampling.temperature > 0 for r in batch_requests)
            greedy = any(r.sampling.temperature == 0 for r in batch_requests)
            sampled_reuse = any(r.reused and r.sampling.temperature > 0 for r in batch_requests)
            reuse_with_survivors = (any(r.reused for r in batch_requests) and
                                    any(not r.reused for r in batch_requests))
            if any(r.end_reason == "eos" for r in batch_requests):
                wave_record["eos_batches"] += 1
                if cohort is not None:
                    wave_record["pipeline_eos_batches"] += 1
            wave_record["reuse_with_survivors"] |= reuse_with_survivors
            if cohort is not None:
                wave_record["features"][cohort]["sampled"] |= sampled
                wave_record["features"][cohort]["greedy"] |= greedy
                if second_feedback:
                    wave_record["second_feedback"].add(cohort)
            self.batches.append({"rows": slots, "max_position": max(positions),
                                 "mixed_after_reuse": sampled_reuse and greedy,
                                 "reuse_with_survivors": reuse_with_survivors})
            if cohort is not None:
                survivors = tuple(slot for slot in slots if slot in self.slot_request and remaining[slot] > 0)
                live_count = sum(slot in self.slot_request and remaining[slot] > 0 for slot in wave)
                if live_count > 16 and survivors:
                    scheduled.append((cohort, survivors))
        if len(fields) != 3:
            raise Failure(f"malformed @@PD record: {fields}")
        try:
            pd_batches, pd_tokens = int(fields[1]), int(fields[2])
        except ValueError as e:
            raise Failure(f"malformed @@PD counts: {fields}") from e
        if pd_batches != physical_batches or pd_tokens != decode_tokens:
            raise Failure(f"@@PD counts {pd_batches}/{pd_tokens} disagree with physical "
                          f"{physical_batches}/{decode_tokens}")
        missing = tuple(slot for slot in wave if slot in self.slot_request and remaining[slot] > 0)
        if missing:
            raise Failure(f"P ended with missing rows or completions for slots {missing}")
        self.pipeline_decode_s += time.monotonic() - started
        self.pipeline_batches += physical_batches
        self.pipeline_tokens += decode_tokens

    def _expected_attention(self) -> Counter:
        expected = Counter()
        for batch in self.batches:
            n = len(batch["rows"])
            blocks = batch["max_position"] // 128 + 1
            if not self.mr_batch or blocks > self.dec_cap:
                groups = [1] * n
            elif n * blocks <= self.dec_cap:
                groups = [n]
            else:
                size = min(n, max(1, self.dec_cap // blocks))
                groups = [min(size, n - first) for first in range(0, n, size)]
            # Examples: B32, position 2176, dec_cap 544 -> 30+2;
            # B16, position 256, dec_cap 34 -> 11+5.
            expected["+".join(map(str, groups))] += 1
        return expected

    @staticmethod
    def _counts(value: str, prefix: str) -> Counter:
        if not value.startswith(prefix):
            raise Failure(f"missing {prefix} in STATS field {value!r}")
        result = Counter()
        text = value[len(prefix):]
        if not text:
            return result
        for item in text.split(","):
            shape, separator, count = item.rpartition(":")
            if not separator or not shape or not count.isdigit():
                raise Failure(f"malformed {prefix} count {item!r}")
            result[shape] += int(count)
        return result

    def finish(self) -> dict:
        self._send("Q")
        fields = self._line().split()
        if len(fields) != 7 or fields[0] != "@@STATS":
            raise Failure(f"expected @@STATS, got {fields}")
        by_rows_text = self._counts(fields[5], "by_rows=")
        by_rows = Counter({int(k): v for k, v in by_rows_text.items()})
        self.stats = {"decode_tokens": int(fields[1]), "decode_seconds": float(fields[2]),
                      "steps": int(fields[3]), "aggregate_tok_s": float(fields[4]), "by_rows": dict(by_rows),
                      "attention_groups": dict(self._counts(fields[6], "attn=")), "binary_logits": self.logits}
        driver_rows = Counter(len(batch["rows"]) for batch in self.batches)
        driver_tokens = sum(len(batch["rows"]) for batch in self.batches)
        if self.stats["steps"] != len(self.batches) or self.stats["decode_tokens"] != driver_tokens:
            raise Failure(f"Q totals disagree with driver: steps={self.stats['steps']}/{len(self.batches)} "
                          f"tokens={self.stats['decode_tokens']}/{driver_tokens}")
        if self.split_pipe and (self.stats["steps"] != self.pipeline_batches or
                                self.stats["decode_tokens"] != self.pipeline_tokens):
            raise Failure("Q totals disagree with the sum of @@PD physical batches and decode tokens")
        if by_rows != driver_rows:
            raise Failure(f"Q by_rows {dict(by_rows)} disagrees with driver {dict(driver_rows)}")
        expected_attention = self._expected_attention()
        actual_attention = Counter(self.stats["attention_groups"])
        if actual_attention != expected_attention:
            raise Failure(f"Q attention groups {dict(actual_attention)} disagree with observed batches "
                          f"and dec_cap={self.dec_cap}: expected {dict(expected_attention)}")
        self.stats.update(max_batch_rows=max(driver_rows, default=0),
                          reordered_batches=sum(batch["rows"] != tuple(sorted(batch["rows"])) for batch in self.batches),
                          mixed_reuse_batches=sum(batch["mixed_after_reuse"] for batch in self.batches),
                          reuse_survivor_batches=sum(batch["reuse_with_survivors"] for batch in self.batches),
                          max_decode_position=max((batch["max_position"] for batch in self.batches), default=-1))
        if self.split_pipe:
            logical_rows = Counter(len(wave["rows"]) for wave in self.logical_waves)
            sampled_cohorts = sorted({c for wave in self.logical_waves for c in ("A", "B")
                                      if wave["features"][c]["sampled"]})
            mixed_waves = sum(all(wave["features"][c]["sampled"] and wave["features"][c]["greedy"]
                                  for c in ("A", "B")) for wave in self.logical_waves)
            self.stats.update(split_pipe=True, pipeline_decode_s=self.pipeline_decode_s,
                              pipeline_waves=len(self.logical_waves),
                              logical_occupancy=[len(wave["rows"]) for wave in self.logical_waves],
                              logical_by_rows=dict(logical_rows),
                              max_logical_rows=max(logical_rows, default=0),
                              p_eos_batches=sum(wave["eos_batches"] for wave in self.logical_waves),
                              pipeline_eos_batches=sum(wave["pipeline_eos_batches"] for wave in self.logical_waves),
                              pipeline_second_feedback_waves=sum({"A", "B"}.issubset(wave["second_feedback"])
                                                                 for wave in self.logical_waves),
                              pipeline_sampled_cohorts=sampled_cohorts,
                              pipeline_mixed_waves=mixed_waves)
        self.p.stdin.close()
        try:
            rc = self.p.wait(timeout=self.args.timeout or None)
        except subprocess.TimeoutExpired as e:
            raise Failure("multi exit wait timed out") from e
        if rc != 0:
            raise Failure(f"multi exited {self.p.returncode}; see {self.log_path}")
        self.p.stdout.close()
        self.log.close()
        return self.stats

    def abort(self) -> None:
        try:
            if self.p.poll() is None:
                # Ordinary comparison failures get a graceful Q/EOF and a drained stdout.
                grace = min(self.args.timeout, 5) if self.args.timeout > 0 else 5
                deadline = time.monotonic() + grace
                try:
                    self._send("Q", deadline)
                except Exception:
                    pass
                try:
                    self.p.stdin.close()
                except Exception:
                    pass
                poller = select.poll()
                poller.register(self.p.stdout.fileno(), select.POLLIN)
                while self.p.poll() is None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    if poller.poll(min(100, max(1, int(remaining * 1000)))):
                        try:
                            if not os.read(self.p.stdout.fileno(), 65536):
                                break
                        except (BlockingIOError, OSError):
                            pass
                if self.p.poll() is None:
                    try:
                        self.p.wait(timeout=max(0, deadline - time.monotonic()))
                    except (subprocess.TimeoutExpired, ValueError):
                        pass
                if self.p.poll() is None:
                    self.p.kill()  # reserved for a process that did not exit by the cleanup deadline
                    self.p.wait()
        finally:
            for stream in (self.p.stdin, self.p.stdout):
                try:
                    stream.close()
                except Exception:
                    pass
            self.log.close()


def ordered_rows(active: dict[int, int], round_index: int) -> list[int]:
    rows = sorted(active)
    if round_index % 3 == 1:
        rows.reverse()
    elif round_index % 3 == 2:
        random.Random(0xC32 + round_index).shuffle(rows)
    return rows


def replay(requests: list[Request], width: int, group_limit: int, split_pipe: bool = False) -> None:
    active: dict[int, int] = {}
    next_request = 0
    round_index = 0
    slot_uses = {s: 0 for s in range(width)}
    cover_reuse = split_pipe and len(requests) > width
    first_pipe = True
    while next_request < len(requests) or active:
        while next_request < len(requests):
            free = [s for s in range(width - 1, -1, -1) if s not in active]
            if not free:
                break
            req = requests[next_request]
            slot = free[0]
            next_request += 1
            slot_uses[slot] += 1
            yield "start", req, slot
            if not req.done:
                active[slot] = req.rid
        if not active:
            break
        rows = ordered_rows(active, round_index)
        if split_pipe:
            # Verification leaves a short request's slot free while n_gen>=3 survivors remain (G already emits 1 token,
            # so n_gen==3 survivors have 2 decode rounds left and need round_limit=1 to survive into reuse).
            max_init_gen = max((r.max_new for r in requests[:width]), default=0)
            round_limit = (1 if max_init_gen <= 3 else 2) if cover_reuse and first_pipe else None
            first_pipe = False
            yield "pipe", rows, round_limit
            for slot in rows:
                rid = active.get(slot)
                if rid is not None and requests[rid].done:
                    active.pop(slot)
        else:
            for first in range(0, len(rows), group_limit):
                group = rows[first:first + group_limit]
                yield "batch", group, None
                for slot in group:
                    rid = active.get(slot)
                    if rid is not None and requests[rid].done:
                        active.pop(slot)
        round_index += 1
    if max(slot_uses.values()) < 2 and len(requests) > width:
        raise Failure("slot reuse was not exercised")


def clean_timing(args, binary_logits: bool) -> bool:
    return not (binary_logits or args.profile or args.route_stats)


def require_verify_evidence(stats: dict, width: int, args) -> None:
    if args.n_gen == 1 and args.allow_n_gen_1:
        return
    target = min(width, 16) if args.split_pipe else min(width, args.group_limit)
    if stats["by_rows"].get(target, 0) < 1:
        raise Failure(f"width {width}: no executed physical batch at target decode width {target}")
    if args.split_pipe and stats["logical_by_rows"].get(width, 0) < 1:
        raise Failure(f"width {width}: no P wave at logical occupancy {width}")
    if target > 1 and stats["reordered_batches"] < 1:
        raise Failure(f"width {width}: no executed reordered physical batch")
    if target > 1 and stats["mixed_reuse_batches"] < 1:
        raise Failure(f"width {width}: no mixed sampled+greedy physical batch after sampled-slot reuse")
    if args.split_pipe:
        if not args.allow_no_eos and stats["p_eos_batches"] < 1:
            raise Failure(f"width {width}: no EOS retirement during P (an EOS in G does not cover decode)")
        if stats["reuse_survivor_batches"] < 1:
            raise Failure(f"width {width}: no reused slot decoded alongside an earlier survivor")
        if width > 16:
            if not args.allow_no_eos and stats.get("pipeline_eos_batches", 0) < 1:
                raise Failure(f"width {width}: no EOS retirement in an accepted A or B pipeline cohort")
            if stats["pipeline_second_feedback_waves"] < 1:
                raise Failure(f"width {width}: no P wave exercised second feedback in both A and B")
            if set(stats["pipeline_sampled_cohorts"]) != {"A", "B"}:
                raise Failure(f"width {width}: seeded sampling was not exercised in both pipeline cohorts")
        if width >= 18 and stats["pipeline_mixed_waves"] < 1:
            raise Failure(f"width {width}: no P wave had simultaneous greedy+seeded rows in both A and B")


def run_candidate(requests: list[Request], args, width: int, directory: Path, fixed: bool,
                  oracle: Oracle | None, group_limit: int) -> dict:
    mp = MultiProcess(args, width, directory, fixed, oracle)
    try:
        if oracle:
            oracle.set_eos(mp.eos)
        for action, value, slot in replay(requests, width, group_limit, args.split_pipe):
            if action == "start":
                mp.start(value, slot)
            elif action == "pipe":
                mp.pipe(value, slot)
            else:
                mp.batch(value)
        stats = mp.finish()
        if oracle:
            require_verify_evidence(stats, width, args)
            oracle.close()
        return stats
    except Exception:
        mp.abort()
        raise


def make_requests(prompts: list[list[int]], directory: Path, args, width: int, reuse: bool, fixed: bool) -> list[Request]:
    requests = []
    split_verify = reuse and args.split_pipe
    short_rid = 0 if width <= 16 else width - 2
    for rid, prompt in enumerate(prompts):
        max_new = args.n_gen
        if split_verify:
            # One A-row retires on the bounded initial P wave; every other initial request survives for reuse alongside it.
            if args.n_gen == 1 and getattr(args, "allow_n_gen_1", False):
                max_new = 1
            else:
                max_new = 2 if rid == short_rid else args.n_gen
        elif not fixed:
            max_new = max(1, args.n_gen - (rid % width) * args.n_gen // (2 * width))
            if reuse and args.n_gen < 4:
                # Exactly one initial request may finish in G; its reused slot makes the first full B mixed.
                max_new = 1 if rid == 0 else max(2, max_new)
        sampling = Sampling()
        sampled = set()
        if split_verify:
            sampled.add(width)  # sampled reuse joins older greedy survivors
            if width <= 16:
                sampled.add(short_rid)
            else:
                # Initial slot allocation is descending: these rids place seeded rows at slot 0 in A and the high slot in B.
                sampled.update((0, width - 1))
        elif reuse:
            sampled.add(width)
        if rid in sampled:
            sampling = Sampling(0.7, 0.9, 32, 0.0, 0xC32000 + rid)
        if len(prompt) > args.ctx - args.n_gen - 8:
            raise Failure(f"request {rid}: prompt leaves less than n_gen + 8 positions")
        path = directory / f"request-{rid}.tokens"
        path.write_text(" ".join(map(str, prompt)) + "\n")
        requests.append(Request(rid, prompt, path, max_new, sampling))
    return requests


def verify(args) -> None:
    if not args.frozen_sha256:
        raise Failure("verify requires --frozen-sha256 for the pinned frozen C1 binary")
    if args.frozen_sha256.lower() != FROZEN_C1_SHA256:
        raise Failure(f"verify expects frozen C1 SHA-256 {FROZEN_C1_SHA256}")
    frozen_hash = sha256_file(args.ink_run)
    if frozen_hash != FROZEN_C1_SHA256:
        raise Failure(f"frozen ink_run hash {frozen_hash}, expected {FROZEN_C1_SHA256}")
    base = read_ids(args.tokens, args.vocab) if args.tokens else []
    for width in args.widths:
        # A bounded first P wave creates reusable slots while survivors remain; later waves combine reuse, greedy and
        # seeded sampling. Evidence gates below require an in-P EOS and second feedback in both initial cohorts.
        count = width + (2 if args.split_pipe else 1)
        directory = args.work_dir / f"verify-c{width}"
        directory.mkdir(parents=True, exist_ok=True)
        prompts = load_prompts(args.prompts, count, args.vocab) if args.prompts else write_prompts(base, count, directory, args, True)
        requests = make_requests(prompts, directory, args, width, True, False)
        for req in requests:
            generate_golden(req, args, clean_env(args), directory)
        oracle = Oracle(requests, args.vocab, directory, args.keep_logits, not args.allow_no_eos)
        stats = run_candidate(requests, args, width, directory, False, oracle, args.group_limit)
        result = {"width": width, "requests": count, "group_limit": args.group_limit,
                  "frozen_sha256": frozen_hash, "rows": stats["decode_tokens"] + count,
                  "n_gen": args.n_gen, "shared_decode_waived": args.n_gen == 1,
                  "decode_steps": stats["steps"], "by_rows": stats["by_rows"],
                  "attention_groups": stats["attention_groups"],
                  "reordered_batches": stats["reordered_batches"],
                  "mixed_reuse_batches": stats["mixed_reuse_batches"],
                  "reuse_survivor_batches": stats["reuse_survivor_batches"],
                  "max_decode_position": stats["max_decode_position"],
                  "binary_logits": stats["binary_logits"],
                  "profiled": args.profile, "route_stats": args.route_stats,
                  "clean_timing": clean_timing(args, stats["binary_logits"]),
                  "status": "IDENTICAL"}
        if args.split_pipe:
            result.update(split_pipe=True, pipeline_decode_s=stats["pipeline_decode_s"],
                          pipeline_waves=stats["pipeline_waves"],
                          logical_occupancy=stats["logical_occupancy"],
                          logical_by_rows=stats["logical_by_rows"],
                          p_eos_batches=stats["p_eos_batches"],
                          pipeline_second_feedback_waves=stats["pipeline_second_feedback_waves"],
                          pipeline_sampled_cohorts=stats["pipeline_sampled_cohorts"],
                          pipeline_mixed_waves=stats["pipeline_mixed_waves"])
        print("VERIFY " + json.dumps(result, separators=(",", ":")), flush=True)
    final_hash = sha256_file(args.ink_run)
    if final_hash != frozen_hash:
        raise Failure(f"frozen ink_run changed during verification: {frozen_hash} -> {final_hash}")


def bench(args) -> None:
    rows = []
    modes = ("fixed", "drain") if args.occupancy == "both" else (args.occupancy,)
    for width in args.widths:
        directory = args.work_dir / f"bench-c{width}"
        directory.mkdir(parents=True, exist_ok=True)
        base = read_ids(args.tokens, args.vocab) if args.tokens else []
        prompts = load_prompts(args.prompts, width, args.vocab) if args.prompts else write_prompts(base, width, directory, args, False)
        for mode in modes:
            fixed = mode == "fixed"
            requests = make_requests(prompts, directory, args, width, False, fixed)
            stats = run_candidate(requests, args, width, directory, fixed, None, args.group_limit)
            per_user = [(r.rid, (r.observed - 1) / r.decode_s if r.decode_s > 0 else 0.0) for r in requests]
            row = {"width": width, "occupancy": mode, "profiled": args.profile,
                   "route_stats": args.route_stats, "clean_timing": clean_timing(args, stats["binary_logits"]),
                   "group_limit": args.group_limit, **stats, "per_user_tok_s": per_user,
                   "python_max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
            rows.append(row)
            print("BENCH " + json.dumps(row, separators=(",", ":")), flush=True)
    (args.work_dir / "bench-results.json").write_text(json.dumps(rows, indent=2) + "\n")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("verify", "bench"))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--card", type=int, required=True)
    p.add_argument("--split", type=int, help="candidate-only split cut (the supported wide split is 24)")
    p.add_argument("--split-cards", type=int, help="candidate-only comma-free head card (the supported wide split uses 0)")
    p.add_argument("--split-pipe", action="store_true", help="candidate-only pipelined split decode (requires split 24, cards 0/1)")
    p.add_argument("--ink-run", type=Path, required=True)
    p.add_argument("--ink-run-multi", type=Path, required=True)
    p.add_argument("--tokens", type=Path, help="base token IDs used to synthesize heterogeneous prompts")
    p.add_argument("--prompts", type=Path, nargs="*", help="explicit prompt files instead of --tokens")
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--vocab", type=int, default=200058)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--n-gen", type=int, default=32)
    p.add_argument("--prompt-tokens", type=int, default=0)
    p.add_argument("--ubatch", type=int, default=512)
    p.add_argument("--widths", type=int, nargs="+")
    p.add_argument("--group-limit", type=int, default=32, help="8 provides the <=8-row service control")
    p.add_argument("--timeout", type=int, default=0, help="per process/step timeout in seconds; 0 disables")
    p.add_argument("--keep-logits", action="store_true")
    p.add_argument("--allow-no-eos", action="store_true", help="explicitly waive the EOS coverage gate")
    p.add_argument("--allow-n-gen-1", action="store_true", help="explicitly waive all shared-decode coverage for --n-gen 1")
    p.add_argument("--frozen-sha256", help="mandatory for verify; must name the audited frozen C1 SHA-256")
    p.add_argument("--profile", action="store_true", help="set INK_PROF=1; resulting timings are not unprofiled gates")
    p.add_argument("--route-stats", action="store_true", help="set INK_ROUTE_STATS=1; adds device waits")
    p.add_argument("--occupancy", choices=("fixed", "drain", "both"), default="both")
    return p


def validate_args(args) -> None:
    if (args.split is None) != (args.split_cards is None):
        raise Failure("--split and --split-cards must be supplied together")
    if args.split is not None and (args.split != 24 or args.split_cards != 0 or args.card != 1):
        raise Failure("only candidate split 24 with --split-cards 0 and final --card 1 is supported")
    if args.split_pipe and (args.split != 24 or args.split_cards != 0 or args.card != 1):
        raise Failure("--split-pipe requires candidate split 24 with --split-cards 0 and final --card 1")
    if not args.tokens and not args.prompts:
        raise Failure("supply --tokens or --prompts")
    if args.mode == "verify" and args.widths is None:
        args.widths = list(SPLIT_DEFAULT_WIDTHS if args.split is not None else DEFAULT_WIDTHS)
    if args.mode == "bench" and args.widths is None:
        args.widths = list(SPLIT_BENCH_WIDTHS if args.split is not None else BENCH_WIDTHS)
    if not args.widths or any(w < 1 or w > 32 for w in args.widths):
        raise Failure("widths must be in 1..32")
    if args.split is not None and any(w < 2 for w in args.widths):
        raise Failure("split widths must be in 2..32; width 1 is rejected before oracle generation")
    if args.n_gen < 1 or args.ctx < 1 or args.ubatch < 1 or args.vocab < 1:
        raise Failure("n-gen, ctx, ubatch and vocab must be positive")
    if args.split is not None and not (max(args.widths) <= args.ubatch <= 896):
        raise Failure("split requires max(widths) <= ubatch <= 896 before oracle generation")
    if args.mode == "verify" and args.n_gen < 2 and not args.allow_n_gen_1:
        raise Failure("verify requires --n-gen >= 2; explicitly use --allow-n-gen-1 to waive shared-decode coverage")
    if args.mode == "verify" and args.split_pipe and args.n_gen < 3 and not (args.n_gen == 1 and args.allow_n_gen_1):
        raise Failure("--split-pipe verify multi-feature coverage requires --n-gen >= 3")
    if args.timeout < 0:
        raise Failure("timeout must be nonnegative")
    if args.group_limit < 1 or args.group_limit > 32:
        raise Failure("group-limit must be in 1..32")
    if args.prompt_tokens and args.prompt_tokens < 1:
        raise Failure("prompt-tokens must be positive")
    for path in (args.model, args.ink_run, args.ink_run_multi):
        if not path.is_file():
            raise Failure(f"not a file: {path}")
    if os.path.realpath(args.ink_run) == os.path.realpath(args.ink_run_multi):
        raise Failure("--ink-run and --ink-run-multi resolve to the same file; the frozen oracle must be distinct")
    args.work_dir.mkdir(parents=True, exist_ok=True)


def main() -> int:
    args = parser().parse_args()
    try:
        validate_args(args)
        if args.mode == "verify":
            verify(args)
        else:
            bench(args)
        return 0
    except (Failure, OSError, subprocess.SubprocessError) as e:
        print(f"bench_c32: FAIL: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
