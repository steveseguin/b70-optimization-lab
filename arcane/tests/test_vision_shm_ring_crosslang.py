#!/usr/bin/env python3
"""Wave CO (W75M5I-Host): Cross-language Python -> C++ live SHM raw-RGB24 ring loopback tests.

Compiles arcane/tests/test_vision_shm_ring_consumer_cpu.cpp into a temporary directory (zero repo
artifacts) and runs:
  1. Standalone C++ VisionShmRingConsumer unit tests.
  2. Real live Python VisionShmRing producer -> compiled C++ VisionShmRingConsumer process
     transferring 448x448 and 1920x1080 RGB24 frames with ring wraparound, max_slice_nums=1..9,
     zero-tempfile ScopedShmRgbSource -> q35_vision::read_rgb() SHA-NI bit-exact digest parity,
     and strict monotonic completion ACKs.
  3. Fail-closed C++ attach rejection on bad magic, bad version, closed flag, geometry mismatch,
     and nonexistent SHM name.
  4. Fail-closed C++ acquire rejection on malformed/oversized/bad-pixel-format/bad-max-slices/
     out-of-order descriptors.
"""
from __future__ import annotations

from collections import deque
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arcane.serve import vision_shm_ring as vshm

CPP_SRC = REPO_ROOT / "arcane" / "tests" / "test_vision_shm_ring_consumer_cpu.cpp"


def _make_rgb(width: int, height: int, seed: int) -> bytes:
    """Fast deterministic raw RGB24 buffer of exact length width * height * 3."""
    n = width * height * 3
    tile = bytes(((seed + i * 29) & 0xFF) for i in range(4093))
    reps = (n // len(tile)) + 1
    return (tile * reps)[:n]


def _expected_read_rgb_digest(rgb: bytes, w: int, h: int, projector: int = 0, n_frames: int = 1) -> str:
    h_obj = hashlib.sha256(rgb)
    h_obj.update(struct.pack("<4Q", projector, n_frames, w, h))
    return h_obj.hexdigest()


class VisionShmRingCrossLangTests(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str] | None = None
    _bin: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="arcane_shm_xlang_")
        out_dir = Path(cls._tmpdir.name)
        inc_args = [
            str(REPO_ROOT / "arcane" / "include"),
            str(REPO_ROOT / "arcane" / "include" / "runtime"),
            str(REPO_ROOT / "arcane" / "src" / "models"),
        ]
        if os.name == "nt":
            cl = shutil.which("cl")
            if not cl:
                raise unittest.SkipTest("MSVC cl.exe not on PATH (run from vcvars64 or WSL/Linux)")
            exe = out_dir / "vision_shm_consumer.exe"
            cmd = [
                cl, "/nologo", "/std:c++20", "/O2", "/W4", "/WX", "/EHsc",
                "/D_CRT_SECURE_NO_WARNINGS", "/DB70_QWEN35_VISION_CPU_ONLY",
                *(f"/I{p}" for p in inc_args),
                f"/Fo{out_dir / 'consumer.obj'}",
                f"/Fe{exe}",
                str(CPP_SRC),
            ]
        else:
            cxx = os.environ.get("CXX_HOST") or shutil.which("g++") or shutil.which("clang++")
            if not cxx:
                raise unittest.SkipTest("No host C++20 compiler found")
            exe = out_dir / "vision_shm_consumer"
            cmd = [
                cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                "-DB70_QWEN35_VISION_CPU_ONLY",
                *(f"-I{p}" for p in inc_args),
                str(CPP_SRC), "-o", str(exe),
            ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to compile {CPP_SRC}:\nCMD: {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        cls._bin = exe

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmpdir is not None:
            cls._tmpdir.cleanup()
            cls._tmpdir = None

    def test_01_cpp_consumer_unit_tests_pass(self) -> None:
        assert self._bin is not None
        res = subprocess.run([str(self._bin), "--unit"], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"stdout={res.stdout}\nstderr={res.stderr}")
        self.assertIn("VISION_SHM_RING_CONSUMER_CPU PASS", res.stdout)

    def test_02_live_python_to_cpp_448_and_1080p_wraparound_and_ack(self) -> None:
        assert self._bin is not None
        max_payload = 1920 * 1080 * 3
        with vshm.VisionShmRing.create(slot_count=3, slot_payload_bytes=max_payload) as ring:
            proc = subprocess.Popen(
                [str(self._bin), "--consume", ring.name, str(ring.slot_count), str(ring.slot_payload_bytes)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            try:
                assert proc.stdin is not None and proc.stdout is not None
                attach_line = proc.stdout.readline().strip()
                self.assertTrue(vshm.parse_shm_attach_reply(attach_line, ring), attach_line)

                # 8 frames across 3 ring slots (exercises 5 wraparounds, 448x448 + 896x672 + 1920x1080, ms=9 & ms=1)
                schedule = [
                    (448, 448, 9, 1),
                    (1920, 1080, 9, 2),
                    (448, 448, 1, 3),
                    (896, 672, 9, 4),
                    (1920, 1080, 1, 5),
                    (448, 448, 4, 6),
                    (1920, 1080, 9, 7),
                    (448, 448, 9, 8),
                ]
                for idx, (w, h, ms, seed) in enumerate(schedule, start=1):
                    rgb = _make_rgb(w, h, seed=seed)
                    key = (1000 + idx) & ((1 << 29) - 1)
                    lease = ring.publish(rgb, w, h, frame_key=key, timestamp_us=idx * 33_333, max_slice_nums=ms)
                    self.assertEqual(lease.seq, idx)
                    self.assertEqual(lease.slot_index, (idx - 1) % 3)

                    wire_cmd = vshm.format_shm_image_command(lease)
                    proc.stdin.write(wire_cmd)
                    proc.stdin.flush()

                    reply = proc.stdout.readline().strip()
                    parts = reply.split()
                    self.assertEqual(len(parts), 8, f"unexpected reply: {reply!r}")
                    self.assertEqual(parts[0], "@@OK")
                    self.assertEqual(int(parts[1]), idx)
                    self.assertEqual(int(parts[2]), key)
                    self.assertEqual((int(parts[3]), int(parts[4])), (w, h))
                    self.assertEqual(int(parts[5]), len(rgb))
                    self.assertEqual(int(parts[6]), ms)
                    self.assertEqual(parts[7], _expected_read_rgb_digest(rgb, w, h))

                    # C++ consumer already ACKed in SHM; host reconciles cleanly.
                    self.assertEqual(ring.ack_seq, idx)
                    ring.host_ack_after_wire_reply(idx)

                self.assertEqual(ring.published_count, 8)
                self.assertEqual(ring.acked_count, 8)
                self.assertEqual(ring.wraparound_count, 5)
                self.assertEqual(ring.in_flight_count, 0)

                proc.stdin.write(vshm.format_shm_close_command(ring))
                proc.stdin.flush()
                proc.stdin.close()
                rc = proc.wait(timeout=5.0)
                stderr_out = proc.stderr.read() if proc.stderr else ""
                self.assertEqual(rc, 0, stderr_out)
            finally:
                for pipe in (proc.stdin, proc.stdout, proc.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except Exception:
                            pass
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=3.0)

    def test_03_cpp_attach_rejects_corrupt_magic_version_closed_and_geometry_mismatch(self) -> None:
        assert self._bin is not None
        with vshm.VisionShmRing.create(slot_count=2, slot_payload_bytes=1024) as ring:
            # 1) Geometry mismatch on attach (wrong slot_count / wrong slot_payload_bytes)
            for bad_sc, bad_pb in ((3, 1024), (2, 2048)):
                res = subprocess.run(
                    [str(self._bin), "--expect-attach-fail", ring.name, str(bad_sc), str(bad_pb)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(res.returncode, 0, f"stdout={res.stdout}\nstderr={res.stderr}")
                self.assertIn("REJECTED_ATTACH", res.stdout)

            assert ring._shm is not None and ring._shm.buf is not None
            orig_hdr = bytes(ring._shm.buf[:64])

            # 2) Corrupt magic
            ring._shm.buf[:8] = b"BADMAGIC"
            res = subprocess.run(
                [str(self._bin), "--expect-attach-fail", ring.name, "2", "1024"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("magic", res.stdout.lower())

            # 3) Unsupported version (99)
            ring._shm.buf[:64] = orig_hdr
            struct.pack_into("<I", ring._shm.buf, 8, 99)
            res = subprocess.run(
                [str(self._bin), "--expect-attach-fail", ring.name, "2", "1024"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("version", res.stdout.lower())

            # 4) Closed flag set
            ring._shm.buf[:64] = orig_hdr
            struct.pack_into("<I", ring._shm.buf, 40, vshm.HEADER_FLAG_CLOSED)
            res = subprocess.run(
                [str(self._bin), "--expect-attach-fail", ring.name, "2", "1024"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("closed", res.stdout.lower())

            # Restore clean header before context exit
            ring._shm.buf[:64] = orig_hdr

    def test_04_cpp_acquire_rejects_malformed_oversized_and_out_of_order_slots(self) -> None:
        assert self._bin is not None
        with vshm.VisionShmRing.create(slot_count=2, slot_payload_bytes=512) as ring:
            rgb = _make_rgb(8, 8, seed=7)  # 192 bytes
            lease = ring.publish(rgb, 8, 8, frame_key=55, max_slice_nums=9)
            self.assertEqual(lease.seq, 1)

            # 1) Out-of-order expected_seq=2 while ack_seq=0 -> rejected fail-closed
            res = subprocess.run(
                [str(self._bin), "--expect-acquire-fail", ring.name, "2", "512", "2"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("REJECTED_ACQUIRE", res.stdout)

            assert ring._shm is not None and ring._shm.buf is not None
            desc_off = vshm.HEADER_SIZE
            orig_desc = bytes(ring._shm.buf[desc_off : desc_off + vshm.SLOT_DESC_SIZE])

            # 2) Oversized byte_len > slot_payload_bytes (and matching huge dims 20x20x3=1200 > 512)
            struct.pack_into("<IIQ", ring._shm.buf, desc_off + 16, 20, 20, 1200)
            res = subprocess.run(
                [str(self._bin), "--expect-acquire-fail", ring.name, "2", "512", "1"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("REJECTED_ACQUIRE", res.stdout)

            # 3) Unsupported pixel_format (99)
            ring._shm.buf[desc_off : desc_off + vshm.SLOT_DESC_SIZE] = orig_desc
            struct.pack_into("<I", ring._shm.buf, desc_off + 12, 99)
            res = subprocess.run(
                [str(self._bin), "--expect-acquire-fail", ring.name, "2", "512", "1"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("REJECTED_ACQUIRE", res.stdout)

            # 4) Invalid max_slice_nums (10)
            ring._shm.buf[desc_off : desc_off + vshm.SLOT_DESC_SIZE] = orig_desc
            struct.pack_into("<I", ring._shm.buf, desc_off + 48, 10)
            res = subprocess.run(
                [str(self._bin), "--expect-acquire-fail", ring.name, "2", "512", "1"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("REJECTED_ACQUIRE", res.stdout)

            # Restore clean descriptor before cleanup
            ring._shm.buf[desc_off : desc_off + vshm.SLOT_DESC_SIZE] = orig_desc

    def test_05_bench_vision_shm_to_cpp_consumer_loopback_zero_tempfiles(self) -> None:
        """Real bench_vision.py --shm (EnginePipeClient + run_pipe_suite) -> compiled C++ VisionShmRingConsumer."""
        assert self._bin is not None
        bench_path = REPO_ROOT / "arcane" / "benchmarks" / "bench_vision.py"
        spec = importlib.util.spec_from_file_location("bench_vision_xlang_shm", bench_path)
        assert spec is not None and spec.loader is not None
        bench = importlib.util.module_from_spec(spec)
        sys.modules["bench_vision_xlang_shm"] = bench
        spec.loader.exec_module(bench)

        cpp_bin = self._bin

        class _CppShmPipeBridgeTransport:
            """Forwards bench_vision.py's exact SR / IS / SR_CLOSE wire commands to real compiled C++ consumer."""

            def __init__(self) -> None:
                self._out: deque[bytes] = deque([
                    b"@@CAP g2=1 sampling=1 vision=1 shm_ring=1 max_slice_nums=1\n",
                    b"@@READY arch=qwen35moe ctx=8192 kv=f16 vocab=248168 eos=151645 tp=1 slots=1 mtp=0 tok=1 vision_framing=minicpmo5\n",
                ])
                self.stderr_lines: list[str] = []
                self.proc: subprocess.Popen[str] | None = None
                self.cpp_exit_code: int | None = None
                self.sr_commands: list[list[str]] = []
                self.is_commands: list[list[str]] = []
                self.sr_close_commands: list[list[str]] = []
                self.cpp_verified: list[dict[str, object]] = []
                self._seen_keys: set[int] = set()

            def _chunks_for(self, w: int, h: int, ms: int) -> list[int]:
                if ms <= 1:
                    # MiniCPM-o max_slice_nums=1 -> overview ONLY (1 chunk, 0 refined slices)
                    return [64] if (w == h) else [63]
                if (w, h) == (448, 448):
                    return [64]
                if (w, h) == (896, 672):
                    return [63] * (1 + min(4, ms))
                if (w, h) == (1920, 1080):
                    return [63] * (1 + min(8, ms))
                return [64]

            def write(self, data: bytes) -> None:
                for raw_line in data.decode("ascii").splitlines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    cmd = parts[0]
                    if cmd == "SR":
                        self.sr_commands.append(parts)
                        assert len(parts) == 4, f"bad SR command: {line!r}"
                        self.proc = subprocess.Popen(
                            [str(cpp_bin), "--consume", parts[1], parts[2], parts[3]],
                            stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                            bufsize=1,
                        )
                        assert self.proc.stdout is not None
                        attach_reply = self.proc.stdout.readline()
                        self._out.append(attach_reply.encode("ascii"))
                    elif cmd == "IS":
                        self.is_commands.append(parts)
                        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
                        # Forward bench_vision.py's EXACT native IS wire line verbatim to compiled C++ consumer!
                        self.proc.stdin.write(line + "\n")
                        self.proc.stdin.flush()
                        cpp_reply = self.proc.stdout.readline().strip()
                        cparts = cpp_reply.split()
                        if len(cparts) != 8 or cparts[0] != "@@OK":
                            raise AssertionError(f"C++ VisionShmRingConsumer rejected IS {line!r}: {cpp_reply!r}")
                        seq_v = int(cparts[1])
                        key_v = int(cparts[2])
                        w_v, h_v = int(cparts[3]), int(cparts[4])
                        bl_v = int(cparts[5])
                        ms_v = int(cparts[6])
                        digest_v = cparts[7]
                        self.cpp_verified.append({
                            "seq": seq_v, "key": key_v, "width": w_v, "height": h_v,
                            "byte_len": bl_v, "max_slice_nums": ms_v, "sha256": digest_v,
                        })
                        cached = key_v in self._seen_keys
                        self._seen_keys.add(key_v)
                        chunks = self._chunks_for(w_v, h_v, ms_v)
                        rows = sum(chunks)
                        chunks_s = ",".join(str(c) for c in chunks)
                        self._out.append(
                            f"@@IMG {key_v} {rows} 160000 0.0150{' cached' if cached else ''} chunks={chunks_s}\n".encode("ascii")
                        )
                    elif cmd == "SR_CLOSE":
                        self.sr_close_commands.append(parts)
                        if self.proc is not None and self.proc.poll() is None:
                            assert self.proc.stdin is not None
                            self.proc.stdin.write(line + "\n")
                            self.proc.stdin.flush()
                            self.proc.stdin.close()
                            self.cpp_exit_code = self.proc.wait(timeout=5.0)
                    elif cmd in ("E", "E0"):
                        self._out.append(b"@@IDS 248001\n")
                    elif cmd == "R":
                        self._out.append(b"@@OK\n")
                    elif cmd == "F":
                        self._out.append(f"@@FED {len(parts) - 1} 42 10.00\n".encode("ascii"))
                    elif cmd in ("G", "G2"):
                        self._out.append(b"@@TOK 42\n")
                        self._out.append(b"@@DONE 1 5.00\n")
                    elif cmd == "D":
                        self._out.append(("@@TEXT " + "MINICPMO55-SD 448X448-OVERVIEW CHUNKS-64".encode("utf-8").hex() + "\n").encode("ascii"))
                    elif cmd == "Q":
                        self._out.append(b"@@BYE\n")
                    else:
                        raise AssertionError(f"Unexpected wire command in SHM loopback (must not emit I): {line!r}")

            def readline_bytes(self, timeout_s: float | None = None) -> bytes:
                return self._out.popleft() if self._out else b""

            def stderr_text(self) -> str:
                return "\n".join(self.stderr_lines)

            def close(self) -> None:
                if self.proc is not None:
                    for pipe in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                        if pipe is not None:
                            try:
                                pipe.close()
                            except Exception:
                                pass
                    if self.proc.poll() is None:
                        self.proc.kill()
                        self.proc.wait(timeout=3.0)
                    if self.cpp_exit_code is None:
                        self.cpp_exit_code = self.proc.returncode

        # Part A: Direct bench_vision.EnginePipeClient --shm across 448x448, 896x672, 1920x1080 & ms in {9, 4, 1}
        bridge_a = _CppShmPipeBridgeTransport()
        client = bench.EnginePipeClient(["cpp-shm-loopback"], vision_framing="minicpmo5", transport=bridge_a)
        try:
            with mock.patch.object(tempfile, "mkstemp", side_effect=AssertionError("0 tempfiles allowed in --shm mode")):
                ring = client.open_shm_ring(slot_payload_bytes=1920 * 1080 * 3, slot_count=3)
                schedule = [
                    (448, 448, 9, 11),
                    (896, 672, 4, 22),
                    (1920, 1080, 9, 33),
                    (896, 672, 1, 44),
                    (1920, 1080, 4, 55),
                ]
                for idx, (w, h, ms, seed) in enumerate(schedule, start=1):
                    rgb = _make_rgb(w, h, seed=seed)
                    key = (5000 + idx) & ((1 << 29) - 1)
                    reg = client.register_shm_rgb(key, w, h, rgb, max_slice_nums=ms)
                    self.assertEqual(reg["transport"], "shm")
                    self.assertEqual(reg["requested_max_slice_nums"], ms)
                    if ms == 1:
                        self.assertEqual(reg["effective_chunks"], [63])
                        self.assertEqual(reg["effective_slice_count"], 0)
                    self.assertEqual(reg["shm_seq"], idx)
                    self.assertEqual(reg["shm_slot_index"], (idx - 1) % 3)
                    got = bridge_a.cpp_verified[-1]
                    self.assertEqual(got["seq"], idx)
                    self.assertEqual(got["key"], key)
                    self.assertEqual((got["width"], got["height"], got["byte_len"]), (w, h, len(rgb)))
                    self.assertEqual(got["max_slice_nums"], ms)
                    self.assertEqual(got["sha256"], _expected_read_rgb_digest(rgb, w, h))
                self.assertEqual(ring.published_count, 5)
                self.assertEqual(ring.acked_count, 5)
                self.assertEqual(ring.wraparound_count, 2)
                self.assertEqual(ring.in_flight_count, 0)
        finally:
            client.close()

        self.assertEqual(len(bridge_a.sr_commands), 1)
        self.assertEqual(len(bridge_a.is_commands), 5)
        self.assertEqual(len(bridge_a.sr_close_commands), 1)
        self.assertEqual(bridge_a.cpp_exit_code, 0)

        # Part B: Full bench_vision.run_pipe_suite(..., use_shm=True, max_slice_nums=4) -> compiled C++ consumer!
        with tempfile.TemporaryDirectory(prefix="arcane_bench_shm_xlang_") as tmp:
            tmp_dir = Path(tmp)
            cases = bench.generate_test_suite(workdir=tmp_dir, cases=("minicpmo_448x448", "vis_896"))
            bridges_b: list[_CppShmPipeBridgeTransport] = []

            def _factory(cmd, *, env=None, timeout_s=180.0, vision_framing=""):
                br = _CppShmPipeBridgeTransport()
                bridges_b.append(br)
                return bench.EnginePipeClient(cmd, env=env, timeout_s=timeout_s, vision_framing="minicpmo5", transport=br)

            with mock.patch.object(tempfile, "mkstemp", side_effect=AssertionError("0 tempfiles allowed in --shm mode")):
                suite = bench.run_pipe_suite(
                    ["cpp-shm-suite"], "MiniCPM-o 5.5 SHM C++ Loopback", cases,
                    workdir=tmp_dir, seq_burst=2, vision_framing="minicpmo5",
                    max_slice_nums=4, use_shm=True, shm_slot_count=3, client_factory=_factory,
                )

            br_b = bridges_b[0]
            self.assertEqual(suite["transport"], "shm")
            self.assertEqual(len(suite["runs"]), 2)
            self.assertTrue(all(r["transport"] == "shm" for r in suite["runs"]))
            for r in suite["runs"]:
                st = r["stage_timers"]
                self.assertIsNotNone(st["shm_publish_ms"])
                self.assertGreaterEqual(st["shm_publish_ms"], 0.0)
                self.assertIsNone(st["ipc_tempfile_ms"], "SHM run must keep ipc_tempfile_ms=None (never overload with shm_publish_ms)")
            self.assertEqual(len(br_b.sr_commands), 1)
            # 2 cases x (1 cold + 1 warm + 2 seq_burst) = 8 IS commands, 0 I commands, 0 tempfiles!
            self.assertEqual(len(br_b.is_commands), 8)
            self.assertTrue(all(c[0] == "IS" and len(c) == 8 and c[7] == "max_slices=4" for c in br_b.is_commands))
            self.assertEqual(len(br_b.sr_close_commands), 1)
            self.assertEqual(br_b.cpp_exit_code, 0)
            # Verify cold frame SHA-256 digests from compiled C++ consumer match decoded case RGB bytes bit-for-bit!
            for idx, case in enumerate(cases):
                cold_cpp = br_b.cpp_verified[idx * 4]
                expected_rgb = case.rgb_path.read_bytes()
                self.assertEqual(cold_cpp["sha256"], _expected_read_rgb_digest(expected_rgb, case.width, case.height))


if __name__ == "__main__":
    unittest.main()
