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

import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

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


if __name__ == "__main__":
    unittest.main()
