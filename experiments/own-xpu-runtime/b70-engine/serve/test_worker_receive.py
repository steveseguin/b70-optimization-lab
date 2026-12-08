"""CPU regressions for the native worker's newline framing."""
import random
import unittest
from unittest.mock import patch

import universal_server as server


class CountingBuffer(bytearray):
    """Count candidate byte ranges, independent of wall time and memchr."""
    searched = 0

    def find(self, needle, start=0):
        self.searched += len(self) - start
        return super().find(needle, start)

    def rfind(self, needle, start=0):
        self.searched += len(self) - start
        return super().rfind(needle, start)


def worker(initial=b""):
    obj = server.EngineWorker.__new__(server.EngineWorker)
    obj._rx_buf = CountingBuffer(initial)
    obj._out_fd = 123
    return obj


class WorkerReceiveTest(unittest.TestCase):
    def test_large_native_ids_only_scan_new_data(self):
        # Ordinary long-context native tokenizer reply, delivered in pipe-sized reads.
        reply = b"@@IDS " + b"120123 " * 1_000_000 + b"\n"
        w = worker()
        reads = [reply[i:i + 8192] for i in range(0, len(reply), 8192)]
        reads[-1] += b"@@OK\n"
        with patch.object(server.os, "read", side_effect=reads) as read:
            self.assertEqual(w._readline_bytes(), reply)
            self.assertEqual(w._readline_bytes(), b"@@OK\n")
        self.assertEqual(read.call_count, len(reads))
        self.assertLessEqual(w._rx_buf.searched, len(reply) + 10)

    def test_batch_long_single_line_scans_only_new_data_and_keeps_tail(self):
        w = worker(b"abc")
        chunks = [b"x" * 4096] * 64 + [b"\nnext\npa", b"rt\n"]
        with patch.object(server.os, "read", side_effect=chunks + [b""]):
            self.assertEqual(w._read_lines_batch(), [b"abc" + b"x" * 262144, b"next"])
            self.assertEqual(w._read_lines_batch(), [b"part"])
            self.assertEqual(w._read_lines_batch(), [])
        self.assertLessEqual(w._rx_buf.searched, 262170)

    def test_both_readers_keep_partial_eof_and_surplus_bytes(self):
        for method, initial, chunks, expected in (
            ("_readline_bytes", b"a\nb", [b"c\n\xff", b""], [b"a\n", b"bc\n", b"\xff", b""]),
            ("_read_lines_batch", b"a\nb", [b"c\n\xff", b""], [[b"a"], [b"bc"], [b"\xff"], []]),
        ):
            w = worker(initial)
            read = getattr(w, method)
            with patch.object(server.os, "read", side_effect=chunks + [b""]) as io:
                self.assertEqual([read() for _ in expected], expected)
                self.assertEqual(io.call_count, 3)
            self.assertEqual(w._rx_buf, b"")

    def test_fragmented_single_and_batch_reads_preserve_record_order(self):
        rng = random.Random(24)
        lines = [bytes([i % 217 + 38]) * rng.randrange(120) for i in range(280)]
        wire = b"\n".join(lines) + b"\n"
        for method in ("_readline_bytes", "_read_lines_batch"):
            for _ in range(10):
                w = worker()
                chunks, start = [], 0
                while start < len(wire):
                    end = start + rng.randrange(1, 400)
                    chunks.append(wire[start:end])
                    start = end
                got = []
                with patch.object(server.os, "read", side_effect=chunks + [b""]):
                    read = getattr(w, method)
                    while data := read():
                        got.extend(data if isinstance(data, list) else [data[:-1]])
                self.assertEqual(got, lines)


if __name__ == "__main__":
    unittest.main()
