#!/usr/bin/env python3
"""Guard the timing, ID and direct-I/O checks without requiring a GPU or a model."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from arcane_probe import Worker, check_health, sha_ids
from verify_dsv41_cold_cache import inspect_log
from verify_dsv41_offload_row_cone import restore_check

WORKER = """
import sys
print('@@CAP g2=1')
print('@@READY arch=test kv=f16 slots=1 mode=lossless')
for line in sys.stdin:
    line = line.strip()
    if line == "Q":
        break
    elif line == "R":
        print('@@OK')
    elif line == "F 2 3 5":
        print('@@FED 3 11 6.0 restored=0 eval=3 restore_ms=0.00')
    elif line == "G 3":
        print('@@TOK 11', '@@TOK 7', '@@EOS 4', '@@DONE 2 10.0', sep=chr(10))
    else:
        print('@@ERR unexpected')
"""
LOG = """
[DeepSeek41] expert profile (.xeh, model test): explicit none (cold order) | save none
[DeepSeek41] offload rank 0: tier0 10 experts | tier1 5 experts | tier2 12 experts streamed | probation 6 per block
[DeepSeek41] ready in 1.0 s: kv=f16 row_invariant=1 spec=dspark(k=5)
[DeepSeek41] offload rank 0: hits 12 resident (11 probation) 3 staged (20% miss) | 2 experts staged in 1 batch | tier2 direct 6 (20.5 MiB) buffered 0 fallbacks 0
"""


class ProbeTests(unittest.TestCase):
    def probe(self, program):
        with (tempfile.TemporaryDirectory() as tmp, patch("arcane_probe.check_idle"),
              patch("arcane_probe.check_health")):
            cmd = [sys.executable, "-B", "-u", "-c", program]
            with Worker(cmd, os.environ.copy(), Path(tmp) / "arm.log", "test") as w:
                return w.generate([2, 3, 5], 3)

    def test_worker(self):
        r = self.probe(WORKER)
        self.assertEqual(r["prefill_tok_s"], 500.)
        self.assertEqual(r["decode_tok_s"], 200.)
        self.assertEqual(r["sha256"], sha_ids([11, 7, 4]))
        self.assertTrue(r["eos"])
        self.assertEqual(r["n"], 2)
        r = self.probe(WORKER.replace("@@EOS", "@@TOK").replace("@@DONE 2", "@@DONE 3"))
        self.assertFalse(r["eos"])
        self.assertEqual(r["n"], 3)

    def test_invalid_measurements(self):
        for before, after in (("restored=0", "restored=1"), ("eval=3", "eval=2"), ("eval=3", ""),
                              ("6.0 restored", "inf restored"), ("@@TOK 11", "@@TOK 9"),
                              ("@@EOS", "@@TOK"), ("@@DONE 2", "@@DONE 3"), ("10.0", "0.0")):
            with self.subTest(before=before), self.assertRaises(RuntimeError):
                self.probe(WORKER.replace(before, after))

    def test_unscored_partial_restore(self):
        program = """
import sys
print('@@READY arch=test tp=1 spec=dspark mtp=5 kv=f16 slots=1 mode=lossless')
for line in sys.stdin:
    if line.strip() == "Q":
        break
    if line.strip() == "R":
        print('@@OK')
    elif line.startswith("F "):
        n = len(line.split()) - 1
        restored = 641 if n == 2048 else 0
        print(f"@@FED {n} 11 6.0 restored={restored} eval={n-restored}")
    elif line.strip() == "G 128":
        print('@@TOK 11', '@@TOK 7', '@@EOS 4', '@@DONE 2 10.0', sep=chr(10))
print('hc_restore pos=641 fast_reset=1 5632 block rows', file=sys.stderr)
""" + f"print({LOG!r}, file=sys.stderr)"
        baseline = (2, True, sha_ids([11, 7, 4]))
        for before, after in (("", ""), ("641 if n", "640 if n"), ("5632", "5120"), ("@@EOS 4", "@@EOS 8")):
            with (self.subTest(change=after), tempfile.TemporaryDirectory() as tmp,
                  patch("arcane_probe.check_idle"), patch("arcane_probe.check_health")):
                args = SimpleNamespace(config="test", candidate="fixed", output=Path(tmp))
                cmd = [sys.executable, "-B", "-u", "-c", program.replace(before, after)]
                params = (args, cmd, "assistant.gguf", os.environ.copy(), [7] * 2048, baseline, "test", 1)
                if before:
                    with self.assertRaises(RuntimeError):
                        restore_check(*params)
                else:
                    result = restore_check(*params)
                    self.assertEqual(result["restored"], 641)
                    self.assertEqual(result["evaluated"], 1407)
                    self.assertNotIn("prefill_tok_s", result)
                    self.assertNotIn("decode_tok_s", result)

    def test_health(self):
        with patch("arcane_probe.journal", return_value="xe: Fault response"):
            with self.assertRaises(RuntimeError):
                check_health("test")

    def test_offload(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "arm.log"
            log.write_text(LOG)
            self.assertEqual(inspect_log(log, 1)["direct_mib"], 20.5)
            with self.assertRaises(RuntimeError):
                inspect_log(log, 1, dspark=False)
            log.write_text(LOG.replace("dspark(k=5)", "none"))
            self.assertEqual(inspect_log(log, 1, dspark=False)["direct_mib"], 20.5)
            with self.assertRaises(RuntimeError):
                inspect_log(log, 2)
            for field in ("none (cold order)", "buffered 0", "fallbacks 0", "spec=dspark(k=5)"):
                with self.subTest(field=field), self.assertRaises(RuntimeError):
                    log.write_text(LOG.replace(field, field[:-1] + "1"))
                    inspect_log(log, 1)


if __name__ == "__main__":
    unittest.main()
