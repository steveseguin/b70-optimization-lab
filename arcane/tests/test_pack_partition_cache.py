#!/usr/bin/env python3
"""CPU-only regression for the dynamic pack partition/inventory cache contract."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "scripts" / "partition_pack_images.py"
spec = importlib.util.spec_from_file_location("partition_pack_images", SOURCE)
part = importlib.util.module_from_spec(spec)
spec.loader.exec_module(part)


class PartitionCache(unittest.TestCase):
    def test_no_reuse_recomputes_partition_and_warm_reuse_still_works(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            obj = root / "qwen4_tu.o"
            obj.write_bytes(b"object")
            out = root / "partitions"
            calls = []

            def fake_prepare(compiler, objects, dest, scratch, families):
                calls.append(tuple(families))
                for family in families:
                    (dest / f"{family}_tu.o").write_bytes(family.encode())

            argv = [str(SOURCE), str(root / "compiler"), str(out), str(obj)]
            with patch.object(sys, "argv", argv), patch.object(part, "prepare", fake_prepare):
                with patch.dict(os.environ, {"B70_REUSE_OBJ": "1"}):
                    part.main()  # initial populate
                    part.main()  # exact reuse
                    self.assertEqual(len(calls), 1)
                with patch.dict(os.environ, {"B70_REUSE_OBJ": "0"}):
                    part.main()  # explicitly fresh
                    self.assertEqual(len(calls), 2)
                with patch.dict(os.environ, {}):
                    os.environ.pop("B70_REUSE_OBJ", None)
                    part.main()  # default is fresh, as in build.sh
                    self.assertEqual(len(calls), 3)
                with patch.dict(os.environ, {"B70_REUSE_OBJ": "1"}):
                    part.main()
                    self.assertEqual(len(calls), 3)
                    (out / "common_tu.o").write_bytes(b"damaged")
                    part.main()
                    self.assertEqual(len(calls), 4)
                    obj.write_bytes(b"changed input")
                    part.main()
                    self.assertEqual(len(calls), 5)

    def test_no_reuse_recomputes_compiler_inventory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bc = root / "device.bc"
            bc.write_bytes(b"bitcode")
            cache = root / "symbols.stamp"
            calls = []
            symbol = "_ZTSexample"

            def fake_run(tool, *args):
                if tool == "llvm-nm":
                    return f"00000000 W {symbol}\n"
                self.assertEqual(tool, "sycl-post-link")
                calls.append(tool)
                table = Path(args[args.index("-o") + 1])
                symbols = root / "symbols.txt"
                symbols.write_text(symbol + "\n")
                table.write_text(f"[Code|Symbols]\n{bc}|{symbols}\n")
                return ""

            with patch.dict(os.environ, {"B70_REUSE_OBJ": "1"}):
                self.assertEqual(part.inventory(fake_run, bc, cache), {symbol})
                self.assertEqual(part.inventory(fake_run, bc, cache), {symbol})
                self.assertEqual(len(calls), 1)
            with patch.dict(os.environ, {"B70_REUSE_OBJ": "0"}):
                self.assertEqual(part.inventory(fake_run, bc, cache), {symbol})
                self.assertEqual(len(calls), 2)
            with patch.dict(os.environ, {}):
                os.environ.pop("B70_REUSE_OBJ", None)
                self.assertEqual(part.inventory(fake_run, bc, cache), {symbol})
                self.assertEqual(len(calls), 3)
            with patch.dict(os.environ, {"B70_REUSE_OBJ": "1"}):
                part.inventory(fake_run, bc, cache)
                self.assertEqual(len(calls), 3)
                bc.write_bytes(b"new bitcode")
                part.inventory(fake_run, bc, cache)
                self.assertEqual(len(calls), 4)


if __name__ == "__main__":
    unittest.main()
