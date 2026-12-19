#!/usr/bin/env python3
"""Negative and boundary checks for the streamed 1214 wide prompt verifier."""
from io import BytesIO
from pathlib import Path
import struct
import tempfile
import unittest

import verify_dsv41_offload_wide as gate


class TestWide(unittest.TestCase):
    def test_resident_source(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference"
            ref = dict(new_gpu_faults=0, sample=gate.SAMPLE, engine_sha256="first", model="m", ple="p",
                       draft="d", source_revision=gate.SOURCE, input_sha256={str(n): str(n) for n in gate.REQUESTS})
            rows = {("sample" if n == 3053 else str(n)): dict(n=3, eos=False, sha256=str(n)) for n in gate.REQUESTS}
            path.write_text(json.dumps(dict(ref, runs=[dict(policy="full", prompts=rows)])))
            expected = {n: (3, False, str(n)) for n in gate.REQUESTS}
            gate.compare_reference(path, ref, expected)
            with self.assertRaises(ValueError):
                gate.compare_reference(path, dict(ref, engine_sha256="second"), expected)

    def test_chunks(self):
        self.assertEqual(gate.chunks(1666, 1024, 641), [(641, 1024), (1665, 1)])
        self.assertEqual(gate.chunks(1025, 512), [(0, 512), (512, 512), (1024, 1)])
        for w in (512, 1024):
            self.assertEqual(gate.skipped(w + 127, w), 0)
            self.assertEqual(gate.skipped(w + 128, w), w)
            self.assertEqual(gate.skipped(w + 254, w), w)
        self.assertEqual(sum(gate.skipped(n, 512) for n in gate.REQUESTS), 90624)
        self.assertEqual(gate.schedule(1024, 512, True)["B70_DSV41_PREFILL_CHUNK"], "512")
        with self.assertRaises(ValueError):
            gate.schedule(512, 1024, True)

    def test_trace_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "worker"
            log.write_text("[DeepSeek41] chunk pos=0 M=1024 50.1 ms\n[DeepSeek41] chunk pos=1024 M=1 2 ms\n")
            gate.check_chunks(log, gate.chunks(1025, 1024))
            with self.assertRaises(ValueError):
                gate.check_chunks(log, gate.chunks(1025, 512))

    def test_layer_order(self):
        def data(rows):
            return b"".join(struct.pack("<iii", layer, rows, 0) + struct.pack("<6i", *range(layer, layer+6))*rows
                            for layer in range(gate.LAYERS))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "routes"
            path.write_bytes(data(1) + data(2))
            first = gate.route_layers(path, [1, 2])
            path.write_bytes(data(3))
            self.assertEqual(first, gate.route_layers(path, [3]))
            raw = data(1)
            for malformed in (raw[:-1], raw[1:], raw + b"extra", raw[:12] + struct.pack("<i", 384) + raw[16:],
                              raw[:8] + struct.pack("<i", 1) + raw[12:]):
                path.write_bytes(malformed)
                with self.assertRaises(ValueError):
                    gate.route_layers(path, [1])

    def test_all_trace_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state"
            records = {"3": dict(n=2, eos=True, prompt_tokens=3)}
            # An EOS is predicted and recorded, but never consumed by the model.
            raw = bytes(5 * gate.SOURCE_WIDTH * 2 + 3 * gate.VOCAB * 4)
            path.write_bytes(raw)
            value = gate.state_identity(path, records)
            self.assertEqual(value["prediction_floats"], 3 * gate.VOCAB)
            self.assertEqual(value["source20_halfs"], 5 * gate.SOURCE_WIDTH)
            self.assertEqual(value, gate.state_identity(path, records, BytesIO(raw)))
            # A byte change in either an early prompt cache row or the
            # final prediction (EOS) must identify the affected position.
            for pos, text in ((gate.SOURCE_WIDTH * 2, "prediction 1, position 1, source20 element 640"),
                              (len(raw) - 4, "prediction 3, position 4, logits element 129279")):
                changed = raw[:pos] + b"!" + raw[pos+1:]
                with self.assertRaisesRegex(ValueError, text):
                    gate.state_identity(path, records, BytesIO(changed))
            for malformed in (raw[:-1], raw + b"!", raw[:-1] + b"!", b"!" + raw[1:]):
                with self.assertRaises(ValueError):
                    gate.state_identity(path, records, BytesIO(malformed))
            for malformed in (raw[:-4] + struct.pack("<f", float("nan")), b"\x00\x7c" + raw[2:]):
                path.write_bytes(malformed)
                with self.assertRaises(ValueError):
                    gate.state_identity(path, records)


if __name__ == "__main__":
    unittest.main()
