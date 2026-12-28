#!/usr/bin/env python3
"""Unit tests for arcane/tests/ltx25_header_census.py (pure Python stdlib)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import ltx25_header_census as census  # noqa: E402


def encode_header(raw_header_obj: object, payload: bytes = b"", header_len_override=None) -> bytes:
    hjson = json.dumps(raw_header_obj, separators=(",", ":")).encode("utf-8")
    hlen = len(hjson) if header_len_override is None else header_len_override
    return struct.pack("<Q", hlen) + hjson + payload


def build_contiguous_spec(tensors):
    """tensors: list of (key, dtype, shape, payload_bytes). Returns (header_dict, payload_bytes)."""
    spec = {}
    payload = bytearray()
    off = 0
    for key, dtype, shape, data in tensors:
        n = len(data)
        spec[key] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + n]}
        payload.extend(data)
        off += n
    return spec, bytes(payload)


def write_raw_st(path: Path, header_obj, payload: bytes = b"", header_len_override=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_header(header_obj, payload, header_len_override))


def write_clean_st(path: Path, tensors, metadata=None) -> None:
    spec, payload = build_contiguous_spec(tensors)
    if metadata is not None:
        spec["__metadata__"] = metadata
    write_raw_st(path, spec, payload)


def u8_tensor_json(obj) -> bytes:
    return json.dumps(obj, separators=(",", ":")).encode("utf-8")


class Ltx25HeaderCensusTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="ltx25-census-test-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "model"
        self.root.mkdir(parents=True, exist_ok=True)

    def _populate_valid_five(self) -> dict:
        payloads = {}
        for key, rel in census.MODEL_FILES.items():
            payloads[key] = self.root / rel

        tok_bytes = u8_tensor_json(
            {"version": "1.0", "model": {"type": "BPE", "vocab": {"<pad>": 0, "cat": 1}}}
        )
        tr_tensors = [
            ("adaln_single.emb.weight", "BF16", [4, 2], b"\x01" * 16),
            ("connectors.0.weight", "BF16", [2, 2], b"\x02" * 8),
            ("patchify_proj.weight", "BF16", [4, 3], b"\x03" * 24),
            ("proj_out.weight", "BF16", [3, 4], b"\x04" * 24),
            ("final_norm.weight", "F32", [4], b"\x05" * 16),
            ("mystery_tensor.bias", "BF16", [2], b"\x06" * 4),
            ("transformer_blocks.0.attn.to_q.weight", "BF16", [4, 4], b"\x07" * 32),
            ("transformer_blocks.0.attn.to_k.bias", "F32", [4], b"\x08" * 16),
            ("transformer_blocks.1.attn.to_q.weight", "BF16", [4, 4], b"\x09" * 32),
        ]
        te_tensors = [
            ("gemma3_12b.transformer.embed_tokens.weight", "BF16", [8, 4], b"\x10" * 64),
            ("gemma3_12b.transformer.layers.0.self_attn.q_proj.weight", "BF16", [4, 4], b"\x11" * 32),
            ("gemma3_12b.transformer.layers.1.mlp.gate_proj.weight", "BF16", [4, 4], b"\x12" * 32),
            ("gemma3_12b.transformer.norm.weight", "BF16", [4], b"\x13" * 8),
            ("text_embedding_projection.video_aggregate_embed.weight", "BF16", [16, 8], b"\x14" * 256),
            ("text_embedding_projection.video_aggregate_embed.bias", "BF16", [16], b"\x15" * 32),
            ("text_embedding_projection.audio_aggregate_embed.weight", "BF16", [32, 8], b"\x16" * 512),
            ("text_embedding_projection.audio_aggregate_embed.bias", "BF16", [32], b"\x17" * 64),
            ("vision_model.encoder.layers.0.weight", "BF16", [4, 4], b"\x18" * 32),
            ("multi_modal_projector.linear.weight", "BF16", [4, 4], b"\x19" * 32),
            ("audio_projector.linear.weight", "BF16", [4, 4], b"\x1a" * 32),
            ("tokenizer_json", "U8", [len(tok_bytes)], tok_bytes),
        ]
        up_tensors = [
            ("upscale_conv.weight", "BF16", [4, 4, 3, 3], b"\x20" * 288),
            ("norm.weight", "F32", [4], b"\x21" * 16),
        ]
        vvae_tensors = [
            ("encoder.conv_in.weight", "BF16", [8, 4, 3], b"\x30" * 192),
            ("encoder.down.0.weight", "BF16", [4, 4], b"\x31" * 32),
            ("NADiffusionDecoder.conv.weight", "BF16", [4, 4], b"\x32" * 32),
            ("decoder.up.0.weight", "BF16", [4, 4], b"\x33" * 32),
            ("per_channel_statistics.mean", "F32", [8], b"\x34" * 32),
            ("per_channel_statistics.std", "F32", [8], b"\x35" * 32),
        ]
        avae_tensors = [
            ("audio_vae.encoder.conv.weight", "BF16", [4, 4], b"\x40" * 32),
            ("decoder.conv.weight", "F32", [4, 4], b"\x41" * 64),
            ("vocoder.conv.weight", "BF16", [4, 4], b"\x42" * 32),
            ("Vocoder.upsampler.weight", "BF16", [4, 4], b"\x43" * 32),
        ]

        write_clean_st(payloads["transformer"], tr_tensors, metadata={"format": "pt", "role": "dit"})
        write_clean_st(payloads["text_encoder"], te_tensors)
        write_clean_st(payloads["upscaler"], up_tensors)
        write_clean_st(payloads["video_vae"], vvae_tensors)
        write_clean_st(payloads["audio_vae"], avae_tensors)
        return {"tokenizer_bytes": tok_bytes}

    def _run_cli_stderr(self, *extra: str) -> tuple[int, Path, str]:
        out = self.root.parent / "census.json"
        argv = ["--model-dir", str(self.root), "--out", str(out), *extra]
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            rc = census.main(argv)
        return rc, out, buf.getvalue()

    def _run_cli(self, *extra: str) -> tuple[int, Path]:
        rc, out, _ = self._run_cli_stderr(*extra)
        return rc, out

    def _valid_manifest_entries(self) -> list[dict]:
        entries = []
        for rel in census.MODEL_FILES.values():
            data = (self.root / rel).read_bytes()
            entries.append({"path": rel, "expected": hashlib.sha256(data).hexdigest(), "size": len(data)})
        return entries

    def test_valid_five_file_multi_component_census(self) -> None:
        info = self._populate_valid_five()
        prompt_json = self.root.parent / "kittens-01.json"
        prompt_json.write_text(json.dumps({"prompt": "a kitten in a yarn box", "seed": 7}), encoding="utf-8")

        rc, out = self._run_cli("--test-prompt-json", str(prompt_json))
        self.assertEqual(rc, 0)
        self.assertTrue(out.is_file())
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertTrue(report["ok"])
        self.assertFalse(report["reads_weights_for_census"])
        self.assertEqual(report["limits"]["max_header_bytes"], 256 * 1024 * 1024)
        self.assertEqual(report["limits"]["sha256_chunk_bytes"], 16 * 1024 * 1024)
        self.assertEqual(set(report["files"].keys()), set(census.MODEL_FILES.keys()))

        # Transformer
        tr = report["files"]["transformer"]
        self.assertEqual(tr["tensor_count"], 9)
        self.assertEqual(tr["num_block_layers"], 2)
        self.assertEqual(tr["metadata"], {"format": "pt", "role": "dit"})
        self.assertEqual(tr["block_tensors"]["count"], 3)
        self.assertEqual(tr["block_tensors"]["bytes"], 32 + 16 + 32)
        self.assertEqual(tr["block_tensors"]["per_block"][0], {"block": 0, "tensor_count": 2, "bytes": 48})
        self.assertEqual(len(tr["block_tensors"]["block_0"]), 2)
        for item in tr["block_tensors"]["block_0"]:
            self.assertEqual(set(item.keys()), {"key", "shape", "dtype", "bytes"})
        nb = tr["non_block"]
        self.assertEqual(nb["count"], 6)
        by_cat = nb["by_category"]
        self.assertEqual(by_cat["adaln_single"]["count"], 1)
        self.assertEqual(by_cat["connectors"]["count"], 1)
        self.assertEqual(by_cat["patchify_proj"]["count"], 1)
        self.assertEqual(by_cat["output"]["count"], 1)
        self.assertEqual(by_cat["other"]["count"], 2)  # final_norm.weight + mystery_tensor.bias
        self.assertEqual(
            by_cat["patchify_proj"]["tensors"][0],
            {
                "key": "patchify_proj.weight",
                "shape": [4, 3],
                "dtype": "BF16",
                "bytes": 24,
                "category": "patchify_proj",
            },
        )

        # Text encoder
        te = report["files"]["text_encoder"]
        self.assertEqual(te["num_layers"], 2)
        self.assertEqual(te["layers"]["tensor_count"], 2)
        self.assertEqual(te["layers"]["bytes"], 64)
        self.assertTrue(te["tokenizer_json"]["present"])
        self.assertEqual(te["tokenizer_json"]["size_bytes"], len(info["tokenizer_bytes"]))
        self.assertEqual(te["tokenizer_json"]["dtype"], "U8")
        # audio_aggregate_embed must NOT be classified as skippable audio projector!
        skip_keys = te["skippable_vision_audio_proj"]["keys"]
        self.assertEqual(len(skip_keys), 3)
        self.assertIn("vision_model.encoder.layers.0.weight", skip_keys)
        self.assertIn("audio_projector.linear.weight", skip_keys)
        self.assertIn("multi_modal_projector.linear.weight", skip_keys)
        self.assertNotIn("text_embedding_projection.audio_aggregate_embed.weight", skip_keys)
        te_proj = te["text_embedding_projection"]
        self.assertEqual(te_proj["count"], 4)
        self.assertEqual(
            te_proj["shapes"]["text_embedding_projection.video_aggregate_embed.weight"], [16, 8]
        )
        self.assertEqual(
            te_proj["shapes"]["text_embedding_projection.audio_aggregate_embed.bias"], [32]
        )
        self.assertIn("gemma3_12b.transformer.embed_tokens.weight", te["non_layer"]["keys"])
        self.assertIn("tokenizer_json", te["non_layer"]["keys"])

        # Upscaler full census
        up = report["files"]["upscaler"]
        self.assertEqual(up["tensor_count"], 2)
        self.assertEqual(len(up["tensors"]), 2)
        self.assertEqual(up["total_tensor_bytes"], 288 + 16)

        # Video VAE
        vv = report["files"]["video_vae"]
        self.assertEqual(vv["Encoder"]["count"], 2)
        self.assertEqual(vv["NADiffusionDecoder"]["count"], 2)
        self.assertEqual(vv["per_channel_statistics"]["count"], 2)
        self.assertEqual(vv["other"]["count"], 0)
        self.assertEqual(
            sum(g["count"] for k, g in vv["groups"].items()),
            vv["tensor_count"],
        )

        # Audio VAE
        av = report["files"]["audio_vae"]
        self.assertEqual(av["audio_vae"]["count"], 2)
        self.assertEqual(av["vocoder"]["count"], 2)
        self.assertEqual(
            av["audio_vae"]["count"] + av["vocoder"]["count"], av["tensor_count"]
        )

        # Prompt summary
        self.assertTrue(report["test_prompt"]["ok"])
        self.assertEqual(report["test_prompt"]["prompt"], "a kitten in a yarn box")

    def test_header_only_reads_ignore_weight_payload_contents(self) -> None:
        self._populate_valid_five()
        te_path = self.root / census.TEXT_ENCODER_REL
        blob = bytearray(te_path.read_bytes())
        # Corrupt weight bytes (NOT tokenizer_json or header) — header census must still pass.
        hdr_len = struct.unpack("<Q", blob[:8])[0]
        blob[8 + hdr_len] ^= 0xFF
        te_path.write_bytes(bytes(blob))
        rc, _ = self._run_cli()
        self.assertEqual(rc, 0)

    def test_header_len_zero_rejected(self) -> None:
        p = self.root / "bad_zero.safetensors"
        write_raw_st(p, {}, b"", header_len_override=0)
        with self.assertRaises(census.CensusError) as ctx:
            census.read_safetensors_header(p)
        self.assertIn("header_len == 0", str(ctx.exception))
        # Also via CLI missing a component or malformed transformer -> non-zero exit.
        write_raw_st(self.root / census.MODEL_FILES["transformer"], {}, b"", header_len_override=0)
        rc, out, err = self._run_cli_stderr()
        self.assertNotEqual(rc, 0)
        self.assertIn("header_len == 0", err)
        self.assertFalse(out.exists())

    def test_header_len_over_cap_and_over_file_rejected(self) -> None:
        # > 256 MiB cap: file tiny on disk, header_len absurdly large.
        p1 = self.root / "over_cap.safetensors"
        p1.write_bytes(struct.pack("<Q", census.MAX_HEADER_BYTES + 1))
        with self.assertRaises(census.CensusError) as ctx:
            census.read_safetensors_header(p1)
        self.assertIn("256 MiB", str(ctx.exception))

        # Exactly cap + huge uint64 max
        p1b = self.root / "over_u64.safetensors"
        p1b.write_bytes(struct.pack("<Q", (1 << 64) - 1))
        with self.assertRaises(census.CensusError):
            census.read_safetensors_header(p1b)

        # header_len <= cap but larger than remaining file (truncated header).
        p2 = self.root / "trunc_hdr.safetensors"
        write_raw_st(p2, {"x": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}, b"\x00")
        raw = bytearray(p2.read_bytes())
        struct.pack_into("<Q", raw, 0, 8192)
        p2.write_bytes(bytes(raw))
        with self.assertRaises(census.CensusError):
            census.read_safetensors_header(p2)

        # File shorter than 8 bytes
        p3 = self.root / "tiny.safetensors"
        p3.write_bytes(b"\x01\x02\x03")
        with self.assertRaises(census.CensusError):
            census.read_safetensors_header(p3)

    def test_overlapping_and_out_of_bounds_data_offsets_rejected(self) -> None:
        cases = {
            "overlap": (
                {
                    "a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
                    "b": {"dtype": "U8", "shape": [4], "data_offsets": [2, 6]},
                },
                b"\x00" * 6,
            ),
            "negative_start": (
                {"a": {"dtype": "U8", "shape": [4], "data_offsets": [-1, 3]}}, b"\x00" * 8
            ),
            "inverted": (
                {"a": {"dtype": "U8", "shape": [2], "data_offsets": [4, 2]}}, b"\x00" * 8
            ),
            "out_of_file_end": (
                {"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 100]}}, b"\x00" * 8
            ),
            "int64_overflow": (
                {"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 1 << 63]}}, b"\x00" * 8
            ),
            "bool_offset": (
                {"a": {"dtype": "U8", "shape": [2], "data_offsets": [False, 2]}}, b"\x00" * 8
            ),
        }
        for name, (spec, payload) in cases.items():
            with self.subTest(case=name):
                p = self.root / f"{name}.safetensors"
                write_raw_st(p, spec, payload)
                with self.assertRaises(census.CensusError):
                    census.read_safetensors_header(p)

        # Adjacent non-overlapping intervals are valid.
        ok_spec = {
            "a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
            "b": {"dtype": "U8", "shape": [4], "data_offsets": [4, 8]},
        }
        ok_p = self.root / "adjacent_ok.safetensors"
        write_raw_st(ok_p, ok_spec, b"\x00" * 8)
        hdr = census.read_safetensors_header(ok_p)
        self.assertEqual(hdr["tensor_count"], 2)

    def test_dtype_byte_size_mismatch_and_unknown_dtype(self) -> None:
        bad_specs = [
            {"a": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 6]}},  # needs 8
            {"a": {"dtype": "F32", "shape": [3], "data_offsets": [0, 10]}},  # needs 12
            {"a": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 16]}},  # over-sized
            {"a": {"dtype": "XYZ9", "shape": [1], "data_offsets": [0, 1]}},  # unknown dtype
            {"a": {"dtype": "BF16", "shape": [-1], "data_offsets": [0, 0]}},  # negative dim
            {"a": {"dtype": "U8", "shape": [(1 << 62), 4], "data_offsets": [0, 0]}},  # numel overflow
        ]
        for i, spec in enumerate(bad_specs):
            with self.subTest(idx=i):
                p = self.root / f"mismatch_{i}.safetensors"
                write_raw_st(p, spec, b"\x00" * 32)
                with self.assertRaises(census.CensusError):
                    census.read_safetensors_header(p)

    def test_invalid_json_and_duplicate_keys_rejected(self) -> None:
        p = self.root / "bad_json.safetensors"
        raw_json = b'{"a": {"dtype": "U8", "shape": [1], "data_offsets": [0,1]}, "a": {"dtype": "U8", "shape": [1], "data_offsets": [1,2]}}'
        p.write_bytes(struct.pack("<Q", len(raw_json)) + raw_json + b"\x00\x00")
        with self.assertRaises(census.CensusError):
            census.read_safetensors_header(p)

        p2 = self.root / "nan_json.safetensors"
        raw_nan = b'{"a": {"dtype": "U8", "shape": [1], "data_offsets": [0,1], "extra": NaN}}'
        p2.write_bytes(struct.pack("<Q", len(raw_nan)) + raw_nan + b"\x00")
        with self.assertRaises(census.CensusError):
            census.read_safetensors_header(p2)

    def _write_manifest_list(self, entries, extra_name="model-verification.json") -> Path:
        mp = self.root.parent / extra_name
        mp.write_text(json.dumps({"files": entries}), encoding="utf-8")
        return mp

    def test_sha256_pass_multichunk_and_formats(self) -> None:
        self._populate_valid_five()
        # Add a >16 MiB file so 16 MiB chunked streaming loop iterates more than once.
        big = self.root / "extra-large.bin"
        chunk = b"A" * census.SHA256_CHUNK_BYTES
        big.write_bytes(chunk + b"B" * (1024 * 1024))
        expected_big_sha = hashlib.sha256(chunk + b"B" * (1024 * 1024)).hexdigest()

        entries = []
        for rel in census.MODEL_FILES.values():
            p = self.root / rel
            data = p.read_bytes()
            entries.append(
                {"path": rel, "expected": hashlib.sha256(data).hexdigest(), "size": len(data)}
            )
        entries.append({"path": "extra-large.bin", "expected": expected_big_sha, "size": big.stat().st_size})
        mp = self._write_manifest_list(entries)
        rc, out = self._run_cli("--verify-sha256", str(mp))
        self.assertEqual(rc, 0)
        rep = json.loads(out.read_text(encoding="utf-8"))
        self.assertTrue(rep["sha256_verification"]["ok"])
        self.assertEqual(rep["sha256_verification"]["passed_files"], 6)

        # Dict-of-dicts format with sha256 key also passes.
        dict_manifest = self.root.parent / "model-verification-dict.json"
        dict_manifest.write_text(
            json.dumps(
                {
                    "files": {
                        rel: {
                            "sha256": hashlib.sha256((self.root / rel).read_bytes()).hexdigest(),
                            "size": (self.root / rel).stat().st_size,
                        }
                        for rel in census.MODEL_FILES.values()
                    }
                }
            ),
            encoding="utf-8",
        )
        rc2, _ = self._run_cli("--verify-sha256", str(dict_manifest))
        self.assertEqual(rc2, 0)

    def test_sha256_fail_closed_mismatch_missing_and_size(self) -> None:
        self._populate_valid_five()
        rel = census.MODEL_FILES["upscaler"]
        target = self.root / rel
        clean_bytes = target.read_bytes()
        entries = []
        for r in census.MODEL_FILES.values():
            data = (self.root / r).read_bytes()
            entries.append({"path": r, "expected": hashlib.sha256(data).hexdigest(), "size": len(data)})
        mp = self._write_manifest_list(entries)

        # Pre-seed --out with sentinel to prove failure never overwrites with a passing receipt.
        out_sentinel = self.root.parent / "census.json"
        out_sentinel.write_text("sentinel-prior-receipt", encoding="utf-8")

        # 1. Bit flip in weight payload (size unchanged) -> digest mismatch -> exit != 0.
        flipped = bytearray(clean_bytes)
        flipped[-1] ^= 0x01
        target.write_bytes(bytes(flipped))
        rc, out = self._run_cli("--verify-sha256", str(mp))
        self.assertNotEqual(rc, 0)
        self.assertEqual(out.read_text(encoding="utf-8"), "sentinel-prior-receipt")

        # Direct API returns ok=False report.
        res_bad = census.verify_sha256_manifest(self.root, mp)
        self.assertFalse(res_bad["ok"])

        # 2. Size mismatch (append a byte) -> fail closed without hashing.
        target.write_bytes(clean_bytes + b"\x00")
        res_size = census.verify_sha256_manifest(self.root, mp)
        self.assertFalse(res_size["ok"])
        up_res = next(r for r in res_size["files"] if r["path"] == rel)
        self.assertFalse(up_res["size_ok"])

        # 3. Restore, then delete a manifest-listed file -> missing file fails closed.
        target.write_bytes(clean_bytes)
        extra = self.root / "listed-only.bin"
        extra.write_bytes(b"abc")
        entries_with_missing = entries + [
            {
                "path": "listed-only.bin",
                "expected": hashlib.sha256(b"abc").hexdigest(),
                "size": 3,
            }
        ]
        mp_missing = self._write_manifest_list(entries_with_missing, "mv-missing.json")
        rc_missing, _ = self._run_cli("--verify-sha256", str(mp_missing))
        self.assertEqual(rc_missing, 0)  # file present now
        extra.unlink()
        rc_missing2, _ = self._run_cli("--verify-sha256", str(mp_missing))
        self.assertNotEqual(rc_missing2, 0)

        # 4. Empty manifest must NOT pass vacuously.
        mp_empty = self._write_manifest_list([], "mv-empty.json")
        rc_empty, _ = self._run_cli("--verify-sha256", str(mp_empty))
        self.assertNotEqual(rc_empty, 0)

        # 5. Manifest without sha256 digest on one entry must fail closed (with all 5 still listed).
        nosha_entries = [
            e if e["path"] != rel else {"path": rel, "size": len(clean_bytes)} for e in entries
        ]
        mp_nosha = self._write_manifest_list(nosha_entries, "mv-nosha.json")
        self.assertFalse(census.verify_sha256_manifest(self.root, mp_nosha)["ok"])
        rc_nosha, _ = self._run_cli("--verify-sha256", str(mp_nosha))
        self.assertNotEqual(rc_nosha, 0)

    def test_tokenizer_extract_valid(self) -> None:
        info = self._populate_valid_five()
        dest = self.root.parent / "extracted" / "tokenizer.json"
        rc, out = self._run_cli("--extract-tokenizer", str(dest))
        self.assertEqual(rc, 0)
        self.assertTrue(dest.is_file())
        raw = dest.read_bytes()
        self.assertEqual(raw, info["tokenizer_bytes"])
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(parsed["model"]["type"], "BPE")
        report = json.loads(out.read_text(encoding="utf-8"))
        tok_ext = report["tokenizer_extraction"]
        self.assertTrue(tok_ext["ok"])
        self.assertEqual(tok_ext["sha256"], hashlib.sha256(info["tokenizer_bytes"]).hexdigest())
        self.assertEqual(tok_ext["bytes"], len(info["tokenizer_bytes"]))

    def test_tokenizer_extract_invalid_json_utf8_and_missing(self) -> None:
        self._populate_valid_five()
        te_path = self.root / census.TEXT_ENCODER_REL
        # 1. Valid UTF-8 but invalid JSON -> fail on JSON, no output file, no leftover temp files.
        tok_bad = b'{"version": "1.0", "model": '
        write_clean_st(te_path, [("tokenizer_json", "U8", [len(tok_bad)], tok_bad)])
        dest = self.root.parent / "out-invalid.json"
        rc, _, err = self._run_cli_stderr("--extract-tokenizer", str(dest))
        self.assertNotEqual(rc, 0)
        self.assertIn("tokenizer_json", err)
        self.assertIn("invalid JSON in tokenizer_json payload", err)
        self.assertFalse(dest.exists())
        leftovers = [p for p in self.root.parent.iterdir() if p.name.startswith(dest.name + ".tmp.")]
        self.assertEqual(leftovers, [])

        # 2. Invalid UTF-8 -> fail on UTF-8, pre-existing destination untouched.
        tok_bad_utf8 = b'\xff\xfe{"a": 1}'
        write_clean_st(te_path, [("tokenizer_json", "U8", [len(tok_bad_utf8)], tok_bad_utf8)])
        sentinel_dest = self.root.parent / "sentinel-tok.json"
        sentinel_dest.write_bytes(b"keep-me")
        rc_utf8, _, err_utf8 = self._run_cli_stderr("--extract-tokenizer", str(sentinel_dest))
        self.assertNotEqual(rc_utf8, 0)
        self.assertIn("tokenizer_json", err_utf8)
        self.assertIn("not valid UTF-8", err_utf8)
        self.assertEqual(sentinel_dest.read_bytes(), b"keep-me")

        # 3. tokenizer_json tensor missing -> fail on missing tokenizer tensor.
        write_clean_st(
            te_path, [("gemma3_12b.transformer.norm.weight", "F32", [2], b"\x00" * 8)]
        )
        rc_missing, _, err_missing = self._run_cli_stderr(
            "--extract-tokenizer", str(self.root.parent / "nope.json")
        )
        self.assertNotEqual(rc_missing, 0)
        self.assertIn("tokenizer_json tensor not found", err_missing)

    def test_manifest_requires_unique_five_coverage_and_safe_paths(self) -> None:
        self._populate_valid_five()
        entries = self._valid_manifest_entries()

        # 1-file manifest missing four canonical components is rejected.
        mp_one = self._write_manifest_list(entries[:1], "mv-one.json")
        with self.assertRaises(census.CensusError) as ctx_one:
            census.verify_sha256_manifest(self.root, mp_one)
        self.assertIn("canonical MODEL_FILES", str(ctx_one.exception))
        rc_one, _, _ = self._run_cli_stderr("--verify-sha256", str(mp_one))
        self.assertNotEqual(rc_one, 0)

        # Duplicate canonical entry is rejected (unique coverage, not just set coverage).
        mp_dup = self._write_manifest_list(entries + [entries[0]], "mv-dup.json")
        with self.assertRaises(census.CensusError) as ctx_dup:
            census.verify_sha256_manifest(self.root, mp_dup)
        self.assertIn("duplicate manifest path", str(ctx_dup.exception))

        # Absolute manifest paths and '..' traversal are rejected outright.
        abs_entries = [dict(e) for e in entries]
        abs_entries[0]["path"] = str(self.root / abs_entries[0]["path"])
        mp_abs = self._write_manifest_list(abs_entries, "mv-abs.json")
        with self.assertRaises(census.CensusError) as ctx_abs:
            census.verify_sha256_manifest(self.root, mp_abs)
        self.assertIn("absolute paths", str(ctx_abs.exception))

        dotdot_entries = [dict(e) for e in entries] + [
            {"path": "../outside.bin", "expected": "0" * 64}
        ]
        mp_dotdot = self._write_manifest_list(dotdot_entries, "mv-dotdot.json")
        with self.assertRaises(census.CensusError):
            census.verify_sha256_manifest(self.root, mp_dotdot)

        # No fallback to manifest_path.parent: a file next to manifest but not model_dir is missing.
        manifest_dir = self.root.parent
        (manifest_dir / "parent-only.bin").write_bytes(b"abc")
        parent_entry = {
            "path": "parent-only.bin",
            "expected": hashlib.sha256(b"abc").hexdigest(),
            "size": 3,
        }
        mp_parent = self._write_manifest_list(
            entries + [parent_entry], "mv-parent-only.json"
        )
        res_parent = census.verify_sha256_manifest(self.root, mp_parent)
        self.assertFalse(res_parent["ok"])
        parent_row = next(r for r in res_parent["files"] if r["path"] == "parent-only.bin")
        self.assertFalse(parent_row["found"])

        # Symlink escaping model_dir is rejected even when its sha256 matches the target bytes.
        outside_dir = Path(self._tmp.name) / "outside"
        outside_dir.mkdir(parents=True, exist_ok=True)
        secret = outside_dir / "secret.bin"
        secret.write_bytes(b"outside-secret")
        link = self.root / "escape-link.bin"
        link.symlink_to(secret)
        esc_entry = {
            "path": "escape-link.bin",
            "expected": hashlib.sha256(b"outside-secret").hexdigest(),
            "size": len(b"outside-secret"),
        }
        mp_esc = self._write_manifest_list(entries + [esc_entry], "mv-symlink.json")
        with self.assertRaises(census.CensusError) as ctx_esc:
            census.verify_sha256_manifest(self.root, mp_esc)
        self.assertIn("symlink escape", str(ctx_esc.exception))
        rc_esc, _, _ = self._run_cli_stderr("--verify-sha256", str(mp_esc))
        self.assertNotEqual(rc_esc, 0)

    def test_manifest_expected_digest_strictness(self) -> None:
        self._populate_valid_five()
        base_entries = self._valid_manifest_entries()

        # 'actual' holds the TRUE sha256, yet an actual-only entry must never pass.
        actual_only = [
            {
                "path": e["path"],
                "size": e["size"],
                "actual": e["expected"],
                "direct_actual": e["expected"],
                "ordinary_actual": e["expected"],
            }
            for e in base_entries
        ]
        mp_act = self._write_manifest_list(actual_only, "mv-actual-only.json")
        res_act = census.verify_sha256_manifest(self.root, mp_act)
        self.assertFalse(res_act["ok"])
        self.assertEqual(res_act["passed_files"], 0)
        rc_act, _, _ = self._run_cli_stderr("--verify-sha256", str(mp_act))
        self.assertNotEqual(rc_act, 0)

        # A valid 'expected' wins and wrong 'actual' keys are ignored.
        mixed = [dict(e, actual="0" * 64, direct_actual="f" * 64) for e in base_entries]
        mp_mix = self._write_manifest_list(mixed, "mv-mixed.json")
        self.assertTrue(census.verify_sha256_manifest(self.root, mp_mix)["ok"])

        # Malformed 'expected' fails closed immediately and never falls back to 'actual'.
        for idx, bad in enumerate(("g" * 64, "abcd", None, 123)):
            with self.subTest(bad=bad):
                rows = [dict(e) for e in base_entries]
                rows[1]["expected"] = bad
                rows[1]["actual"] = base_entries[1]["expected"]
                mp_bad = self._write_manifest_list(rows, f"mv-bad-exp-{idx}.json")
                with self.assertRaises(census.CensusError) as ctx:
                    census.verify_sha256_manifest(self.root, mp_bad)
                self.assertIn("expected", str(ctx.exception))
                rc_bad, _, err_bad = self._run_cli_stderr("--verify-sha256", str(mp_bad))
                self.assertNotEqual(rc_bad, 0)
                self.assertIn("expected", err_bad)

    def test_payload_gaps_trailing_bytes_and_exact_spec_keys(self) -> None:
        gap_mid = {
            "a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
            "b": {"dtype": "U8", "shape": [4], "data_offsets": [8, 12]},
        }
        p_gap = self.root / "gap_mid.safetensors"
        write_raw_st(p_gap, gap_mid, b"\x00" * 12)
        with self.assertRaises(census.CensusError) as ctx_gap:
            census.read_safetensors_header(p_gap)
        self.assertIn("gap", str(ctx_gap.exception))

        p_lead = self.root / "gap_lead.safetensors"
        write_raw_st(p_lead, {"a": {"dtype": "U8", "shape": [4], "data_offsets": [2, 6]}}, b"\x00" * 6)
        with self.assertRaises(census.CensusError):
            census.read_safetensors_header(p_lead)

        p_trail = self.root / "trailing_byte.safetensors"
        write_raw_st(
            p_trail, {"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}, b"\x00" * 5
        )
        with self.assertRaises(census.CensusError) as ctx_trail:
            census.read_safetensors_header(p_trail)
        self.assertIn("trailing", str(ctx_trail.exception))

        # Extra or missing tensor entry keys are rejected.
        p_extra = self.root / "extra_key.safetensors"
        write_raw_st(
            p_extra,
            {"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4], "extra": "x"}},
            b"\x00" * 4,
        )
        with self.assertRaises(census.CensusError) as ctx_extra:
            census.read_safetensors_header(p_extra)
        self.assertIn("exact keys", str(ctx_extra.exception))

        p_missing = self.root / "missing_key.safetensors"
        write_raw_st(p_missing, {"a": {"dtype": "U8", "data_offsets": [0, 4]}}, b"\x00" * 4)
        with self.assertRaises(census.CensusError):
            census.read_safetensors_header(p_missing)

    def test_non_string_metadata_rejected(self) -> None:
        for i, bad_meta in enumerate((
            {"format": 3},
            {"format": None},
            {"format": True},
            ["format"],
            None,
        )):
            with self.subTest(meta=bad_meta):
                p = self.root / f"bad_meta_{i}.safetensors"
                spec = {
                    "__metadata__": bad_meta,
                    "a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
                }
                write_raw_st(p, spec, b"\x00" * 2)
                with self.assertRaises(census.CensusError) as ctx:
                    census.read_safetensors_header(p)
                self.assertIn("__metadata__", str(ctx.exception))

    def test_tokenizer_key_dtype_shape_and_json_root_strictness(self) -> None:
        self._populate_valid_five()
        te_path = self.root / census.TEXT_ENCODER_REL
        valid_raw = u8_tensor_json({"model": {"type": "BPE"}})

        # 'not_tokenizer_json' must be neither categorized nor extracted as tokenizer_json.
        write_clean_st(
            te_path, [("not_tokenizer_json", "U8", [len(valid_raw)], valid_raw)]
        )
        rc_census, out_census = self._run_cli()
        self.assertEqual(rc_census, 0)
        rep = json.loads(out_census.read_text(encoding="utf-8"))
        self.assertFalse(rep["files"]["text_encoder"]["tokenizer_json"]["present"])

        dest = self.root.parent / "tok-not-real.json"
        rc_not_tok, _, err_not_tok = self._run_cli_stderr("--extract-tokenizer", str(dest))
        self.assertNotEqual(rc_not_tok, 0)
        self.assertIn("tokenizer_json tensor not found", err_not_tok)
        self.assertFalse(dest.exists())

        # Dotted '.tokenizer_json' suffix IS accepted by both categorizer and extractor.
        write_clean_st(
            te_path, [("model.tokenizer_json", "U8", [len(valid_raw)], valid_raw)]
        )
        dest_dotted = self.root.parent / "tok-dotted.json"
        rc_dotted, _ = self._run_cli("--extract-tokenizer", str(dest_dotted))
        self.assertEqual(rc_dotted, 0)
        self.assertEqual(dest_dotted.read_bytes(), valid_raw)

        # I8 dtype is rejected (only U8 is allowed).
        write_clean_st(te_path, [("tokenizer_json", "I8", [len(valid_raw)], valid_raw)])
        rc_i8, _, err_i8 = self._run_cli_stderr(
            "--extract-tokenizer", str(self.root.parent / "tok-i8.json")
        )
        self.assertNotEqual(rc_i8, 0)
        self.assertIn("expected U8", err_i8)

        # Multi-dimensional U8 shape is rejected (must be a 1D vector).
        write_clean_st(te_path, [("tokenizer_json", "U8", [1, len(valid_raw)], valid_raw)])
        rc_2d, _, err_2d = self._run_cli_stderr(
            "--extract-tokenizer", str(self.root.parent / "tok-2d.json")
        )
        self.assertNotEqual(rc_2d, 0)
        self.assertIn("1D", err_2d)

        # Valid JSON that is not an object (null or array) is rejected.
        for tag, raw in (("null", b"null"), ("array", b"[1, 2]")):
            with self.subTest(root=tag):
                write_clean_st(te_path, [("tokenizer_json", "U8", [len(raw)], raw)])
                bad_dest = self.root.parent / f"tok-{tag}.json"
                rc_root, _, err_root = self._run_cli_stderr(
                    "--extract-tokenizer", str(bad_dest)
                )
                self.assertNotEqual(rc_root, 0)
                self.assertIn("JSON object", err_root)
                self.assertFalse(bad_dest.exists())

    def test_canonical_input_output_aliases_rejected(self) -> None:
        self._populate_valid_five()
        te_path = self.root / census.TEXT_ENCODER_REL
        before = te_path.read_bytes()

        # --out aliasing an input model file is rejected and leaves the model file untouched.
        rc_out, _, err_out = self._run_cli_stderr("--out", str(te_path))
        self.assertNotEqual(rc_out, 0)
        self.assertIn("alias", err_out)
        self.assertEqual(te_path.read_bytes(), before)

        # --extract-tokenizer aliasing an input model file (via symlink path too) is rejected.
        sym_alias = self.root.parent / "te-alias-link.safetensors"
        sym_alias.symlink_to(te_path)
        rc_tok, _, err_tok = self._run_cli_stderr("--extract-tokenizer", str(sym_alias))
        self.assertNotEqual(rc_tok, 0)
        self.assertIn("alias", err_tok)
        self.assertEqual(te_path.read_bytes(), before)

        # --out and --extract-tokenizer naming the same canonical destination are rejected.
        shared = self.root.parent / "shared-out.json"
        rc_same, _, err_same = self._run_cli_stderr(
            "--extract-tokenizer", str(shared), "--out", str(shared)
        )
        self.assertNotEqual(rc_same, 0)
        self.assertIn("alias", err_same)
        self.assertFalse(shared.exists())


if __name__ == "__main__":
    unittest.main()
