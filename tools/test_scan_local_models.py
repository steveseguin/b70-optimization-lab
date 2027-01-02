#!/usr/bin/env python3
"""Unit tests for the read-only zero-duplication local GGUF model cache scanner."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

SCANNER_DIR = Path(__file__).resolve().parent
if str(SCANNER_DIR) not in sys.path:
    sys.path.insert(0, str(SCANNER_DIR))

import scan_local_models as slm  # noqa: E402

SCANNER_SCRIPT = SCANNER_DIR / "scan_local_models.py"


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def build_fake_gguf(
    *,
    version: int = 3,
    tensor_count: int = 4,
    architecture: str | None = "llama",
    name: str | None = "Demo Model",
    file_type: int | None = None,
    extra_kvs: list[tuple[str, int, bytes]] | None = None,
    payload: bytes = b"\x00" * 64,
) -> bytes:
    """Create a minimal syntactically valid GGUF v2/v3 byte sequence."""
    kvs: list[bytes] = []
    if extra_kvs:
        for key, vtype, encoded_val in extra_kvs:
            kvs.append(_pack_gguf_str(key) + struct.pack("<I", vtype) + encoded_val)
    if architecture is not None:
        kvs.append(_pack_gguf_str("general.architecture") + struct.pack("<I", 8) + _pack_gguf_str(architecture))
    if name is not None:
        kvs.append(_pack_gguf_str("general.name") + struct.pack("<I", 8) + _pack_gguf_str(name))
    if file_type is not None:
        kvs.append(_pack_gguf_str("general.file_type") + struct.pack("<I", 4) + struct.pack("<I", file_type))

    header = struct.pack("<4sIQQ", b"GGUF", version, tensor_count, len(kvs))
    return header + b"".join(kvs) + payload


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_ollama_blob(ollama_root: Path, data: bytes) -> tuple[str, Path]:
    digest = sha256_hex(data)
    blobs = ollama_root / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    blob_path = blobs / f"sha256-{digest}"
    blob_path.write_bytes(data)
    return f"sha256:{digest}", blob_path


def write_ollama_manifest(ollama_root: Path, rel_manifest: str, layers: list[dict]) -> Path:
    manifest_path = ollama_root / "manifests" / rel_manifest
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"schemaVersion": 2, "layers": layers}), encoding="utf-8")
    return manifest_path


def snapshot_tree(root: Path) -> dict[str, tuple]:
    """Capture complete read-only snapshot of every entry inside ``root``."""
    snap: dict[str, tuple] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        base = Path(dirpath)
        for name in dirnames + filenames:
            p = base / name
            rel = p.relative_to(root).as_posix()
            st = os.lstat(p)
            if p.is_symlink():
                snap[rel] = ("symlink", os.readlink(p), st.st_mode, st.st_mtime_ns)
            elif p.is_dir():
                snap[rel] = ("dir", st.st_mode, st.st_mtime_ns)
            elif p.is_file():
                snap[rel] = ("file", st.st_size, sha256_hex(p.read_bytes()), st.st_mode, st.st_mtime_ns)
            else:
                snap[rel] = ("other", st.st_mode, st.st_mtime_ns)
    return snap


class TestZeroDupModelScanner(unittest.TestCase):
    def test_ollama_valid_model_projector_adapter_and_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ollama = tmp_path / "ollama"

            model_bytes = build_fake_gguf(architecture="qwen2", name="Qwen2 Demo", file_type=15, payload=b"M" * 128)
            proj_bytes = build_fake_gguf(architecture="clip", name="Vision Proj", payload=b"P" * 64)
            adapter_bytes = build_fake_gguf(architecture="qwen2", name="Style LoRA", payload=b"A" * 48)

            m_digest, _ = write_ollama_blob(ollama, model_bytes)
            p_digest, _ = write_ollama_blob(ollama, proj_bytes)
            a_digest, _ = write_ollama_blob(ollama, adapter_bytes)

            write_ollama_manifest(
                ollama,
                "registry.ollama.ai/library/qwen2-vl/7b",
                [
                    {"mediaType": "application/vnd.ollama.image.model", "digest": m_digest, "size": len(model_bytes)},
                    {"mediaType": "application/vnd.ollama.image.projector", "digest": p_digest, "size": len(proj_bytes)},
                    {"mediaType": "application/vnd.ollama.image.adapter", "digest": a_digest, "size": len(adapter_bytes)},
                    {"mediaType": "application/vnd.ollama.image.template", "digest": "sha256:" + "0" * 64, "size": 10},
                ],
            )

            # Second tag referencing the exact same physical model blob (no double counting).
            write_ollama_manifest(
                ollama,
                "registry.ollama.ai/library/qwen2-vl/latest",
                [{"mediaType": "application/vnd.ollama.image.model", "digest": m_digest, "size": len(model_bytes)}],
            )

            # Missing model blob
            write_ollama_manifest(
                ollama,
                "registry.ollama.ai/library/missing/latest",
                [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:" + "f" * 64, "size": 123}],
            )

            # Invalid manifest JSON
            bad_json = ollama / "manifests/registry.ollama.ai/library/broken/latest"
            bad_json.parent.mkdir(parents=True, exist_ok=True)
            bad_json.write_text("{not valid json", encoding="utf-8")

            # Invalid manifest schema
            bad_schema = ollama / "manifests/registry.ollama.ai/library/noschema/latest"
            bad_schema.parent.mkdir(parents=True, exist_ok=True)
            bad_schema.write_text(json.dumps({"hello": "world"}), encoding="utf-8")

            # Digest path traversal attempt
            write_ollama_manifest(
                ollama,
                "registry.ollama.ai/library/traversal/latest",
                [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:../../etc/passwd", "size": 10}],
            )

            # Truncated blob vs declared size
            trunc_bytes = build_fake_gguf(architecture="llama", name="Truncated", payload=b"T" * 16)
            t_digest, _ = write_ollama_blob(ollama, trunc_bytes)
            write_ollama_manifest(
                ollama,
                "registry.ollama.ai/library/trunc/latest",
                [{"mediaType": "application/vnd.ollama.image.model", "digest": t_digest, "size": len(trunc_bytes) + 100}],
            )

            # Size mismatch (actual > declared)
            write_ollama_manifest(
                ollama,
                "registry.ollama.ai/library/oversized/latest",
                [{"mediaType": "application/vnd.ollama.image.model", "digest": t_digest, "size": len(trunc_bytes) - 1}],
            )

            # Valid model with missing projector blob -> model kept, warning + rejection emitted
            write_ollama_manifest(
                ollama,
                "registry.ollama.ai/library/badproj/latest",
                [
                    {"mediaType": "application/vnd.ollama.image.model", "digest": t_digest, "size": len(trunc_bytes)},
                    {"mediaType": "application/vnd.ollama.image.projector", "digest": "sha256:" + "e" * 64, "size": 64},
                ],
            )

            # Escaping symlink blob outside Ollama root
            outside = tmp_path / "outside.gguf"
            outside_bytes = build_fake_gguf(name="Outside Secret", payload=b"S" * 32)
            outside.write_bytes(outside_bytes)
            escape_hex = sha256_hex(outside_bytes)
            (ollama / "blobs" / f"sha256-{escape_hex}").symlink_to(outside)
            write_ollama_manifest(
                ollama,
                "registry.ollama.ai/library/escape/latest",
                [{"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{escape_hex}", "size": len(outside_bytes)}],
            )

            report = slm.scan_local_models(roots=[("ollama", ollama)], ref_dir=tmp_path / "refs")
            self.assertTrue(report["read_only"])
            self.assertFalse(report["modified_files"])
            self.assertEqual(len(report["models"]), 3)

            by_name = {m["display_name"]: m for m in report["models"]}
            qwen = by_name["qwen2-vl:7b"]
            self.assertEqual(qwen["architecture"], "qwen2")
            self.assertEqual(qwen["general_name"], "Qwen2 Demo")
            self.assertEqual(qwen["file_type"], 15)
            self.assertEqual(qwen["gguf_version"], 3)
            self.assertEqual(qwen["size_bytes"], len(model_bytes))
            self.assertEqual({c["role"] for c in qwen["companions"]}, {"projector", "adapter"})
            self.assertTrue(all(c["digest_verified"] for c in qwen["companions"]))

            # qwen2-vl:latest shares the exact same physical inode as qwen2-vl:7b -> 0 reclaimable!
            qwen_latest = by_name["qwen2-vl:latest"]
            self.assertTrue(qwen_latest["is_duplicate"])
            self.assertTrue(qwen_latest["already_linked_to_canonical"])
            self.assertEqual(qwen_latest["reclaimable_bytes_if_linked"], 0)
            self.assertEqual(report["summary"]["total_reclaimable_bytes_if_linked"], 0)
            self.assertEqual(
                report["summary"]["total_physical_unique_bytes"],
                len(model_bytes) + len(proj_bytes) + len(adapter_bytes) + len(trunc_bytes),
            )

            self.assertTrue(by_name["badproj:latest"]["companion_warnings"])

            reasons = {r["reason_code"] for r in report["rejected"]}
            self.assertTrue(
                {
                    "MISSING_BLOB",
                    "INVALID_MANIFEST_JSON",
                    "INVALID_MANIFEST_SCHEMA",
                    "INVALID_DIGEST",
                    "TRUNCATED_GGUF",
                    "SIZE_MISMATCH",
                    "SYMLINK_ESCAPE",
                }.issubset(reasons),
                f"Missing expected reason codes, got {reasons}",
            )

    def test_lmstudio_single_mmproj_and_split_grouping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lms = tmp_path / "lmstudio"

            # Single GGUF v2 + companion mmproj
            single_dir = lms / "org" / "single-vl"
            single_dir.mkdir(parents=True)
            single_bytes = build_fake_gguf(version=2, architecture="gemma3", name="Gemma3 VL", payload=b"G" * 100)
            mmproj_bytes = build_fake_gguf(version=3, architecture="clip", name="mmproj-gemma3", payload=b"V" * 80)
            (single_dir / "gemma3-vl-q4.gguf").write_bytes(single_bytes)
            (single_dir / "mmproj-model-f16.gguf").write_bytes(mmproj_bytes)

            # 2-part split GGUF
            split_dir = lms / "org" / "big-split"
            split_dir.mkdir(parents=True)
            part1 = build_fake_gguf(architecture="qwen3", name="Big Split", payload=b"1" * 120)
            part2 = build_fake_gguf(architecture="qwen3", name="Big Split", payload=b"2" * 140)
            (split_dir / "big-model-00001-of-00002.gguf").write_bytes(part1)
            (split_dir / "big-model-00002-of-00002.gguf").write_bytes(part2)

            # Incomplete split GGUF (missing shard 2)
            inc_dir = lms / "org" / "incomplete"
            inc_dir.mkdir(parents=True)
            (inc_dir / "half-00001-of-00002.gguf").write_bytes(part1)

            # Invalid split shard index
            bad_idx_dir = lms / "org" / "badidx"
            bad_idx_dir.mkdir(parents=True)
            (bad_idx_dir / "bad-00000-of-00002.gguf").write_bytes(part1)

            # Orphan mmproj alone in directory
            orphan_dir = lms / "org" / "orphan"
            orphan_dir.mkdir(parents=True)
            (orphan_dir / "mmproj-alone.gguf").write_bytes(mmproj_bytes)

            # Non-gguf file should be ignored cleanly
            (single_dir / "README.md").write_text("hello", encoding="utf-8")

            report = slm.scan_local_models(roots=[("lmstudio", lms)], ref_dir=tmp_path / "refs")
            self.assertEqual(len(report["models"]), 2)
            by_name = {m["display_name"]: m for m in report["models"]}

            single = by_name["Gemma3 VL"]
            self.assertEqual(single["gguf_version"], 2)
            self.assertFalse(single["is_split"])
            self.assertEqual(single["size_bytes"], len(single_bytes))
            self.assertEqual(single["companion_size_bytes"], len(mmproj_bytes))
            self.assertEqual(single["companions"][0]["role"], "mmproj")

            split = by_name["Big Split"]
            self.assertTrue(split["is_split"])
            self.assertEqual(split["shard_count"], 2)
            self.assertEqual(split["size_bytes"], len(part1) + len(part2))
            self.assertEqual([s["part"] for s in split["shards"]], [1, 2])
            self.assertTrue(split["entry_path"].endswith("big-model-00001-of-00002.gguf"))

            self.assertEqual(len(report["unattached_companions"]), 1)
            reasons = {r["reason_code"] for r in report["rejected"]}
            self.assertIn("INCOMPLETE_SPLIT_SHARDS", reasons)
            self.assertIn("INVALID_SPLIT_SHARD_INDEX", reasons)

            # Read-only reference plan for split model includes both shard entries.
            split_plan = next(p for p in report["reference_plan"] if p["model_id"] == split["id"])
            self.assertEqual(len(split_plan["shards"]), 2)
            self.assertEqual(split_plan["action"], "read_only_plan")
            self.assertFalse((tmp_path / "refs").exists())

    def test_hf_snapshot_symlink_and_symlink_escape_attacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            hf = tmp_path / "hf_hub"

            # Valid HF snapshot symlink pointing to ../../blobs/<sha256> inside cache root
            repo = hf / "models--acme--tiny-gguf"
            blobs = repo / "blobs"
            snap = repo / "snapshots" / "deadbeef"
            blobs.mkdir(parents=True)
            snap.mkdir(parents=True)
            valid_bytes = build_fake_gguf(architecture="mistral", name="Tiny HF", payload=b"H" * 96)
            blob_file = blobs / sha256_hex(valid_bytes)
            blob_file.write_bytes(valid_bytes)
            (snap / "tiny.gguf").symlink_to(Path("..") / ".." / "blobs" / blob_file.name)
            (snap / "config.json").write_text("{}", encoding="utf-8")

            # Attack 1: symlink pointing to a real valid GGUF OUTSIDE cache root
            outside = tmp_path / "secret_outside.gguf"
            outside.write_bytes(build_fake_gguf(name="Secret Outside", payload=b"X" * 64))
            evil_snap = hf / "models--evil--escape" / "snapshots" / "main"
            evil_snap.mkdir(parents=True)
            (evil_snap / "escape_abs.gguf").symlink_to(outside)
            (evil_snap / "escape_rel.gguf").symlink_to(Path("..") / ".." / ".." / ".." / "secret_outside.gguf")

            # Attack 2: dangling symlink escaping outside cache root (must be SYMLINK_ESCAPE, not BROKEN_SYMLINK)
            (evil_snap / "escape_dangling.gguf").symlink_to(Path("..") / ".." / ".." / ".." / "nonexistent.gguf")

            # Attack 3: escaping directory symlink inside snapshots
            outside_dir = tmp_path / "outside_dir"
            outside_dir.mkdir()
            (outside_dir / "sneaky.gguf").write_bytes(build_fake_gguf(name="Sneaky", payload=b"Z" * 32))
            (evil_snap / "sneaky_dir").symlink_to(outside_dir)

            # Broken symlink staying inside root
            (snap / "missing_internal.gguf").symlink_to(Path("..") / ".." / "blobs" / "does_not_exist")

            # Symlink loop staying inside root
            loop_a = snap / "loop_a.gguf"
            loop_b = snap / "loop_b.gguf"
            loop_a.symlink_to("loop_b.gguf")
            loop_b.symlink_to("loop_a.gguf")

            report = slm.scan_local_models(roots=[("huggingface", hf)], ref_dir=tmp_path / "refs")
            self.assertEqual(len(report["models"]), 1)
            self.assertEqual(report["models"][0]["display_name"], "Tiny HF")
            self.assertEqual(report["models"][0]["source"], "huggingface")
            self.assertIn("acme/tiny-gguf@deadbeef", report["models"][0]["source_ref"])

            by_name = {Path(r["path"]).name: r["reason_code"] for r in report["rejected"]}
            self.assertEqual(by_name.get("escape_abs.gguf"), "SYMLINK_ESCAPE")
            self.assertEqual(by_name.get("escape_rel.gguf"), "SYMLINK_ESCAPE")
            self.assertEqual(by_name.get("escape_dangling.gguf"), "SYMLINK_ESCAPE")
            self.assertEqual(by_name.get("sneaky_dir"), "SYMLINK_ESCAPE")
            self.assertEqual(by_name.get("missing_internal.gguf"), "BROKEN_SYMLINK")
            self.assertEqual(by_name.get("loop_a.gguf"), "SYMLINK_LOOP")
            self.assertEqual(by_name.get("loop_b.gguf"), "SYMLINK_LOOP")

    def test_cross_tool_duplicate_detection_and_hardlinked_zero_savings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ollama = tmp_path / "ollama"
            lms = tmp_path / "lmstudio"
            hf = tmp_path / "hf"

            shared_model = build_fake_gguf(architecture="llama", name="Shared 8B", payload=b"Q" * 1024)
            shared_mmproj = build_fake_gguf(architecture="clip", name="Shared MMProj", payload=b"C" * 512)

            # Separate physical copy in Ollama (+ projector)
            m_digest, ollama_blob = write_ollama_blob(ollama, shared_model)
            p_digest, _ = write_ollama_blob(ollama, shared_mmproj)
            write_ollama_manifest(
                ollama,
                "registry.ollama.ai/library/shared/8b",
                [
                    {"mediaType": "application/vnd.ollama.image.model", "digest": m_digest, "size": len(shared_model)},
                    {"mediaType": "application/vnd.ollama.image.projector", "digest": p_digest, "size": len(shared_mmproj)},
                ],
            )

            # Separate physical copy in LM Studio (+ identical mmproj)
            lms_dir = lms / "pub" / "shared"
            lms_dir.mkdir(parents=True)
            (lms_dir / "shared-8b.gguf").write_bytes(shared_model)
            (lms_dir / "mmproj-shared.gguf").write_bytes(shared_mmproj)

            # Third copy in HF: separate physical copy
            hf_repo = hf / "models--pub--shared-gguf"
            (hf_repo / "blobs").mkdir(parents=True)
            (hf_repo / "snapshots" / "rev1").mkdir(parents=True)
            hf_blob = hf_repo / "blobs" / sha256_hex(shared_model)
            hf_blob.write_bytes(shared_model)
            (hf_repo / "snapshots" / "rev1" / "shared-8b.gguf").symlink_to(
                Path("..") / ".." / "blobs" / hf_blob.name
            )

            # Fourth copy already hardlinked to Ollama blob (must NOT inflate reclaimable bytes!)
            hl_dir = lms / "pub" / "already-linked"
            hl_dir.mkdir(parents=True)
            os.link(ollama_blob, hl_dir / "shared-linked.gguf")

            for mode in ("auto", "full", "sampled"):
                report = slm.scan_local_models(
                    roots=[("ollama", ollama), ("lmstudio", lms), ("huggingface", hf)],
                    ref_dir=tmp_path / "refs",
                    hash_mode=mode,
                )
                summary = report["summary"]
                self.assertEqual(summary["total_model_entries"], 4)
                self.assertEqual(summary["unique_model_count"], 1)
                self.assertEqual(summary["duplicate_model_entries"], 3)

                # Exactly 2 extra physical model copies + 1 extra physical mmproj copy can be reclaimed.
                expected_reclaim = 2 * len(shared_model) + len(shared_mmproj)
                self.assertEqual(summary["total_reclaimable_bytes_if_linked"], expected_reclaim)
                self.assertEqual(report["total_reclaimable_gb_if_linked"], round(expected_reclaim / 1_000_000_000, 9))
                # Physical disk currently holds 3 separate model inodes + 2 separate mmproj inodes.
                expected_physical = 3 * len(shared_model) + 2 * len(shared_mmproj)
                self.assertEqual(summary["total_physical_unique_bytes"], expected_physical)
                self.assertEqual(summary["total_bytes_after_linking"], len(shared_model) + len(shared_mmproj))

                plan_types = {p["suggested_link_type"] for p in report["reference_plan"]}
                self.assertIn("hardlink", plan_types)
                self.assertIn("already_linked", plan_types)

    def test_truncated_bad_magic_suspicious_and_fifo_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lms = tmp_path / "lmstudio"
            lms.mkdir()

            # Valid GGUF with skipped array + ANSI escape chars in general.name
            ansi_name = "Clean\x1b[31mName\nLine2"
            good_bytes = build_fake_gguf(
                architecture="phi3",
                name=ansi_name,
                extra_kvs=[("tokenizer.ggml.scores", 9, struct.pack("<IQ", 6, 2) + struct.pack("<ff", 1.0, 2.0))],
                payload=b"K" * 32,
            )
            (lms / "good.gguf").write_bytes(good_bytes)

            # Empty / truncated / bad-magic / bad-version / suspicious headers
            (lms / "empty.gguf").write_bytes(b"")
            (lms / "short_magic.gguf").write_bytes(b"GG")
            (lms / "short_header.gguf").write_bytes(b"GGUF\x03\x00\x00\x00\x00\x00")
            (lms / "not_gguf.gguf").write_text('{"format": "not a gguf"}', encoding="utf-8")
            (lms / "v1_old.gguf").write_bytes(build_fake_gguf(version=1, architecture=None, name=None))
            (lms / "fake_kv_count.gguf").write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 1, 50))
            huge_str_hdr = (
                struct.pack("<4sIQQ", b"GGUF", 3, 0, 1)
                + struct.pack("<Q", 10**12)
                + b"\x00" * 32
            )
            (lms / "huge_str.gguf").write_bytes(huge_str_hdr)

            # Non-regular file (FIFO) must fail closed without blocking
            has_fifo = hasattr(os, "mkfifo")
            if has_fifo:
                os.mkfifo(lms / "pipe.gguf")

            report = slm.scan_local_models(roots=[("lmstudio", lms)], ref_dir=tmp_path / "refs")
            self.assertEqual(len(report["models"]), 1)
            self.assertEqual(report["models"][0]["architecture"], "phi3")
            self.assertNotIn("\x1b", report["models"][0]["display_name"])
            self.assertNotIn("\n", report["models"][0]["display_name"])

            by_name = {Path(r["path"]).name: r["reason_code"] for r in report["rejected"]}
            self.assertEqual(by_name["empty.gguf"], "TRUNCATED_GGUF")
            self.assertEqual(by_name["short_magic.gguf"], "TRUNCATED_GGUF")
            self.assertEqual(by_name["short_header.gguf"], "TRUNCATED_GGUF")
            self.assertEqual(by_name["not_gguf.gguf"], "INVALID_GGUF_MAGIC")
            self.assertEqual(by_name["v1_old.gguf"], "UNSUPPORTED_GGUF_VERSION")
            self.assertEqual(by_name["fake_kv_count.gguf"], "TRUNCATED_GGUF")
            self.assertEqual(by_name["huge_str.gguf"], "SUSPICIOUS_GGUF_HEADER")
            if has_fifo:
                self.assertEqual(by_name["pipe.gguf"], "NOT_REGULAR_FILE")

    def test_cli_json_human_schema_and_non_destructive_guarantee(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fixtures = tmp_path / "fixtures"
            ollama = fixtures / "ollama"
            lms = fixtures / "lmstudio"
            hf = fixtures / "hf"
            ref_dir = tmp_path / "do_not_create_refs"

            model_data = build_fake_gguf(architecture="qwen3", name="Qwen3 4B", payload=b"W" * 512)
            digest, _ = write_ollama_blob(ollama, model_data)
            write_ollama_manifest(
                ollama,
                "registry.ollama.ai/library/qwen3/4b",
                [{"mediaType": "application/vnd.ollama.image.model", "digest": digest, "size": len(model_data)}],
            )
            (lms / "pub").mkdir(parents=True)
            (lms / "pub" / "qwen3-4b.gguf").write_bytes(model_data)
            (lms / "pub" / "corrupt.gguf").write_bytes(b"NOPE_NOT_GGUF")

            hf_repo = hf / "models--org--qwen3"
            (hf_repo / "blobs").mkdir(parents=True)
            (hf_repo / "snapshots" / "main").mkdir(parents=True)
            blob = hf_repo / "blobs" / sha256_hex(model_data)
            blob.write_bytes(model_data)
            (hf_repo / "snapshots" / "main" / "qwen3-4b.gguf").symlink_to(Path("..") / ".." / "blobs" / blob.name)

            before = snapshot_tree(tmp_path)

            # JSON CLI mode with auto-detected --roots
            proc_json = subprocess.run(
                [
                    sys.executable,
                    str(SCANNER_SCRIPT),
                    "--roots",
                    str(ollama),
                    str(lms),
                    str(hf),
                    "--ref-dir",
                    str(ref_dir),
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            parsed = json.loads(proc_json.stdout)
            for key in slm.SCHEMA_DOC["required"]:
                self.assertIn(key, parsed)
            self.assertTrue(parsed["read_only"])
            self.assertFalse(parsed["modified_files"])
            self.assertEqual(parsed["summary"]["unique_model_count"], 1)
            self.assertEqual(parsed["summary"]["total_model_entries"], 3)
            self.assertEqual(parsed["summary"]["total_reclaimable_bytes_if_linked"], 2 * len(model_data))
            self.assertEqual(len(parsed["reference_plan"]), 3)
            self.assertTrue(all(p["ref_path"].startswith(str(ref_dir)) for p in parsed["reference_plan"]))

            # Human-readable CLI mode (zero jargon)
            proc_human = subprocess.run(
                [
                    sys.executable,
                    str(SCANNER_SCRIPT),
                    "--roots",
                    str(ollama),
                    str(lms),
                    str(hf),
                    "--ref-dir",
                    str(ref_dir),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            out = proc_human.stdout
            self.assertIn("Read-Only - nothing was changed", out)
            self.assertIn("Space you could save by linking duplicates:", out)
            self.assertIn("Ollama", out)
            self.assertIn("LM Studio", out)
            self.assertIn("Hugging Face", out)
            self.assertIn("INVALID_GGUF_MAGIC", out)
            self.assertNotIn("\x1b[", out)

            # Schema CLI mode
            proc_schema = subprocess.run(
                [sys.executable, str(SCANNER_SCRIPT), "--schema"],
                capture_output=True,
                text=True,
                check=True,
            )
            schema = json.loads(proc_schema.stdout)
            self.assertEqual(schema["schema_version"], slm.SCHEMA_VERSION)

            # Strictly non-destructive: zero files created, edited, linked, or deleted.
            self.assertFalse(ref_dir.exists())
            after = snapshot_tree(tmp_path)
            self.assertEqual(before, after)

    def test_escaping_ollama_manifests_symlink_and_windows_env_vars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outside_manifests = tmp_path / "outside_manifests"
            outside_manifests.mkdir()
            (outside_manifests / "fake").write_text("{}", encoding="utf-8")

            ollama = tmp_path / "ollama"
            ollama.mkdir()
            (ollama / "manifests").symlink_to(outside_manifests)

            report = slm.scan_local_models(roots=[("ollama", ollama)], ref_dir=tmp_path / "refs")
            self.assertEqual(report["models"], [])
            self.assertEqual(report["rejected"][0]["reason_code"], "SYMLINK_ESCAPE")

            # Verify %USERPROFILE%, OLLAMA_MODELS, and HF_HOME expansion works safely.
            old_env = {k: os.environ.get(k) for k in ("USERPROFILE", "OLLAMA_MODELS", "HF_HOME")}
            try:
                os.environ["USERPROFILE"] = str(tmp_path / "winhome")
                os.environ["OLLAMA_MODELS"] = str(tmp_path / "env_ollama")
                os.environ["HF_HOME"] = str(tmp_path / "env_hf")
                defaults = slm.default_cache_roots()
                paths = {(src, str(p)) for src, p in defaults}
                self.assertIn(("ollama", str(tmp_path / "env_ollama")), paths)
                self.assertIn(("ollama", str(tmp_path / "winhome" / ".ollama" / "models")), paths)
                self.assertIn(("lmstudio", str(tmp_path / "winhome" / ".lmstudio" / "models")), paths)
                self.assertIn(("huggingface", str(tmp_path / "env_hf" / "hub")), paths)
                self.assertIn(("huggingface", str(tmp_path / "winhome" / ".cache" / "huggingface" / "hub")), paths)
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
