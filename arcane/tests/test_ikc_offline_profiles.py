# SPDX-License-Identifier: Apache-2.0
"""Offline static profile tests for amd-rocm and nvidia-cuda (Track 1 Step 4)."""
from argparse import Namespace
import contextlib
import io
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.ikc import cli, lint_core, offline  # noqa: E402

FIXTURES = ROOT / "arcane/tests/ikc_profiles"
SPIRV_LE = b"\x03\x02\x23\x07"
SPIRV_BE = b"\x07\x23\x02\x03"
UNSUPPORTED_SPILL = {"value": None, "status": "unsupported"}


def mp_pack(obj):
    """Minimal MessagePack encoder for synthetic test payloads."""
    if isinstance(obj, dict):
        n = len(obj)
        head = bytes([0x80 | n]) if n < 16 else b"\xde" + struct.pack(">H", n)
        return head + b"".join(mp_pack(k) + mp_pack(v) for k, v in obj.items())
    if isinstance(obj, list):
        n = len(obj)
        head = bytes([0x90 | n]) if n < 16 else b"\xdc" + struct.pack(">H", n)
        return head + b"".join(mp_pack(v) for v in obj)
    if isinstance(obj, str):
        raw = obj.encode("utf-8")
        if len(raw) < 32:
            head = bytes([0xA0 | len(raw)])
        elif len(raw) < 256:
            head = b"\xd9" + bytes([len(raw)])
        else:
            head = b"\xda" + struct.pack(">H", len(raw))
        return head + raw
    if isinstance(obj, bool):
        return b"\xc3" if obj else b"\xc2"
    if isinstance(obj, int) and 0 <= obj < 128:
        return bytes([obj])
    if isinstance(obj, int) and -32 <= obj < 0:
        return bytes([obj & 0xFF])
    if isinstance(obj, int) and 0 <= obj <= 0xFF:
        return b"\xcc" + struct.pack(">B", obj)
    if isinstance(obj, int) and 0 <= obj <= 0xFFFF:
        return b"\xcd" + struct.pack(">H", obj)
    if isinstance(obj, int) and -0x8000 <= obj < 0:
        return b"\xd1" + struct.pack(">h", obj)
    if isinstance(obj, float):
        return b"\xcb" + struct.pack(">d", obj)
    raise ValueError(obj)


def elf_note(owner, ntype, desc):
    name = owner + b"\x00"
    name_pad = name + b"\x00" * ((-len(name)) % 4)
    desc_pad = desc + b"\x00" * ((-len(desc)) % 4)
    return struct.pack("<III", len(name), len(desc), ntype) + name_pad + desc_pad


def make_elf64(sections, e_machine=224):
    """Build a tiny ELF64 image with a NULL section, .shstrtab, and given sections."""
    all_secs = [(".shstrtab", 3, None)] + list(sections)
    shstr = b"\x00"
    name_off = {}
    for name, _, _ in all_secs[1:]:
        name_off[name] = len(shstr)
        shstr += name.encode() + b"\x00"
    name_off[".shstrtab"] = len(shstr)
    shstr += b".shstrtab\x00"
    all_secs[0] = (".shstrtab", 3, shstr)

    pos = 64
    body = bytearray(b"\x00" * 64)
    shdrs = [bytes(64)]
    for name, stype, data in all_secs:
        align = 8 if stype == 7 else 1
        pad = (-pos) % align
        body.extend(b"\x00" * pad)
        pos += pad
        body.extend(data)
        shdrs.append(struct.pack("<IIQQQQIIQQ", name_off[name], stype, 0, 0, pos, len(data),
                                 0, 0, align, 0))
        pos += len(data)
    shoff = (pos + 7) & ~7
    body.extend(b"\x00" * (shoff - pos))
    for sh in shdrs:
        body.extend(sh)
    e_ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + b"\x00" * 8
    body[:64] = struct.pack("<16sHHIQQQIHHHHHH", e_ident, 2, e_machine, 1, 0, 0, shoff, 0,
                            64, 56, 0, 64, len(shdrs), 1)
    return bytes(body)


def run_py(py_args, cwd=ROOT):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH="")
    return subprocess.run(py_args, cwd=cwd, env=env, capture_output=True, text=True, timeout=60)


class ProfileManifestTests(unittest.TestCase):
    def test_manifest_contracts_and_discovery(self):
        available = cli.profiles()
        for name in ("amd-rocm", "nvidia-cuda", "intel-xe"):
            self.assertIn(name, available)
        for name in ("amd-rocm", "nvidia-cuda"):
            data = available[name]
            self.assertEqual(data["schema"], "ikc.profile.v1")
            self.assertEqual(data["profile_id"], name)
            self.assertEqual(data["status"], "offline-static-only")
            self.assertIs(data["register_gates"], False)
            self.assertNotIn("default", data)
            self.assertEqual(data["backend_caps"], {"spill_bytes": True})
            self.assertEqual(json.loads((ROOT / "tools/ikc/profiles" / name / "profile.json").read_text()), data)


class AmdOfflineProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = cli.profile("amd-rocm")
        cls.clean = (FIXTURES / "amd_clean.hsaco").read_bytes()
        cls.spill = (FIXTURES / "amd_spill.hsaco").read_bytes()

    def assert_unsupported(self, code, row):
        self.assertEqual(code, 5)
        self.assertEqual(row["status"], "unsupported")
        self.assertEqual(row["spill_bytes"], UNSUPPORTED_SPILL)

    def test_clean_fixture_pass(self):
        code, row = self.mod.probe(self.clean)
        self.assertEqual((code, row["status"]), (0, "pass"))
        self.assertEqual(row["spill_bytes"], {"value": 0, "status": "pass"})
        self.assertEqual(row["kernel_count"], 2)

    def test_spill_fixture_fails_even_with_exit_code_zero(self):
        # Register spill counts are not bytes: byte value stays None while status fails.
        for exit_code in (None, 0):
            code, row = self.mod.probe(self.spill, exit_code)
            self.assertEqual((code, row["status"]), (1, "fail"))
            self.assertIsNone(row["spill_bytes"]["value"])
            self.assertEqual(row["spill_bytes"]["status"], "fail")
            self.assertGreater(row["spill_registers"], 0)
        self.assertGreaterEqual(row["scratch_bytes"], 64)
        for blob in (self.clean, self.spill):
            owners = [(owner, nt) for name, st, data in self.mod._elf_sections(blob)
                      if st == 7 for owner, nt, _ in self.mod._elf_notes(data)]
            self.assertEqual(owners, [(b"AMDGPU", 32)])

    def test_nonzero_exit_code_fails_clean_artifact(self):
        for exit_code in (1, 2, 42):
            code, row = self.mod.probe(self.clean, exit_code)
            self.assertEqual((code, row["status"]), (1, "fail"))

    def test_unsupported_non_elf_spirv_and_missing_metadata_fixtures(self):
        blobs = [
            (FIXTURES / "amd_invalid.elf").read_bytes(),
            (FIXTURES / "amd_no_metadata.elf").read_bytes(),
            (FIXTURES / "amd_host_x86.elf").read_bytes(),
            b"", b"not an ELF at all\n", b"\x7fELF", SPIRV_LE + bytes(64), SPIRV_BE + bytes(64),
            b"\x00\x01\x02\x03\x7fELF\x00",
        ]
        for blob in blobs:
            self.assert_unsupported(*self.mod.probe(blob))

    def test_truncated_and_corrupt_elf_never_pass_or_raise(self):
        for cut in (0, 1, 4, 16, 32, 63, 64, 120, len(self.clean) // 2, len(self.clean) - 1):
            self.assert_unsupported(*self.mod.probe(self.clean[:cut]))
        shoff = struct.unpack_from("<Q", self.clean, 40)[0]
        corruptions = []
        for offset, fmt, val in (
            (40, "<Q", len(self.clean) + 1000),  # e_shoff past EOF
            (60, "<H", 99),                      # e_shnum huge
            (62, "<H", 99),                      # e_shstrndx out of range
            (58, "<H", 16),                      # e_shentsize too small
            (shoff + 2 * 64 + 24, "<Q", len(self.clean) + 500),  # .note sh_offset past EOF
            (shoff + 2 * 64 + 32, "<Q", 10**9),  # .note sh_size huge
        ):
            blob = bytearray(self.clean)
            struct.pack_into(fmt, blob, offset, val)
            corruptions.append(bytes(blob))
        # Corrupt the note descsz to overrun section
        idx = self.clean.find(b"AMDGPU\x00")
        self.assertGreater(idx, 0)
        blob = bytearray(self.clean)
        struct.pack_into("<I", blob, idx - 8, 0x7FFFFFFF)
        corruptions.append(bytes(blob))
        for blob in corruptions:
            self.assert_unsupported(*self.mod.probe(blob))

    def test_corrupt_and_hostile_msgpack_returns_unsupported(self):
        hostile = [
            b"\x81\xa3foo",                         # truncated map value
            b"\xdd\xff\xff\xff\xff\x00",           # array32 claiming 4B items
            b"\xdf\xff\xff\xff\xff\x00\x00",       # map32 claiming 4B pairs
            b"\x81\xa4keys\x01",                   # kernel list missing -> unsupported
            mp_pack({"amdhsa.kernels": "not-a-list"}),
            mp_pack({"amdhsa.kernels": [{"vgpr_spill_count": -1}]}),
            mp_pack({"amdhsa.kernels": [{"vgpr_spill_count": True}]}),
        ]
        for payload in hostile:
            blob = make_elf64([(".note", 7, elf_note(b"AMD", 32, payload))])
            self.assert_unsupported(*self.mod.probe(blob))

    def test_partial_or_missing_spill_metadata_never_false_pass(self):
        missing_fields = {".name": "k_meta_only", ".vgpr_count": 32, ".sgpr_count": 16}
        clean_one = {".name": "k_ok", ".sgpr_spill_count": 0, ".vgpr_spill_count": 0,
                     ".private_segment_fixed_size": 0}
        for kernels in ([missing_fields], [clean_one, missing_fields], []):
            blob = make_elf64([(".note", 7, elf_note(b"AMD", 32, mp_pack({"amdhsa.kernels": kernels})))])
            self.assert_unsupported(*self.mod.probe(blob))

    def test_negative_controls_scratch_and_second_kernel_spill(self):
        k_clean = {".name": "k0", ".sgpr_spill_count": 0, ".vgpr_spill_count": 0,
                   ".private_segment_fixed_size": 0}
        k_scratch = {".name": "k1", ".sgpr_spill_count": 0, ".vgpr_spill_count": 0,
                     ".private_segment_fixed_size": 1}
        k_second_spill = {".name": "k2", ".sgpr_spill_count": 0, ".vgpr_spill_count": 1,
                          ".private_segment_fixed_size": 0}
        for kernels, expected in (([k_scratch], (0, "warn")), ([k_clean, k_second_spill], (1, "fail")),
                                  ([k_clean, k_scratch], (0, "warn"))):
            blob = make_elf64([(".note", 7, elf_note(b"AMD", 32, mp_pack({"amdhsa.kernels": kernels})))])
            code, row = self.mod.probe(blob)
            self.assertEqual((code, row["status"]), expected)
            if expected == (0, "warn"):
                self.assertEqual((row["spills"], row["scratch_warnings"]), (0, 1))

    def test_amdgpu_config_and_yaml_note_metadata(self):
        yaml_clean = (b"amdhsa.kernels:\n  - Name: k_cfg\n    PrivateSegmentFixedSize: 0\n"
                      b"    SGPRSpillCount: 0\n    VGPRSpillCount: 0\n")
        yaml_spill = (b"amdhsa.kernels:\n  - Name: k_cfg\n    PrivateSegmentFixedSize: 16\n"
                      b"    SGPRSpillCount: 0\n    VGPRSpillCount: 0\n")
        for section_name, stype, data, expected in (
            (".AMDGPU.config", 1, yaml_clean, (0, "pass")),
            (".AMDGPU.config", 1, yaml_spill, (0, "warn")),
            (".note", 7, yaml_clean, (0, "pass")),
            (".note", 7, yaml_spill, (0, "warn")),
        ):
            sec = data if section_name == ".AMDGPU.config" else elf_note(b"AMD", 32, data)
            code, row = self.mod.probe(make_elf64([(section_name, stype, sec)]))
            self.assertEqual((code, row["status"]), expected)

    def test_msgpack_big_endian_uint16_map16_array16_and_floats(self):
        def kernel_map(extra_key, extra_val):
            entries = [(f"pad{i:02d}", 0) for i in range(16)]
            entries.append((".name", "k_" + "x" * 300))
            entries.extend([
                (".sgpr_spill_count", 0),
                (".vgpr_spill_count", 0),
                (extra_key, extra_val),
            ])
            # 20 pairs -> map16, values explicitly forced to uint16 (0xcd).
            out = b"\xde" + struct.pack(">H", len(entries))
            for k, v in entries:
                out += mp_pack(k)
                out += mp_pack(v) if isinstance(v, str) else b"\xcd" + struct.pack(">H", v)
            return out

        k_clean = kernel_map(".private_segment_fixed_size", 0)
        k_spill = kernel_map(".spill_bytes", 256)  # BE 0x0100 = 256 (LE would read 1)
        payload_both = (b"\x81" + mp_pack("amdhsa.kernels") + b"\xdc" + struct.pack(">H", 2) + k_clean + k_spill)
        payload_clean = b"\x81" + mp_pack("amdhsa.kernels") + b"\xdc\x00\x01" + k_clean
        code, row = self.mod.probe(make_elf64([(".note", 7, elf_note(b"AMDGPU", 32, payload_both))]))
        self.assertEqual((code, row["status"], row["kernel_count"]), (1, "fail", 2))
        self.assertEqual(row["spill_bytes"], {"value": 256, "status": "fail"})
        code, row = self.mod.probe(make_elf64([(".note", 7, elf_note(b"AMDGPU", 32, payload_clean))]))
        self.assertEqual((code, row["status"]), (0, "pass"))
        self.assertEqual(row["spill_bytes"], {"value": 0, "status": "pass"})

        r = self.mod._MsgpackReader(
            b"\xca" + struct.pack(">f", 1.5) + b"\xcb" + struct.pack(">d", -2.25)
            + b"\xd1" + struct.pack(">h", -258) + b"\xce" + struct.pack(">I", 70000)
            + b"\xd3" + struct.pack(">q", -5000000000)
        )
        vals = [r.unpack() for _ in range(5)]
        self.assertEqual(vals, [1.5, -2.25, -258, 70000, -5000000000])

    def test_note_owners_amdgpu32_amd10_and_mixed_notes(self):
        clean_k = {".name": "k_clean", ".sgpr_spill_count": 0, ".vgpr_spill_count": 0,
                   ".private_segment_fixed_size": 0}
        spill_k = {".name": "k_spill", ".sgpr_spill_count": 1, ".vgpr_spill_count": 2,
                   ".private_segment_fixed_size": 0}
        clean_mp = mp_pack({"amdhsa.kernels": [clean_k]})
        spill_mp = mp_pack({"amdhsa.kernels": [spill_k]})

        for owner, nt, payload, want in (
            (b"AMDGPU", 32, clean_mp, 0), (b"AMDGPU", 32, spill_mp, 1),
            (b"AMD", 10, clean_mp, 0), (b"AMD", 10, spill_mp, 1),
            (b"AMD", 32, clean_mp, 0),
            (b"AMDGPU", 10, clean_mp, 5), (b"AMD", 1, clean_mp, 5), (b"LLVM", 32, clean_mp, 5),
        ):
            code, _ = self.mod.probe(make_elf64([(".note", 7, elf_note(owner, nt, payload))]))
            self.assertEqual(code, want, f"owner={owner} ntype={nt}")

        mixed_clean = elf_note(b"AMD", 10, clean_mp) + elf_note(b"AMDGPU", 32, clean_mp)
        code, row = self.mod.probe(make_elf64([(".note", 7, mixed_clean)]))
        self.assertEqual((code, row["status"], row["kernel_count"]), (0, "pass", 2))

        mixed_dirty = elf_note(b"AMD", 10, clean_mp) + elf_note(b"AMDGPU", 32, spill_mp)
        code, row = self.mod.probe(make_elf64([(".note", 7, mixed_dirty)]))
        self.assertEqual((code, row["status"], row["kernel_count"]), (1, "fail", 2))

    def test_yaml_block_merge_hex_and_duplicate_keys(self):
        yaml_docs = [
            # Metadata-less kernel must not merge into the next clean kernel.
            b"amdhsa.kernels:\n  - Name: k_bare\n  - Name: k_ok\n    VGPRSpillCount: 0\n"
            b"    SGPRSpillCount: 0\n    PrivateSegmentFixedSize: 0\n",
            b"amdhsa.kernels:\n  - Name: k0\n    VGPRSpillCount: 0\n    SGPRSpillCount: 0\n"
            b"    PrivateSegmentFixedSize: 0\n  - Name: k_bare\n",
            # Non-decimal hex value must raise, not be silently ignored.
            b"amdhsa.kernels:\n  - Name: k_hex\n    VGPRSpillCount: 0x10\n"
            b"    SGPRSpillCount: 0\n    PrivateSegmentFixedSize: 0\n",
            # Duplicate numeric key must never overwrite earlier spill with 0.
            b"amdhsa.kernels:\n  - Name: k_dup\n    VGPRSpillCount: 4\n    VGPRSpillCount: 0\n"
            b"    SGPRSpillCount: 0\n    PrivateSegmentFixedSize: 0\n",
            b"amdhsa.kernels:\n  - Name: k_dup2\n    SGPRSpillCount: 2\n"
            b"    sgpr_spill_count: 0\n    SGPRSpillCount: 0\n    PrivateSegmentFixedSize: 0\n",
        ]
        for doc in yaml_docs:
            for section, payload in ((".note", elf_note(b"AMDGPU", 32, doc)), (".AMDGPU.config", doc)):
                self.assert_unsupported(*self.mod.probe(make_elf64([(section, 7 if section == ".note" else 1, payload)])))

        # Same numeric metadata key twice (exact spelling) is also rejected.
        doc_dup = (b"amdhsa.kernels:\n  - Name: k_dup\n    vgpr_spill_count: 8\n"
                   b"    vgpr_spill_count: 0\n    sgpr_spill_count: 0\n")
        self.assert_unsupported(*self.mod.probe(make_elf64([(".note", 7, elf_note(b"AMD", 10, doc_dup))])))

        # Spill via register counts only is exact pass/fail; explicit spill_bytes are exact bytes.
        yaml_spill = (b"amdhsa.kernels:\n  - Name: k_s\n    VGPRSpillCount: 3\n"
                      b"    SGPRSpillCount: 0\n    PrivateSegmentFixedSize: 0\n")
        code, row = self.mod.probe(make_elf64([(".AMDGPU.config", 1, yaml_spill)]))
        self.assertEqual((code, row["status"]), (1, "fail"))
        self.assertIsNone(row["spill_bytes"]["value"])
        yaml_bytes_spill = (b"amdhsa.kernels:\n  - Name: k_b\n    SpillBytes: 48\n"
                            b"    PrivateSegmentFixedSize: 0\n")
        code, row = self.mod.probe(make_elf64([(".AMDGPU.config", 1, yaml_bytes_spill)]))
        self.assertEqual((code, row["spill_bytes"]), (1, {"value": 48, "status": "fail"}))

    def test_raw_msgpack_duplicate_numeric_key_and_bool_exit_and_nobits_shstrtab(self):
        dup_kernel = (b"\x84" + mp_pack(".name") + mp_pack("k") + mp_pack("vgpr_spill_count") + b"\x04"
                      + mp_pack("vgpr_spill_count") + b"\x00" + mp_pack("sgpr_spill_count") + b"\x00")
        payload = b"\x81" + mp_pack("amdhsa.kernels") + b"\x91" + dup_kernel
        self.assert_unsupported(*self.mod.probe(make_elf64([(".note", 7, elf_note(b"AMDGPU", 32, payload))])))

        for blob in (self.clean, self.spill):
            for bad_exit in (True, False):
                self.assert_unsupported(*self.mod.probe(blob, bad_exit))

        # SHT_NOBITS .shstrtab must not be sliced as file bytes.
        blob = bytearray(make_elf64([(".note", 7, elf_note(b"AMDGPU", 32, b"\x80"))]))
        shoff = struct.unpack_from("<Q", blob, 40)[0]
        struct.pack_into("<I", blob, shoff + 64 + 4, 8)  # section 1 (.shstrtab) -> SHT_NOBITS
        self.assert_unsupported(*self.mod.probe(bytes(blob)))

    def test_random_byte_mutations_bounded(self):
        rng = random.Random(7)
        for _ in range(80):
            blob = bytearray(self.clean)
            for _ in range(rng.randint(1, 4)):
                blob[rng.randrange(len(blob))] = rng.randrange(256)
            code, row = self.mod.probe(bytes(blob), rng.choice([None, 0]))
            self.assertIn(code, (0, 1, 5))
            self.assertIn(row["status"], ("pass", "fail", "warn", "unsupported"))
            if row["status"] == "unsupported":
                self.assertEqual(row["spill_bytes"], UNSUPPORTED_SPILL)

    def test_789_partial_spill_coverage_truth_table_yaml_msgpack_and_compare(self):
        def make_mp_elf(kernels):
            return make_elf64([(".note", 7, elf_note(b"AMDGPU", 32, mp_pack({"amdhsa.kernels": kernels})))])

        def make_yaml_elf(text, section=".note"):
            raw = text.encode("utf-8")
            if section == ".AMDGPU.config":
                return make_elf64([(".AMDGPU.config", 1, raw)])
            return make_elf64([(".note", 7, elf_note(b"AMDGPU", 32, raw))])

        # 1. SGPR=0, VGPR=absent -> null/unsupported (BOTH MessagePack and YAML .note/.AMDGPU.config!)
        sgpr0_mp = make_mp_elf([{".name": "k_sgpr0", ".sgpr_spill_count": 0}])
        sgpr0_yaml = make_yaml_elf("amdhsa.kernels:\n  - .name: k_sgpr0\n    .sgpr_spill_count: 0\n")
        sgpr0_cfg = make_yaml_elf("amdhsa.kernels:\n  - Name: k_sgpr0\n    SGPRSpillCount: 0\n", ".AMDGPU.config")
        for blob in (sgpr0_mp, sgpr0_yaml, sgpr0_cfg):
            code, row = self.mod.probe(blob)
            self.assertEqual((code, row["status"]), (0, "pass"))
            self.assertEqual(row["spill_bytes"], UNSUPPORTED_SPILL)
            self.assertIsNone(row["spill_registers"])
            self.assertEqual(row["sgpr_spill_count"], 0)
            self.assertIsNone(row["vgpr_spill_count"])
            k0 = row["kernels"][0]
            self.assertIsNone(k0["spill_bytes"])
            self.assertEqual(k0["spill_status"], "unsupported")
            self.assertIsNone(k0["spill_registers"])
            self.assertEqual(k0["sgpr_spill_count"], 0)
            self.assertIsNone(k0["vgpr_spill_count"])
            self.assertIn("spill_coverage=unsupported", offline.format_scan(code, row, Path("k.hsaco")))

        # 2. SGPR=absent, VGPR=0 -> null/unsupported (BOTH MessagePack and YAML!)
        vgpr0_mp = make_mp_elf([{".name": "k_vgpr0", ".vgpr_spill_count": 0}])
        vgpr0_yaml = make_yaml_elf("amdhsa.kernels:\n  - .name: k_vgpr0\n    .vgpr_spill_count: 0\n")
        for blob in (vgpr0_mp, vgpr0_yaml):
            code, row = self.mod.probe(blob)
            self.assertEqual((code, row["status"]), (0, "pass"))
            self.assertEqual(row["spill_bytes"], UNSUPPORTED_SPILL)
            self.assertIsNone(row["spill_registers"])
            self.assertIsNone(row["sgpr_spill_count"])
            self.assertEqual(row["vgpr_spill_count"], 0)
            self.assertIsNone(row["kernels"][0]["spill_bytes"])

        # 3. SGPR=0, VGPR=0 -> 0/pass
        both0_mp = make_mp_elf([{".name": "k_both0", ".sgpr_spill_count": 0, ".vgpr_spill_count": 0}])
        code, row = self.mod.probe(both0_mp)
        self.assertEqual((code, row["status"]), (0, "pass"))
        self.assertEqual(row["spill_bytes"], {"value": 0, "status": "pass"})
        self.assertEqual((row["spill_registers"], row["sgpr_spill_count"], row["vgpr_spill_count"]), (0, 0, 0))
        self.assertNotIn("spill_coverage=unsupported", offline.format_scan(code, row, Path("k.hsaco")))

        # 4. Positive single counter, other absent -> null/fail, preserving observed positive counter!
        sgpr_pos_mp = make_mp_elf([{".name": "k_s3", ".sgpr_spill_count": 3}])
        vgpr_pos_mp = make_mp_elf([{".name": "k_v5", ".vgpr_spill_count": 5}])
        vgpr_pos_yaml = make_yaml_elf("amdhsa.kernels:\n  - .name: k_v5\n    .vgpr_spill_count: 5\n")
        code, row = self.mod.probe(sgpr_pos_mp)
        self.assertEqual((code, row["status"]), (1, "fail"))
        self.assertEqual(row["spill_bytes"], {"value": None, "status": "fail"})
        self.assertIsNone(row["spill_registers"])
        self.assertEqual(row["sgpr_spill_count"], 3)
        self.assertIsNone(row["vgpr_spill_count"])
        self.assertIn("sgpr_spill_count=3", offline.format_scan(code, row, Path("k.hsaco")))

        for blob in (vgpr_pos_mp, vgpr_pos_yaml):
            code, row = self.mod.probe(blob)
            self.assertEqual((code, row["status"]), (1, "fail"))
            self.assertEqual(row["spill_bytes"], {"value": None, "status": "fail"})
            self.assertIsNone(row["spill_registers"])
            self.assertIsNone(row["sgpr_spill_count"])
            self.assertEqual(row["vgpr_spill_count"], 5)
            self.assertIn("vgpr_spill_count=5", offline.format_scan(code, row, Path("k.hsaco")))

        # 5. Explicit byte count 0, no register counters -> 0/pass for bytes, unknown register counts!
        exp0_mp = make_mp_elf([{".name": "k_exp0", ".spill_bytes": 0}])
        exp0_yaml = make_yaml_elf("amdhsa.kernels:\n  - Name: k_exp0\n    SpillBytes: 0\n")
        for blob in (exp0_mp, exp0_yaml):
            code, row = self.mod.probe(blob)
            self.assertEqual((code, row["status"]), (0, "pass"))
            self.assertEqual(row["spill_bytes"], {"value": 0, "status": "pass"})
            self.assertIsNone(row["spill_registers"])
            self.assertIsNone(row["sgpr_spill_count"])
            self.assertIsNone(row["vgpr_spill_count"])

        # Contradictory explicit spill_bytes=0 + positive vgpr_spill_count=2 MUST fail with spill_bytes=None/fail!
        contra_mp = make_mp_elf([{".name": "k_bad", ".spill_bytes": 0, ".vgpr_spill_count": 2}])
        code, row = self.mod.probe(contra_mp)
        self.assertEqual((code, row["status"]), (1, "fail"))
        self.assertEqual(row["spill_bytes"], {"value": None, "status": "fail"})
        self.assertEqual(row["vgpr_spill_count"], 2)

        # 6. Scratch only -> null/unsupported spill coverage, scratch reported independently!
        scratch64_mp = make_mp_elf([{".name": "k_scr64", ".private_segment_fixed_size": 64}])
        code, row = self.mod.probe(scratch64_mp)
        self.assertEqual((code, row["status"]), (0, "warn"))
        self.assertEqual(row["spill_bytes"], UNSUPPORTED_SPILL)
        self.assertEqual((row["scratch_bytes"], row["scratch_warnings"]), (64, 1))
        self.assertIsNone(row["spill_registers"])
        self.assertIsNone(row["sgpr_spill_count"])
        self.assertIsNone(row["vgpr_spill_count"])
        human = offline.format_scan(code, row, Path("k.hsaco"))
        self.assertIn("spill_coverage=unsupported", human)
        self.assertIn("scratch_bytes=64", human)

        scratch0_mp = make_mp_elf([{".name": "k_scr0", ".private_segment_fixed_size": 0}])
        code, row = self.mod.probe(scratch0_mp)
        self.assertEqual((code, row["status"]), (0, "pass"))
        self.assertEqual(row["spill_bytes"], UNSUPPORTED_SPILL)
        self.assertEqual(row["scratch_bytes"], 0)
        self.assertIsNone(row["spill_registers"])

        # 7. Mixed complete + partial kernels: aggregate unknown conservatively!
        mixed_partial = make_mp_elf([
            {".name": "k_ok", ".sgpr_spill_count": 0, ".vgpr_spill_count": 0},
            {".name": "k_half", ".sgpr_spill_count": 0},
        ])
        code, row = self.mod.probe(mixed_partial)
        self.assertEqual((code, row["status"], row["kernel_count"]), (0, "pass", 2))
        self.assertEqual(row["spill_bytes"], UNSUPPORTED_SPILL)
        self.assertIsNone(row["spill_registers"])
        self.assertEqual(row["sgpr_spill_count"], 0)
        self.assertIsNone(row["vgpr_spill_count"])

        mixed_fail = make_mp_elf([
            {".name": "k_ok", ".sgpr_spill_count": 0, ".vgpr_spill_count": 0},
            {".name": "k_bad", ".vgpr_spill_count": 2},
        ])
        code, row = self.mod.probe(mixed_fail)
        self.assertEqual((code, row["status"], row["spills"]), (1, "fail", 1))
        self.assertEqual(row["spill_bytes"], {"value": None, "status": "fail"})
        self.assertIsNone(row["spill_registers"])
        self.assertIsNone(row["sgpr_spill_count"])
        self.assertEqual(row["vgpr_spill_count"], 2)

        # 8. Alias conflicts fail closed (rc=5), matching single-field aliases stay unsupported coverage!
        for conflict in (
            {".name": "k", ".sgpr_spill_count": 0, "SGPRSpillCount": 1},
            {".name": "k", ".vgpr_spill_count": 0, "VGPRSpillCount": 2},
            {".name": "k", ".spill_bytes": 0, "SpillBytes": 16},
        ):
            self.assert_unsupported(*self.mod.probe(make_mp_elf([conflict])))
        code, row = self.mod.probe(make_mp_elf([{".name": "k", ".sgpr_spill_count": 0, "SGPRSpillCount": 0}]))
        self.assertEqual((code, row["spill_bytes"]), (0, UNSUPPORTED_SPILL))

        # 9. `ikc compare` known0 <-> unknown BOTH directions return rc=5 + committed ikc.pyz parity!
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            artifacts = {
                "clean": both0_mp,
                "sgpr0": sgpr0_mp,
                "vgpr0": vgpr0_mp,
                "scratch64": scratch64_mp,
                "mixed_partial": mixed_partial,
                "exp0": exp0_mp,
                "vgpr2": make_mp_elf([{".name": "k_v", ".vgpr_spill_count": 2}]),
                "vgpr5": make_mp_elf([{".name": "k_v", ".vgpr_spill_count": 5}]),
            }
            jsons = {}
            for tag, blob in artifacts.items():
                ep = work / f"{tag}.hsaco"
                jp = work / f"{tag}.json"
                ep.write_bytes(blob)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    cli.main(["scan", str(ep), "--profile", "amd-rocm", "--json"], root=ROOT)
                jp.write_text(buf.getvalue(), encoding="utf-8")
                jsons[tag] = jp

            # Known-0 vs any incomplete coverage -> rc=5 in BOTH directions!
            for unk in ("sgpr0", "vgpr0", "scratch64", "mixed_partial"):
                for base_t, cand_t in (("clean", unk), (unk, "clean"), (unk, unk)):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        code = cli.main(["compare", str(jsons[base_t]), str(jsons[cand_t]), "--json"], root=ROOT)
                    self.assertEqual(code, 5, (base_t, cand_t, buf.getvalue()))
                    parsed = json.loads(buf.getvalue())
                    self.assertEqual((parsed["ok"], parsed["status"]), (False, "unsupported"))

            # Known-0 vs explicit byte-0 passes (bytes certified 0!).
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = cli.main(["compare", str(jsons["clean"]), str(jsons["exp0"]), "--json"], root=ROOT)
            self.assertEqual(code, 0, buf.getvalue())

            # Known-0 or unknown vs positive single counter fails (rc=1); vgpr 2 -> 5 also fails (rc=1)!
            for base_t, cand_t in (("clean", "vgpr5"), ("sgpr0", "vgpr5"), ("vgpr2", "vgpr5")):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    code = cli.main(["compare", str(jsons[base_t]), str(jsons[cand_t]), "--json"], root=ROOT)
                self.assertEqual(code, 1, (base_t, cand_t, buf.getvalue()))

            # Committed ikc/ikc.pyz parity check for #789!
            pyz = ROOT / "ikc/ikc.pyz"
            self.assertTrue(pyz.is_file())
            with zipfile.ZipFile(pyz) as zf:
                self.assertIsNone(zf.testzip())
            for tag in ("sgpr0", "vgpr0", "scratch64"):
                proc = run_py([sys.executable, "-I", "-S", str(pyz), "scan",
                               str(work / f"{tag}.hsaco"), "--profile", "amd-rocm", "--json"], cwd=work)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(json.loads(proc.stdout)["spill_bytes"], UNSUPPORTED_SPILL)
            cmp_proc = run_py([sys.executable, "-I", "-S", str(pyz), "compare",
                               str(jsons["clean"]), str(jsons["sgpr0"]), "--json"], cwd=work)
            self.assertEqual(cmp_proc.returncode, 5, cmp_proc.stdout + cmp_proc.stderr)


class NvidiaOfflineProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = cli.profile("nvidia-cuda")

    def assert_unsupported(self, code, row):
        self.assertEqual(code, 5)
        self.assertEqual(row["status"], "unsupported")
        self.assertEqual(row["spill_bytes"], UNSUPPORTED_SPILL)

    def test_clean_and_multi_clean_pass(self):
        for fname in ("ptxas_clean.log", "ptxas_multi_clean.log"):
            for exit_code in (None, 0):
                code, row = self.mod.probe((FIXTURES / fname).read_bytes(), exit_code)
                self.assertEqual((code, row["status"]), (0, "pass"))
                self.assertEqual(row["spill_bytes"], {"value": 0, "status": "pass"})

    def test_spill_and_multi_kernel_spill_fail(self):
        code, row = self.mod.probe((FIXTURES / "ptxas_spill.log").read_bytes())
        self.assertEqual((code, row["status"]), (1, "fail"))
        self.assertEqual(row["spill_bytes"], {"value": 224, "status": "fail"})
        self.assertEqual(row["stack_frame_bytes"], 64)

        code, row = self.mod.probe((FIXTURES / "ptxas_multi_kernel.log").read_bytes())
        self.assertEqual((code, row["status"]), (1, "fail"))
        self.assertEqual(row["kernel_count"], 3)
        self.assertEqual(row["violating_kernels"], 1)
        # Explicit exit_code=0 must not mask spills
        code, _ = self.mod.probe((FIXTURES / "ptxas_multi_kernel.log").read_bytes(), 0)
        self.assertEqual(code, 1)

    def test_nonzero_exit_code_fails_clean_log(self):
        blob = (FIXTURES / "ptxas_clean.log").read_bytes()
        for exit_code in (1, 2, 9):
            code, row = self.mod.probe(blob, exit_code)
            self.assertEqual((code, row["status"]), (1, "fail"))

    def test_unparseable_and_non_log_inputs_unsupported(self):
        blobs = [
            (FIXTURES / "ptxas_unparseable.log").read_bytes(),
            b"", b"\n\n", b"Build succeeded.\n", b"\x00\x01\x02", b"\xff\xfe\x00",
            b"\x7fELF" + bytes(60), SPIRV_LE + bytes(32), SPIRV_BE + bytes(32),
            b"ptxas info    : Used 32 registers\n",  # no kernel/spill metrics
            b"ptxas info    : Compiling entry function 'a' for 'sm_80'\nptxas info    : Used 16 registers\n"
            b"0 bytes spill stores, 0 bytes spill loads\n",  # missing stack frame metric
        ]
        for blob in blobs:
            self.assert_unsupported(*self.mod.probe(blob))

    def test_partial_multi_kernel_metadata_never_false_pass(self):
        log = ((FIXTURES / "ptxas_clean.log").read_bytes() +
               b"ptxas info    : Compiling entry function 'k_late' for 'sm_80'\n")
        self.assert_unsupported(*self.mod.probe(log))
        log2 = ((FIXTURES / "ptxas_clean.log").read_bytes() +
                b"ptxas info    : Function properties for k_late\n    0 bytes stack frame\n")
        self.assert_unsupported(*self.mod.probe(log2))

    def test_negative_controls_individual_spill_and_stack_fields(self):
        base = "ptxas info    : Function properties for k\n    {} bytes stack frame, {} bytes spill stores, {} bytes spill loads\nptxas info    : Used 32 registers\n"
        for stack, stores, loads in ((1, 0, 0), (0, 4, 0), (0, 0, 4), (16, 32, 16)):
            code, row = self.mod.probe(base.format(stack, stores, loads).encode())
            want = (0, "warn") if (stack and not (stores or loads)) else (1, "fail")
            self.assertEqual((code, row["status"]), want)

    def test_bool_exit_code_rejected(self):
        clean = (FIXTURES / "ptxas_clean.log").read_bytes()
        for bad_exit in (True, False):
            self.assert_unsupported(*self.mod.probe(clean, bad_exit))

    def test_ptxas_duplicate_metrics_and_mixed_cuobjdump_rejected(self):
        header = (b"ptxas info    : Compiling entry function 'k' for 'sm_80'\n"
                  b"ptxas info    : Function properties for k\n")
        clean_body = b"    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        cases = [
            # Duplicate stack/store/load/register metrics must never overwrite.
            header + b"    64 bytes stack frame\n    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            b"ptxas info    : Used 32 registers\n",
            header + clean_body + b"    0 bytes spill stores\nptxas info    : Used 32 registers\n",
            header + clean_body + b"ptxas info    : Used 32 registers\nptxas info    : Used 32 registers\n",
            # Mixed ptxas spill/stack and cuobjdump tokens in one kernel block.
            header + clean_body + b"ptxas info    : Used 32 registers\n  REG:32 STACK:0 SHARED:0 LOCAL:0\n",
            b"Function k:\n  0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            b"  REG:32 STACK:0 LOCAL:0\n",
            b"Function k:\n  REG:32 STACK:0 LOCAL:0\n  0 bytes stack frame\n",
        ]
        for text in cases:
            self.assert_unsupported(*self.mod.probe(text))

    def test_fatal_without_error_word_fails(self):
        clean = (FIXTURES / "ptxas_clean.log").read_bytes()
        for line in (b"ptxas fatal   : Internal compiler fault\n",
                     b"nvcc fatal   : Unsupported gpu architecture 'compute_999'\n",
                     b"ptxas error    : Out of memory\n"):
            for blob in (clean + line, line):
                code, row = self.mod.probe(blob)
                self.assertEqual((code, row["status"]), (1, "fail"))

    def test_unanchored_prose_fake_zero_rejected(self):
        prose = [
            b"Used 32 registers, 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n",
            b"benchmark summary: kernel used 32 registers, 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n",
        ]
        for blob in prose:
            self.assert_unsupported(*self.mod.probe(blob))
        # Explicit ptxas info prefix or real kernel header anchors ptxas rows.
        anchored = b"ptxas info    : Used 32 registers, 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        self.assertEqual(self.mod.probe(anchored)[0], 0)

    def test_cuobjdump_requires_reg_stack_and_local(self):
        for line in (b"  REG:32 STACK:0\n", b"  REG:32 LOCAL:0\n", b"  STACK:0 LOCAL:0\n"):
            self.assert_unsupported(*self.mod.probe(b"Function k:\n" + line))
        self.assertEqual(self.mod.probe(b"Function k:\n  REG:32 STACK:0 LOCAL:0\n")[0], 0)
        self.assertEqual(self.mod.probe(b"Function k:\n  REG:32 STACK:0 LOCAL:16\n")[0], 0)
        self.assertEqual(self.mod.probe(b"Function k:\n  REG:32 STACK:0 LOCAL:16\n")[1]["status"], "warn")

    def test_nonzero_lmem_fails(self):
        clean = (FIXTURES / "ptxas_clean.log").read_bytes()
        self.assertEqual(self.mod.probe(clean + b"ptxas info    : 0 bytes lmem\n")[0], 0)
        for extra in (b"ptxas info    : 16 bytes lmem\n",
                      b"ptxas info    : Used 32 registers, 8 bytes lmem\n"):
            code, row = self.mod.probe(clean + extra)
            self.assertEqual((code, row["status"]), (1, "fail"))
        code, row = self.mod.probe(b"ptxas info    : Used 32 registers, 32 bytes lmem\n")
        self.assertEqual((code, row["status"]), (1, "fail"))

    def test_cuobjdump_resource_usage_and_errors(self):
        clean = b"Function k_gemm:\n  REG:32 STACK:0 SHARED:1024 LOCAL:0 CONSTANT[0]:364\n"
        dirty = b"Function k_gemm:\n  REG:64 STACK:16 SHARED:1024 LOCAL:0 CONSTANT[0]:364\n"
        local = b"Function k_gemm:\n  REG:64 STACK:0 SHARED:1024 LOCAL:32 CONSTANT[0]:364\n"
        local16 = b"Function k_gemm:\n  REG:24 STACK:0 SHARED:0 LOCAL:16\n"
        incomplete = b"Function k_gemm:\n  REG:64\n"
        # #775: cuobjdump resource-only logs have no spill-load/store counters; even STACK:0/LOCAL:0
        # must leave per-kernel and aggregate spill_bytes null/unsupported rather than certifying 0.
        code_c, row_c = self.mod.probe(clean)
        self.assertEqual((code_c, row_c["status"]), (0, "pass"))
        self.assertEqual(row_c["spill_bytes"], UNSUPPORTED_SPILL)
        k_c = row_c["kernels"][0]
        self.assertEqual((k_c["format"], k_c["registers"], k_c["stack_frame_bytes"]), ("cuobjdump", 32, 0))
        self.assertEqual((k_c["cuobj_stack_bytes"], k_c["cuobj_local_bytes"]), (0, 0))
        self.assertIsNone(k_c["spill_stores_bytes"])
        self.assertIsNone(k_c["spill_loads_bytes"])
        self.assertIsNone(k_c["spill_bytes"])

        for blob, want_stack, want_cu_stack, want_cu_local in (
            (dirty, 16, 16, 0),
            (local, 32, 0, 32),
            (local16, 16, 0, 16),
        ):
            code_w, row_w = self.mod.probe(blob)
            self.assertEqual((code_w, row_w["status"]), (0, "warn"))
            self.assertEqual(row_w["spill_bytes"], UNSUPPORTED_SPILL)
            self.assertEqual(row_w["stack_frame_bytes"], want_stack)
            k_w = row_w["kernels"][0]
            self.assertEqual((k_w["cuobj_stack_bytes"], k_w["cuobj_local_bytes"]), (want_cu_stack, want_cu_local))
            self.assertIsNone(k_w["spill_stores_bytes"])
            self.assertIsNone(k_w["spill_loads_bytes"])
            self.assertIsNone(k_w["spill_bytes"])

        # Mixed ptxas clean (0 spill) + cuobjdump resource-only kernel must NOT certify aggregate 0.
        mixed_clean = (FIXTURES / "ptxas_clean.log").read_bytes() + b"\n" + clean
        code_mc, row_mc = self.mod.probe(mixed_clean)
        self.assertEqual((code_mc, row_mc["status"]), (0, "pass"))
        self.assertEqual(row_mc["kernel_count"], 2)
        self.assertEqual(row_mc["spill_bytes"], UNSUPPORTED_SPILL)
        self.assertEqual(row_mc["kernels"][0]["spill_bytes"], 0)
        self.assertIsNone(row_mc["kernels"][1]["spill_bytes"])

        # Mixed ptxas spilling + cuobjdump resource-only kernel still fails on observed spill.
        mixed_spill = (FIXTURES / "ptxas_spill.log").read_bytes() + b"\n" + clean
        code_ms, row_ms = self.mod.probe(mixed_spill)
        self.assertEqual((code_ms, row_ms["status"]), (1, "fail"))
        self.assertEqual(row_ms["spill_bytes"], {"value": None, "status": "fail"})

        self.assert_unsupported(*self.mod.probe(incomplete))
        err_log = (FIXTURES / "ptxas_clean.log").read_bytes() + b"ptxas error    : Out of memory\n"
        self.assertEqual(self.mod.probe(err_log)[0], 1)

    def test_cuobjdump_compare_unknown_vs_known_zero_and_pyz_parity(self):
        cuobj_zero = b"Function k_gemm:\n  REG:32 STACK:0 SHARED:0 LOCAL:0\n"
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            cu_log = work / "cuobj_zero.log"
            cu_log.write_bytes(cuobj_zero)
            p_ptx_clean = work / "ptx_clean.json"
            p_ptx_spill = work / "ptx_spill.json"
            p_cu_zero = work / "cu_zero.json"

            for art, out_p, want in (
                (FIXTURES / "ptxas_clean.log", p_ptx_clean, 0),
                (FIXTURES / "ptxas_spill.log", p_ptx_spill, 1),
                (cu_log, p_cu_zero, 0),
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    code = cli.main(["scan", str(art), "--profile", "nvidia-cuda", "--json"], root=ROOT)
                self.assertEqual(code, want)
                out_p.write_text(buf.getvalue(), encoding="utf-8")

            self.assertEqual(json.loads(p_cu_zero.read_text())["spill_bytes"], UNSUPPORTED_SPILL)
            self.assertEqual(json.loads(p_ptx_clean.read_text())["spill_bytes"], {"value": 0, "status": "pass"})

            # Unknown vs known zero (both directions) and unknown vs unknown stay unsupported (exit 5).
            for base_p, cand_p in ((p_ptx_clean, p_cu_zero), (p_cu_zero, p_ptx_clean), (p_cu_zero, p_cu_zero)):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    code = cli.main(["compare", str(base_p), str(cand_p), "--json"], root=ROOT)
                self.assertEqual(code, 5, (base_p.name, cand_p.name, buf.getvalue()))
                parsed = json.loads(buf.getvalue())
                self.assertEqual((parsed["ok"], parsed["status"]), (False, "unsupported"))

            # Unknown baseline vs actual ptxas spill still fails (exit 1).
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = cli.main(["compare", str(p_cu_zero), str(p_ptx_spill), "--json"], root=ROOT)
            self.assertEqual(code, 1)
            self.assertEqual(json.loads(buf.getvalue())["status"], "fail")

            # Committed ikc/ikc.pyz parity check for #775 (must match rebuilt archive).
            pyz = ROOT / "ikc/ikc.pyz"
            self.assertTrue(pyz.is_file())
            proc = run_py([sys.executable, "-I", "-S", str(pyz), "scan", str(cu_log),
                           "--profile", "nvidia-cuda", "--json"], cwd=work)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            pyz_out = json.loads(proc.stdout)
            self.assertEqual(pyz_out["spill_bytes"], UNSUPPORTED_SPILL)
            self.assertIsNone(pyz_out["kernels"][0]["spill_bytes"])


class CliOfflineScanIntegrationTests(unittest.TestCase):
    def test_offline_scan_and_cli_main_for_both_profiles(self):
        cases = [
            ("amd-rocm", "amd_clean.hsaco", None, 0, "pass"),
            ("amd-rocm", "amd_spill.hsaco", None, 1, "fail"),
            ("amd-rocm", "amd_clean.hsaco", 3, 1, "fail"),
            ("amd-rocm", "amd_invalid.elf", None, 5, "unsupported"),
            ("amd-rocm", "amd_no_metadata.elf", None, 5, "unsupported"),
            ("nvidia-cuda", "ptxas_clean.log", None, 0, "pass"),
            ("nvidia-cuda", "ptxas_spill.log", None, 1, "fail"),
            ("nvidia-cuda", "ptxas_multi_kernel.log", None, 1, "fail"),
            ("nvidia-cuda", "ptxas_clean.log", 2, 1, "fail"),
            ("nvidia-cuda", "ptxas_unparseable.log", None, 5, "unsupported"),
        ]
        with tempfile.TemporaryDirectory() as td:
            for prof, fname, exit_code, want_code, want_status in cases:
                artifact = FIXTURES / fname
                sarif = Path(td) / f"{prof}-{fname}.sarif"
                args = Namespace(profile=prof, artifact=artifact, exit_code=exit_code, sarif=sarif)
                code, row = offline.scan(args)
                self.assertEqual((code, row["status"], row["profile_id"]), (want_code, want_status, prof))
                self.assertIn("sha256", row)
                self.assertTrue(sarif.is_file())
                self.assertEqual(sarif.read_text().count('"version": "2.1.0"'), 1)
                if want_status == "unsupported":
                    self.assertEqual(row["spill_bytes"], UNSUPPORTED_SPILL)

                cli_args = ["scan", str(artifact), "--profile", prof, "--json"]
                if exit_code is not None:
                    cli_args += ["--exit-code", str(exit_code)]
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    cli_code = cli.main(cli_args, root=ROOT)
                self.assertEqual(cli_code, want_code)
                parsed = json.loads(buf.getvalue())
                self.assertEqual(parsed["status"], want_status)
                self.assertEqual(parsed["profile_id"], prof)
                # Default human summary is concise text rather than JSON.
                human_args = ["scan", str(artifact), "--profile", prof]
                if exit_code is not None:
                    human_args += ["--exit-code", str(exit_code)]
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    human_code = cli.main(human_args, root=ROOT)
                self.assertEqual(human_code, want_code)
                first = buf.getvalue().splitlines()[0]
                if want_status == "unsupported":
                    self.assertTrue(first.startswith(f"UNSUPPORTED [{prof}] "), first)
                else:
                    self.assertTrue(first.startswith(f"{want_status.upper()} [{prof}] "), first)

    def test_bare_check_demo_and_bare_scan_default_to_intel_xe(self):
        available = cli.profiles()
        self.assertEqual(cli.default_profile(available), "intel-xe")
        parser = cli.build_parser(ROOT)
        self.assertEqual(parser.parse_args(["check", "--demo"]).profile, "intel-xe")
        self.assertEqual(parser.parse_args(["scan", "dummy.bin"]).profile, "intel-xe")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(["check", "--demo"], root=ROOT)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(buf.getvalue())["caught"],
                         dict(corrupted_packing=True, fma_drift=True, spill=True, invalid_timing=True))

        with tempfile.TemporaryDirectory() as td:
            art = Path(td) / "zeinfo.txt"
            art.write_bytes(b"kernels:\n  - name: demo\n    execution_env:\n      simd_size: 16\n")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = cli.main(["scan", str(art)], root=ROOT)
            self.assertEqual(code, 0)
            self.assertTrue(buf.getvalue().startswith("PASS [intel-xe] kernels=1 spills=0 scratch_warn=0"))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli.main(["scan", str(art), "--json"], root=ROOT)
            self.assertEqual(json.loads(buf.getvalue())["profile_id"], "intel-xe")

    def test_register_gates_false_does_not_add_vendor_gates(self):
        parser = cli.build_parser(ROOT)
        sub = next(a for a in parser._actions if hasattr(a, "choices") and a.choices)
        for vendor_cmd in ("spill-check", "isa-diff", "g0-validate", "env-check"):
            # Present from intel-xe default gates; amd-rocm/nvidia-cuda must not register them.
            self.assertIn(vendor_cmd, sub.choices)
        # Probe entry points only: neither non-default module defines register().
        for name in ("amd-rocm", "nvidia-cuda"):
            self.assertFalse(hasattr(cli.profile(name), "register"))


class CoreIntegrityLintAndPyZTests(unittest.TestCase):
    def test_lint_core_script_and_functions(self):
        proc = run_py([sys.executable, str(ROOT / "tools/ikc/lint_core.py")])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("found 0 errors", proc.stdout)
        self.assertEqual(lint_core.core_errors(ROOT), [])
        self.assertEqual(lint_core.license_errors(ROOT), [])

    def test_build_pyz_size_demo_and_profile_scans(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            pyz_path = work / "ikc.pyz"
            proc = run_py([sys.executable, str(ROOT / "tools/ikc/build_pyz.py"), "--out", str(pyz_path)])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            size = pyz_path.stat().st_size
            self.assertLess(size, 5_000_000)

            demo = run_py([sys.executable, "-I", "-S", str(pyz_path), "check", "--demo"], cwd=work)
            self.assertEqual(demo.returncode, 0, demo.stderr + demo.stdout)
            self.assertTrue(all(json.loads(demo.stdout)["caught"].values()))

            # Bare scan inside standalone pyz still defaults to intel-xe.
            intel_log = work / "intel_log.txt"
            intel_log.write_bytes(b"kernels:\n  - name: demo\n    execution_env:\n      simd_size: 16\n")
            bare = run_py([sys.executable, "-I", "-S", str(pyz_path), "scan", str(intel_log)], cwd=work)
            self.assertEqual(bare.returncode, 0, bare.stderr + bare.stdout)
            self.assertTrue(bare.stdout.startswith("PASS [intel-xe] kernels=1"), bare.stdout)
            bare = run_py([sys.executable, "-I", "-S", str(pyz_path), "scan", str(intel_log), "--json"], cwd=work)
            self.assertEqual(bare.returncode, 0, bare.stderr + bare.stdout)
            self.assertEqual(json.loads(bare.stdout)["profile_id"], "intel-xe")
            with zipfile.ZipFile(pyz_path) as bundle:
                for name in bundle.namelist():
                    self.assertNotIn(b"arcane/", bundle.read(name), name)
                    self.assertFalse(name.startswith("ikc/bindings/"), name)

            pyz_cases = [
                ("amd-rocm", "amd_clean.hsaco", 0),
                ("amd-rocm", "amd_spill.hsaco", 1),
                ("amd-rocm", "amd_invalid.elf", 5),
                ("nvidia-cuda", "ptxas_clean.log", 0),
                ("nvidia-cuda", "ptxas_spill.log", 1),
                ("nvidia-cuda", "ptxas_multi_kernel.log", 1),
                ("nvidia-cuda", "ptxas_unparseable.log", 5),
            ]
            for prof, fname, want in pyz_cases:
                res = run_py([sys.executable, "-I", "-S", str(pyz_path), "scan",
                              str(FIXTURES / fname), "--profile", prof, "--json"], cwd=work)
                self.assertEqual(res.returncode, want, f"{prof} {fname}: {res.stderr}{res.stdout}")
                self.assertEqual(json.loads(res.stdout)["profile_id"], prof)


if __name__ == "__main__":
    unittest.main(verbosity=2)
