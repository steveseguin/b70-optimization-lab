#!/usr/bin/env python3
"""Offline CPU tests for schema-v2 .ze_info inventory and --strict-g2 receipts (no GPU/compiler)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ARCANE_TESTS = Path(__file__).resolve().parent
if str(ARCANE_TESTS) not in sys.path:
    sys.path.insert(0, str(ARCANE_TESTS))

import arcane_zeinfo as ze  # noqa: E402

SCRIPT = ARCANE_TESTS / "arcane_zeinfo.py"


def kernel_yaml(name, spill=0, private=0, scratch=0, simd=16, grf=128, buffers=(), omit=()):
    lines = [
        f"  - name: {name}",
        "    execution_env:",
        f"      simd_size: {simd}",
    ]
    if grf is not None:
        lines.append(f"      grf_count: {grf}")
    if spill is not None and "spill" not in omit:
        lines.append(f"      spill_size: {spill}")
    if private is not None and "private" not in omit:
        lines.append(f"      private_size: {private}")
    if scratch is not None and "scratch" not in omit:
        lines.append(f"      scratch_size: {scratch}")
    if buffers:
        lines.append("    per_thread_memory_buffers:")
        for btype, usage, size in buffers:
            lines.append(f"      - type: {btype}")
            lines.append(f"        usage: {usage}")
            lines.append(f"        size: {size}")
    return "\n".join(lines) + "\n"


def elf_image(kernels, device="bmg-g31", architecture="xe2", extra_prefix="---\n"):
    yaml = extra_prefix
    if device is not None:
        yaml += f"device: {device}\n"
    if architecture is not None:
        yaml += f"architecture: {architecture}\n"
    section = (
        yaml + "kernels:\n" + "".join(kernels)
        + "kernels_misc_info:\n  - name: ignored\n    args_info: []\n...\n"
    ).encode("utf-8")
    names = b"\x00.ze_info\x00"
    table = bytearray(4 * 64)
    table[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<H", table, 18, 205)  # EM_INTELGT
    struct.pack_into("<Q", table, 40, 64)  # e_shoff
    struct.pack_into("<HHH", table, 58, 64, 3, 1)  # e_shentsize, e_shnum, e_shstrndx
    struct.pack_into("<QQ", table, 128 + 24, len(table), len(names))
    struct.pack_into("<I", table, 192, 1)  # .ze_info name offset in .shstrtab
    struct.pack_into("<QQ", table, 192 + 24, len(table) + len(names), len(section))
    return bytes(table) + names + section


def multi_image(*images):
    return b"HOST-BINARY-HEADER\x00" + b"".join(images)


def clean(name, **kw):
    kw.setdefault("spill", 0)
    kw.setdefault("private", 0)
    kw.setdefault("scratch", 0)
    return kernel_yaml(name, **kw)


def legacy_dirty(name, private=128):
    # Legacy private memory + per-thread memory buffer (PTMB=True), zero spill counters.
    return kernel_yaml(
        name, spill=0, private=private, scratch=0,
        buffers=(("private", "private_space", max(private, 64)),),
    )


class ZeInfoG2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp_ctx = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmp_ctx.name)
        self.addCleanup(self.tmp_ctx.cleanup)

    def write_case(self, binary, manifest, log_text="ocloc: build ok\n", ocloc_exit=0, log_name="ocloc.log"):
        bpath = self.tmp / "image.bin"
        bpath.write_bytes(binary)
        mpath = self.tmp / "manifest.json"
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
        lpath = self.tmp / log_name
        lpath.write_text(log_text, encoding="utf-8")
        return bpath, mpath, lpath

    def run_strict(self, bpath, manifest_path, log_path, ocloc_exit=0, extra=None):
        cmd = [
            sys.executable, "-B", str(SCRIPT), str(bpath),
            "--strict-g2", "--manifest", str(manifest_path),
            "--ocloc-log", str(log_path), "--ocloc-exit", str(ocloc_exit),
        ] + list(extra or [])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        self.assertTrue(proc.stdout.strip(), f"no JSON output: {proc.stderr}")
        receipt = json.loads(proc.stdout)
        expected_rc = 0 if receipt["status"] == "pass" else 1
        self.assertEqual(proc.returncode, expected_rc, (receipt, proc.stderr))
        self.assertIn(receipt["status"], ("pass", "fail", "unverified"))
        self.assertIsInstance(receipt["failures"], list)
        return receipt

    # (a) #707 swap regression: legacy (private=128 / PTMB=True) vs target (0 / False).
    def test_a_swap_regression_same_name_and_distinct_names(self):
        # Same-name variant in image 0 (legacy) vs image 1 (target).
        good_bin = multi_image(
            elf_image([legacy_dirty("SharedK")]),
            elf_image([clean("SharedK")]),
        )
        swapped_bin = multi_image(
            elf_image([clean("SharedK")]),
            elf_image([legacy_dirty("SharedK")]),
        )
        # Aggregate scan() totals are identical for good and swapped!
        good_totals = ze.scan(self._write("good.bin", good_bin))
        swap_totals = ze.scan(self._write("swap.bin", swapped_bin))
        self.assertEqual(good_totals["private_kernels"], swap_totals["private_kernels"])
        self.assertEqual(good_totals["thread_buffer_kernels"], swap_totals["thread_buffer_kernels"])
        self.assertEqual(good_totals["spills"], swap_totals["spills"])

        manifest = {"allow_unlisted": True, "targets": [{"name": "SharedK", "image_index": 1, "count": 1}]}
        b1, m1, l1 = self.write_case(good_bin, manifest)
        ok = self.run_strict(b1, m1, l1)
        self.assertEqual(ok["status"], "pass", ok)
        self.assertEqual(ok["failures"], [])

        b2, m2, l2 = self.write_case(swapped_bin, manifest, log_name="ocloc-swap.log")
        bad = self.run_strict(b2, m2, l2)
        self.assertEqual(bad["status"], "fail", bad)
        self.assertTrue(bad["failures"], bad)

        # Also by-name manifest (multiplicity 1) on single-name target pair is ambiguous -> fail.
        amb_manifest = {"targets": [{"name": "SharedK"}]}
        _, ma, la = self.write_case(good_bin, amb_manifest, log_name="ocloc-amb.log")
        amb = self.run_strict(self.tmp / "image.bin", ma, la)
        self.assertEqual(amb["status"], "fail")

        # Distinct kernel names: totals match when swapped, manifest selects target name only.
        d_good = multi_image(
            elf_image([legacy_dirty("LegacyKernel")]),
            elf_image([clean("TargetKernel")]),
        )
        d_swap = multi_image(
            elf_image([clean("LegacyKernel")]),
            elf_image([legacy_dirty("TargetKernel")]),
        )
        dm = {"allow_unlisted": True, "targets": ["TargetKernel"]}
        _, md, ld = self.write_case(d_good, dm, log_name="ocloc-d.log")
        self.assertEqual(self.run_strict(self.tmp / "image.bin", md, ld)["status"], "pass")
        bswap, ms, ls = self.write_case(d_swap, dm, log_name="ocloc-ds.log")
        self.assertEqual(self.run_strict(bswap, ms, ls)["status"], "fail")

    def _write(self, name, data):
        p = self.tmp / name
        p.write_bytes(data)
        return p

    # (b) Same-name variants across multiple images distinguished by image_index; legacy ignored.
    def test_b_same_name_multiple_images_and_unrelated_legacy_ignored(self):
        blob = multi_image(
            elf_image([legacy_dirty("DupK")], device="bmg-g31"),
            elf_image([clean("DupK"), legacy_dirty("UnrelatedLegacy")], device="bmg-g21"),
        )
        inv = ze.scan_inventory(self._write("multi.bin", blob))
        self.assertEqual(inv["version"], 2)
        self.assertEqual(len(inv["images"]), 2)
        self.assertEqual(inv["images"][0]["image_index"], 0)
        self.assertEqual(inv["images"][1]["image_index"], 1)
        self.assertEqual(inv["images"][1]["device"], "bmg-g21")
        self.assertEqual(inv["images"][0]["architecture"], "xe2")
        for meta in inv["images"]:
            self.assertEqual(len(meta["section_sha256"]), 64)
        dup_rows = [v for v in inv["variants"] if v["name"] == "DupK"]
        self.assertEqual([r["image_index"] for r in dup_rows], [0, 1])
        self.assertEqual(dup_rows[0]["private_bytes"], 128)
        self.assertTrue(dup_rows[0]["thread_buffer"])
        self.assertEqual(dup_rows[1]["private_bytes"], 0)
        self.assertFalse(dup_rows[1]["thread_buffer"])
        self.assertIn("grf_count", dup_rows[0])
        self.assertIn("simd_size", dup_rows[0])

        # Targeting image 1 ignores legacy DupK in image 0 and UnrelatedLegacy in image 1.
        m = {"allow_unlisted": True, "targets": [{"name": "DupK", "image_index": 1}]}
        b, mp, lp = self.write_case(blob, m)
        r = self.run_strict(b, mp, lp)
        self.assertEqual(r["status"], "pass", r)

        # Targeting image 0 inspects the legacy one -> fail.
        m0 = {"targets": [{"name": "DupK", "image_index": 0}]}
        b0, m0p, l0p = self.write_case(blob, m0, log_name="ocloc-0.log")
        self.assertEqual(self.run_strict(b0, m0p, l0p)["status"], "fail")

        # Manifest flag allow_unlisted=False rejects UnrelatedLegacy too.
        m_strict = {"targets": [{"name": "DupK", "image_index": 1}], "allow_unlisted": False}
        _, ms, ls = self.write_case(blob, m_strict, log_name="ocloc-ms.log")
        rs = self.run_strict(self.tmp / "image.bin", ms, ls)
        self.assertEqual(rs["status"], "fail")
        self.assertTrue(any("UnrelatedLegacy" in f for f in rs["failures"]))

        # Duplicate identical target variants in the declared image are ambiguous for count 1.
        dup_in_image = multi_image(elf_image([clean("K"), clean("K")]))
        b, mp, lp = self.write_case(dup_in_image, {"targets": [{"name": "K", "count": 1}]},
                                    log_name="ocloc-dup.log")
        self.assertEqual(self.run_strict(b, mp, lp)["status"], "fail")

        # Absent variant and wrong image_index -> fail.
        for target in ({"name": "MissingK"}, {"name": "DupK", "image_index": 7}):
            _, mp2, lp2 = self.write_case(blob, {"targets": [target]}, log_name="ocloc-abs.log")
            self.assertEqual(self.run_strict(self.tmp / "image.bin", mp2, lp2)["status"], "fail")

    # (c) Missing required metadata field / missing ocloc log.
    def test_c_missing_counter_and_missing_ocloc_log(self):
        for field in ("spill", "private", "scratch"):
            with self.subTest(missing=field):
                blob = multi_image(elf_image([clean("TargetK", omit=(field,))]))
                inv = ze.scan_inventory(self._write(f"miss-{field}.bin", blob))
                row = inv["variants"][0]
                self.assertIsNone(row[f"{field}_bytes"], "missing counter must not silently default to 0")
                b, mp, lp = self.write_case(
                    blob,
                    {"require_explicit_zero_counters": True, "targets": ["TargetK"]},
                    log_name=f"ocloc-{field}.log",
                )
                r = self.run_strict(b, mp, lp)
                self.assertEqual(r["status"], "fail", r)
                self.assertTrue(any(field in f for f in r["failures"]), r)

        # Real IGC/NEO 26.44 .ze_info v1.74 omits zero-valued spill/private/scratch keys -> passes default --strict-g2,
        # while missing simd_size still fails unconditionally.
        neo_blob = multi_image(elf_image([
            "  - name: NeoK\n    execution_env:\n      grf_count: 128\n      simd_size: 1\n"
        ]))
        b_neo, mp_neo, lp_neo = self.write_case(neo_blob, ["NeoK"], log_name="ocloc-neo.log")
        r_neo = self.run_strict(b_neo, mp_neo, lp_neo)
        self.assertEqual(r_neo["status"], "pass", r_neo)

        no_simd = multi_image(elf_image([
            "  - name: NoSimdK\n    execution_env:\n      grf_count: 128\n"
        ]))
        b_ns, mp_ns, lp_ns = self.write_case(no_simd, ["NoSimdK"], log_name="ocloc-nosimd.log")
        r_ns = self.run_strict(b_ns, mp_ns, lp_ns)
        self.assertEqual(r_ns["status"], "fail", r_ns)
        self.assertTrue(any("simd_size" in f for f in r_ns["failures"]), r_ns)

        blob = multi_image(elf_image([clean("TargetK")]))
        b, mp, _ = self.write_case(blob, ["TargetK"], log_name="ocloc-missing-base.log")
        missing_log = self.tmp / "does-not-exist-ocloc.log"
        r = self.run_strict(b, mp, missing_log)
        self.assertEqual(r["status"], "unverified", r)
        self.assertTrue(r["failures"])
        # Directory instead of a log file -> also unreadable as log -> unverified.
        r2 = self.run_strict(b, mp, self.tmp)
        self.assertEqual(r2["status"], "unverified", r2)

    # (d) Each dirty counter / PTMB / ocloc exit / ocloc stderr diagnostic fails.
    def test_d_individual_dirty_lanes_and_ocloc_diagnostics(self):
        dirty_kernels = [
            ("spill-bytes", clean("K", spill=16)),
            ("spill-fill", kernel_yaml("K", spill=0, private=0, scratch=0,
                                       buffers=(("scratch", "spill_fill", 512),))),
            ("private-bytes", clean("K", private=64)),
            ("thread-buffer-zero-sizes", kernel_yaml(
                "K", spill=0, private=0, scratch=0,
                buffers=(("scratch", "single_space", 0),))),
        ]
        for label, yaml_text in dirty_kernels:
            with self.subTest(lane=label):
                blob = multi_image(elf_image([yaml_text]))
                inv = ze.scan_inventory(self._write(f"d-{label}.bin", blob))["variants"][0]
                if label == "spill-fill":
                    self.assertEqual(inv["spill_fill_bytes"], 512)
                    self.assertEqual(inv["spill_bytes"], 0)
                if label == "thread-buffer-zero-sizes":
                    self.assertTrue(inv["thread_buffer"])
                    self.assertEqual(inv["private_bytes"], 0)
                b, mp, lp = self.write_case(blob, ["K"], log_name=f"ocloc-{label}.log")
                self.assertEqual(self.run_strict(b, mp, lp)["status"], "fail")

        clean_blob = multi_image(elf_image([clean("K")]))
        b, mp, lp = self.write_case(clean_blob, ["K"])
        self.assertEqual(self.run_strict(b, mp, lp, ocloc_exit=2)["status"], "fail")

        for label, log_text in (
            ("spill-warning", "warning: kernel spilled 128 bytes\n"),
            ("spill-zero-word", "note: spill fill buffer optimized\n"),
            ("error-diag", "error: unsupported subgroup size\n"),
            ("fatal-diag", "FATAL: out of memory\n"),
        ):
            with self.subTest(ocloc_log=label):
                _, mp2, lp2 = self.write_case(clean_blob, ["K"], log_text=log_text,
                                              log_name=f"ocloc-{label}.txt")
                r = self.run_strict(b, mp2, lp2, ocloc_exit=0)
                self.assertEqual(r["status"], "fail", r)
                self.assertEqual(r["ocloc_log_sha256"], hashlib.sha256(log_text.encode()).hexdigest())

    # (e) Scratch-only is distinct from spill/private/PTMB and passes when others are zero/false.
    def test_e_scratch_only_distinction(self):
        blob = multi_image(elf_image([
            kernel_yaml("ScratchK", spill=0, private=0, scratch=16384, grf=None),
        ]))
        bpath = self._write("scratch.bin", blob)
        inv = ze.scan_inventory(bpath)
        row = inv["variants"][0]
        self.assertEqual(row["scratch_bytes"], 16384)
        self.assertEqual(row["spill_bytes"], 0)
        self.assertEqual(row["spill_fill_bytes"], 0)
        self.assertEqual(row["private_bytes"], 0)
        self.assertFalse(row["thread_buffer"])
        self.assertNotIn("grf_count", row)  # grf_count only when present
        report = ze.scan(bpath)
        self.assertEqual((report["spills"], report["private_kernels"], report["thread_buffer_kernels"]), (0, 0, 0))
        b, mp, lp = self.write_case(blob, ["ScratchK"])
        self.assertEqual(self.run_strict(b, mp, lp)["status"], "pass")

    # (f) Zero-valued positive control passes and receipt fields are complete; scan_inventory metadata.
    def test_f_positive_control_pass_and_inventory_schema(self):
        img0 = elf_image([clean("K0", grf=64), clean("Common", scratch=128)], device="bmg-g31", architecture="xe2")
        img1 = elf_image([clean("K1"), clean("Common", spill=0)], device="bmg-g21", architecture="xe2")
        blob = multi_image(img0, img1)
        b, mp, lp = self.write_case(blob, {"targets": [
            {"name": "K0", "image_index": 0, "count": 1},
            {"name": "K1"},
            {"name": "Common", "image_index": 0},
            {"name": "Common", "image_index": 1, "multiplicity": 1},
        ]}, log_text="ocloc completed cleanly\n", ocloc_exit=0)
        r = self.run_strict(b, mp, lp, ocloc_exit=0)
        self.assertEqual(r["status"], "pass", r)
        self.assertEqual(r["version"], 2)
        self.assertEqual(r["sha256"], hashlib.sha256(blob).hexdigest())
        self.assertEqual(r["ocloc_log_sha256"], hashlib.sha256(b"ocloc completed cleanly\n").hexdigest())
        self.assertEqual(r["ocloc_exit"], 0)
        self.assertEqual(r["failures"], [])

        # Other supported manifest shapes (mapping and list of names) also pass.
        for idx, mdata in enumerate(({"K0": 1, "K1": 1, "Common": 2}, ["K0", "K1", {"name": "Common", "count": 2}])):
            with self.subTest(manifest_shape=mdata):
                _, mp2, lp2 = self.write_case(blob, mdata, log_name=f"ocloc-shape-{idx}.log")
                self.assertEqual(self.run_strict(b, mp2, lp2)["status"], "pass")

        inv = ze.scan_inventory(b)
        self.assertEqual((inv["version"], inv["schema_version"]), (2, 2))
        self.assertEqual(len(inv["images"]), 2)
        self.assertEqual(inv["images"][1]["device"], "bmg-g21")
        common = [v for v in inv["variants"] if v["name"] == "Common"]
        self.assertEqual([(v["image_index"], v["scratch_bytes"]) for v in common], [(0, 128), (1, 0)])

        # grf_count omitted from YAML -> key omitted in inventory variant.
        no_grf = multi_image(elf_image([clean("NoGrf", grf=None)], device=None, architecture=None))
        ninv = ze.scan_inventory(self._write("nogrf.bin", no_grf))
        self.assertNotIn("grf_count", ninv["variants"][0])
        self.assertNotIn("device", ninv["images"][0])
        self.assertNotIn("architecture", ninv["images"][0])

    def test_h_strict_g2_audit_regressions(self):
        # 1. allow_unlisted=False must catch same-name extra variant in another image.
        dup_blob = multi_image(elf_image([clean("DupK", private=64)]), elf_image([clean("DupK")]))
        b_dup, mp_dup, lp_dup = self.write_case(
            dup_blob,
            {"allow_unlisted": False, "targets": [{"name": "DupK", "image_index": 1, "count": 1}]},
        )
        r_dup = self.run_strict(b_dup, mp_dup, lp_dup)
        self.assertEqual(r_dup["status"], "fail", r_dup)
        self.assertTrue(any("unexpected unlisted variant DupK (image_index=0)" in f for f in r_dup["failures"]), r_dup)

        # 2. Flow-style per_thread_memory_buffers must fail closed (not silently report clean).
        flow_yaml = (
            "  - name: FlowK\n"
            "    execution_env:\n"
            "      simd_size: 16\n"
            "      spill_size: 0\n"
            "      private_size: 0\n"
            "      scratch_size: 0\n"
            "    per_thread_memory_buffers: [{type: scratch, usage: spill_fill, size: 512}]\n"
        )
        b_flow, mp_flow, lp_flow = self.write_case(multi_image(elf_image([flow_yaml])), ["FlowK"])
        r_flow = self.run_strict(b_flow, mp_flow, lp_flow)
        self.assertEqual(r_flow["status"], "fail", r_flow)

        # 3. Pinned manifest sha256 mismatch must fail.
        clean_blob = multi_image(elf_image([clean("K")]))
        b_sha, mp_sha, lp_sha = self.write_case(
            clean_blob,
            {"sha256": "0" * 64, "targets": [{"name": "K"}]},
        )
        r_sha = self.run_strict(b_sha, mp_sha, lp_sha)
        self.assertEqual(r_sha["status"], "fail", r_sha)
        self.assertTrue(any("manifest sha256 mismatch" in f for f in r_sha["failures"]), r_sha)

        # 4. Confirmed spill failure takes precedence over missing ocloc_exit (status=fail, not unverified).
        spill_blob = multi_image(elf_image([clean("SpillK", spill=32)]))
        b_sp, mp_sp, lp_sp = self.write_case(spill_blob, ["SpillK"])
        r_sp = ze.strict_g2_receipt(b_sp, mp_sp, lp_sp, None)
        self.assertEqual(r_sp["status"], "fail", r_sp)

    # (g) Legacy scan() + added_spills() + --baseline backward compatibility.
    def test_g_legacy_scan_and_baseline_backward_compat(self):
        # Use legacy spill_mem_size spelling too.
        base_yaml = elf_image([
            "  - name: Spilled\n    execution_env:\n      simd_size: 16\n      spill_mem_size: 32\n",
            clean("Clean"),
        ])
        base = multi_image(base_yaml)
        report_img = multi_image(elf_image([clean("Clean", spill=0)]))
        bpath = self._write("legacy-base.bin", base)
        rpath = self._write("legacy-new.bin", report_img)

        r_base = ze.scan(bpath)
        self.assertEqual(set(r_base), {
            "sha256", "images", "kernels", "spills", "spill_kernels",
            "private_kernels", "thread_buffer_kernels", "resource_kernels",
        })
        self.assertEqual(r_base["spills"], 1)
        self.assertEqual(ze.added_spills(r_base, r_base), [])
        new_report = ze.scan(rpath)
        self.assertEqual(ze.added_spills(new_report, r_base), [])
        self.assertEqual(ze.added_spills(r_base, new_report), [("Spilled", 32, 0)])

        # CLI preserves the report on failure so a baseline can still be saved.
        p1 = subprocess.run([sys.executable, "-B", str(SCRIPT), str(bpath)],
                            capture_output=True, text=True, timeout=30)
        self.assertEqual(p1.returncode, 1, p1.stderr)
        self.assertEqual(json.loads(p1.stdout), r_base)

        # CLI --baseline exit 0 when no new spills; exit 1 when a new/changed spill appears.
        p2 = subprocess.run([sys.executable, "-B", str(SCRIPT), str(rpath), "--baseline", str(bpath)],
                            capture_output=True, text=True, timeout=30)
        self.assertEqual(p2.returncode, 0, p2.stderr)
        j2 = json.loads(p2.stdout)
        self.assertEqual(j2["baseline_sha256"], r_base["sha256"])
        self.assertEqual(j2["new_or_changed"], [])

        p3 = subprocess.run([sys.executable, "-B", str(SCRIPT), str(bpath), "--baseline", str(rpath)],
                            capture_output=True, text=True, timeout=30)
        self.assertEqual(p3.returncode, 1)
        j3 = json.loads(p3.stdout)
        self.assertEqual(j3["new_or_changed"], [["Spilled", 32, 0]])

        # Saved .json baseline file path also works as before.
        bjson = self.tmp / "baseline.json"
        bjson.write_text(json.dumps(new_report), encoding="utf-8")
        p4 = subprocess.run([sys.executable, "-B", str(SCRIPT), str(bpath), "--baseline", str(bjson)],
                            capture_output=True, text=True, timeout=30)
        self.assertEqual(p4.returncode, 1)
        self.assertEqual(json.loads(p4.stdout)["new_or_changed"], [["Spilled", 32, 0]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
