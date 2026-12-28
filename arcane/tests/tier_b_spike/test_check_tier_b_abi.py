#!/usr/bin/env python3
"""Unit test for check_tier_b_abi.py on synthetic .zebin files. No GPU, no oneAPI."""
import contextlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_tier_b_abi as abi  # noqa: E402

KERNEL = "__sycl_kernel_tier_b_rms_norm_row"

ZE_INFO = """\
---
version:         '1.71'
kernels:
  - name:            {name}
    user_attributes:
      reqd_work_group_size: [ 32, 1, 1 ]
    execution_env:
      grf_count:       128
      has_no_stateless_write: true
      required_work_group_size: [ 32, 1, 1 ]
      simd_size:       32
      slm_size:        128
    payload_arguments:
      - arg_type:        arg_bypointer
        offset:          0
        size:            8
        arg_index:       0
        addrmode:        stateless
        addrspace:       global
        access_type:     readwrite
      - arg_type:        arg_byvalue
        offset:          8
        size:            4
        arg_index:       1
    per_thread_payload_arguments:
      - arg_type:        local_id
        offset:          0
        size:            64
{extra}kernels_misc_info:
  - name:            {name}
    args_info:
      - index:           0
        address_qualifier: __global
        type_name:       'float*;8'
...
"""

IMPLICIT = """\
      - arg_type:        private_base_stateless
        offset:          16
        size:            8
"""
PTMB = """\
    per_thread_memory_buffers:
      - type:            scratch
        usage:           spill_fill_space
        size:            4096
"""
BTI = """\
    binding_table_indices:
      - bti_value:       {value}
        arg_index:       0
"""


def ze_info(name=KERNEL, extra=""):
    return ZE_INFO.format(name=name, extra=extra)


def swap(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def zebin(text):
    """A minimal 64-bit ELF for EM_INTELGT holding one .ze_info section."""
    names = b"\0.ze_info\0.shstrtab\0"
    body = text.encode()
    table = 64 + len(body) + len(names)
    ident = b"\x7fELF\x02\x01\x01" + bytes(9)
    header = ident + struct.pack("<HHIQQQIHHHHHH", 1, 205, 1, 0, 0, table, 0, 64, 0, 0, 64, 3, 2)

    def section(name, kind, offset, size):
        return struct.pack("<IIQQQQIIQQ", name, kind, 0, 0, offset, size, 0, 0, 1, 0)

    return (header + body + names + section(0, 0, 0, 0) + section(1, 0xff000011, 64, len(body))
            + section(10, 3, 64 + len(body), len(names)))


class CheckTierBAbi(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def write(self, name, text):
        path = self.dir / name
        path.write_bytes(zebin(text))
        return path

    def run_main(self, a, b, *extra):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = abi.main([str(self.write("a.zebin", a)), str(self.write("b.zebin", b)), *map(str, extra)])
        return code, json.loads(out.getvalue())

    def test_matching(self):
        # A new .ze_info version and other access hints are not an ABI change.
        other = swap(swap(ze_info(), "'1.71'", "'1.74'"), "readwrite", "readonly")
        code, report = self.run_main(ze_info(), other, "--json", self.dir / "r.json")
        self.assertEqual((code, report["diffs"], report["spills"]), (0, [], []))
        self.assertTrue(report["ok"] and report["abi_identical"] and report["explicit_args_identical"]
                        and report["spill_gate_ok"])
        self.assertEqual(report, json.loads((self.dir / "r.json").read_text()))
        args = report["kernels"][KERNEL]["a"]["payload_arguments"]
        self.assertEqual([(a["arg_index"], a["offset"], a["size"], a["is_implicit"]) for a in args],
                         [(0, 0, 8, False), (1, 8, 4, False)])

    def assert_malformed(self, text, message):
        """Two equally broken files must be refused, not found equal."""
        code, report = self.run_main(text, text)
        self.assertEqual(code, 2, report)
        self.assertFalse(report["ok"] or report["abi_identical"] or report["spill_gate_ok"])
        self.assertIn(message, report["error"])

    def test_offset_drift(self):
        code, report = self.run_main(ze_info(), swap(ze_info(), "offset:          8\n", "offset:          16\n"))
        self.assertEqual(code, 1)
        self.assertFalse(report["abi_identical"])
        self.assertTrue(report["explicit_args_identical"] and report["spill_gate_ok"])
        self.assertEqual(report["diffs"], [dict(kernel=KERNEL, section="payload_arguments", entry="arg1",
                                                field="offset", a=8, b=16)])

    def test_implicit_argument_drift(self):
        after = "    per_thread_payload_arguments:"
        added = swap(ze_info(), after, IMPLICIT + after)
        code, report = self.run_main(ze_info(), added)
        self.assertEqual(code, 1)
        self.assertFalse(report["abi_identical"])
        self.assertTrue(report["explicit_args_identical"])
        self.assertEqual([(d["entry"], d["field"], d["a"], d["b"]) for d in report["diffs"]],
                         [("private_base_stateless", "present", False, True)])
        self.assertTrue(report["kernels"][KERNEL]["b"]["payload_arguments"][-1]["is_implicit"])

    def test_explicit_argument_drift(self):
        code, report = self.run_main(ze_info(), swap(ze_info(), "size:            4\n", "size:            8\n"))
        self.assertEqual(code, 1)
        self.assertFalse(report["abi_identical"] or report["explicit_args_identical"])

    def test_spill_fails_even_when_both_sides_match(self):
        cases = {
            "spill_mem_size": swap(ze_info(), "      simd_size:", "      spill_size: 2624\n      simd_size:"),
            "private_mem_size": swap(ze_info(), "      simd_size:", "      private_size: 512\n      simd_size:"),
            "scratch_mem_size": swap(ze_info(), "      simd_size:", "      scratch_size: 256\n      simd_size:"),
            "per_thread_memory_buffers": ze_info(extra=PTMB),
        }
        for field, text in cases.items():
            with self.subTest(field):
                code, report = self.run_main(text, text)
                self.assertEqual(code, 1)
                self.assertTrue(report["abi_identical"])
                self.assertFalse(report["spill_gate_ok"] or report["ok"])
                self.assertIn(field, {s["field"] for s in report["spills"]})
                self.assertEqual({s["source"] for s in report["spills"]}, {"a", "b"})

    def test_source_offset_drift(self):
        text = [swap(ze_info(), "arg_index:       1\n", f"arg_index:       1\n        source_offset:   {n}\n")
                for n in (0, 4)]
        code, report = self.run_main(*text)
        self.assertEqual((code, [(d["entry"], d["field"], d["a"], d["b"]) for d in report["diffs"]]),
                         (1, [("arg1", "source_offset", 0, 4)]))
        self.assertFalse(report["explicit_args_identical"])

    def test_malformed_payload_is_refused(self):
        text = ze_info()
        start, end = text.index("    payload_arguments:"), text.index("    per_thread_payload_arguments:")
        after = "    per_thread_payload_arguments:"
        cases = {
            "payload removed": (text[:start] + text[end:], "missing or empty"),
            "payload empty": (text[:start] + "    payload_arguments:" + "\n" + text[end:], "missing or empty"),
            "null arg_index": (swap(text, "arg_index:       1", "arg_index:"), "arg_byvalue without arg_index"),
            "no arg_index": (swap(text, "        arg_index:       1\n", ""), "arg_byvalue without arg_index"),
            "text arg_index": (swap(text, "arg_index:       1", "arg_index:       one"), "arg_index"),
            "duplicate arg_index": (swap(text, "arg_index:       1", "arg_index:       0"), "[0, 0]"),
            "gap in arg_index": (swap(text, "arg_index:       1", "arg_index:       2"), "[0, 2]"),
            "explicit overlap": (swap(text, "offset:          8\n", "offset:          4\n"), "overlap"),
            "implicit overlap": (swap(text, after, IMPLICIT.replace("16", "8") + after), "overlap"),
            "zero size": (swap(text, "size:            4\n", "size:            0\n"), "size"),
            "negative offset": (swap(text, "offset:          8\n", "offset:          -8\n"), "offset"),
            "no offset": (swap(text, "        offset:          8\n", ""), "offset"),
            "no arg_type": (swap(text, "      - arg_type:        arg_byvalue\n        offset:", "      - offset:"),
                            "missing arg_type"),
            "no addrspace": (swap(text, "        addrspace:       global\n", ""), "without addrspace"),
            "per-thread size": (swap(text, "size:            64", "size:            none"), "size"),
        }
        for name, (broken, message) in cases.items():
            with self.subTest(name):
                self.assert_malformed(broken, message)

    def test_null_index_on_implicit_argument(self):
        after = "    per_thread_payload_arguments:"
        text = swap(ze_info(), after, IMPLICIT + "        arg_index:" + "\n" + after)
        code, report = self.run_main(text, text)
        self.assertEqual((code, report["diffs"]), (0, []))
        self.assertTrue(report["kernels"][KERNEL]["a"]["payload_arguments"][-1]["is_implicit"])

    def test_counters_are_parsed_strictly(self):
        for key in ("spill_size", "spill_mem_size", "private_memory_size", "scratch_mem_size"):
            for value in ("128 # comment", "'128'", "0x80", "-1", "", "true"):
                with self.subTest(key=key, value=value):
                    self.assert_malformed(swap(ze_info(), "      simd_size:",
                                               f"      {key}: {value}\n      simd_size:"),
                                          key)

    def test_spill_fill_space_reports_exact_bytes(self):
        text = swap(ze_info(extra=PTMB), "      simd_size:", "      spill_size: 64\n      simd_size:")
        for spill, source in ((4096, ze_info(extra=PTMB)), (4160, text)):
            code, report = self.run_main(source, source)
            kernel = report["kernels"][KERNEL]["a"]
            self.assertEqual((code, kernel["spill_fill_bytes"], kernel["execution_env"]["spill_mem_size"]),
                             (1, 4096, spill))
            self.assertIn(("spill_mem_size", spill), {(s["field"], s["bytes"]) for s in report["spills"]})
        # Another usage is not a register spill, but still fails the gate as a thread buffer.
        text = ze_info(extra=PTMB.replace("spill_fill_space", "single_space"))
        code, report = self.run_main(text, text)
        self.assertEqual((code, report["kernels"][KERNEL]["a"]["spill_fill_bytes"]), (1, 0))
        self.assertEqual({s["field"] for s in report["spills"]}, {"per_thread_memory_buffers"})

    def test_malformed_thread_buffers_are_refused(self):
        head = "    per_thread_memory_buffers:" + "\n"
        for body, message in (("      - scratch\n", "not a list of maps"),
                              ("      - type:            scratch\n        usage:           spill_fill_space\n", "size"),
                              ("      - type:            scratch\n        size:            64\n", "missing usage")):
            with self.subTest(message):
                self.assert_malformed(ze_info(extra=head + body), message)

    def test_json_parent_is_created(self):
        target = self.dir / "new" / "deep" / "r.json"
        self.assertEqual(self.run_main(ze_info(), ze_info(), "--json", target)[0], 0)
        self.assertTrue(json.loads(target.read_text())["ok"])

    def test_spill_in_ocloc_log(self):
        log = self.dir / "ocloc.log"
        for line, code in (("Build succeeded.", 0), ("Spill memory used = 0 bytes", 0),
                           ("warning: Spill memory used = 5504 bytes for kernel k", 1),
                           ("kernel k compiled SIMD32 allocated 128 regs and spilled around 44", 1)):
            with self.subTest(line):
                log.write_text(line + "\n")
                self.assertEqual(self.run_main(ze_info(), ze_info(), "--ocloc-log", log)[0], code)

    def test_execution_env_and_tables(self):
        for old, new, where in (("grf_count:       128", "grf_count:       256", "grf_count"),
                                ("simd_size:       32", "simd_size:       16", "simd_size"),
                                ("size:            64", "size:            32", "size")):
            with self.subTest(where):
                code, report = self.run_main(ze_info(), swap(ze_info(), old, new))
                self.assertEqual((code, [d["field"] for d in report["diffs"]]), (1, [where]))
        for field in ("offset_to_skip_per_thread_data_load", "inline_data_payload_size"):
            with self.subTest(field):
                text = [swap(ze_info(), "      simd_size:", f"      {field}: {n}\n      simd_size:") for n in (32, 128)]
                code, report = self.run_main(*text)
                self.assertEqual((code, [(d["field"], d["a"], d["b"]) for d in report["diffs"]]), (1, [(field, 32, 128)]))
        code, report = self.run_main(ze_info(extra=BTI.format(value=0)), ze_info(extra=BTI.format(value=1)))
        self.assertEqual((code, [(d["section"], d["field"]) for d in report["diffs"]]),
                         (1, [("binding_table_indices", "bti_value")]))

    def test_kernel_set_and_filter(self):
        # A split module may carry a second kernel; --kernel compares just the exported one.
        text = ze_info()
        start, end = text.index("  - name:"), text.index("kernels_misc_info:")
        both = text[:end] + text[start:end].replace(KERNEL, "other") + text[end:]
        code, report = self.run_main(both, text)
        self.assertEqual((code, report["diffs"][0]["section"], report["diffs"][0]["entry"]), (1, "kernels", "other"))
        self.assertEqual(self.run_main(both, text, "--kernel", KERNEL)[0], 0)
        code, report = self.run_main(both, text, "--kernel", "other")
        self.assertEqual(code, 2)
        self.assertIn("kernel not found: other", report["error"])

    def test_unreadable_input_fails_closed(self):
        good = self.write("good.zebin", ze_info())
        bad = self.dir / "bad.zebin"
        bad.write_bytes(b"not an ELF file")
        for path in (bad, self.dir / "missing.zebin"):
            with self.subTest(path.name), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(abi.main([str(good), str(path)]), 2)


if __name__ == "__main__":
    unittest.main()
