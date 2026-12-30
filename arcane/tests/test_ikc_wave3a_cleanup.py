# SPDX-License-Identifier: Apache-2.0
"""Wave 3A-1 regressions: contracts bypasses, scan UX/policy, plan/compare, core neutrality."""
from array import array
import contextlib
import io
import json
import random
from pathlib import Path
import shlex
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "arcane/tests"))

from tools.ikc import cli, layouts, offline  # noqa: E402
from test_ikc_offline_profiles import FIXTURES, elf_note, make_elf64, mp_pack  # noqa: E402

contracts = cli.profile("intel-xe").contracts
UNMEASURED = contracts.UNMEASURED


def run_cli(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli.main(argv, root=ROOT)
    return code, buf.getvalue()


class ContractsBypassRegressionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.layouts = [{"layout_id": "L", "status": "stable"}]
        self.oracles = [{"oracle_id": "O", "mode": "EXACT", "oracle_kind": "arithmetic",
                         "reference_arithmetic_bound": True, "lossless": True, "status": "stable"}]
        self.data = dict(name="k", numerics_mode="EXACT", oracle_id="O", layout_id="L",
                         oracle_kind="arithmetic", nan_policy="preserve", fma_policy="never",
                         input_domain="finite", tail_policy="reject", reference_arithmetic_bound=True,
                         workload_buckets=["x"], temp_device_scratch_bytes=0, temp_host_scratch_bytes=0)

    def check(self, data=None, layouts=None, oracles=None, conformance=False):
        (self.root / "layouts_v0.json").write_text(json.dumps({"layouts": self.layouts if layouts is None else layouts}))
        (self.root / "oracles_v0.json").write_text(json.dumps({"oracles": self.oracles if oracles is None else oracles}))
        path = self.root / "a_g0_manifest.json"
        path.write_text(json.dumps(self.data if data is None else data))
        return contracts.validate(path, self.root / "layouts_v0.json", self.root / "oracles_v0.json",
                                  conformance=conformance)

    def test_canonical_id_resolution_and_collisions(self):
        layouts = [{"layout_id": "q8_0_planar_v0", "canonical_id": "ikc:layout/q8_0-planar@1",
                    "status": "experimental"}]
        self.assertTrue(self.check(dict(self.data, layout_id="ikc:layout/q8_0-planar@1"),
                                   layouts=layouts)["ok"])
        with self.assertRaises(ValueError):
            contracts._entries({"layouts": [
                {"layout_id": "A", "canonical_id": "shared"},
                {"layout_id": "B", "canonical_id": "shared"},
            ]}, "layout")
        with self.assertRaises(ValueError):
            contracts._entries({"layouts": [
                {"layout_id": "A", "canonical_id": "B"},
                {"layout_id": "B"},
            ]}, "layout")
        real = contracts._registry(ROOT / "arcane/include/kernels/registry/q8_0_planar_g0_manifest.json",
                                   "layout", None)
        self.assertEqual(real["ikc:layout/q8_0-planar@1"]["layout_id"], "q8_0_planar_v0")

    def test_alias_equality_and_oracle_bound_cross_check(self):
        b_oracle = [{"oracle_id": "O", "mode": "BOUNDED", "lossless": False, "status": "stable",
                     "task_gate_id": "T", "rel_l2_bound": 0.01, "max_abs_bound": 0.05}]
        b_data = dict(self.data, numerics_mode="BOUNDED", lossless=False, task_gate_id="T",
                      rel_l2_bound=0.01, max_abs_bound=0.05)
        self.assertTrue(self.check(b_data, oracles=b_oracle)["ok"])
        self.assertFalse(self.check(dict(b_data, rel_l2=0.2, rel_l2_bound=0.01), oracles=b_oracle)["ok"])
        self.assertFalse(self.check(dict(b_data, max_abs=0.01, max_abs_bound=0.05), oracles=b_oracle)["ok"])
        # Alias matching each other must STILL match the resolved oracle bound.
        self.assertFalse(self.check(dict(b_data, rel_l2=0.02, rel_l2_bound=0.02), oracles=b_oracle)["ok"])
        self.assertFalse(self.check(dict(b_data, rel_l2_bound=0.02), oracles=b_oracle)["ok"])

        l_oracle = [{"oracle_id": "O", "mode": "LOSSY", "lossless": False, "status": "experimental",
                     "task_gate_id": "T", "error_bound": 0.05}]
        l_data = dict(name="k", numerics_mode="LOSSY", oracle_id="O", layout_id="L",
                      oracle_kind="arithmetic", lossless=False, act_dtype="i8", error_bound=0.05,
                      task_gate_id="T", status="experimental", input_domain="finite",
                      tail_policy="reject", workload_buckets=["x"],
                      temp_device_scratch_bytes=0, temp_host_scratch_bytes=0)
        self.assertTrue(self.check(l_data, oracles=l_oracle)["ok"])
        self.assertFalse(self.check(dict(l_data, error_bound=0.2), oracles=l_oracle)["ok"])

    def test_task_gate_id_matching_and_fake_rejection(self):
        l_oracle = [{"oracle_id": "O", "mode": "LOSSY", "lossless": False, "status": "experimental",
                     "task_gate_id": "real_gate", "error_bound": 0.05}]
        base = dict(name="k", numerics_mode="LOSSY", oracle_id="O", layout_id="L",
                    oracle_kind="arithmetic", lossless=False, act_dtype="i8", error_bound=0.05,
                    input_domain="finite", tail_policy="reject", workload_buckets=["x"],
                    temp_device_scratch_bytes=0, temp_host_scratch_bytes=0)
        self.assertTrue(self.check(dict(base, status="experimental", task_gate_id="real_gate"),
                                   oracles=l_oracle)["ok"])
        self.assertFalse(self.check(dict(base, status="experimental", task_gate_id="fake_gate"),
                                    oracles=l_oracle)["ok"])
        no_gate_oracle = [{"oracle_id": "O", "mode": "BOUNDED", "lossless": False,
                           "status": "experimental"}]
        b_base = dict(self.data, numerics_mode="BOUNDED", lossless=False, task_gate_id="invented",
                      rel_l2_bound=0.1, max_abs_bound=0.2)
        self.assertFalse(self.check(dict(b_base, status="draft"), oracles=no_gate_oracle,
                                    conformance=False)["ok"])
        unmeasured_oracle = [dict(no_gate_oracle[0], error_bound_status=UNMEASURED)]
        self.assertTrue(self.check(dict(b_base, status="draft"), oracles=unmeasured_oracle,
                                   conformance=False)["ok"])
        self.assertFalse(self.check(dict(b_base, status="draft"), oracles=unmeasured_oracle,
                                    conformance=True)["ok"])
        self.assertFalse(self.check(dict(b_base, status="stable"), oracles=unmeasured_oracle,
                                    conformance=False)["ok"])

    def test_stable_requires_stable_oracle_and_layout_all_modes(self):
        for mode in ("EXACT", "BOUNDED"):
            extra = {} if mode == "EXACT" else dict(lossless=False, task_gate_id="T", rel_l2_bound=0.1,
                                                    max_abs_bound=0.2)
            data = dict(self.data, numerics_mode=mode, status="stable", **extra)
            orc = dict(self.oracles[0], mode=mode, **extra)
            self.assertTrue(self.check(data, oracles=[orc])["ok"], mode)
            self.assertFalse(self.check(data, oracles=[dict(orc, status="experimental")])["ok"], mode)
            self.assertFalse(self.check(data, oracles=[orc],
                                        layouts=[{"layout_id": "L", "status": "experimental"}])["ok"], mode)
        # LOSSY with a stable gated oracle but an experimental layout.
        l_oracle = [{"oracle_id": "O", "mode": "LOSSY", "lossless": False, "status": "stable",
                     "task_gate_id": "T", "error_bound": 0.05}]
        l_data = dict(name="k", numerics_mode="LOSSY", oracle_id="O", layout_id="L",
                      oracle_kind="arithmetic", lossless=False, act_dtype="i8", error_bound=0.05,
                      task_gate_id="T", status="stable", input_domain="finite",
                      tail_policy="reject", workload_buckets=["x"],
                      temp_device_scratch_bytes=0, temp_host_scratch_bytes=0)
        self.assertTrue(self.check(l_data, oracles=l_oracle)["ok"])
        self.assertFalse(self.check(l_data, layouts=[{"layout_id": "L", "status": "draft"}],
                                    oracles=l_oracle)["ok"])

    def assert_error(self, result, text):
        self.assertFalse(result["ok"], result)
        self.assertIn(text, "\n".join(result["errors"]))

    def test_nested_bindings_inherit_stable(self):
        oracles = self.oracles + [{"oracle_id": "E", "status": "experimental"}]
        tables = self.layouts + [{"layout_id": "E", "status": "experimental"}]
        for field, kind in (("oracle_id", "oracle"), ("layout_id", "layout")):
            message = f"non-stable {kind}"
            for nested in ({field: "E"}, [{"deep": {field: "E"}}], {field: "E", "status": "deprecated"},
                           {"status": "experimental", "inner": {field: "E"}}):
                result = self.check(dict(self.data, status="stable", bindings=nested), tables, oracles)
                self.assert_error(result, message)
            # The same omission under a non-stable object, and an open declaration, are both honest.
            self.assertTrue(self.check(dict(self.data, bindings={field: "E"}), tables, oracles)["ok"])
            self.assertTrue(self.check(dict(self.data, status="stable",
                                            bindings={field: "E", "status": "experimental"}), tables, oracles)["ok"])
            # An enclosing stable object counts even if the manifest itself is not stable.
            self.assert_error(self.check(dict(self.data, group={"status": "stable", "b": {field: "E"}}),
                                         tables, oracles), message)
        self.assertTrue(self.check(dict(self.data, status="stable", b={"oracle_id": "O", "layout_id": "L"}))["ok"])
        # A nested stable claim without its own IDs rests on the enclosing oracle and layout.
        self.assert_error(self.check(dict(self.data, layout_id="E", b={"status": "stable"}), tables),
                          "$.b: stable entry cannot reference non-stable layout")
        self.assert_error(self.check(dict(self.data, oracle_id="E", b={"status": "stable"}), oracles=oracles),
                          "$.b: stable entry cannot reference non-stable oracle")

    def test_nested_task_gate_without_oracle_id(self):
        self.assert_error(self.check(dict(self.data, b={"task_gate_id": "fake"})), "$.b: unregistered or fake")
        gated = [dict(self.oracles[0], task_gate_id="T")]
        self.assertTrue(self.check(dict(self.data, b={"task_gate_id": "T"}), oracles=gated)["ok"])
        self.assert_error(self.check(dict(self.data, b={"task_gate_id": "fake"}), oracles=gated), "$.b: task_gate_id")
        unmeasured = [dict(self.oracles[0], status="experimental", error_bound_status=UNMEASURED)]
        data = dict(self.data, b={"task_gate_id": "declared"})
        self.assertTrue(self.check(data, oracles=unmeasured)["ok"])
        self.assertFalse(self.check(data, oracles=unmeasured, conformance=True)["ok"])
        self.assert_error(self.check(dict(self.data, b={"task_gate_id": "declared", "status": "stable"}),
                                     oracles=unmeasured), "$.b: unregistered or fake")

    def test_stable_oracles_pin_their_bounds(self):
        exact = self.oracles[0]
        bounded = dict(oracle_id="O", mode="BOUNDED", lossless=False, status="stable", task_gate_id="T",
                       rel_l2_bound=0.1, max_abs=0.2)
        lossy = dict(oracle_id="O", mode="LOSSY", lossless=False, status="stable", task_gate_id="T", error_bound=0.1)
        for entry, required in ((exact, ("reference_arithmetic_bound", "lossless")),
                                (bounded, ("rel_l2_bound", "max_abs", "task_gate_id")),
                                (lossy, ("error_bound", "task_gate_id"))):
            contracts._entries({"oracles": [entry]}, "oracle")
            for key in required:
                partial = {k: v for k, v in entry.items() if k != key}
                with self.subTest(mode=entry["mode"], missing=key), self.assertRaises(ValueError):
                    contracts._entries({"oracles": [partial]}, "oracle")
        contracts._entries({"oracles": [dict(bounded, status="experimental", task_gate_id=None, rel_l2_bound=0)]}, "oracle")
        contracts._entries({"oracles": [{"oracle_id": "O", "mode": "EXACT", "oracle_kind": "byte_bijection",
                                         "status": "stable"}]}, "oracle")
        # A stable oracle without an explicit mode is rejected at registry load time.
        data = dict(self.data, numerics_mode="BOUNDED", lossless=False, task_gate_id="T", rel_l2=0.9, max_abs=9)
        result = self.check(data, oracles=[{"oracle_id": "O", "status": "stable", "task_gate_id": "T"}])
        self.assert_error(result, "stable oracle requires explicit mode")

    def test_registry_canonical_id_aliases_and_exact_numbers(self):
        for bad in ("", "  ", 7, ["L"], False):
            with self.subTest(canonical_id=bad), self.assertRaises(ValueError):
                contracts._entries({"layouts": [{"layout_id": "L", "canonical_id": bad}]}, "layout")
        contracts._entries({"layouts": [{"layout_id": "L", "canonical_id": None}]}, "layout")
        for alias in ("rel_l2", "max_abs"):
            with self.assertRaises(ValueError):
                contracts._entries({"oracles": [{"oracle_id": "O", alias: 0.1, alias + "_bound": 0.2}]}, "oracle")
        same = contracts._same_number
        self.assertFalse(same(10**18, 10**18 + 1))
        self.assertTrue(same(1, 1.0) and same(1e-3, 0.001))
        self.assertFalse(same(True, 1) or same("1", 1) or same(None, None))


class SpillWarnPolicyTests(unittest.TestCase):
    def test_intel_spills_fail_scratch_private_ptmb_warn(self):
        mod = cli.profile("intel-xe")
        prefix = b"kernels:\n  - name: k\n    execution_env:\n      simd_size: 16\n"
        for extra in (b"      scratch_size: 16\n", b"      private_size: 8\n"):
            code, row = mod.probe(prefix + extra)
            self.assertEqual((code, row["status"]), (0, "warn"))
        ptmb = prefix + b"    per_thread_memory_buffers:\n      - type: 1\n        usage: scratch\n        size: 16\n"
        self.assertEqual(mod.probe(ptmb)[1]["status"], "warn")
        self.assertEqual(mod.probe(prefix)[1]["status"], "pass")
        code, row = mod.probe(prefix + b"      spill_size: 4\n      scratch_size: 16\n")
        self.assertEqual((code, row["status"]), (1, "fail"))

    def test_amd_spills_fail_private_scratch_warns(self):
        mod = cli.profile("amd-rocm")
        for fields, want_code, want_status in (
            ({"private_segment_fixed_size": 32}, 0, "warn"),
            ({"vgpr_spill_count": 2}, 1, "fail"),
            ({}, 0, "pass"),
        ):
            k = {".name": "k", ".sgpr_spill_count": 0, ".vgpr_spill_count": 0,
                 ".private_segment_fixed_size": 0}
            k.update({("." + key): val for key, val in fields.items()})
            blob = make_elf64([(".note", 7, elf_note(b"AMDGPU", 32, mp_pack({"amdhsa.kernels": [k]})))])
            code, row = mod.probe(blob)
            self.assertEqual((code, row["status"]), (want_code, want_status))

    def test_nvidia_spills_fail_stack_warns_and_vulkan_spills_fail(self):
        mod = cli.profile("nvidia-cuda")
        stack_only = (b"ptxas info    : Function properties for k\n"
                      b"    64 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
                      b"ptxas info    : Used 32 registers\n")
        self.assertEqual(mod.probe(stack_only)[:1], (0,))
        self.assertEqual(mod.probe(stack_only)[1]["status"], "warn")
        spilling = stack_only.replace(b"0 bytes spill stores", b"8 bytes spill stores")
        self.assertEqual(mod.probe(spilling)[:1], (1,))

        vk = cli.profile("vulkan")
        self.assertEqual(vk.probe(json.dumps({"stats": {"Spill Count": 2}}).encode())[:1], (1,))
        self.assertEqual(vk.probe(json.dumps({"stats": {"Spill Count": 0}}).encode())[:1], (0,))

    def test_scan_human_summary_json_and_sarif_levels(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            # Intel scratch-only ze_info metadata -> warn (exit 0), SARIF warning.
            warn_file = work / "warn.txt"
            warn_file.write_bytes(b"kernels:\n  - name: warn_k\n    execution_env:\n      simd_size: 16\n"
                                  b"      scratch_size: 32\n")
            sarif = work / "warn.sarif"
            code, human = run_cli(["scan", str(warn_file), "--sarif", str(sarif)])
            self.assertEqual(code, 0)
            first = human.splitlines()[0]
            self.assertTrue(first.startswith("WARN [intel-xe] "), first)
            self.assertIn("kernels=1", first)
            self.assertIn("spills=0", first)
            self.assertIn("scratch_warn=1", first)
            self.assertIn(f"({warn_file})", first)
            self.assertEqual(len(human.splitlines()), 2)
            self.assertTrue(human.splitlines()[1].startswith("  "))
            self.assertIn("warn_k", human.splitlines()[1])
            self.assertEqual(json.loads(sarif.read_text())["runs"][0]["results"][0]["level"], "warning")

            code, out = run_cli(["scan", str(warn_file), "--json"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["status"], "warn")

            # Spiller first, then scratch warnings in the indented lines.
            spill_file = work / "mix.txt"
            spill_file.write_bytes(b"kernels:\n"
                                   b"  - name: scratch_only\n    execution_env:\n      simd_size: 16\n"
                                   b"      scratch_size: 16\n"
                                   b"  - name: spiller_k\n    execution_env:\n      simd_size: 16\n"
                                   b"      spill_size: 8\n")
            code, human = run_cli(["scan", str(spill_file)])
            self.assertEqual(code, 1)
            self.assertTrue(human.startswith("FAIL [intel-xe]"), human)
            lines = human.splitlines()
            self.assertEqual(len(lines), 3)
            self.assertIn("spiller_k", lines[1])
            self.assertIn("scratch_only", lines[2])

            # Unsupported -> UNSUPPORTED [profile] <reason> and SARIF warning level.
            spv = work / "raw.spv"
            spv.write_bytes(b"\x03\x02\x23\x07" + bytes(16))
            code, human = run_cli(["scan", str(spv), "--profile", "vulkan", "--sarif", str(sarif)])
            self.assertEqual(code, 5)
            self.assertTrue(human.startswith("UNSUPPORTED [vulkan] "), human)
            self.assertEqual(json.loads(sarif.read_text())["runs"][0]["results"][0]["level"], "warning")

            # AMD and NVIDIA scan --json integration.
            code, out = run_cli(["scan", str(FIXTURES / "amd_clean.hsaco"), "--profile", "amd-rocm", "--json"])
            self.assertEqual((code, json.loads(out)["status"]), (0, "pass"))
            code, out = run_cli(["scan", str(FIXTURES / "ptxas_spill.log"), "--profile", "nvidia-cuda", "--json"])
            self.assertEqual((code, json.loads(out)["status"]), (1, "fail"))

    def test_probe_ambiguity_never_passes(self):
        unsupported = {"value": None, "status": "unsupported"}
        code, row = cli.profile("intel-xe").probe(b"build log \xff\xfe")
        self.assertEqual((code, row["status"], row["spill_bytes"]), (5, "unsupported", unsupported))
        self.assertEqual(row["error"], "invalid UTF-8 in text artifact")

        def amd(**fields):
            kernel = {".name": "k", **fields}
            payload = mp_pack({"amdhsa.kernels": [kernel]})
            return cli.profile("amd-rocm").probe(make_elf64([(".note", 7, elf_note(b"AMDGPU", 32, payload))]))

        code, row = amd(**{".sgpr_spill_count": 0, "SGPRSpillCount": 2})
        self.assertEqual(code, 5)
        self.assertIn("conflicting alias metadata values", row["error"])
        self.assertEqual(amd(**{".sgpr_spill_count": 0, "SGPRSpillCount": 0})[0], 0)
        code, row = amd(**{".private_segment_fixed_size": 64})
        self.assertEqual((code, row["status"], row["spill_bytes"]), (0, "warn", unsupported))
        self.assertIsNone(row["kernels"][0]["spill_bytes"])

        log = ("ptxas info    : Function properties for k\n    0 bytes stack frame, 0 bytes spill stores, "
               "0 bytes spill loads\nptxas info    : Used 32 registers\n")
        cuobj = "Function k:\n  REG:32 STACK:0 LOCAL:0\n"
        cuda = cli.profile("nvidia-cuda")
        for text, metrics in ((log, ("0 bytes spill stores", "0 bytes spill loads", "0 bytes stack frame",
                                     "Used 32 registers")), (cuobj, ("REG:32", "STACK:0", "LOCAL:0"))):
            self.assertEqual(cuda.probe(text.encode())[0], 0)
            for metric in metrics:
                doubled = text.replace(metric, metric + ", " + metric.replace("0", "8"))
                with self.subTest(metric=metric):
                    self.assertEqual(cuda.probe(doubled.encode())[0], 5)
        self.assertEqual(cuda.probe((log + "0 bytes lmem, 8 bytes lmem\n").encode())[0], 1)

    def test_vulkan_sibling_telemetry_and_scratch(self):
        def vk(doc):
            return cli.profile("vulkan").probe(json.dumps(doc).encode())

        clean = {"stats": {"Spill Count": 0}}
        for key in ("spill_count", "Spill Bytes", "scratch_memory_size"):
            for doc in ({"pipelines": [{key: 2, **clean}]}, {"executables": [{key: 2, **clean}]},
                        {"pipelines": [{key: 2, "executables": [clean]}]},
                        {"pipelines": [{"executables": [{key: 2, **clean}]}]}, {key: 2, **clean}):
                with self.subTest(doc=doc):
                    self.assertEqual(vk(doc)[0], 5)
        unsupported = {"value": None, "status": "unsupported"}
        self.assertEqual(vk(clean)[1]["scratch_bytes"], unsupported)
        scratch = {"stats": {"Spill Count": 0, "Scratch Memory Size": 64}}
        code, row = vk({"pipelines": [clean, scratch, scratch]})
        self.assertEqual((code, row["status"], row["spills"], row["scratch_warnings"]), (0, "warn", 0, 2))
        self.assertEqual(row["scratch_bytes"], {"value": None, "status": "warn"})
        self.assertEqual(vk({"pipelines": [scratch, scratch]})[1]["scratch_bytes"], {"value": 128, "status": "warn"})
        self.assertEqual(row["spill_bytes"], unsupported)
        self.assertEqual(vk({"stats": {"Spill Count": 0, "Scratch Memory Size": 0}})[1]["status"], "pass")
        self.assertEqual(vk({"stats": {"Spill Count": 1, "Scratch Memory Size": 64}})[0], 1)
        for bad in (True, -1, 1.5, "64", 1 << 64):
            self.assertEqual(vk({"stats": {"Spill Count": 0, "Scratch Memory Size": bad}})[0], 5)

    def test_scan_summary_reports_causes(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "log"
            path.write_bytes(b"irrelevant")
            for name in cli.profiles():
                code, row = cli.profile(name).probe(b"irrelevant", 3)
                self.assertEqual((code, row["spills"], row["scratch_warnings"]), (1, 0, 0), name)
                code, human = run_cli(["scan", str(path), "--profile", name, "--exit-code", "3"])
                self.assertEqual(code, 1)
                self.assertIn("spills=0", human)
                self.assertIn(row["error"], human)
            # A backend that reports no counts at all must not gain a spill either.
            self.assertIn("spills=0", offline.format_scan(1, dict(status="fail", error="boom", spill_bytes=None), "x"))
            path.write_text("kernels:\n  - name: k\n    execution_env:\n      simd_size: 0\n")
            _, human = run_cli(["scan", str(path)])
            self.assertEqual(human.splitlines()[1], "  k: simd_size=0")
            path.write_text("spill: 4, spill: 8\nspill: 16\nBuild succeeded.\n")
            _, human = run_cli(["scan", str(path)])
            lines = human.splitlines()
            self.assertIn("diagnostics=3 spills=3", lines[0])
            self.assertIn("compiler diagnostic", lines[0])
            self.assertNotIn("kernels=", lines[0])
            self.assertEqual(lines[1:], ["  line 1: diagnostics=2 spill_bytes=12", "  line 2: diagnostics=1 spill_bytes=16"])


class PlanCompareAndNeutralityTests(unittest.TestCase):
    def _plan_args(self, seed=7):
        return ["plan", "--host-id", "h", "--driver-version", "d", "--compiler-version", "c",
                "--oracle-id", "o", "--profile-id", "intel-xe", "--buckets", "b0,b1",
                "--aa-samples", '{"b0": [0.999, 1, 1.001], "b1": [0.999, 1, 1.001]}',
                "--baseline-sha256", "a" * 64, "--order-seed", str(seed)]

    def test_plan_generation_validation_and_verify_round_trip(self):
        code, out1 = run_cli(self._plan_args(7))
        self.assertEqual(code, 0, out1)
        plan = json.loads(out1)
        self.assertEqual(plan["schema"], "ikc.plan.v1")
        code2, out2 = run_cli(self._plan_args(7))
        self.assertEqual(out1, out2)
        rng = random.Random(7)
        self.assertEqual(plan["block_order"],
                         [rng.choice(("ABBA", "BAAB")) for _ in plan["block_order"]])
        self.assertIn("ABBA", plan["block_order"])
        self.assertIn("BAAB", plan["block_order"])

        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            plan_path = work / "plan.json"
            plan_path.write_text(json.dumps(plan))
            code, val = run_cli(["plan", "--validate", str(plan_path)])
            self.assertEqual(code, 0, val)
            self.assertEqual(json.loads(val)["plan_sha256"], plan["plan_sha256"])

            bad = dict(plan, order_seed=999)
            bad_path = work / "bad.json"
            bad_path.write_text(json.dumps(bad))
            code, val = run_cli(["plan", "--validate", str(bad_path)])
            self.assertNotEqual(code, 0)

            # Round-trip into verify using the preregistered block_order and buckets.
            n = len(plan["buckets"])
            identity = {k: plan[k] for k in ("host_id", "driver_version", "compiler_version",
                                            "oracle_id", "profile_id", "baseline_artifact_sha256",
                                            "timing_domain")}
            native = [10.0] * (2 * n)
            cand = [9.0] * (2 * n)
            ev = dict(identity, native=native, candidate=cand,
                      buckets=plan["buckets"], block_order=plan["block_order"])
            rec = dict(plan=plan, plan_sha256=plan["plan_sha256"], evidence=ev,
                       evidence_sha256=offline._digest(ev))
            rec_path = work / "receipt.json"
            rec_path.write_text(json.dumps(rec))
            code, out = run_cli(["verify", str(rec_path), "--plan-sha256", plan["plan_sha256"]])
            self.assertEqual(code, 0, out)
            self.assertTrue(json.loads(out)["ok"])

            # Relabeled buckets or another block order are not the preregistered experiment.
            for key in ("buckets", "block_order"):
                other = dict(ev, **{key: plan[key][::-1]})
                rec_path.write_text(json.dumps(dict(rec, evidence=other, evidence_sha256=offline._digest(other))))
                code, out = run_cli(["verify", str(rec_path)])
                self.assertEqual(code, 1)
                self.assertIn(f"{key} differs from the preregistered plan", out)
            rec_path.write_text(json.dumps(rec))

            # Compare verify outputs (receipt bucket maps) in JSON and Markdown.
            rec2 = dict(rec, evidence=dict(ev))
            rec2["evidence"] = dict(ev, candidate=[10.6] * (2 * n))
            rec2["evidence_sha256"] = offline._digest(rec2["evidence"])
            rec2_path = work / "receipt2.json"
            rec2_path.write_text(json.dumps(rec2))
            code, cmp_json = run_cli(["compare", str(rec_path), str(rec2_path), "--json"])
            self.assertNotEqual(code, 0, cmp_json)
            self.assertTrue(json.loads(cmp_json)["regressed_buckets"])
            code, cmp_md = run_cli(["compare", str(rec_path), str(rec_path), "--md"])
            self.assertEqual(code, 0)
            self.assertIn("| Bucket |", cmp_md)

    def test_compare_scan_reports(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            base_p, cand_p = work / "base.json", work / "cand.json"
            code, b_out = run_cli(["scan", str(FIXTURES / "ptxas_clean.log"), "--profile", "nvidia-cuda", "--json"])
            base_p.write_text(b_out)
            code, c_out = run_cli(["scan", str(FIXTURES / "ptxas_spill.log"), "--profile", "nvidia-cuda", "--json"])
            cand_p.write_text(c_out)
            code, out = run_cli(["compare", str(base_p), str(cand_p), "--json"])
            self.assertNotEqual(code, 0)
            self.assertTrue(json.loads(out)["new_spills"])
            code, md = run_cli(["compare", str(base_p), str(cand_p), "--md"])
            self.assertIn("| Metric | Baseline | Candidate |", md)
            code, same = run_cli(["compare", str(base_p), str(base_p), "--json"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(same)["status"], "pass")

    def compare(self, baseline, candidate):
        with tempfile.TemporaryDirectory() as td:
            paths = [Path(td, name) for name in ("b.json", "c.json")]
            for path, doc in zip(paths, (baseline, candidate)):
                path.write_text(json.dumps(doc))
            code, out = run_cli(["compare", *map(str, paths), "--json"])
            return code, json.loads(out)

    def test_compare_rejects_unrecognized_inputs(self):
        scan = dict(status="pass", profile_id="p")
        for docs in (({}, {}), ([], []), ({"ok": True}, {"ok": True}), (scan, {}), ({"status": "pass"},) * 2,
                     (scan, dict(scan, profile_id="q")), ({"buckets": {"b": {}}},) * 2,
                     (scan, dict(scan, kernels="none"))):
            with self.subTest(docs=docs):
                code, row = self.compare(*docs)
                self.assertNotEqual(code, 0)
                self.assertIn("error", row)

    def test_compare_status_regressions(self):
        def receipt(status):
            return {"buckets": {"a": {"status": "pass"}, **({"b": {"status": status}} if status else {})}}

        for status in ("fail", "inconclusive", "unsupported", "skipped", "native_fallback", None):
            code, row = self.compare(receipt("pass"), receipt(status))
            self.assertEqual((code, row.get("regressed_buckets")), (1, ["b"]), status)
        self.assertEqual(self.compare(receipt("skipped"), receipt("native_fallback"))[0], 0)
        for before in ("pass", "warn"):
            for after in ("fail", "unsupported"):
                code, row = self.compare(dict(status=before, profile_id="p"), dict(status=after, profile_id="p"))
                self.assertEqual((code, row.get("status")), (1, "fail"), (before, after))
                self.assertTrue(row["new_spills"])

    def test_compare_log_diagnostics(self):
        def log(*sizes):
            return dict(status="fail", profile_id="p", diagnostics=[dict(line=1, bytes=n) for n in sizes])

        for before, after, want in (((4,), (4, 4), 1), ((4,), (8,), 1), ((8,), (4, 4), 1), ((4, 4), (4,), 0),
                                    ((4,), (4, 0), 0)):
            code, row = self.compare(log(*before), log(*after))
            self.assertEqual((code, bool(row["new_spills"])), (want, bool(want)), (before, after))

    def test_plan_validation_hardening(self):
        code, out = run_cli(self._plan_args(7) + ["--max-n-pairs", "16"])
        self.assertEqual(code, 0, out)
        plan = json.loads(out)
        plan.pop("plan_sha256")

        def validate(sha=True, **change):
            payload = dict(plan, **change)
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "plan.json"
                path.write_text(json.dumps(dict(payload, plan_sha256=offline._digest(payload)) if sha else payload))
                code, out = run_cli(["plan", "--validate", str(path)])
            return code, json.loads(out)

        self.assertEqual(validate()[0], 0)
        self.assertEqual(validate(sha=False), (1, dict(ok=False, error="missing plan_sha256",
                                                       errors=["missing plan_sha256"])))
        n = len(plan["block_order"])
        bad = [dict(buckets=v) for v in ([], "b0", [{}] * n, [""] * n, [1] * n, None)]
        bad += [dict(max_n_pairs=v) for v in (5, 2 * n - 1, True, 0)]
        for vals in ([1, 1, 1], [[1, 1], [2, 2], [3, 3]], [0.9, 1], [True, 0.9, 1.1], [0, 1, 1.1], [-1, 1, 1.1],
                     [[1, 0], 1, 1.1], [[1, True], 1, 1.1], [[1], 1, 1.1], [[1e308, 1e-308], 1, 1.1], ["inf", 1, 1.1],
                     [None, 1, 1.1], [{}, 1, 1.1], 5):
            bad.append(dict(aa_samples={"b0": vals, "b1": [0.999, 1, 1.001]}))
        for change in bad:
            with self.subTest(change=change):
                code, row = validate(**change)
                self.assertNotEqual(code, 0)
                self.assertIn("error", row)

    def test_layout_buffers_and_external_command_are_bounded(self):
        raw = layouts.generate_raw("q8_0-planar", "Q8_0", 1, 64)
        self.assertEqual(len(raw), 68)
        packed = layouts.pack("q8_0-planar", "Q8_0", raw, 1, 64)
        self.assertEqual(layouts.pack("q8_0-planar", "Q8_0", array("H", raw), 1, 64), packed)
        with self.assertRaises(ValueError):
            layouts.pack("q8_0-planar", "Q8_0", array("H", [0] * 68), 1, 64)

        def external(body):
            with tempfile.TemporaryDirectory() as td:
                script = Path(td) / "cmd.py"
                script.write_text("import sys\nfrom pathlib import Path\n" + body)
                code, out = run_cli(["check-layout", "q8_0-planar", "--cmd",
                                     shlex.join([sys.executable, "-I", str(script)])])
            return code, out

        code, out = external("Path(sys.argv[6]).write_bytes(bytes(1 << 20))\n")
        self.assertEqual(code, 1)
        self.assertIn("output is larger than the expected", out)
        noisy = "for s in (sys.stdout, sys.stderr): s.write('x' * (1 << 20))\nsys.exit('last words')\n"
        code, out = external(noisy)
        self.assertEqual(code, 1)
        self.assertIn("last words", out)
        status, tail = layouts._run_bounded([sys.executable, "-c", "import sys\n" + noisy], 60)
        self.assertEqual((status, len(tail)), (1, layouts.MAX_CAPTURE))

    def test_zero_arcane_paths_outside_bindings_and_layout_wiring(self):
        for path in (ROOT / "tools/ikc").rglob("*"):
            if path.suffix not in (".py", ".json"):
                continue
            rel = path.relative_to(ROOT / "tools/ikc")
            if rel.parts[0] == "bindings" or "__pycache__" in rel.parts:
                continue
            self.assertNotIn("arcane/", path.read_text(encoding="utf-8"), str(path))
        code, out = run_cli(["check-layout", "--list"])
        self.assertEqual(code, 0, out)
        self.assertIn("layouts", json.loads(out))


class R2DeltaRegressionTests(unittest.TestCase):
    def test_contracts_r2_delta_fixes(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            layouts_p = work / "layouts_v0.json"
            oracles_p = work / "oracles_v0.json"
            manifest_p = work / "m_g0_manifest.json"
            layouts_p.write_text(json.dumps({"layouts": [{"layout_id": "L", "status": "stable"}]}))
            base = dict(name="m", oracle_id="O", layout_id="L", numerics_mode="EXACT",
                        oracle_kind="arithmetic", reference_arithmetic_bound=True, lossless=True,
                        nan_policy="preserve", fma_policy="never", tail_policy="reject",
                        input_domain="all", workload_buckets=["x"],
                        temp_device_scratch_bytes=0, temp_host_scratch_bytes=0)

            def val(data, oracles):
                oracles_p.write_text(json.dumps({"oracles": oracles}))
                manifest_p.write_text(json.dumps(data))
                return contracts.validate(manifest_p, layouts_p, oracles_p)

            # Mode-less stable oracle rejected.
            self.assertFalse(val(base, [{"oracle_id": "O", "status": "stable"}])["ok"])
            # Nested bound override without oracle_id rejected against inherited BOUNDED oracle.
            b_oracle = [{"oracle_id": "O", "mode": "BOUNDED", "lossless": False, "status": "stable",
                         "task_gate_id": "T", "rel_l2_bound": 0.1, "max_abs_bound": 0.2}]
            b_data = dict(base, status="stable", numerics_mode="BOUNDED", lossless=False,
                          task_gate_id="T", rel_l2_bound=0.1, max_abs_bound=0.2,
                          bindings=[{"rel_l2_bound": 0.9}])
            self.assertFalse(val(b_data, b_oracle)["ok"])
            # Implicit-stable LOSSY binding waiver rejected.
            l_oracle = [{"oracle_id": "O", "mode": "LOSSY", "lossless": False, "status": "stable",
                         "task_gate_id": "T", "error_bound": 0.1}]
            l_data = dict(base, status="stable", numerics_mode="LOSSY", act_dtype="i8",
                          lossless=False, task_gate_id="T", error_bound=0.1,
                          bindings=[{"mode": "LOSSY", "lossless": False,
                                     "task_gate_policy": "waived_with_rationale"}])
            self.assertFalse(val(l_data, l_oracle)["ok"])

    def test_scanners_r2_delta_fixes(self):
        nv = cli.profile("nvidia-cuda")
        bad_float = (b"ptxas info    : Function properties for k\n"
                     b"    0 bytes stack frame, 8.0 bytes spill stores, 0 bytes spill loads\n"
                     b"ptxas info    : Used 32 registers\n")
        self.assertEqual(nv.probe(bad_float)[0], 5)
        pre_header = (b"    8 bytes spill stores, 0 bytes spill loads\n"
                      b"ptxas info    : Function properties for k\n"
                      b"    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
                      b"ptxas info    : Used 32 registers\n")
        self.assertEqual(nv.probe(pre_header)[0], 5)

        amd = cli.profile("amd-rocm")
        quoted_yaml = b'kernels:\n  - ".name": k\n    ".sgpr_spill_count": 2\n'
        elf_q = make_elf64([(".note", 7, elf_note(b"AMDGPU", 32, quoted_yaml))])
        self.assertEqual(amd.probe(elf_q)[0], 1)
        both_cols = mp_pack({
            "amdhsa.kernels": [{".name": "k", ".sgpr_spill_count": 0}],
            "kernels": [{".name": "k", ".sgpr_spill_count": 2}],
        })
        self.assertEqual(amd.probe(make_elf64([(".note", 7, elf_note(b"AMDGPU", 32, both_cols))]))[0], 5)

        xe = cli.profile("intel-xe")
        self.assertEqual(xe.probe(b"kernels:\n  - name: k\n    execution_env:\n      simd_size: 3\n")[0], 1)
        simd3_res = xe.probe(b"kernels:\n  - name: k\n    execution_env:\n      simd_size: 3\n")[1]
        self.assertIn("invalid simd_size", simd3_res["error"])
        self.assertNotIn("register spill", simd3_res["error"])
        self.assertEqual(xe.probe(b"", exit_code=True)[0], 5)
        appended = b"kernels:\n  - name: k\n    execution_env:\n      simd_size: 16\nspilled around 64 bytes\n"
        self.assertEqual(xe.probe(appended)[0], 1)
        self.assertEqual(xe.probe(appended)[1]["spills"], 1)

        # #773: Mixed .ze_info YAML + trailing compiler failure/malformed diagnostics must never false-pass.
        clean_ze = b"kernels:\n  - name: k\n    execution_env:\n      simd_size: 16\n"
        self.assertEqual(xe.probe(clean_ze)[0], 0)
        # Valid YAML whose kernel name resembles error terms must still pass cleanly.
        error_like_name = (b"kernels:\n  - name: error_build_failed_exit_1\n"
                           b"    execution_env:\n      simd_size: 16\n")
        self.assertEqual(xe.probe(error_like_name)[:1], (0,))
        self.assertEqual(xe.probe(error_like_name)[1]["status"], "pass")
        # Scratch-only metadata remains WARN (exit 0).
        scratch_ze = clean_ze + b"      scratch_size: 64\n"
        self.assertEqual((xe.probe(scratch_ze)[0], xe.probe(scratch_ze)[1]["status"]), (0, "warn"))
        # Standalone log-only failure still fails with spills=0.
        c_log, r_log = xe.probe(b"error: compilation failed\n", exit_code=0)
        self.assertEqual((c_log, r_log["status"], r_log["spills"]), (1, "fail", 0))
        # Appended failure diagnostics fail even with explicit exit_code=0 and do not invent spill counts.
        for trailer in (
            b"error: compilation failed\n",
            b"build failed\n",
            b"ocloc exit code: 1\n",
            b"ocloc exit code: -11\n",
            b"...\nerror: compilation failed\n",
            b"malformed trailing diagnostic text\n",
        ):
            for ex in (None, 0):
                with self.subTest(trailer=trailer, exit_code=ex):
                    c_m, r_m = xe.probe(clean_ze + trailer, exit_code=ex)
                    self.assertEqual((c_m, r_m["status"], r_m["spills"]), (1, "fail", 0))
                    self.assertIn("error", r_m)
                    self.assertNotIn("register spill", r_m["error"])
        # CLI integration (plain and JSON) on mixed .ze_info + failure trailer.
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mixed_fail.txt"
            p.write_bytes(clean_ze + b"error: compilation failed\n")
            c_plain, out_plain = run_cli(["scan", str(p), "--profile", "intel-xe"])
            self.assertEqual(c_plain, 1)
            self.assertTrue(out_plain.startswith("FAIL [intel-xe]"), out_plain)
            self.assertIn("spills=0", out_plain)
            self.assertIn("compiler diagnostic", out_plain)
            c_json, out_json = run_cli(["scan", str(p), "--profile", "intel-xe", "--json"])
            self.assertEqual(c_json, 1)
            doc = json.loads(out_json)
            self.assertEqual((doc["status"], doc["spills"]), ("fail", 0))
            self.assertEqual(doc["error"], "compiler diagnostic")

        vk = cli.profile("vulkan")
        nested = {"pipelines": [{"stats": {"Spill Count": 0}, "executables": [{"stats": {"Spill Count": 2}}]}]}
        self.assertEqual(vk.probe(json.dumps(nested).encode())[0], 5)
        mixed = {"pipelines": [{"stats": {"Spill Count": 0}},
                               {"stats": {"Spill Count": 0, "Scratch Memory Size": 64}}]}
        code, row = vk.probe(json.dumps(mixed).encode())
        self.assertEqual((code, row["status"], row["scratch_bytes"]), (0, "warn", {"value": None, "status": "warn"}))

    def test_compare_r2_delta_fixes(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            def cmp_docs(b, c):
                bp, cp = work / "b.json", work / "c.json"
                bp.write_text(json.dumps(b))
                cp.write_text(json.dumps(c))
                return run_cli(["compare", str(bp), str(cp), "--json"])

            # Duplicate-name "k" must not collide with literal "k#2".
            b_dup = {"status": "fail", "profile_id": "intel-xe", "variants": [
                {"name": "k", "spill_bytes": 1}, {"name": "k", "spill_bytes": 1}, {"name": "k#2", "spill_bytes": 0}]}
            c_dup = {"status": "fail", "profile_id": "intel-xe", "variants": [
                {"name": "k", "spill_bytes": 1}, {"name": "k", "spill_bytes": 1}, {"name": "k#2", "spill_bytes": 2}]}
            self.assertEqual(cmp_docs(b_dup, c_dup)[0], 1)
            # Diagnostic max spill regression [4,8] -> [1,10] caught despite lower total.
            b_d = {"status": "fail", "profile_id": "intel-xe", "diagnostics": [{"bytes": 4}, {"bytes": 8}]}
            c_d = {"status": "fail", "profile_id": "intel-xe", "diagnostics": [{"bytes": 1}, {"bytes": 10}]}
            self.assertEqual(cmp_docs(b_d, c_d)[0], 1)
            # One-sided profile_id rejected.
            self.assertEqual(cmp_docs({"status": "pass", "profile_id": "intel-xe", "variants": []},
                                      {"status": "pass", "variants": []})[0], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
