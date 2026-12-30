#!/usr/bin/env python3
"""Offline Phase 0a regressions. All contract documents and images are synthetic."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arcane_kernel_gate as gate
import arcane_zeinfo as ze
from test_arcane_zeinfo_g2 import clean, elf_image


class Fixtures(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def put(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            path.write_bytes(data)
        else:
            path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8", newline="")
        return path

    def gate(self, *argv, **extra):
        args = gate.build_parser().parse_args(list(map(str, argv)))
        # Inject the new evidence fields directly so the old parser also runs the gate.
        vars(args).update(extra)
        return args.func(args)

    def image(self, *rows):
        return self.put("image", elf_image(rows))


def cases(cls, method, **examples):
    """Give each mutation its own independently runnable unittest and log entry."""
    for label, value in examples.items():
        def test(self, value=value):
            method(self, value)
        setattr(cls, "test_" + method.__name__ + "_" + label, test)


REPORT = dict(sha256="a" * 64, images=1, kernels=1, spills=0, spill_kernels=[],
              private_kernels=0, thread_buffer_kernels=0)


class Spill(Fixtures):
    def report(self, change):
        data = dict(REPORT, **change)
        if change == {}:
            del data["spills"]
        code, _ = self.gate("spill-check", self.put("scan.json", data), "--require-zero-all")
        self.assertNotEqual(code, 0)

    def test_layouts_as_spill_report(self):
        p = self.put("layouts_v0.json", {"layouts": [{"layout_id": "example"}]})
        self.assertNotEqual(self.gate("spill-check", p, "--require-zero-all")[0], 0)

    def test_no_policy(self):
        self.assertNotEqual(self.gate("spill-check", self.put("r.json", REPORT))[0], 0)

    def log(self, data):
        p = self.put("build.log", data)
        self.assertNotEqual(self.gate("spill-check", "--ocloc-log", p, "--require-zero-all")[0], 0)

    def test_failed_exit(self):
        p = self.put("build.log", "Build succeeded.\n")
        self.assertNotEqual(self.gate("spill-check", "--ocloc-log", p, "--require-zero-all",
                                      ocloc_exit=2)[0], 0)


cases(Spill, Spill.report, missing_key={}, schema_v2={"schema_version": 2},
      bool={"private_kernels": False}, negative={"spills": -1}, fractional={"spills": 0.0},
      inconsistent={"spill_kernels": [dict(name="k", spill_bytes=4, spill_fill_bytes=0)]})
cases(Spill, Spill.log, garbage="random text", spilled_around="spilled around 4\nBuild succeeded.\n",
      around_fraction="spilled around 0.5\nBuild succeeded.\n",
      fractional_size="spill_mem_size: 0.25\nBuild succeeded.\n",
      hex_size="spill: 0x0040\nBuild succeeded.\n",
      hex_fill="spill_fill_bytes=0x00Af\nBuild succeeded.\n")


class Env(Fixtures):
    def check(self, text, allow=None, nested=False):
        inc = self.root / "arcane/include"
        ker = inc / "kernels"
        path = ker / "sub/foo.hpp"
        path.parent.mkdir(parents=True, exist_ok=True)
        if text is not None:
            path.write_text(text)
        args = ["env-check", "--root", path.parent if nested else ker, "--include-root", inc, path]
        if allow is None:
            args += ["--no-allowlist"]
        else:
            args += ["--strict-allowlist", "--allowlist",
                     self.put("env.json", {"include_root": "arcane/include", "headers": allow})]
        return self.gate(*args)

    def refuse(self, text):
        self.assertNotEqual(self.check(text)[0], 0)

    def mutable(self, text):
        code, result = self.check(text)
        self.assertEqual(code, 1, result)
        # An env_* call also triggers a separate environment violation.
        self.assertEqual(result["mutable_sites"], 1, result)

    def test_function_declarations(self):
        code, result = self.check("""
            static Pool empty();
            static Pool other(void);
            static int variadic(...);
            static Pool make(Context& ctx, int count = 1);
            static bool ready(unsigned, const void*);
            static Pool copy(Pool);
            static void visit(void (*callback)(int));
            static int run(Context ctx) { return 0; }
        """)
        self.assertEqual(code, 0, result)

    def test_continued_macro(self):
        macro = "#define DECLARE(x) \\\n  do { \\\n    static int hidden; \\\n  } while (0)\n"
        code, result = self.check(macro + "static int real;\n")
        self.assertEqual(code, 1, result)
        self.assertEqual([(v["line"], v["declaration"]) for v in result["violations"]],
                         [(5, "static int real;")])

    def test_flat_angle_include(self):
        self.put("arcane/include/kernels/other/reader.hpp", 'int f(){ return env_int("X",0); }')
        self.refuse("#include <reader.hpp>")

    def test_custom_root(self):
        code, result = self.check('int f(){return env_int("X",0);}',
                                  ["arcane/include/kernels/sub/foo.hpp"], nested=True)
        self.assertEqual(code, 0, result)

    def test_stale_explicit_header(self):
        self.assertNotEqual(self.check("//clean", ["arcane/include/kernels/sub/foo.hpp"])[0], 0)

    def test_stale_mutable(self):
        self.put("arcane/include/kernels/a.hpp", "static const int a=1;")
        al = self.put("mutable.json", {"sites": [{"header": "arcane/include/kernels/a.hpp",
                                                  "line": 1, "declaration": "static int a;"}]})
        inc = self.root / "arcane/include"
        code, res = self.gate("env-check", "--root", inc / "kernels", "--include-root", inc,
                              "--allowlist", self.put("al.json", {"headers": []}),
                              "--strict-allowlist", mutable_allowlist=al)
        self.assertNotEqual(code, 0, res)


cases(Env, Env.refuse, missing=None, secure='void f(){secure_getenv("X");}',
      environ='char **f(){return environ;}', wrapper='int f(){return env_custom("X");}',
      local_static="void f(){static Pool pool;}", tls="inline thread_local int n = 0;",
      global_state="namespace foo { inline std::atomic<bool> ready{false}; }",
      plain_global="int count;", multiline="void f(){ static\n std::mutex mu; }")
cases(Env, Env.mutable, atomic_call='static std::atomic<bool> v(env_flag("X", false));',
      pool_context="void f() { static Pool pool(ctx); }",
      quoted='static std::string name("value");', char="static char c('c');",
      address_arg="static Pool pool(make_context(&ctx));",
      thread_call="thread_local Pool pool(make_context());")


class Isa(Fixtures):
    def test_empty(self):
        self.assertNotEqual(self.gate("isa-diff", self.put("a", ""), self.put("b", ""))[0], 0)

    def resource(self, field):
        isa = self.put("a", "add r0 r1")
        base = dict(REPORT, grf_count=128, simd_size=16, slm_size=0,
                    required_work_group_size=[8, 1, 1], launch_count=1, barriers=0, events=1)
        candidate = dict(base)
        if field == "missing":
            del base["grf_count"], candidate["grf_count"]
        elif field == "dropped":
            del candidate["events"]
        else:
            candidate[field] = [16, 1, 1] if isinstance(base[field], list) else base[field] + 1
        code, _ = self.gate("isa-diff", isa, isa, "--zeinfo-baseline", self.put("a.json", base),
                            "--zeinfo-candidate", self.put("b.json", candidate))
        self.assertNotEqual(code, 0)


cases(Isa, Isa.resource, **{s: s for s in ("missing", "dropped", "grf_count", "simd_size", "slm_size",
                                          "required_work_group_size", "launch_count", "barriers", "events")})


class Timing(Fixtures):
    def abba(self, **options):
        fields = dict(native="1,1,1,1,1,1", candidate="1,1,1,1,1,1", aa_samples="1,.999,1.001",
                      order_seed=1, block_order="ABBA,ABBA,BAAB", buckets="x,x,x", expected_buckets="x")
        fields.update(options)
        return self.gate("abba-ci", "--native", "1", "--candidate", "1", **fields)

    def invalid(self, change):
        try:
            code, result = self.abba(**change)
        except ValueError as exc:
            self.fail(f"uncaught timing error instead of invalid-input result: {exc}")
        self.assertNotEqual(code, 0)
        self.assertIn("error", result)  # NaN must be invalid input, not a statistical verdict.

    def test_disagreement(self):
        code, result = self.abba(native="1,1,1,1,0.99,0.99")
        self.assertEqual(code, 4, result)
        self.assertLess(result["student_t_lcb"], .99)
        self.assertGreaterEqual(result["bootstrap_lcb"], .99)

    def test_underpowered(self):
        self.assertEqual(self.abba(aa_samples="0.9,1,1.1")[0], 4)


cases(Timing, Timing.invalid, n2=dict(native="1,1", candidate="1,1", block_order="ABBA", buckets="x"),
      nan=dict(native="1,nan,1,1,1,1"), inf=dict(candidate="inf,1,1,1,1,1"),
      no_aa=dict(aa_samples=None), zero_noise=dict(aa_samples="1,1,1"),
      missing_order=dict(block_order=None), fixed_order=dict(block_order="ABBA,ABBA,ABBA"),
      dropped_bucket=dict(expected_buckets="x,y"), no_plan=dict(expected_buckets=None),
      weaken_threshold=dict(threshold=.98, native=",".join(["0.9899"] * 6)))


class G0(Fixtures):
    def manifest(self, **change):
        self.put("layouts_v0.json", {"layouts": [{"layout_id": "L", "status": "stable"}]})
        self.put("oracles_v0.json", {"oracles": [{"oracle_id": "O"}]})
        data = dict(name="test", numerics_mode="EXACT", oracle_id="O", layout_id="L",
                    oracle_kind="arithmetic", nan_policy="preserve", fma_policy="never",
                    input_domain="finite", tail_policy="reject", reference_arithmetic_bound=True,
                    workload_buckets=["x"], temp_device_scratch_bytes=0, temp_host_scratch_bytes=0)
        data.update(change)
        if data["oracle_kind"] == "byte_bijection":
            data.pop("reference_arithmetic_bound")
        return self.put("a_g0_manifest.json", data)

    def reject(self, change):
        code, result = self.gate("g0-validate", self.manifest(**change))
        self.assertNotEqual(code, 0, result)

    def accept(self, change):
        code, result = self.gate("g0-validate", self.manifest(**change))
        self.assertEqual(code, 0, result)

    def test_discovery(self):
        self.manifest()
        self.put("sub/b_g0_manifest.json", {})
        try:
            code, result = self.gate("g0-validate", self.root)
        except IsADirectoryError:
            self.fail("directory not searched")
        self.assertEqual(code, 1)
        self.assertEqual(len(result["manifests"]), 2)

    def test_all(self):
        self.manifest()
        code, result = self.gate("g0-validate", self.root / "a_g0_manifest.json", all=True)
        self.assertIn("manifests", result)

    def binding(self, binding):
        path = self.manifest(downstream_compute_oracle_bindings=[binding])
        code, result = self.gate("g0-validate", path)
        self.assertEqual(code, 1, result)
        self.assertTrue(any("downstream_compute_oracle_bindings[0]" in e for e in result["errors"]), result)

    def test_registered_nonlossless_binding(self):
        for mode, label in (("LOSSY", "called_lossless"), ("BOUNDED", "lossless")):
            with self.subTest(mode=mode):
                path = self.manifest(downstream_compute_oracle_bindings=[dict(mode=mode, oracle_id="bound")])
                self.put("oracles_v0.json", {"oracles": {"O": {}, "bound": {"mode": mode, label: False}}})
                code, result = self.gate("g0-validate", path)
                self.assertEqual(code, 0, result)

    def lossy(self, declaration, oracle, *, nested=False, error=None):
        if nested:
            path = self.manifest(downstream_compute_oracle_bindings=[dict(declaration, oracle_id="bound")])
        else:
            path = self.manifest(numerics_mode="LOSSY", act_dtype="i8", error_bound=.1,
                                 lossless=False, oracle_id="bound", **declaration)
        self.put("oracles_v0.json", {"oracles": {"O": {}, "bound": dict(mode="LOSSY", lossless=False, error_bound=.1, **oracle)}})
        for args in (("g0-validate", path), ("check", "--static", path)):
            with self.subTest(command=args[0], declaration=declaration, oracle=oracle):
                code, result = self.gate(*args)
                self.assertEqual(code, int(error is not None), result)
                if error:
                    self.assertIn(error, "\n".join(result["errors"]))

    def test_stable_lossy_requires_own_gate(self):
        for fields in ({}, {"task_gate_id": "  "}, {"task_gate_id": 1}):
            self.lossy(dict(status="stable", **fields), stable_lossy, error="task_gate_id")

    def test_stable_lossy_rejects_waiver(self):
        for fields in (dict(status="stable"), stable_lossy):
            self.lossy(dict(fields, task_gate_policy="waived_with_rationale"), stable_lossy,
                       error="task_gate_policy")
        for bad_policy in ("microbench_waived", "exempt", "  ", ["waived_with_rationale"], {"waived": True}, True, 1):
            self.lossy(dict(stable_lossy, task_gate_policy=bad_policy), stable_lossy,
                       error="task_gate_policy")

    def test_stable_lossy_rejects_experimental_waiver(self):
        for oracle in (waived_lossy, dict(waived_lossy, task_gate_id="T")):
            self.lossy(stable_lossy, oracle, error="oracle")
        self.lossy(stable_lossy, dict(status="experimental"), error="task_gate_id")
        self.lossy(stable_lossy, dict(status="deprecated", task_gate_id="T"), error="oracle")
        self.lossy(stable_lossy, {}, error="oracle")
        self.lossy(stable_lossy, dict(task_gate_id="T"), error="oracle")
        # Mode-less empty oracle stub referenced by stable LOSSY manifest must fail.
        path = self.manifest(numerics_mode="LOSSY", act_dtype="i8", error_bound=.1,
                             lossless=False, oracle_id="stub", **stable_lossy)
        self.put("oracles_v0.json", {"oracles": {"O": {}, "stub": {"status": "stable", "task_gate_id": "T"}}})
        for args in (("g0-validate", path), ("check", "--static", path)):
            code, result = self.gate(*args)
            self.assertEqual(code, 1, result)
            self.assertIn("oracle", "\n".join(result["errors"]))

    def test_stable_lossy_registry_declaration(self):
        self.lossy(stable_lossy, dict(status="stable"), error="task_gate_id")
        self.lossy(stable_lossy, dict(stable_lossy, task_gate_policy="waived_with_rationale"),
                   error="task_gate_policy")

    def test_stable_lossy_binding(self):
        self.lossy(dict(status="stable", mode="LOSSY"), stable_lossy, nested=True,
                   error="downstream_compute_oracle_bindings[0]")
        self.lossy(dict(stable_lossy, numerics_mode="LOSSY"), waived_lossy, nested=True,
                   error="downstream_compute_oracle_bindings[0]")
        self.lossy(dict(stable_lossy, mode="LOSSY", task_gate_policy="waived_with_rationale"),
                   stable_lossy, nested=True, error="task_gate_policy")
        self.lossy(dict(status="stable"), stable_lossy, nested=True, error="task_gate_id")

    def test_nonstable_lossy_needs_gate_or_waiver(self):
        for fields in ({}, dict(status="draft"), dict(status="experimental")):
            self.lossy(fields, waived_lossy, error="task_gate_id")
        self.lossy(dict(status="experimental", task_gate_policy="waived"), waived_lossy,
                   nested=True, error="task_gate_policy")
        self.lossy(dict(status="experimental", mode="LOSSY"), {}, nested=True, error="task_gate_id")

    def test_lossy_declarations(self):
        self.lossy(stable_lossy, stable_lossy)
        self.lossy(dict(stable_lossy, mode="LOSSY"), stable_lossy, nested=True)
        self.lossy(waived_lossy, waived_lossy)
        self.lossy(dict(status="experimental", mode="LOSSY"), waived_lossy, nested=True)
        self.lossy(dict(waived_lossy, called_lossless=True), waived_lossy, error="lossless")

    def test_unmeasured_registered_oracle(self):
        path = self.manifest()
        entry = dict(mode="EXACT", oracle_kind="arithmetic", reference_arithmetic_bound=True,
                     lossless=True, evidence={"limits": [["declared_limit_unmeasured"]]})
        for status, command, expected in (("experimental", "g0-validate", 0),
                                          ("experimental", "check", 1), ("stable", "g0-validate", 1)):
            with self.subTest(status=status, command=command):
                self.put("oracles_v0.json", {"oracles": {"O": dict(entry, status=status)}})
                args = ["--static", path] if command == "check" else [path]
                code, result = self.gate(command, *args)
                self.assertEqual(code, expected, result)
                if expected:
                    self.assertIn("$: unmeasured registered oracle", result["errors"])


stable_lossy = dict(status="stable", task_gate_id="T")
waived_lossy = dict(status="experimental", task_gate_policy="waived_with_rationale")
bounded = dict(numerics_mode="BOUNDED", task_gate_id="T", rel_l2_bound=.1, max_abs_bound=.2)
cases(G0, G0.reject, nan=dict(bounded, max_abs_bound=float("nan"), lossless=False),
      infinity=dict(bounded, rel_l2_bound=float("inf"), lossless=False),
      bool_int={"downstream_compute_oracle_bindings": [{"temp_host_scratch_bytes": True}]},
      bool_bound={"downstream_compute_oracle_bindings": [{"rel_l2_bound": False}]},
      bad_oracle=dict(oracle_id="unknown"), bad_layout=dict(layout_id="unknown"),
      nested_oracle=dict(downstream_compute_oracle_bindings={"x": [{"oracle_id": "unknown"}]}),
      nested_layout=dict(downstream_compute_oracle_bindings=[{"layout_id": "unknown"}]),
      bounded_lossless=dict(bounded, lossless=True), bounded_unspecified=bounded,
      lossy_lossless=dict(numerics_mode="LOSSY", act_dtype="i8", error_bound=.1, lossless=True),
      malformed_label=dict(called_lossless="false"), conflicting_labels=dict(lossless=True, called_lossless=False),
      nested_called_lossless=dict(downstream_compute_oracle_bindings=[dict(mode="LOSSY", called_lossless=True)]),
      unmeasured_list=dict(evidence=[["declared_limit_unmeasured"]]),
      unknown_kind=dict(oracle_kind="invalid"), unmeasured=dict(bounded, lossless=False,
                                                              measurement="declared_limit_unmeasured"))
cases(G0, G0.binding, lossy=dict(mode="LOSSY"), bad_mode=dict(numerics_mode="BOGUS"),
      bad_kind=dict(oracle_kind="bogus"), bare_lossy=dict(oracle_id="O", mode="LOSSY"),
      bare_bounded=dict(oracle_id="O", numerics_mode="BOUNDED"),
      bare_exact=dict(oracle_id="O", mode="EXACT"))
cases(G0, G0.accept, bytes=dict(oracle_kind="byte_bijection"),
      unbound_nonlossless=dict(reference_arithmetic_bound=False, lossless=False))


class Scanner(Fixtures):
    def test_hex_spill_diagnostic(self):
        code, result = self.gate("scan", self.put("log", "spill: 0x00Af\nBuild succeeded.\n"))
        self.assertEqual(code, 1, result)
        self.assertEqual(result["error"], "compiler diagnostic")
        self.assertEqual(result["diagnostics"][0]["bytes"], 175)

    def test_log_mentioning_kernels(self):
        for line in ("Compiled kernels: 4", "kernels:", "summary kernels:\n  execution_env:"):
            with self.subTest(line=line):
                code, result = self.gate("scan", self.put("log", line + "\nBuild succeeded.\n"))
                self.assertEqual(code, 0, result)
                self.assertEqual(result["diagnostics"], [])

    def test_raw_kernel_yaml(self):
        yaml = ("kernels: \t\n" + clean("K", spill=4)).replace("\n", "\r\n")
        code, result = self.gate("scan", self.put("metadata", yaml))
        self.assertEqual(code, 1, result)
        self.assertEqual(result["violations"], 1)

    def test_host_elf_and_embedded_image(self):
        image = elf_image([clean("K", spill=4)])
        host = image[:18] + b"\x3e\x00" + image[20:]  # EM_X86_64
        code, result = self.gate("scan", self.put("host", host))
        self.assertEqual(code, 5, result)
        self.assertEqual(result["status"], "unsupported")
        self.assertIsNone(result["spill_bytes"]["value"])
        code, result = self.gate("scan", self.put("bundle", host + image))
        self.assertEqual(code, 1, result)
        self.assertEqual(result["violations"], 1)

    def test_malformed_intel_elf(self):
        for size in (32, 64):
            with self.subTest(size=size):
                code, result = self.gate("scan", self.put("broken", elf_image([clean("K")])[:size]))
                self.assertEqual(code, 1, result)
                self.assertIn("Intel GPU", result["error"])

    def strict(self, targets, *rows, log="ok"):
        return ze.strict_g2_receipt(self.image(*rows), self.put("targets.json", {"targets": targets}),
                                    self.put("build.log", log), 0)["status"]

    def test_spill_fill_space(self):
        path = self.image(clean("K", buffers=[("scratch", "spill_fill_space", 4)]))
        self.assertEqual(ze.scan(path)["spills"], 1)
        self.assertEqual(ze.scan_inventory(path)["variants"][0]["spill_fill_bytes"], 4)

    def test_crlf(self):
        path = self.image(clean("K", spill=4).replace("\n", "\r\n"))
        try:
            self.assertEqual(ze.scan(path)["spills"], 1)
            self.assertEqual(ze.scan_inventory(path)["variants"][0]["spill_bytes"], 4)
        except ValueError as exc:
            self.fail(str(exc))

    def test_ptmb_indent(self):
        yaml = clean("K", buffers=[("scratch", "spill_fill", 4)])
        path = self.image(yaml.replace("      -", "        -").replace("        usage", "          usage")
                          .replace("        size", "          size"))
        self.assertEqual(ze.scan(path)["spills"], 1)

    def regression(self, change):
        baseline = ze.scan(self.image(clean("K")))
        self.assertTrue(ze.added_spills(ze.scan(self.image(clean("K", **change))), baseline))

    def malformed(self, value):
        with self.assertRaises(ValueError):
            ze.scan(self.image(clean("K", spill=value)))

    def test_malformed_report_row(self):
        bad = dict(REPORT, spills=1, spill_kernels=[dict(name="K", spill_bytes=True, spill_fill_bytes=0)])
        with self.assertRaises(ValueError):
            ze.added_spills(bad, REPORT)

    def test_duplicate_target(self):
        self.assertEqual(self.strict(["K", "K"], clean("K")), "fail")

    def test_duplicate_report(self):
        self.assertNotEqual(self.strict([{"name": "K", "count": 2}], clean("K"), clean("K")), "pass")

    def test_unlisted(self):
        self.assertEqual(self.strict(["K"], clean("K"), clean("other")), "fail")

    def test_exit_on_spill(self):
        p = self.image(clean("K", spill=4))
        proc = subprocess.run([sys.executable, "-B", HERE / "arcane_zeinfo.py", p], capture_output=True)
        self.assertEqual(proc.returncode, 1, proc.stderr)

    def benign(self, log):
        self.assertEqual(self.strict(["K"], clean("K"), log=log), "pass")

    def test_omitted_zero(self):
        row = ze.scan_inventory(self.image(clean("K", omit=["spill"])))["variants"][0]
        self.assertEqual(row.get("metrics", {}).get("spill_bytes"),
                         dict(value=0, status="pass", source="omitted_zero_in_valid_metadata"))

    def test_unsupported(self):
        row = ze.scan_inventory(self.image(clean("K", grf=None)))["variants"][0]
        self.assertEqual(row.get("metrics", {}).get("grf_count", {}).get("status"), "unsupported")


cases(Scanner, Scanner.regression, scratch={"scratch": 4}, private={"private": 8},
      ptmb={"buffers": [("scratch", "single_space", 0)]})
cases(Scanner, Scanner.malformed, fractional="0.5", negative=-1, boolean=False)
cases(Scanner, Scanner.benign, zero="0 spills", decimal_zero="spill: 0", hex_zero="spill: 0x0",
      around_zero="spilled around 0", kernel_name="compiled kernel my_spill_kernel")


if __name__ == "__main__":
    unittest.main(verbosity=2)
