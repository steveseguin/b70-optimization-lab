#!/usr/bin/env python3
"""Unit tests for arcane_kernel_gate.py (pure CPU, stdlib unittest)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import arcane_kernel_gate as gate  # noqa: E402


class TestEnvCheck(unittest.TestCase):
    def _make_tree(self, tmp: Path) -> Path:
        inc = tmp / "include"
        ker = inc / "kernels"
        ker.mkdir(parents=True)
        (ker / "clean.hpp").write_text(
            '// getenv("FAKE_COMMENT")\n'
            '/* env_int("BLOCK_COMMENT") */\n'
            'inline const char* const s = "std::getenv(\\"LITERAL\\")";\n'
            "inline int ok(int x) { return x + 1; }\n",
            encoding="utf-8",
        )
        (ker / "direct_getenv.hpp").write_text(
            "#include <cstdlib>\n"
            'inline const char* f() { return std::getenv("FOO"); }\n',
            encoding="utf-8",
        )
        (ker / "direct_wrap.hpp").write_text(
            'inline int g() { return env_int("BAR", 0); }\n',
            encoding="utf-8",
        )
        (ker / "mid.hpp").write_text('#include "direct_wrap.hpp"\n', encoding="utf-8")
        (ker / "transitive.hpp").write_text('#include "mid.hpp"\n', encoding="utf-8")
        (ker / "cycle_a.hpp").write_text('#include "cycle_b.hpp"\n', encoding="utf-8")
        (ker / "cycle_b.hpp").write_text('#include "cycle_a.hpp"\n', encoding="utf-8")
        return inc

    def test_direct_transitive_and_comment_immunity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            inc = self._make_tree(Path(td))
            ker = inc / "kernels"
            code, res = gate.cmd_env_check(
                gate.build_parser().parse_args(
                    ["env-check", "--root", str(ker), "--include-root", str(inc), "--no-allowlist"]
                )
            )
            self.assertEqual(code, 1)
            by_name = {Path(v["header"]).name: v for v in res["violations"]}
            self.assertNotIn("clean.hpp", by_name)
            self.assertNotIn("cycle_a.hpp", by_name)
            self.assertEqual(by_name["direct_getenv.hpp"]["kind"], "direct")
            self.assertTrue(by_name["direct_getenv.hpp"]["direct_getenv"])
            self.assertEqual(by_name["direct_wrap.hpp"]["kind"], "direct")
            self.assertEqual(by_name["transitive.hpp"]["kind"], "transitive")
            self.assertEqual(
                [Path(p).name for p in by_name["transitive.hpp"]["chain"]],
                ["transitive.hpp", "mid.hpp", "direct_wrap.hpp"],
            )

    def test_allowlist_pass_and_reject_new(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inc = self._make_tree(tmp)
            ker = inc / "kernels"
            al = tmp / "allow.json"
            al.write_text(json.dumps({"headers": [
                f"include/kernels/{name}.hpp"
                for name in ("direct_getenv", "direct_wrap", "mid", "transitive")
            ]}))
            code, res = gate.cmd_env_check(
                gate.build_parser().parse_args(
                    [
                        "env-check",
                        "--root",
                        str(ker),
                        "--include-root",
                        str(inc),
                        "--allowlist",
                        str(al),
                        "--strict-allowlist",
                    ]
                )
            )
            self.assertEqual(code, 0)
            self.assertTrue(res["ok"])
            (ker / "new_bad.hpp").write_text('#include "mid.hpp"\n', encoding="utf-8")
            code, res = gate.cmd_env_check(
                gate.build_parser().parse_args(
                    [
                        "env-check",
                        "--root",
                        str(ker),
                        "--include-root",
                        str(inc),
                        "--allowlist",
                        str(al),
                    ]
                )
            )
            self.assertEqual(code, 1)
            self.assertEqual(len(res["violations"]), 1)
            self.assertTrue(res["violations"][0]["header"].endswith("new_bad.hpp"))

    def test_cross_subdir_flat_include_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            inc = Path(td) / "include"
            dpas = inc / "kernels" / "dpas"
            moe = inc / "kernels" / "moe"
            dpas.mkdir(parents=True)
            moe.mkdir(parents=True)
            (dpas / "direct_wrap.hpp").write_text(
                'inline int g() { return env_int("BAR", 0); }\n', encoding="utf-8"
            )
            (moe / "consumer.hpp").write_text('#include "direct_wrap.hpp"\n', encoding="utf-8")
            code, res = gate.cmd_env_check(
                gate.build_parser().parse_args(
                    [
                        "env-check",
                        "--root",
                        str(inc / "kernels"),
                        "--include-root",
                        str(inc),
                        "--no-allowlist",
                    ]
                )
            )
            self.assertEqual(code, 1)
            by_name = {Path(v["header"]).name: v for v in res["violations"]}
            self.assertIn("consumer.hpp", by_name)
            self.assertEqual(by_name["consumer.hpp"]["kind"], "transitive")
            self.assertEqual(
                [Path(p).name for p in by_name["consumer.hpp"]["chain"]],
                ["consumer.hpp", "direct_wrap.hpp"],
            )

    def test_live_repo_allowlist(self) -> None:
        code, res = gate.cmd_env_check(
            gate.build_parser().parse_args(["env-check", "--strict-allowlist"])
        )
        self.assertEqual(code, 0, msg=json.dumps(res, indent=2))
        self.assertEqual(res["violations"], [])
        self.assertEqual(res["stale_allowlist"], [])


class TestSpillCheck(unittest.TestCase):
    def test_ocloc_logs_and_zeinfo_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            clean_log = tmp / "clean.log"
            clean_log.write_text("Build succeeded.\nSpill memory used: 0 bytes\n", encoding="utf-8")
            bad_log = tmp / "bad.log"
            bad_log.write_text("warning: Spill memory used: 128 bytes\n", encoding="utf-8")
            bad_log2 = tmp / "bad2.log"
            bad_log2.write_text("spill_fill_bytes=64\n", encoding="utf-8")

            clean_ze = tmp / "clean.json"
            clean_ze.write_text(
                json.dumps(
                    {
                        "sha256": "aaa",
                        "images": 1,
                        "kernels": 4,
                        "spills": 0,
                        "spill_kernels": [],
                        "private_kernels": 0,
                        "thread_buffer_kernels": 0,
                    }
                ),
                encoding="utf-8",
            )
            ptmb_ze = tmp / "ptmb.json"
            ptmb_ze.write_text(
                json.dumps(
                    {
                        "sha256": "bbb",
                        "images": 1,
                        "kernels": 4,
                        "spills": 0,
                        "spill_kernels": [],
                        "private_kernels": 1,
                        "thread_buffer_kernels": 1,
                    }
                ),
                encoding="utf-8",
            )
            new_spill_ze = tmp / "spill.json"
            new_spill_ze.write_text(
                json.dumps(
                    {
                        "sha256": "ccc",
                        "images": 1,
                        "kernels": 4,
                        "spills": 1,
                        "spill_kernels": [{"name": "k0", "spill_bytes": 32, "spill_fill_bytes": 0}],
                        "private_kernels": 0,
                        "thread_buffer_kernels": 0,
                    }
                ),
                encoding="utf-8",
            )

            c, _ = gate.cmd_spill_check(
                gate.build_parser().parse_args(
                    ["spill-check", str(clean_ze), "--ocloc-log", str(clean_log), "--require-zero-all"]
                )
            )
            self.assertEqual(c, 0)

            for lg in (bad_log, bad_log2):
                c, r = gate.cmd_spill_check(
                    gate.build_parser().parse_args(
                        ["spill-check", str(clean_ze), "--ocloc-log", str(lg), "--require-zero-all"]
                    )
                )
                self.assertEqual(c, 1)
                self.assertTrue(r["ocloc_nonzero_spills"])

            c, _ = gate.cmd_spill_check(
                gate.build_parser().parse_args(["spill-check", str(ptmb_ze), "--require-zero-all"])
            )
            self.assertEqual(c, 1)

            c, r = gate.cmd_spill_check(
                gate.build_parser().parse_args(
                    ["spill-check", str(new_spill_ze), "--baseline", str(clean_ze)]
                )
            )
            self.assertEqual(c, 1)
            self.assertEqual(len(r["new_or_changed"]), 1)


class TestIsaDiff(unittest.TestCase):
    def test_offset_shift_pass_and_op_change_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            a = tmp / "a.isa"
            b = tmp / "b.isa"
            c = tmp / "c.isa"
            a.write_text(
                "/* [00000000] */ add (16|M0) r1.0<1>:f r2.0<1;1,0>:f r3.0<1;1,0>:f\n"
                "00000010: send.dc (16|M0) r4 r5 0x0 0x100\n",
                encoding="utf-8",
            )
            b.write_text(
                "/* [00000040] */ add (16|M0) r1.0<1>:f r2.0<1;1,0>:f r3.0<1;1,0>:f\n"
                "00000050: send.dc (16|M0) r4 r5 0x0 0x100\n",
                encoding="utf-8",
            )
            c.write_text(
                "/* [00000040] */ mul (16|M0) r1.0<1>:f r2.0<1;1,0>:f r3.0<1;1,0>:f\n"
                "00000050: send.dc (16|M0) r4 r5 0x0 0x100\n",
                encoding="utf-8",
            )
            code, res = gate.cmd_isa_diff(gate.build_parser().parse_args(["isa-diff", str(a), str(b)]))
            self.assertEqual(code, 0)
            self.assertTrue(res["identical"])
            code, res = gate.cmd_isa_diff(gate.build_parser().parse_args(["isa-diff", str(a), str(c)]))
            self.assertEqual(code, 1)
            self.assertFalse(res["identical"])


class TestAbbaCi(unittest.TestCase):
    def test_student_t_quantiles(self) -> None:
        refs = {1: 6.313752, 5: 2.015048, 10: 1.812461, 30: 1.697261}
        for df, expected in refs.items():
            got = gate.student_t_quantile(0.95, df)
            self.assertAlmostEqual(got, expected, delta=1e-4)

    def test_pass_inconclusive_fail_and_aa(self) -> None:
        plan = ["--order-seed", "1", "--block-order", "ABBA,ABBA,BAAB",
                "--buckets", "x,x,x", "--expected-buckets", "x",
                "--aa-samples", "1.002,0.998,1.001,0.999,1.003,0.997"]
        c, r = gate.cmd_abba_ci(
            gate.build_parser().parse_args(
                [
                    "abba-ci", *plan,
                    "--native",
                    "10.05,10.04,10.06,10.05,10.04,10.06",
                    "--candidate",
                    "10.00,10.00,10.00,10.00,10.00,10.00",
                ]
            )
        )
        self.assertEqual(c, 0)
        self.assertEqual(r["verdict"], "PASS")
        self.assertGreaterEqual(r["student_t_lcb"], 0.99)
        self.assertGreater(r["aa_calibration"]["n_required_for_threshold_80pct_power"], 0)

        c, r = gate.cmd_abba_ci(
            gate.build_parser().parse_args(
                [
                    "abba-ci", *plan,
                    "--native",
                    "10.5,10.4,9.6,9.7,10.3,9.8",
                    "--candidate",
                    "10.0,10.0,10.0,10.0,10.0,10.0",
                ]
            )
        )
        self.assertEqual(c, 4)
        self.assertEqual(r["verdict"], "INCONCLUSIVE_NOISE")

        c, r = gate.cmd_abba_ci(
            gate.build_parser().parse_args(
                [
                    "abba-ci", *plan,
                    "--native",
                    "9.85,9.84,9.86,9.85,9.84,9.86",
                    "--candidate",
                    "10.00,10.00,10.00,10.00,10.00,10.00",
                ]
            )
        )
        self.assertEqual(c, 1)
        self.assertEqual(r["verdict"], "FAIL_BELOW_THRESHOLD")


class TestG0Validate(unittest.TestCase):
    def _run(self, obj: dict):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "layouts_v0.json").write_text(json.dumps({"layout_id": "xetile16_v0"}))
            (Path(td) / "oracles_v0.json").write_text(json.dumps({"oracles": {
                "muse_gguf_cpu_ref_v0": {}, "my_fast_kernel": {}, "ref": {}
            }}))
            p = Path(td) / "g0.json"
            p.write_text(json.dumps(obj), encoding="utf-8")
            return gate.cmd_g0_validate(gate.build_parser().parse_args(["g0-validate", str(p)]))

    def test_valid_exact_pilot_manifest(self) -> None:
        c, r = self._run(
            {
                "name": "pilot1_band_map_v0",
                "layout_id": "xetile16_v0",
                "oracle_id": "muse_gguf_cpu_ref_v0",
                "numerics_mode": "EXACT",
                "reference_arithmetic_bound": True,
                "nan_policy": "preserve_canonical_qnan",
                "fma_policy": "B70_NO_FMA",
                "input_domain": "finite_f32_normal_subnormal",
                "tail_policy": "fail_closed_if_k_mod_256_ne_0",
                "workload_buckets": ["pack_iq3_xxs", "pack_q2_k", "pack_q4_k"],
                "temp_device_scratch_bytes": 0,
                "temp_host_scratch_bytes": 33554432,
            }
        )
        self.assertEqual(c, 0, msg=r)

    def test_reject_lossless_loophole_and_missing_fields(self) -> None:
        c, r = self._run(
            {
                "name": "bad_exact",
                "oracle_id": "my_fast_kernel",
                "numerics_mode": "EXACT",
                "reference_arithmetic_bound": False,
                "nan_policy": "any",
                "fma_policy": "fma",
                "input_domain": "finite",
                "tail_policy": "pad_zero",
                "workload_buckets": ["m1"],
                "temp_device_scratch_bytes": 0,
                "temp_host_scratch_bytes": 0,
            }
        )
        self.assertEqual(c, 1)
        self.assertTrue(any("reference_arithmetic_bound" in e for e in r["errors"]))

        c, r = self._run(
            {
                "name": "bad_bounded",
                "oracle_id": "ref",
                "numerics_mode": "BOUNDED",
                "input_domain": "chat",
                "tail_policy": "pad",
                "workload_buckets": [],
                "rel_l2_bound": 0.01,
                "max_abs_bound": 0.1,
                "called_lossless": True,
                "temp_device_scratch_bytes": 0,
                "temp_host_scratch_bytes": 0,
            }
        )
        self.assertEqual(c, 1)
        self.assertTrue(any("task_gate_id" in e for e in r["errors"]))
        self.assertTrue(any("workload_buckets" in e for e in r["errors"]))
        self.assertTrue(any("called_lossless" in e for e in r["errors"]))


if __name__ == "__main__":
    unittest.main()
