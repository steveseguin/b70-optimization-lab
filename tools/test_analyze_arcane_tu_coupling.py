"""CPU-only tests. Synthetic files stay in memory, the real Arcane tree is read-only."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import re
import shlex
import unittest
from unittest.mock import patch

if __package__:
    from . import analyze_arcane_tu_coupling as analyzer
else:
    import analyze_arcane_tu_coupling as analyzer


Q4 = "src/models/qwen4_tu.cpp"
Q35 = "src/models/qwen35_tu.cpp"
INK = "src/models/inkling2_tu.cpp"
MAIN = "tools/b70_engine.cpp"


def invoke(*args):
    output = io.StringIO()
    with redirect_stdout(output):
        status = analyzer.main(list(args))
    return status, output.getvalue()


class SyntheticTree(unittest.TestCase):
    def setUp(self):
        self.files = dict.fromkeys(analyzer.TUS, "")

    def scan(self):
        return analyzer.analyze_tree(self.files.get)

    def cli(self, *args):
        with patch.object(analyzer, "analyze", return_value=self.scan()):
            return invoke(*args)

    def test_diamond_cycle_duplicate_and_physical_lines(self):
        self.files.update({
            Q4: '#include "a.h"\n#include "b.h"\n#include "./a.h"\n',
            "include/a.h": '#include "c.inc"\n\n// blank and comment count\n',
            "include/b.h": '#include "runtime/../c.inc"',
            "include/c.inc": '#include "a.h"\nint c;',
            "include/unreachable.h": '#include "missing.h"',
        })
        report = self.scan()
        row = report["tus"][Q4]
        self.assertEqual(row["source_loc"], 3)
        self.assertEqual(row["transitive_loc"], 9)
        self.assertEqual(row["headers"], ["include/a.h", "include/b.h", "include/c.inc"])
        self.assertEqual(report["unique_loc"], 9)
        self.assertEqual(report["total_tu_loc"], 9)
        self.assertEqual(report["headers"]["include/c.inc"]["tus"], [Q4])
        self.assertFalse(report["unresolved"])

    def test_search_order_and_distinct_equal_basenames(self):
        self.files.update({
            Q4: '#include "x.h"\n#include <x.h>\n#include "loaders/x.h"\n#include <vector>',
            "src/models/x.h": "local",
            "include/runtime/x.h": "runtime",
            "include/loaders/x.h": "loader",
            "include/kernels/dpas/x.h": "dpas",
        })
        report = self.scan()
        self.assertEqual(report["includes"][Q4],
                         ["include/loaders/x.h", "include/runtime/x.h", "src/models/x.h"])
        self.assertFalse(report["unresolved"])

    def test_pack_lookup_appends_src_only_for_pack_headers(self):
        self.files.update({
            Q4: '#include "pack_adapter.hpp"',
            "src/models/pack_adapter.hpp": '#include "runtime/pack_abi.hpp"',
            "include/runtime/pack_abi.hpp": '#include "models/model_factories.hpp"\n#include <x.h>',
            "src/models/model_factories.hpp": "",
            "src/x.h": "",
            "include/kernels/sampling/x.h": "",
        })
        report = self.scan()
        self.assertFalse(report["unresolved"])
        self.assertEqual(report["includes"]["include/runtime/pack_abi.hpp"],
                         ["include/kernels/sampling/x.h", "src/models/model_factories.hpp"])
        self.files[Q4] += '\n#include "models/model_factories.hpp"'
        self.assertEqual(self.scan()["unresolved"][0]["source"], Q4)
        del self.files["src/models/model_factories.hpp"]
        self.assertEqual(self.cli("--check")[0], 1)
        self.assertIn("include/runtime/pack_abi.hpp", {u["source"] for u in self.scan()["unresolved"]})

    def test_pack_abi_exemption_is_edge_specific(self):
        adapter = "src/models/pack_adapter.hpp"
        abi = "include/runtime/pack_abi.hpp"
        api = "src/models/inkling2_wide_cache_api.hpp"
        graph = "src/models/inkling2_graph.hpp"
        self.files.update({
            Q4: '#include "pack_adapter.hpp"',
            adapter: '#include "runtime/pack_abi.hpp"',
            abi: '#include "models/inkling2_wide_cache_api.hpp"',
            api: "", graph: "",
        })
        self.assertEqual(self.cli("--strict")[0], 0)
        for parent, child in ((Q4, graph), (Q4, api), (adapter, graph), (abi, graph), (api, graph)):
            with self.subTest(parent=parent, child=child):
                operand = child.removeprefix("src/" if parent == abi else "src/models/")
                with patch.dict(self.files, {parent: self.files[parent] + f'\n#include "{operand}"'}):
                    status, output = self.cli("--check", "--json")
                    self.assertEqual(status, 1)
                    issue, = json.loads(output)["violations"]
                    self.assertEqual(issue["path"][-2:], [parent, child])
                    self.assertIn(INK, issue["reason"])

    def test_model_pack_adapter_must_not_reach_host_cli(self):
        adapter = "src/models/pack_adapter.hpp"
        abi = "include/runtime/pack_abi.hpp"
        self.files.update({
            Q4: '#include "pack_adapter.hpp"',
            MAIN: '#include "runtime/pack_abi.hpp"',
            adapter: '#include "runtime/pack_abi.hpp"',
            abi: "",
            "include/host_bridge.hpp": '#include "../src/models/pack_adapter.hpp"',
        })
        self.assertEqual(self.cli("--strict")[0], 0)
        for extra, parent in (
            ('#include "../src/models/pack_adapter.hpp"', MAIN),
            ('#include "host_bridge.hpp"', "include/host_bridge.hpp"),
        ):
            with self.subTest(parent=parent), patch.dict(
                self.files, {MAIN: self.files[MAIN] + "\n" + extra}
            ):
                status, output = self.cli("--check", "--json")
                self.assertEqual(status, 1)
                issue, = json.loads(output)["violations"]
                self.assertEqual(issue["path"][-2:], [parent, adapter])
                self.assertIn("model TU adapter reachable from host CLI", issue["reason"])

    def test_indented_directives_comments_raw_strings_and_splicing(self):
        self.files[Q4] = (
            '/* #include "ghost.h"\n#include "ghost.h" */\n'
            'const char *s = "/* //"; // #include "ghost.h"\n'
            'auto text = R"doc(\n#include "ghost.h"\n)doc";\n'
            '// ignored \\\n#include "ghost.h"\n'
            '  # /**/ include \\\n "real.h" // comment\n'
        )
        self.files["include/real.h"] = ""
        report = self.scan()
        self.assertEqual(report["includes"][Q4], ["include/real.h"])
        self.assertFalse(report["unresolved"])

    def test_constant_guards_and_unknown_macros(self):
        self.files[Q4] = """
#if 0
#if UNKNOWN
#include "disabled.h"
#endif
#elif 1
#include "a.h"
#else
#include "never.h"
#endif
#ifdef FEATURE
#include "b.h"
#else
#include "c.h"
#endif
#include "d.h"
"""
        for name in "abcd":
            self.files[f"include/{name}.h"] = ""
        report = self.scan()
        self.assertEqual(report["includes"][Q4], [f"include/{name}.h" for name in "abcd"])
        self.assertFalse(report["unresolved"])

    def test_bad_conditional_does_not_silently_truncate(self):
        for source in ("#endif", "#else", "#elif 0", "#if 1"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                self.files[MAIN] = source
                self.scan()

    def test_three_indirect_consumers_threshold_and_budget(self):
        for tu in (Q4, Q35, INK):
            self.files[tu] = '#include "common.h"'
        self.files["include/common.h"] = '#include "leaf.h"\n'
        self.files["include/leaf.h"] = "line one\nline two"
        self.files[Q4] += '\n#include "pair.h"'
        self.files[Q35] += '\n#include "pair.h"'
        self.files["include/pair.h"] = "pair"
        report = self.scan()
        self.assertEqual(report["high_fanout"], ["include/leaf.h", "include/common.h"])
        self.assertEqual(report["headers"]["include/leaf.h"]["fanout"], 3)
        self.assertEqual(report["headers"]["include/pair.h"]["fanout"], 2)
        self.assertEqual(report["total_tu_loc"], 16)
        self.assertEqual(self.cli("--max-high-fanout", "2")[0], 0)
        self.assertEqual(self.cli("--max-high-fanout", "1")[0], 1)
        self.assertNotIn("include/pair.h", self.cli()[1])
        self.assertIn("include/pair.h", self.cli("--all")[1])
        self.assertTrue(any("leaf.h" in tip for tip in report["recommendations"]))

    def test_indirect_private_header_reports_complete_path(self):
        self.files.update({
            Q4: '#include "qwen4_graph.hpp"',
            "src/models/qwen4_graph.hpp": '#include "bridge.h"',
            "include/bridge.h": '#include "../src/models/inkling2_wide.hpp"',
            "src/models/inkling2_wide.hpp": "",
        })
        status, output = self.cli("--check", "--json")
        self.assertEqual(status, 1)
        issue, = json.loads(output)["violations"]
        self.assertEqual(issue["path"], [Q4, "src/models/qwen4_graph.hpp",
                                         "include/bridge.h", "src/models/inkling2_wide.hpp"])
        self.assertIn(INK, issue["reason"])
        self.assertEqual(self.cli()[0], 0)
        self.assertIn("bridge.h -> src/models/inkling2_wide.hpp", self.cli()[1])

    def test_exception_does_not_allow_second_edge(self):
        self.files.update({
            Q4: '#include "qwen4_graph.hpp"',
            "src/models/qwen4_graph.hpp": '#include "qwen35_vision.hpp"',
            "src/models/qwen35_vision.hpp": "",
        })
        self.assertEqual(self.cli("--check")[0], 0)
        self.assertEqual(self.cli("--strict")[0], 1)
        self.files[Q4] += '\n#include "qwen35_vision.hpp"'
        report = self.scan()
        self.assertEqual(len(report["known_couplings"]), 1)
        self.assertEqual(report["violations"][0]["path"], [Q4, "src/models/qwen35_vision.hpp"])
        self.assertEqual(self.cli("--check")[0], 1)

    def test_shared_contract_cannot_hide_private_or_device_headers(self):
        self.files.update({
            Q4: '#include "model_factories.hpp"',
            MAIN: '#include "../src/models/model_factories.hpp"',
            "src/models/model_factories.hpp": '#include "qwen4_graph.hpp"\n#include "device.hpp"',
            "src/models/qwen4_graph.hpp": "",
            "include/runtime/device.hpp": "",
        })
        issues = self.scan()["violations"]
        self.assertEqual(len(issues), 3)
        self.assertTrue(any("shared header" in v["reason"] for v in issues))
        self.assertTrue(any("host CLI" in v["reason"] for v in issues))

    def test_other_models_and_ptq10_ownership(self):
        other = "src/models/other_models_tu.cpp"
        self.files[other] = '#include "dense_graph.hpp"\n#include "gemma4_graph.hpp"'
        self.files[Q35] = '#include "ptq10_ops.hpp"'
        for header in ("dense_graph.hpp", "gemma4_graph.hpp", "ptq10_ops.hpp"):
            self.files["src/models/" + header] = ""
        self.assertEqual(self.cli("--strict")[0], 0)
        self.files[other] += '\n#include "ptq10_ops.hpp"'
        self.assertEqual(self.cli("--check")[0], 1)

    def test_new_graph_and_included_cpp_require_review(self):
        self.files[INK] = '#include "unassigned_graph.hpp"\n#include "qwen35_tu.cpp"'
        self.files["src/models/unassigned_graph.hpp"] = ""
        self.assertEqual({v["reason"] for v in self.scan()["violations"]},
                         {"unassigned model header", "included implementation file"})

    def test_external_angle_headers_ignored_but_unresolved_project_files_fail(self):
        self.files[MAIN] = ('#include <sycl/sycl.hpp>\n#include <kernels/dpas/absent.h>\n'
                            '#include "lost.hpp"\n#include HEADER\n#include "../../outside.h"')
        self.files["../outside.h"] = "outside"
        report = self.scan()
        self.assertEqual([v["include"] for v in report["unresolved"]],
                         ["kernels/dpas/absent.h", "lost.hpp", "HEADER", "../../outside.h"])
        self.assertFalse(report["headers"])
        self.assertEqual(self.cli("--check")[0], 1)

    def test_muse_wide_cache_and_qwen35_tap_bridges_reject_leaks(self):
        muse = "src/models/muse_tu.cpp"
        muse_api = "src/models/muse_wide_cache_api.hpp"
        q35_tap = "src/models/qwen35_tap.hpp"
        self.files.update({
            muse: '#include "muse_wide_cache_api.hpp"',
            Q35: '#include "qwen35_tap.hpp"',
            MAIN: '#include "../src/models/muse_wide_cache_api.hpp"\n#include "../src/models/qwen35_tap.hpp"',
            muse_api: "#include <cstdint>\n",
            q35_tap: "#include <vector>\n",
            "src/models/muse_glimmer_graph.hpp": "",
            "src/models/qwen35_graph.hpp": "",
        })
        self.assertEqual(self.cli("--check")[0], 0)
        # Bridge importing a private Muse graph header must fail --check.
        self.files[muse_api] = '#include "muse_glimmer_graph.hpp"\n'
        self.assertEqual(self.cli("--check")[0], 1)
        self.files[muse_api] = "#include <cstdint>\n"
        # Unrelated TU importing muse_wide_cache_api.hpp must fail --check.
        self.files[Q4] = '#include "muse_wide_cache_api.hpp"'
        self.assertEqual(self.cli("--check")[0], 1)
        self.files[Q4] = ""
        # Bridge importing a private Qwen3.5 graph header must fail --check.
        self.files[q35_tap] = '#include "qwen35_graph.hpp"\n'
        self.assertEqual(self.cli("--check")[0], 1)
        self.files[q35_tap] = "#include <vector>\n"
        # Unrelated TU importing qwen35_tap.hpp must fail --check.
        self.files[Q4] = '#include "qwen35_tap.hpp"'
        self.assertEqual(self.cli("--check")[0], 1)

    def test_missing_translation_unit_is_an_input_error(self):
        del self.files[INK]
        with self.assertRaisesRegex(ValueError, INK):
            self.scan()
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            invoke("--root", str(Path(__file__).parent / "nonexistent-tree"))
        self.assertEqual(error.exception.code, 2)

    def test_digest_stable_and_sensitive_to_same_length_edit(self):
        self.files[Q4] = '#include "file.h"'
        self.files["include/file.h"] = "alpha"
        first = self.scan()
        self.assertEqual(first, self.scan())
        self.files["include/file.h"] = "omega"
        self.assertNotEqual(first["source_sha256"], self.scan()["source_sha256"])


class ArcaneTree(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = analyzer.analyze()

    def test_sources_and_search_order_match_both_builds(self):
        self.assertEqual(len(analyzer.TUS), 9)
        for script in ("build.sh", "build_dev.sh"):
            with self.subTest(script=script):
                source = (analyzer.DEFAULT_ROOT / "scripts" / script).read_text(encoding="utf-8")
                # obj_stamp and compile_one also compare against the main
                # path. Count manifest entries only, preserving real duplicates.
                name = "TUS" if script == "build.sh" else "SRCS"
                manifest = re.search(rf"^{name}=\((.*?)^\)", source, re.M | re.S)[1]
                entries = shlex.split(manifest, comments=True)
                sources = [e.split("|")[1] if name == "TUS" else e for e in entries]
                self.assertCountEqual(sources, ["$HERE/" + p for p in analyzer.TUS])
                dirs = re.findall(r'"-I\$HERE/(include[^"$]*)"', source.split("for sub in")[0])
                kernels = re.search(r'for sub in ([^;]+); do INCLUDE_FLAGS', source)[1].split()
                dirs.extend("include/kernels/" + k for k in kernels)
                self.assertEqual(tuple(dirs), analyzer.INCLUDE_DIRS)
                extras = re.findall(r'INCLUDE_FLAGS\+=\("-I\$HERE/([^"$]+)"\)', source)
                expected = analyzer.PACK_INCLUDE_DIRS if script == "build.sh" else analyzer.INCLUDE_DIRS
                self.assertEqual(tuple(dirs + extras), expected)

    def test_factory_cli_and_shared_kernels(self):
        report = self.report
        self.assertFalse(report["unresolved"])
        self.assertFalse(report["violations"])
        self.assertEqual(report["headers"]["src/models/pack_adapter.hpp"]["tus"],
                         [tu for tu in analyzer.TUS if tu != MAIN])
        self.assertEqual(report["headers"]["include/runtime/pack_abi.hpp"]["tus"], list(analyzer.TUS))
        self.assertEqual(set(report["includes"]["include/runtime/pack_abi.hpp"]), {
            "src/models/model_factories.hpp", "include/runtime/dense_prefix_ckpt.hpp",
            "src/models/qwen4_wide_cache_api.hpp", "src/models/dsv41_wide_cache_api.hpp",
            "src/models/inkling2_wide_cache_api.hpp",
        })
        self.assertEqual(report["headers"]["src/models/model_factories.hpp"]["fanout"], len(analyzer.TUS))
        self.assertEqual(report["headers"]["src/models/qwen4_graph.hpp"]["tus"], [Q4])
        muse = "src/models/muse_tu.cpp"
        self.assertEqual(report["headers"]["src/models/muse_glimmer_graph.hpp"]["tus"], [muse])
        self.assertNotIn("src/models/dense_graph.hpp", report["tus"][muse]["headers"])
        self.assertNotIn("include/runtime/device.hpp", report["tus"][MAIN]["headers"])
        self.assertNotIn("src/models/dense_graph.hpp", report["tus"]["src/models/mla_moe_tu.cpp"]["headers"])
        for path in ("include/kernels/dpas/xe2_gemv.hpp", "include/kernels/norm_hc/xe2_ops.hpp"):
            self.assertIn(path, report["high_fanout"])
            self.assertTrue(any(path in tip for tip in report["recommendations"]))

    def test_shared_prefill_and_sampling_do_not_pull_in_foreign_graphs(self):
        headers = self.report["headers"]
        deepseek = "src/models/mla_moe_tu.cpp"
        other = "src/models/other_models_tu.cpp"
        muse = "src/models/muse_tu.cpp"
        for name in ("qwen4_q8p_prefill_fast", "qwen4_hc_prefill_fast"):
            self.assertEqual(headers[f"src/models/{name}.hpp"]["tus"], [Q4, deepseek])
        self.assertEqual(headers["src/models/gemma4_softcap_argmax.hpp"]["tus"], [other, muse])
        self.assertEqual(headers["src/models/gemma4_graph.hpp"]["tus"], [other])
        self.assertEqual(headers["src/models/nemochonk_graph.hpp"]["tus"], ["src/models/nemochonk_tu.cpp"])
        reviewed = {(edge["path"][0], *edge["path"][-2:]) for edge in self.report["known_couplings"]}
        self.assertEqual(reviewed, set(analyzer.KNOWN))

    def test_muse_df2_shared_validator_boundary(self):
        muse = "src/models/muse_tu.cpp"
        shared = "include/runtime/muse_df2_validate.hpp"
        private = "src/models/muse_glimmer_dflash_host.hpp"
        headers = self.report["headers"]
        # The host-only DF2 geometry/validator header is shared by exactly the CLI and Muse TU.
        self.assertEqual(headers[shared]["tus"], [muse, MAIN])
        # The model-private DFlash host header must no longer reach the CLI (directly or transitively).
        self.assertEqual(headers[private]["tus"], [muse])
        self.assertNotIn(private, self.report["tus"][MAIN]["headers"])
        # The shared validator pulls only runtime/loader dependencies, never model-private code.
        self.assertTrue(self.report["includes"][shared])
        for child in self.report["includes"][shared]:
            self.assertTrue(child.startswith("include/"), child)
        self.assertIsNone(analyzer.boundary(MAIN, MAIN, shared))
        self.assertIsNotNone(analyzer.boundary(MAIN, MAIN, private))
        self.assertIsNotNone(analyzer.boundary(MAIN, shared, private))

    def test_muse_wide_cache_api_and_qwen35_tap_boundaries(self):
        muse = "src/models/muse_tu.cpp"
        muse_api = "src/models/muse_wide_cache_api.hpp"
        q35_tap = "src/models/qwen35_tap.hpp"
        headers = self.report["headers"]
        # Both narrow host-only bridge headers have exact 2-TU fanout and zero local includes.
        self.assertEqual(headers[muse_api]["tus"], [muse, MAIN])
        self.assertEqual(self.report["includes"][muse_api], [])
        self.assertNotIn(muse_api, self.report["includes"]["include/runtime/pack_abi.hpp"])
        self.assertNotIn("src/models/muse_glimmer_graph.hpp", self.report["tus"][MAIN]["headers"])
        self.assertNotIn("include/runtime/device.hpp", self.report["tus"][MAIN]["headers"])
        self.assertEqual(headers[q35_tap]["tus"], [Q35, MAIN])
        self.assertEqual(self.report["includes"][q35_tap], [])
        self.assertNotIn("src/models/qwen35_graph.hpp", self.report["tus"][MAIN]["headers"])

    def test_host_sampler_and_qwen_repack_boundaries(self):
        headers = self.report["headers"]
        self.assertEqual(headers["include/kernels/sampling/sampler_params.hpp"]["fanout"], len(analyzer.TUS))
        self.assertNotIn(MAIN, headers["include/kernels/sampling/xe2_sampler.hpp"]["tus"])
        self.assertIn(Q35, headers["src/models/q4_0_p_repack.hpp"]["tus"])
        self.assertEqual(headers["src/models/gemma4_mtp.hpp"]["tus"], ["src/models/other_models_tu.cpp"])
        self.assertTrue(analyzer.boundary(MAIN, "src/models/model_graph.hpp",
                                         "include/kernels/sampling/xe2_sampler.hpp"))
        self.assertTrue(analyzer.boundary(Q35, "src/models/qwen35_mtp.hpp", "src/models/gemma4_mtp.hpp"))

    def test_reverse_index_and_line_totals(self):
        report = self.report
        root = analyzer.DEFAULT_ROOT
        self.assertEqual(set(report["high_fanout"]), {path for path, row in report["headers"].items()
                                                     if row["fanout"] >= 3})
        for path, info in report["headers"].items():
            self.assertEqual(info["tus"], [tu for tu in analyzer.TUS if path in report["tus"][tu]["headers"]])
            self.assertEqual(info["fanout"], len(info["tus"]))
        for tu, row in report["tus"].items():
            files = set(row["headers"]) | {tu}
            self.assertEqual(row["transitive_loc"], sum(len((root / p).read_bytes().splitlines()) for p in files))
        self.assertGreater(report["total_tu_loc"], report["unique_loc"])

    def test_cli_json_and_human_summary(self):
        status, output = invoke("--root", str(analyzer.DEFAULT_ROOT.parent), "--json", "--check")
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(output), self.report)
        text = analyzer.summary(self.report)
        self.assertIn("High fan-out (>= 3 TUs)", text)
        self.assertIn("Recommended splits", text)
        for path in (*analyzer.TUS, *self.report["high_fanout"]):
            self.assertIn(path, text)


if __name__ == "__main__":
    unittest.main()
