#!/usr/bin/env python3
"""Host-only startup policy and stderr checks; no SYCL, checkpoint or GPU."""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


GRAPH = Path(__file__).resolve().parents[1] / "src" / "models" / "qwen4_graph.hpp"


class WideMtpWarningTest(unittest.TestCase):
    def test_exact_graph_policy(self):
        source = GRAPH.read_text(encoding="utf-8")
        helper = re.search(r"^    int startup_mtp_depth\(.*?^    }", source, re.M | re.S)
        self.assertIsNotNone(helper)
        loader_call = "startup_mtp_depth(req_mtp_draft, req_mtp_adaptive.enabled, req_dflash_dir.empty())"
        self.assertEqual(source.count(loader_call), 2, "GGUF and packed/HF must share the warning policy")
        constants = []
        for name in ("MAX_MTP_DRAFT", "MAX_WIDE_MTP_DRAFT", "MAX_WIDE_MTP_SLOTS"):
            match = re.search(rf"^    static constexpr int {name} = \d+;$", source, re.M)
            self.assertIsNotNone(match, name)
            constants.append(match.group())
        cpp = "\n".join((
            "#include <algorithm>\n#include <cstdio>\n#include <cstdlib>",
            "struct Fixture { int wide_slots; bool has_mtp;",
            *constants,
            helper.group(),
            "};",
            "int main(int argc, char** argv) {",
            "    if (argc != 6) return 2;",
            "    Fixture f{std::atoi(argv[1]), std::atoi(argv[2]) != 0};",
            '    std::printf("%d\\n", f.startup_mtp_depth(std::atoi(argv[3]),',
            "        std::atoi(argv[4]) != 0, std::atoi(argv[5]) != 0));",
            "}",
        ))
        # slots, MTP head, requested depth, adaptive, non-DFlash, effective, warn
        cases = (
            (1, True, -1, False, True, 2, False),
            (1, True, -1, True, True, 5, False),
            (1, True, 99, True, True, 7, False),
            (2, True, -1, False, True, 0, False),
            (8, True, 2, False, True, 2, False),
            (8, True, 5, False, True, 3, False),
            (9, True, 2, False, True, 0, True),
            (12, True, 5, True, True, 0, True),
            (9, True, 0, False, True, 0, False),
            (9, True, -1, True, True, 0, False),
            (9, False, 2, False, True, 0, False),
            (9, True, 2, False, False, 0, False),
        )
        with tempfile.TemporaryDirectory() as folder:
            source_file = Path(folder) / "test.cpp"
            binary = Path(folder) / "test"
            source_file.write_text(cpp, encoding="utf-8")
            subprocess.run([os.environ.get("CXX", "g++"), "-std=c++20", "-Wall", "-Wextra", "-Werror",
                            str(source_file), "-o", str(binary)], check=True, timeout=30)
            for slots, head, request, adaptive, allow_warn, depth, warn in cases:
                with self.subTest(slots=slots, head=head, request=request, adaptive=adaptive, allow_warn=allow_warn):
                    run = subprocess.run([str(binary), str(slots), str(int(head)), str(request), str(int(adaptive)),
                                          str(int(allow_warn))], capture_output=True, text=True, check=True, timeout=5)
                    self.assertEqual(run.stdout, f"{depth}\n")
                    if warn:
                        self.assertEqual(run.stderr.count("\n"), 1)
                        self.assertIn(f"--mtp {request} ignored with --slots {slots}", run.stderr)
                        self.assertIn("at most 8 slots (effective MTP depth 0)", run.stderr)
                    else:
                        self.assertEqual(run.stderr, "")


if __name__ == "__main__":
    unittest.main()
