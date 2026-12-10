#!/usr/bin/env python3
"""CPU contract check for the Gemma4 logits allocation and live rows."""
import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

SOURCE = Path(__file__).resolve().parents[1] / (
    "experiments/own-xpu-runtime/b70-engine/src/models/gemma4_graph.hpp"
)


def capture(pattern, source):
    match = re.search(pattern, source, re.M)
    if not match:
        raise ValueError("Gemma4 source contract changed: " + pattern)
    return match[0]


CPP = r"""
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>

struct Model {
    @LIMIT@
    static constexpr int MAX_BATCH = MAX_WIDE_BATCH;
    struct Cfg { int vocab_size; } cfg;
    struct Device {
        size_t cells = 0;
        template<class T> T* alloc_dev(size_t count) { cells = count; return nullptr; }
    } dev;
    float* d_logits = nullptr;
    int wide_slots;
    Model(int requested, int vocab) : cfg{vocab}, @SLOTS@ {
        @ALLOC@
    }
    void check_wide(int B) {
        @GUARD@
    }
};

int main() {
    size_t checks = 0;
    for (const int vocab : {1, 257, 262144}) {
        for (const int requested : {-10, 0, 1, 2, 3, 4, 8, 31, 32, 63, 64, 65, 128}) {
            Model graph(requested, vocab);
            const int expected = std::clamp(requested, 1, 64);
            assert(graph.wide_slots == expected);
            assert(graph.dev.cells == static_cast<size_t>(expected) * vocab);
            for (int B = -1; B <= 65; ++B) {
                bool accepted = true;
                try { graph.check_wide(B); }
                catch (const std::runtime_error&) { accepted = false; }
                assert(accepted == (B >= 1 && B <= expected));
                if (accepted) {
                    assert(static_cast<size_t>(B) * vocab <= graph.dev.cells);
                    if (B == expected) assert(static_cast<size_t>(B) * vocab == graph.dev.cells);
                }
                ++checks;
            }
        }
    }
    std::cout << checks << " Gemma4 logits capacity cases passed\n";
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    source = parser.parse_args().source.read_text(encoding="utf-8")
    # The two projection callers currently write one row and B rows; fail
    # closed if that source contract changes, rather than modeling stale bounds.
    assert re.findall(r"launch_gemm\(q, lm_head\.type, lm_head\.ptr, d_norm, d_logits, "
                      r"cfg\.vocab_size, cfg\.n_embd, ([^)]+)\);", source) == ["1", "B"]
    cpp = (CPP.replace("@LIMIT@", capture(r"static constexpr int MAX_WIDE_BATCH = \d+;", source))
           .replace("@SLOTS@", capture(r"wide_slots\(std::max\(1, std::min\(num_slots, MAX_BATCH\)\)\)", source)
                        .replace("num_slots", "requested"))
           .replace("@ALLOC@", capture(r"\bd_logits = dev\.alloc_dev<float>\([^;\n]+\);", source))
           .replace("@GUARD@", capture(r'if \(B <= 0 \|\| B > wide_slots \|\| B > MAX_BATCH\) '
                                        r'throw std::runtime_error\("Invalid wide batch size"\);', source)))
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory) / "test.cpp"
        binary = Path(directory) / "test"
        fixture.write_text(cpp, encoding="utf-8")
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        flags = shlex.split(os.environ.get("CXXFLAGS", ""))
        subprocess.run(compiler + ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror"] +
                       flags + [str(fixture), "-o", str(binary)], check=True)
        subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    main()
