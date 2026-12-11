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
#include <string>
#include <array>

struct Model {
    @LIMIT@
    static constexpr int MAX_BATCH = MAX_WIDE_BATCH;
    struct Cfg { int vocab_size; } cfg;
    struct Device {
        size_t cells = 0;
        template<class T> T* alloc_dev(size_t count) { cells = count; return nullptr; }
    } dev;
    std::array<Device, 4> devs;
    struct Peer { float* d_logits = nullptr; };
    std::array<Peer, 4> peers;
    Peer& peer(int r) { return peers.at(r); }
    float* d_logits = nullptr;
    int wide_slots;
    int tp;
    bool lm_shard;
    int v_local;
    Model(int requested, int vocab, int ranks, bool shard)
        : cfg{vocab}, @SLOTS@, tp(ranks), lm_shard(shard) {
        @LOCAL@
        @BRANCH@ {
            @SHARD_ALLOC@
            @PEER_LOOP@ {
                auto& pr = peer(r);
                @PEER_ALLOC@
            }
        } else {
            @WHOLE_ALLOC@
        }
    }
    void check_wide(int B) {
        @TP_GUARD@
        @GUARD@
    }
};

int main() {
    size_t checks = 0;
    for (const int vocab : {1, 257, 262144}) {
        for (const int requested : {-10, 0, 1, 2, 3, 4, 8, 31, 32, 63, 64, 65, 128}) {
            Model graph(requested, vocab, 1, false);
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
    for (const int vocab : {65536, 262144}) {
        for (const int tp : {2, 4}) {
            for (const int slots : {1, 8, 64}) {
                for (const bool shard : {false, true}) {
                    Model graph(slots, vocab, tp, shard);
                    const auto expected = static_cast<size_t>(vocab / tp);
                    assert(graph.dev.cells == (shard ? expected : static_cast<size_t>(slots) * vocab));
                    for (int r = 1; r < tp; ++r)
                        assert(graph.devs[r].cells == (shard ? expected : 0));
                    for (int B : {1, slots}) {
                        bool rejected = false;
                        try { graph.check_wide(B); }
                        catch (const std::runtime_error&) { rejected = true; }
                        assert(rejected);
                        ++checks;
                    }
                }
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
    # Wave-15S routes these same buffers through project(); recognize both
    # forms while still checking the row count and destination at each caller.
    projected_rows = re.findall(
        r"\b(?:launch_gemm\s*\(\s*q\s*,\s*lm_head\.type\s*,\s*lm_head\.ptr"
        r"|project\s*\(\s*q\s*,\s*lm_head)\s*,\s*d_norm\s*,\s*d_logits\s*,\s*"
        r"cfg\.vocab_size\s*,\s*cfg\.n_embd\s*,\s*([^)]*)\)\s*;",
        source,
    )
    assert [rows.strip() for rows in projected_rows] == ["1", "B"], (
        f"Unexpected Gemma4 d_logits projection row counts: {projected_rows}"
    )
    shard = re.search(
        r"(if \(lm_shard\)) \{\s*(d_logits = dev\.alloc_dev<float>\([^;]+\);)"
        r"[^{}]*(for \(int r = 1; r < tp; \+\+r\)) \{\s*auto& pr = peer\(r\);\s*"
        r"(pr\.d_logits = devs\[r\]\.alloc_dev<float>\([^;]+\);)[^{}]*\}"
        r"\s*\} else \{\s*(d_logits = dev\.alloc_dev<float>\([^;]+\);)\s*\}",
        source,
    )
    assert shard, "Gemma4 rank and whole-head logits allocation branches changed"
    cpp = (CPP.replace("@LIMIT@", capture(r"static constexpr int MAX_WIDE_BATCH = \d+;", source))
           .replace("@SLOTS@", capture(r"wide_slots\(std::max\(1, std::min\(num_slots, MAX_BATCH\)\)\)", source)
                        .replace("num_slots", "requested"))
           .replace("@LOCAL@", capture(r"\bv_local = lm_shard \? cfg\.vocab_size / tp : cfg\.vocab_size;", source))
           .replace("@BRANCH@", shard[1])
           .replace("@SHARD_ALLOC@", shard[2])
           .replace("@PEER_LOOP@", shard[3])
           .replace("@PEER_ALLOC@", shard[4])
           .replace("@WHOLE_ALLOC@", shard[5])
           .replace("@TP_GUARD@", capture(r'if \(tp > 1\) throw std::runtime_error\("Gemma4 wide batching[^;\n]+;', source))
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
