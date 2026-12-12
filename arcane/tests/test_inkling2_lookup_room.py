#!/usr/bin/env python3
"""Check native Inkling lookup index catch-up without a GPU or checkpoint."""

from pathlib import Path
import os
import subprocess
import tempfile

ENGINE = Path(__file__).resolve().parents[1]
HARNESS = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

// Preparation telemetry is independent of the lookup index.
namespace ink_df2 { struct Drafter { struct PrepareStats {}; }; }
constexpr int verify_max = 8;
PRODUCTION_STATE

auto lookup(SpecState& sp, std::vector<int32_t>& seen, int32_t cur_tok, int room) {
    constexpr int spec_max = 7, vocab = 200058;
PRODUCTION_LOOKUP
    return std::pair{lnn, gl};
}

int main() {
    {
        // Unique tokens make every indexed window distinct.
        std::vector<int32_t> prompt(32768);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int32_t(i);
        SpecState idle, eager;
        const auto result = lookup(idle, prompt, 40000, 0);
        assert(result.first == 0 && result.second.empty());
        for (const auto& map : idle.ngrams) assert(map.empty());
        lookup(eager, prompt, 40000, 1);
        size_t entries = 0;
        for (const auto& map : eager.ngrams) entries += map.size();
        assert(entries == 98298);
        assert(prompt.size() == 32768);
        std::cout << "32K zero-room index: 0 instead of " << entries << " entries\n";
    }
    size_t checks = 0;
    std::mt19937 rng(822174);
    for (int trial = 0; trial < 4096; ++trial) {
        SpecState lazy, eager;
        std::vector<int32_t> seen;
        const int size = trial % 313;
        const int32_t choices = trial % 2 ? 4 : 2048;
        for (int j = 0; j < size; ++j) seen.push_back(int32_t(rng() % choices));
        if (trial % 3 == 0 && seen.size() > 4) seen[2] = 200060;  // picture sentinel
        for (int j = 0; j < 18; ++j) {
            const int32_t cur = int32_t(rng() % choices);
            const int room = j % 6 < 3 ? 0 : (1 + int(rng() % 7));
            const size_t size_before = seen.size();
            if (room == 0) {
                int before[3] = {lazy.upto[0], lazy.upto[1], lazy.upto[2]};
                // Before the guard, the index always caught up, even though
                // there was no guess to consume. Only index state matters here.
                lookup(eager, seen, cur, 1);
                const auto actual = lookup(lazy, seen, cur, 0);
                assert(actual.first == 0 && actual.second.empty());
                for (int k = 0; k < 3; ++k) assert(lazy.upto[k] == before[k]);
            } else {
                const auto expected = lookup(eager, seen, cur, room);
                const auto actual = lookup(lazy, seen, cur, room);
                assert(actual == expected);
                for (int k = 0; k < 3; ++k) {
                    assert(lazy.upto[k] == eager.upto[k]);
                    assert(lazy.ngrams[k] == eager.ngrams[k]);
                }
                ++checks;
            }
            assert(seen.size() == size_before);
            seen.push_back(cur);  // stand-in for committing the input position
        }
    }
    std::cout << checks << " eligible follow-up lookups matched\n";
}
"""


def extract(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


def main():
    source = (ENGINE / "src/models/inkling2_graph.hpp").read_text()
    state = extract(source, "    struct SpecState {", "    } spec;") + "};"
    loop = extract(source, "        // Lookup guesses:", "        const float ql")
    body = HARNESS.replace("PRODUCTION_STATE", state).replace("PRODUCTION_LOOKUP", loop)
    flags = (["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-no-pie"]
             if os.getenv("SANITIZE") == "1" else [])
    with tempfile.TemporaryDirectory() as directory:
        cpp = Path(directory, "test.cpp")
        exe = Path(directory, "test")
        cpp.write_text(body)
        subprocess.run([os.getenv("CXX", "c++"), "-std=c++20", "-O2", "-Wall", "-Wextra",
                        "-Werror", *flags, str(cpp), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
