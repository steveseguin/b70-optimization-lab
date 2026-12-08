#!/usr/bin/env python3
"""CPU regression for exact Qwen4 incremental PLE row selection (no SYCL)."""

import os
from pathlib import Path
import subprocess
import tempfile

ENGINE = Path(__file__).resolve().parents[1]
HARNESS = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

PRODUCTION_HASH

struct Graph {
    static constexpr int MAX_PREFILL_CHUNK_1X = 4096;
    struct {
        int ple_ngram_size, ple_heads_per_ngram, ple_n_heads, ple_eos_token_id = 151;
        std::vector<uint64_t> ple_layer_multipliers;
        std::vector<uint32_t> ple_head_offsets, ple_head_vocab_sizes;
    } cfg;
    std::vector<std::vector<int32_t>> slot_token_history;
PRODUCTION_WINDOW
};

int main() {
    std::mt19937_64 rng(779418);
    size_t checked = 0;
    for (int n : {2, 3, 4, 8}) for (int heads : {1, 4, 8}) {
        Graph g;
        auto& c = g.cfg;
        c.ple_ngram_size = n;
        c.ple_heads_per_ngram = heads;
        const int H = c.ple_n_heads = (n - 1) * heads;
        for (int i = 0; i < n; ++i) c.ple_layer_multipliers.push_back(rng());
        for (int i = 0; i < H; ++i) {
            c.ple_head_offsets.push_back(i * 30001);
            c.ple_head_vocab_sizes.push_back(1000 + rng() % 10007);
        }
        for (int trial = 0; trial < 160; ++trial) {
            const int pos = trial % 5 ? int(rng() % 96) : trial % 7;
            std::vector<int32_t> seq(pos + 8);
            for (int32_t& t : seq) {
                const auto kind = rng() % 11;
                t = kind == 0 ? c.ple_eos_token_id : kind == 1 ? -1 : int32_t(rng() % 151936);
            }
            g.slot_token_history = {{seq.begin(), seq.begin() + pos}};
            const auto* tok = seq.data() + pos;
            for (int M = 1; M <= 8; ++M) {
                std::vector<int32_t> ref(M * H), got(M * H);
                ple_compute_ngram_rows(seq.data(), pos, M, n, heads, c.ple_eos_token_id,
                    c.ple_layer_multipliers.data(), c.ple_head_offsets.data(), c.ple_head_vocab_sizes.data(),
                    ref.data());
                g.compute_ple_rows_window(pos, tok, M, got.data());
                assert(got == ref);
                std::fill(got.begin(), got.end(), -777);
                for (int j = 0; j < M; ++j) {
                    // Simulates one submit at a time, checking future stashes remain untouched.
                    g.compute_ple_rows_window(pos, tok, j + 1, got.data(), j);
                    assert(std::equal(ref.begin(), ref.begin() + (j + 1) * H, got.begin()));
                    assert(std::all_of(got.begin() + (j + 1) * H, got.end(), [](int x) { return x == -777; }));
                }
                for (int begin = 0; begin < M; ++begin) {
                    // A ready/final deferred range may contain multiple missing rows.
                    std::fill(got.begin(), got.end(), -777);
                    g.compute_ple_rows_window(pos, tok, M, got.data(), begin);
                    assert(std::all_of(got.begin(), got.begin() + begin * H, [](int x) { return x == -777; }));
                    assert(std::equal(ref.begin() + begin * H, ref.end(), got.begin() + begin * H));
                    checked += size_t(M - begin) * H;
                }
            }
        }
    }
    std::cout << checked << " suffix row IDs matched; earlier rows untouched\n";
}
"""


def extract(source, start, end):
    begin = source.index(start)
    return source[begin:source.index(end, begin)]


def main():
    graph = (ENGINE / "src/models/qwen4_graph.hpp").read_text()
    ops = (ENGINE.parent / "shared/xe2_ops.hpp").read_text()
    window = extract(graph, "    void compute_ple_rows_window(", "    // Wave-8I: PLE n-gram")
    hash_impl = extract(ops, "inline void ple_compute_ngram_rows(", "// Wide-batch per-slot PLE")
    body = HARNESS.replace("PRODUCTION_WINDOW", window).replace("PRODUCTION_HASH", hash_impl)
    with tempfile.TemporaryDirectory() as d:
        cpp, exe = Path(d) / "test.cpp", Path(d) / "test"
        cpp.write_text(body)
        extra = (["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-no-pie"]
                 if os.getenv("SANITIZE") == "1" else [])
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                        *extra, cpp, "-o", exe], check=True)
        subprocess.run([exe], check=True)


if __name__ == "__main__":
    main()
