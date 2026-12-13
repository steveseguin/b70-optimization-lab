"""CPU-only + ASan/UBSan test for #351 JSON grammar tree checkpoint reuse."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ARCANE = Path(__file__).resolve().parents[1]
SRC_DIR = ARCANE / "src" / "models"
SAMPLING_DIR = ARCANE / "include" / "kernels" / "sampling"

CPP = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "model_graph.hpp"

using namespace b70;
using namespace b70::json_schema;

struct Tree {
    std::vector<int32_t> ids;
    std::vector<int> p;
    void add(int32_t tok, int parent) {
        ids.push_back(tok);
        p.push_back(parent);
    }
};

static JsonVerifyPlan run_tree(const Engine& root, uint32_t bits, const Tree& t) {
    Engine root_copy(root);
    JsonVerifyPlan plan(root_copy, bits, int(t.ids.size()));
    plan.tree(root, t.ids.data(), int(t.ids.size()), [&](int i) { return t.p[i]; });
    return plan;
}

static Tree make_bench_tree(int n, int shape) {
    Tree t;
    t.add(0, 0);
    for (int i = 1; i < n; ++i)
        t.add('a' + (i % 26), shape == 0 ? i - 1 : shape == 1 ? (i - 1) / 2 : (i % 3 == 0 ? 0 : i - 1));
    return t;
}

int main(int argc, char** argv) {
    const char* ck_env = std::getenv("ARCANE_JSON_TREE_CHECKPOINT");
    const bool want_ck = !ck_env || !ck_env[0] || (std::strcmp(ck_env, "0") != 0 && std::strcmp(ck_env, "false") != 0);
    assert(JsonVerifyPlan::json_tree_checkpoint_enabled() == want_ck);

    constexpr int vocab_n = 248320;
    std::vector<std::string> pieces;
    pieces.reserve(vocab_n);
    for (int i = 0; i < 256; ++i) pieces.emplace_back(1, char(i));
    pieces.emplace_back();  // 256 = terminal EOS
    for (int i = 257; i < vocab_n; ++i)
        pieces.push_back(i % 32 == 0 ? ("abc" + std::to_string(i)) : ("content" + std::to_string(i)));
    Vocabulary vocab(std::move(pieces), 256);

    std::mt19937 rng(164);
    size_t checked_rows = 0;
    for (int mode = 0; mode < 3; ++mode) {
        Engine root(
            vocab,
            mode == 2
                ? Schema::compile(R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false})")
                : Schema::json_object());
        assert(root.feed(mode == 0 ? "{\"text\":\"" : mode == 1 ? "{}" : "{\"ok\":"));
        const Mask saved = root.allowed_mask();
        for (int rep = 0; rep < 256; ++rep) {
            Tree t;
            t.add(0, 0);
            int rows = 1 + int(rng() % 8);
            for (int i = 1; i < rows; ++i) {
                const char* bytes = " \t\natruefalsenull}{[]\\\"";
                int32_t tok = (rng() % 4 == 0) ? 256
                              : (rng() % 11 == 0) ? -1
                              : (rng() % 13 == 0) ? (vocab_n + 7)
                              : int32_t(bytes[rng() % std::char_traits<char>::length(bytes)]);
                t.add(tok, int(rng() % unsigned(i)));
            }
            auto plan = run_tree(root, vocab_n, t);
            assert(plan.rows() == rows);
            std::printf("m=%d r=%d v:", mode, rows);
            for (uint8_t v : plan.valid) std::printf("%u", unsigned(v));
            uint64_t hash = 14695981039346656037ull;
            for (uint32_t w : plan.masks) {
                hash ^= w;
                hash *= 1099511628211ull;
            }
            std::printf(":%016llx\n", static_cast<unsigned long long>(hash));
            checked_rows += size_t(rows);
        }
        assert(root.allowed_mask() == saved && !root.stopped());

        // Malformed parent checks (including when preceded by a dead branch).
        for (int scenario = 0; scenario < 2; ++scenario) {
            Tree malformed;
            malformed.add(0, 0);
            malformed.add(256, 0);
            malformed.add('a', scenario == 0 ? 2 : -1);
            bool threw = false;
            try { (void)run_tree(root, vocab_n, malformed); }
            catch (const std::invalid_argument&) { threw = true; }
            assert(threw);
        }

        // Stopped root yields 0 rows without error.
        Engine stopped_root(vocab, Schema::json_object());
        assert(stopped_root.feed("{}"));
        assert(stopped_root.step(256) && stopped_root.stopped());
        Tree small;
        small.add(0, 0);
        small.add('a', 0);
        auto empty_plan = run_tree(stopped_root, vocab_n, small);
        assert(empty_plan.rows() == 0);
    }
    std::printf("checked_rows=%zu\n", checked_rows);

    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        std::string schema = R"({"type":"object","additionalProperties":false,"properties":{"text":{"type":"string"})";
        for (int i = 0; i < 80; ++i) schema += ",\"f" + std::to_string(i) + "\":{\"type\":\"integer\"}";
        schema += "}}";
        Engine root(vocab, Schema::compile(schema));
        for (int i = 0; i < 80; ++i) {
            root.reset();
            assert(root.feed("{\"f" + std::to_string(i) + "\":0,"));
            (void)root.allowed_mask();
        }
        root.reset();
        assert(root.feed("{\"text\":\""));
        (void)root.allowed_mask();
        auto t = make_bench_tree(8, 1);
        std::vector<double> us;
        for (int i = 0; i < 31; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            auto p = run_tree(root, vocab_n, t);
            auto t1 = std::chrono::steady_clock::now();
            assert(p.rows() == 8);
            us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(us.begin(), us.end());
        std::fprintf(stderr, "BENCH ck=%d cache=%zu p50=%.2f us\n",
                     int(want_ck), root.cached(), us[us.size() / 2]);
    }
    return 0;
}
"""


class JsonTreeCheckpointCPU(unittest.TestCase):
    def test_checkpoint_parity_and_asan(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe_opt = Path(tmp) / "tree_ck_opt"
            exe_asan = Path(tmp) / "tree_ck_asan"
            common_flags = [
                "g++", "-std=c++20", "-Wall", "-Wextra", "-Werror",
                "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY",
                "-I", str(SRC_DIR), "-I", str(SAMPLING_DIR),
                "-x", "c++", "-",
            ]
            subprocess.run(common_flags + ["-O2", "-o", str(exe_opt)], check=True, text=True, input=CPP)
            subprocess.run(
                common_flags + ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-o", str(exe_asan)],
                check=True, text=True, input=CPP,
            )

            outputs = {}
            for val in (None, "1", "0", "false"):
                env = os.environ.copy()
                env.pop("ARCANE_JSON_TREE_CHECKPOINT", None)
                if val is not None:
                    env["ARCANE_JSON_TREE_CHECKPOINT"] = val
                outputs[val] = subprocess.check_output([str(exe_opt), "--bench"], env=env, timeout=30)

            self.assertEqual(outputs[None], outputs["1"])
            self.assertEqual(outputs[None], outputs["0"])
            self.assertEqual(outputs[None], outputs["false"])

            asan_env = os.environ.copy()
            asan_env["ASAN_OPTIONS"] = "detect_leaks=0"
            for val in ("1", "0"):
                asan_env["ARCANE_JSON_TREE_CHECKPOINT"] = val
                asan_out = subprocess.check_output([str(exe_asan)], env=asan_env, timeout=45)
                self.assertEqual(asan_out, outputs[None])


if __name__ == "__main__":
    unittest.main()
