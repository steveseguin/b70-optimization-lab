#!/usr/bin/env python3
"""Wave-24J (#526): Gemma 4 KV ring rejects unsupported wide decode before mutating state."""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
GEMMA4 = ROOT / "arcane/src/models/gemma4_graph.hpp"
ENGINE = ROOT / "arcane/src/engine.hpp"
MAIN = ROOT / "arcane/tools/b70_engine.cpp"


class Gemma4RingWideRejectTest(unittest.TestCase):
    def test_source_wiring(self):
        g4 = GEMMA4.read_text(encoding="utf-8")
        eng = ENGINE.read_text(encoding="utf-8")
        main = MAIN.read_text(encoding="utf-8")

        self.assertIn(
            "bool supports_wide_batch() const override { return tp == 1 && !swa_ring_.active; }",
            g4,
        )
        m = re.search(
            r"void forward_wide_batch\([^)]*\)\s*override\s*\{(.*?)hc\.invalidate\(\);",
            g4,
            re.S,
        )
        self.assertIsNotNone(m, "forward_wide_batch missing hc.invalidate()")
        guard_prefix = m.group(1)
        self.assertIn("if (swa_ring_.active)", guard_prefix)
        self.assertIn("throw std::runtime_error", guard_prefix)
        self.assertNotIn("mtp_h_valid_ = false", guard_prefix)
        self.assertNotIn("run_layers(", guard_prefix)

        self.assertIn(
            "std::string wide_request_error(",
            eng,
        )
        self.assertIn(
            "if (!graph || !graph->supports_wide_batch())",
            eng,
        )
        self.assertIn(
            "err = eng.wide_request_error(toks, slots, pos_arr);",
            main,
        )
        self.assertIn('reply("@@ERR bad_wide_args " + err);', main)

    def test_policy_and_session_preservation_asan_ubsan(self):
        g4 = GEMMA4.read_text(encoding="utf-8")
        eng = ENGINE.read_text(encoding="utf-8")

        supports = re.search(r"    bool supports_wide_batch\(\) const override \{[^\n]+\}", g4)
        self.assertIsNotNone(supports)
        wide_err = re.search(r"    std::string wide_request_error\(.*?    \}", eng, re.S)
        self.assertIsNotNone(wide_err)

        cpp = f"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

struct SwRing {{ bool active = false; }};
struct Hc {{
    int invalidations = 0;
    void invalidate() {{ ++invalidations; }}
}};

struct FakeGemma4Graph {{
    int tp = 1;
    SwRing swa_ring_;
    Hc hc;
    bool mtp_h_valid_ = true;
    int cur_pos = 0;
    int run_calls = 0;

    {supports.group().replace("override ", "")}

    void forward_wide_batch(const int32_t*, const int32_t*, const int32_t*, int, int32_t* out) {{
        if (swa_ring_.active)
            throw std::runtime_error("Gemma4 wide K/V path is not supported with B70_GEMMA4_SWA_KV_RING=1");
        if (tp > 1)
            throw std::runtime_error("Gemma4 wide batching runs on one card");
        hc.invalidate();
        mtp_h_valid_ = false;
        ++run_calls;
        out[0] = 777;
    }}
}};

struct FakeUniversalEngine {{
    FakeGemma4Graph* graph = nullptr;
    {wide_err.group()}
}};

int main() {{
    // 1. Ring active, single card -> supports_wide_batch() == false, wide_request_error() non-empty.
    FakeGemma4Graph g_ring;
    g_ring.tp = 1;
    g_ring.swa_ring_.active = true;
    g_ring.cur_pos = 640;  // beyond a 512-token SWA window
    FakeUniversalEngine e_ring{{&g_ring}};
    assert(!g_ring.supports_wide_batch());
    assert(!e_ring.wide_request_error({{10}}, {{0}}, {{640}}).empty());
    assert(!e_ring.wide_request_error({{10}}, {{0}}, {{128}}).empty());  // rewind also rejected cleanly
    assert(!e_ring.wide_request_error({{10}}, {{0}}, {{64}}).empty());   // in-window also rejected cleanly

    // Direct caller hits forward_wide_batch exception BEFORE touching hc, mtp_h_valid_, cur_pos, or run_calls.
    bool threw = false;
    int32_t out = -1;
    try {{
        g_ring.forward_wide_batch(nullptr, nullptr, nullptr, 1, &out);
    }} catch (const std::runtime_error&) {{
        threw = true;
    }}
    assert(threw);
    assert(out == -1);
    assert(g_ring.hc.invalidations == 0);
    assert(g_ring.mtp_h_valid_);
    assert(g_ring.cur_pos == 640);
    assert(g_ring.run_calls == 0);

    // 2. Ring off, single card -> wide path still permitted and runs.
    FakeGemma4Graph g_ok;
    g_ok.tp = 1;
    g_ok.swa_ring_.active = false;
    FakeUniversalEngine e_ok{{&g_ok}};
    assert(g_ok.supports_wide_batch());
    assert(e_ok.wide_request_error({{10}}, {{0}}, {{0}}).empty());
    g_ok.forward_wide_batch(nullptr, nullptr, nullptr, 1, &out);
    assert(out == 777);
    assert(g_ok.run_calls == 1);
    assert(g_ok.hc.invalidations == 1);
    assert(!g_ok.mtp_h_valid_);

    // 3. TP > 1 with ring off -> still rejected.
    FakeGemma4Graph g_tp;
    g_tp.tp = 2;
    g_tp.swa_ring_.active = false;
    FakeUniversalEngine e_tp{{&g_tp}};
    assert(!g_tp.supports_wide_batch());
    assert(!e_tp.wide_request_error({{10}}, {{0}}, {{0}}).empty());

    // 4. Null graph -> rejected.
    FakeUniversalEngine e_null{{nullptr}};
    assert(!e_null.wide_request_error({{10}}, {{0}}, {{0}}).empty());

    std::printf("GEMMA4_W24J_RING_WIDE_REJECT_OK\\n");
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "t.cpp"
            exe = Path(td) / "t"
            src.write_text(cpp, encoding="utf-8")
            subprocess.run(
                [
                    os.environ.get("CXX", "g++"),
                    "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer",
                    str(src), "-o", str(exe),
                ],
                check=True, timeout=30,
            )
            res = subprocess.run([str(exe)], capture_output=True, text=True, check=True, timeout=10)
            self.assertIn("GEMMA4_W24J_RING_WIDE_REJECT_OK", res.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
