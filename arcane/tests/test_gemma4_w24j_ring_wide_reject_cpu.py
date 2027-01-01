#!/usr/bin/env python3
"""Gemma 4 SWA K/V ring and wide slots. Wave-24J (#526) had the ring reject wide decode before mutating state; since #242 P0-1
the circular ring serves 1..64 slots, and what is still rejected up front is TP > 1 and a rewind whose window rows are gone.
The policy test compiles the graph's own supports_*(), check_slot_floor(), rewind_slot(), kv_slot_rows() and SlotView."""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "arcane/src/models"
GEMMA4 = MODELS / "gemma4_graph.hpp"
ENGINE = ROOT / "arcane/src/engine.hpp"
MAIN = ROOT / "arcane/tools/b70_engine.cpp"


def method(text, head, indent="    "):
    """The member that starts with `head`, up to its closing brace at the same indentation."""
    i = text.index(indent + head)
    line_end = text.index("\n", i)
    if text[i:line_end].rstrip().endswith("}"):
        return text[i:line_end + 1]
    return text[i:re.compile(rf"^{indent}}};?\n", re.M).search(text, i).end()]


class Gemma4RingWideTest(unittest.TestCase):
    def test_source_wiring(self):
        g4 = GEMMA4.read_text(encoding="utf-8")
        eng = ENGINE.read_text(encoding="utf-8")
        main = MAIN.read_text(encoding="utf-8")

        self.assertIn("bool supports_wide_batch() const override { return tp == 1; }", g4)
        self.assertIn("bool supports_slot_prefill() const noexcept override { return tp == 1 && wide_slots > 1; }", g4)
        self.assertNotIn("Gemma4 wide K/V path is not supported", g4)
        # Every refusal of both slot APIs comes before the first change of state.
        for head in ("void forward_wide_batch_masked(", "int32_t prefill_slot_chunk(", "void prefill_slots_batch("):
            body = method(g4, head)
            guard = body[:body.index("hc.invalidate()")]
            self.assertRegex(guard, r"check_slot_floor\((?:it\.)?slot, (?:it\.)?pos")
            for change in ("mtp_h_valid_ = false", "rewind_slot(", "run_layers("):
                self.assertNotIn(change, guard, head)
        # These read linear SWA rows and stay refused on the ring.
        self.assertIn("return tp == 1 && wide_slots > 1 && !swa_ring_.active && fork_kv_on_;", g4)

        self.assertIn("std::string wide_request_error(", eng)
        self.assertIn("if (!graph || !graph->supports_wide_batch())", eng)
        self.assertIn("err = eng.wide_request_error(toks, slots, pos_arr);", main)
        self.assertIn('reply("@@ERR bad_wide_args " + err);', main)
        # WC, WCB and W / WN / WM: only the ring's own refusal keeps the session; any other invalid_argument may come from mid-pass.
        self.assertEqual(len(re.findall(r'catch \(const std::invalid_argument& e\) \{(?:\s*//[^\n]*)*\s*if \(std::string_view\(e\.what\(\)\)'
                                        r'\.starts_with\("Gemma4 SWA ring: slot "\)\) reply\("@@ERR bad_wide_args " \+ one_line\(e\.what\(\)\)\);'
                                        r'\s*else failed\(e\);\s*\} catch \(const std::exception& e\) \{\s*failed\(e\);', main)), 3)

    def test_slots_rewind_and_views_asan_ubsan(self):
        g4 = GEMMA4.read_text(encoding="utf-8")
        members = "\n".join(method(g4, h).replace(" override", "") for h in (
            "bool supports_wide_batch() const", "bool supports_slot_prefill() const", "int kv_slot_rows(",
            "void check_slot_floor(", "void rewind_slot(", "struct SlotView {", "void set_serve_mode("))
        # W's own preflight, up to its first change of state.
        wide = method(g4, "void forward_wide_batch_masked(").replace(" override", "")
        members += "\n" + wide[:wide.index("hc.invalidate()")] + "(void)needs_logits; }\n"
        cpp = r"""
#define B70_GEMMA4_RING_HOST_ONLY 1
#define B70_SHARED_HOST_ONLY 1
#include "gemma4_swa_kv_ring.hpp"
#include "xe2_host_cache.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>
#include <string_view>
#include <vector>
using namespace b70;
namespace sycl { struct half { uint16_t bits; }; }
namespace sampler { struct SamplingParams { int top_k = 0; }; }
namespace R = b70::gemma4_ring;
struct SlotState { int writes = 0; void write(int, const int32_t*, int) { ++writes; } };
struct Gemma4Graph {
    struct Layer {
        bool is_swa = false, has_kv = true;
        int n_kv_heads = 2, head_dim = 256;
        sycl::half *k_f16 = nullptr, *v_f16 = nullptr, *k_sc = nullptr, *v_sc = nullptr;
        int8_t *k_q8 = nullptr, *v_q8 = nullptr;
    };
    int tp = 1, wide_slots = 12, slot_ctx = 4096, cur_pos = 0, kv_slot_ = 0;
    R::native::Config swa_ring_;
    sampler::SamplingParams sampling_;
    std::vector<Layer> layers;
    std::array<int, 64> wide_slot_len{}, wide_slot_floor{};
    std::array<std::vector<std::pair<int, int>>, 64> slot_pic_spans_{};
    std::array<SlotState, 64> slot_prefix_{};
    static constexpr int MAX_BATCH = 64, MAX_WIDE_BATCH = 64;
    struct { int vocab_size = 100; } cfg;
    static void validate_token_ids(const int32_t*, int, int) {}
    struct { bool serve_mode = true; int inits = 0; void init(const char*, int) { ++inits; } bool active(int) const { return false; } } hc;
    std::vector<int> hc_term_h_{1};
    bool hc_swa_logged = false, hc_swa_tail = true, exact_prefix_h_enabled_ = true;
    enum class SwaPoisonMode { Off, Nan, Finite } hc_poison_mode = SwaPoisonMode::Off;
    int hc_wide_slots() const { return 1; }
    static void sync_hc_checks(Gemma4Graph&) {}
""" + members + r"""
};
template <class F> bool throws(F f) { try { f(); } catch (const std::exception&) { return true; } return false; }

int main() {
    for (const bool ring : {true, false}) {
        Gemma4Graph g;
        g.swa_ring_ = R::native::decide(ring, R::PoisonOld::Off, 1024, g.wide_slots, g.tp, g.slot_ctx);
        assert(g.swa_ring_.active == ring && g.supports_wide_batch() && g.supports_slot_prefill());

        // Owner SWA (Q8_0), full attention (FP16), shared SWA without planes: each slot's view lands on its own rows.
        const size_t dim = 512, swa_rows = ring ? 1280 : 4096;
        std::vector<int8_t> q8(12 * swa_rows * dim);
        std::vector<sycl::half> sc(12 * swa_rows * dim / 32), f16(12 * size_t(4096) * dim);
        g.layers.resize(3);
        g.layers[0].is_swa = g.layers[2].is_swa = true;
        g.layers[0].k_q8 = g.layers[0].v_q8 = q8.data();
        g.layers[0].k_sc = g.layers[0].v_sc = sc.data();
        g.layers[1].k_f16 = g.layers[1].v_f16 = f16.data();
        g.layers[2].has_kv = false;
        g.wide_slot_len[0] = 77;
        for (const int slot : {0, 1, 11}) {
            {
                const Gemma4Graph::SlotView view(g, slot, 5);
                assert(g.kv_slot_ == slot && g.cur_pos == 5);
                assert(g.layers[0].k_q8 == q8.data() + size_t(slot) * swa_rows * dim && g.layers[0].v_q8 == g.layers[0].k_q8);
                assert(g.layers[0].k_sc == sc.data() + size_t(slot) * swa_rows * dim / 32 && g.layers[0].v_sc == g.layers[0].k_sc);
                assert(g.layers[1].k_f16 == f16.data() + size_t(slot) * 4096 * dim && g.layers[1].v_f16 == g.layers[1].k_f16);
                assert(!g.layers[2].k_q8 && !g.layers[2].k_f16 && !g.layers[2].k_sc);
                q8[size_t(g.layers[0].k_q8 - q8.data()) + swa_rows * dim - 1] = 1;   // last byte of the slot is inside the plane
            }
            assert(g.layers[0].k_q8 == q8.data() && g.layers[0].v_sc == sc.data() && g.layers[1].v_f16 == f16.data());
            assert(g.kv_slot_ == 0 && g.cur_pos == 77);
        }

        // Slot 3 runs to 3000, slot 4 to 10, as WC chunks do. The marks of one do not touch the other.
        auto pass = [&](int slot, int pos, int M) {
            g.check_slot_floor(slot, pos);
            g.rewind_slot(slot, pos);
            if (ring) (void)R::native::translate(g.swa_ring_, slot, pos, M);
            g.wide_slot_len[slot] = pos + M;
        };
        for (int p = 0; p < 3000; p += 250) pass(3, p, 250);
        pass(4, 0, 10);
        pass(3, 3000, 1);
        pass(4, 10, 1);
        pass(3, 2990, 1);                                                // a short rewind keeps its window
        const auto before = g.wide_slot_len;
        const auto marks = g.swa_ring_.hw;
        assert(throws([&] { pass(3, 2500, 1); }) == ring);               // rows 1477.. were overwritten by 2757..
        if (ring) assert(g.wide_slot_len == before && g.swa_ring_.hw == marks);   // refused before any change
        if (ring) {   // W with slot 4 fine and slot 3 lost: one refusal, of the type and text that serve answers without needs_reset
            const int32_t toks[] = {1, 2}, slots[] = {4, 3}, pos[] = {5, 2500};
            int32_t out[2];
            bool refused = false;
            try { g.forward_wide_batch_masked(toks, slots, pos, 2, nullptr, out); }
            catch (const std::invalid_argument& e) { refused = std::string_view(e.what()).starts_with("Gemma4 SWA ring: slot 3 "); }
            assert(refused && g.wide_slot_len == before && g.swa_ring_.hw == marks);
        }
        pass(3, 0, 256);                                                 // a restart is always fine
        pass(3, 256, 1);
        assert(!ring || (g.swa_ring_.hw[3] == 257 && g.swa_ring_.hw[4] == 11));
    }
    // The ring has no host cache, with --serve or without: an explicit request is an error, auto turns it off.
    for (const bool serve : {true, false}) {
        Gemma4Graph g;
        g.swa_ring_.active = true;
        setenv("B70_HOST_CACHE", "1", 1);
        assert(throws([&] { g.set_serve_mode(serve); }));
        unsetenv("B70_HOST_CACHE");
        g.set_serve_mode(serve);
        assert(!g.hc.serve_mode && g.hc.inits == 0 && g.hc_term_h_.empty() && g.hc_swa_logged);
    }
    Gemma4Graph tp2;
    tp2.tp = 2;
    tp2.swa_ring_ = R::native::decide(true, R::PoisonOld::Off, 1024, 1, 2, 4096);
    assert(!tp2.swa_ring_.active && !tp2.supports_wide_batch() && !tp2.supports_slot_prefill());
    std::puts("GEMMA4_RING_WIDE_SLOTS_OK");
}
"""
        with tempfile.TemporaryDirectory() as td:
            src, exe = Path(td) / "t.cpp", Path(td) / "t"
            src.write_text(cpp, encoding="utf-8")
            subprocess.run([os.environ.get("CXX", "g++"), "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror",
                            "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer",
                            f"-I{MODELS}", f"-I{ROOT / 'arcane/include/runtime'}", str(src), "-o", str(exe)], check=True, timeout=60)
            res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("GEMMA4_RING_WIDE_SLOTS_OK", res.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
