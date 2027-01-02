#!/usr/bin/env python3
"""P0-3: Gemma 4 MTP on the circular SWA ring and with several slots. Host only, no GPU and no oneAPI.
The model drives gemma4_swa_kv_ring.hpp through decode_step_mtp()'s schedule (draft at P, verify 1 + k rows, roll back to
P + commit) between wide steps of other slots, and checks every row that the drafter reads, with stale rows poisoned."""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

MODELS = Path(__file__).resolve().parents[1] / "src/models"

MODEL = r"""
#define B70_GEMMA4_RING_HOST_ONLY 1
#include "gemma4_swa_kv_ring.hpp"
#include <cstdlib>
#include <random>
#include <vector>
namespace R = b70::gemma4_ring;
namespace N = R::native;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); std::exit(1); } } while (0)

struct Sim {
    N::Config c;
    std::vector<std::vector<long>> row;   // per slot, per ring row: the id of the K/V written there, -1 = poisoned
    std::vector<std::vector<long>> want;  // per slot, per position: the id written last
    long id = 0;
    Sim(int W, int slots, int ctx) : c(N::decide(true, R::PoisonOld::Nan, W, slots, 1, ctx)) {
        CHECK(c.active && c.cap == W + 256);
        row.assign(slots, std::vector<long>(c.cap, -1));
        want.assign(slots, std::vector<long>(ctx, -2));
    }
    void target(int s, int pos0, int M) {   // translate, write, poison, attend
        (void)N::translate(c, s, pos0, M);
        for (int p = pos0; p < pos0 + M; ++p) row[s][p % c.cap] = want[s][p] = ++id;
        const auto st = N::stale_span(pos0, M, c.window, c.cap);
        for (int i = 0; i < st.stale; ++i) row[s][N::stale_row(i, st.first, c.cap)] = -1;
        for (int m = 0; m < M; ++m)
            for (int p = R::live_lo(pos0 + m, c.window); p <= pos0 + m; ++p) CHECK(row[s][p % c.cap] == want[s][p]);
    }
    bool draft(int P) {   // Gemma4Mtp::draft(): the query at P sees [max(0, P - win), P) of slot 0
        const int win = c.window - 1;
        const auto live = N::read_span(P - 1, 1, win, c.cap);
        CHECK(live.ok && live.lo == std::max(0, P - win) && live.len == P - live.lo);
        for (int i = 0; i < live.len; ++i) {
            // The linear kernel indexes rows from direct_pos0; the ring kernel wraps.
            const int r = live.wraps ? (live.row + i) % c.cap : live.direct_pos0 + 1 - live.len + i;
            CHECK(r >= 0 && r < c.cap && row[0][r] == want[0][live.lo + i]);
        }
        // The linear kernel starts at max(0, direct_pos0 + 1 - win): the same window length as on linear K/V.
        if (!live.wraps) CHECK(live.direct_pos0 + 1 - std::max(0, live.direct_pos0 + 1 - win) == live.len);
        return live.wraps;
    }
};

int main() {
    for (const auto& [P, lo, wraps] : {std::array<int, 3>{1, 0, 0}, {1023, 0, 0}, {1025, 2, 0}, {1280, 257, 0}, {1281, 258, 1}, {2303, 1280, 0}}) {
        const auto s = N::read_span(P - 1, 1, 1023, 1280);
        CHECK(s.ok && s.lo == lo && s.wraps == bool(wraps) && s.len == P - lo);
    }
    std::mt19937 rng(3);
    for (const int W : {2, 64, 512, 1024}) for (const int slots : {1, 12, 64}) {
        const int ctx = 12 * (W + 256);
        Sim g(W, slots, ctx);
        std::vector<int> len(slots, 0);
        long drafts = 0, wrapped = 0, plain = 0;
        bool h_valid = false;
        while (len[0] + 300 < ctx) {
            const int what = int(rng() % 16);
            if (len[0] == 0 || what == 0) {   // a prompt chunk on the serial path leaves h valid
                const int M = 1 + int(rng() % 256);
                g.target(0, len[0], M);
                len[0] += M; h_valid = true;
            } else if (what == 1) {           // W / WC on some slot: h is dropped, slot 0 may have moved
                const int s = int(rng() % slots);
                if (len[s] + 1 >= ctx) len[s] = 0;
                g.target(s, len[s], 1);
                ++len[s]; h_valid = false;
            } else if (!h_valid) {            // decode_step_mtp() without h: forward_chunk() of one row
                g.target(0, len[0], 1);
                ++len[0]; h_valid = true; ++plain;
            } else {
                const int k = 1 + int(rng() % 4), P = len[0];
                wrapped += g.draft(P);
                ++drafts;
                g.target(0, P, 1 + k);
                len[0] = P + 1 + int(rng() % (k + 1));
                CHECK(g.c.hw[0] - len[0] <= 4 && g.c.hw[0] <= R::live_lo(len[0], W) + g.c.cap);
            }
        }
        std::printf("SIM W=%d slots=%d drafts=%ld wrapped=%ld plain=%ld ok\n", W, slots, drafts, wrapped, plain);
        CHECK(drafts > 50 && plain > 0 && wrapped < drafts && (wrapped > 0) == (W > 2));   // W = 2: one row, no wrap
    }
    std::puts("PASS");
}
"""


def body(text, head):
    i = text.index(head)
    return text[i:text.index("\n    }\n", i)]


class Gemma4P03Test(unittest.TestCase):
    def test_ring_drafter_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, exe = Path(tmp) / "model.cpp", Path(tmp) / "model"
            src.write_text("#include <algorithm>\n#include <array>\n" + MODEL, encoding="utf-8")
            subprocess.run([os.environ.get("CXX", "g++"), "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror",
                            "-fsanitize=address,undefined", "-fno-sanitize-recover=all", f"-I{MODELS}", str(src), "-o", str(exe)],
                           check=True)
            res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        self.assertEqual(res.returncode, 0, res.stdout[-2000:] + res.stderr[-2000:])
        self.assertIn("PASS", res.stdout)
        self.assertEqual(res.stdout.count(" ok\n"), 12)

    def test_source_wiring(self):
        g4 = (MODELS / "gemma4_graph.hpp").read_text(encoding="utf-8")
        mtp = (MODELS / "gemma4_mtp.hpp").read_text(encoding="utf-8")
        draft = body(mtp, "    void draft(sycl::queue& q")
        self.assertIn('#include "gemma4_swa_kv_ring.hpp"', mtp)
        self.assertIn("read_span(P - 1, 1, win, swa_ring_cap)", draft)
        self.assertEqual(len(re.findall(r"launch_gqa_attn_ring_auto<(?:true|false), false>\(", draft)), 2)
        self.assertEqual(len(re.findall(r"d_attn,\s+1, kv_pos0, n_heads", draft)), 2)
        self.assertIn("lw.rope_dim, P, lw.rope_theta", draft)   # RoPE keeps the logical position
        self.assertIn("swa_ring_cap != 0 && (swa_window < 2 || swa_ring_cap < swa_window)", mtp)
        # Without a valid h the step is a plain target step, whatever moved slot 0.
        step = body(g4, "    // One speculative step: feed cur_tok")
        self.assertLess(step.index("if (!mtp_h_valid_ || P <= 0 || k <= 0) {"), step.index("mtp_->draft("))
        for head in ("void forward_wide_batch_masked(", "int32_t prefill_slot_chunk(", "void prefill_slots_batch(", "bool fork_slot_kv(",
                     "void load_slot_snapshot("):
            self.assertIn("mtp_h_valid_ = false;", body(g4, "    " + head), head)
        for head in ("void forward_wide_batch_masked(", "int32_t prefill_slot_chunk(", "void prefill_slots_batch("):
            self.assertIn("validate_token_ids(", body(g4, "    " + head), head)   # picture IDs are above the vocabulary

    def test_image_span_boundary_guards(self):
        g4 = (MODELS / "gemma4_graph.hpp").read_text(encoding="utf-8")
        self.assertIn("slot_pic_spans_", g4)
        check_fn = body(g4, "    void check_slot_floor(")
        rewind_fn = body(g4, "    void rewind_slot(")
        fork_fn = body(g4, "    bool fork_slot_kv(")
        mm_fn = body(g4, "    int32_t forward_multimodal(")
        self.assertIn("cannot rewind inside image span", check_fn)
        self.assertIn("lo < pos && pos < hi", check_fn)
        self.assertIn("slot_pic_spans_[static_cast<size_t>(slot)].clear()", rewind_fn)
        self.assertIn("s.second > pos", rewind_fn)
        self.assertIn("cannot fork slot", fork_fn)
        self.assertLess(fork_fn.index("cannot fork slot"), fork_fn.index("fork_kv::launch("))
        self.assertIn("span.second <= n_pos", fork_fn)
        self.assertIn("slot_pic_spans_[0].push_back({pic_pos0, pic_pos0 + part.count})", mm_fn)
        # Execute boundary rule on slot 0 and a forked destination slot (transitive safety).
        spans = [(10, 50), (80, 120)]
        def allowed(s, pos):
            return not any(lo < pos < hi for lo, hi in s)
        self.assertTrue(allowed(spans, 0))
        self.assertTrue(allowed(spans, 10))
        self.assertTrue(allowed(spans, 50))
        self.assertFalse(allowed(spans, 11))
        self.assertFalse(allowed(spans, 49))
        self.assertFalse(allowed(spans, 100))
        forked = [sp for sp in spans if sp[1] <= 60]
        self.assertEqual(forked, [(10, 50)])
        self.assertFalse(allowed(forked, 25))
        self.assertTrue(allowed(forked, 50))


if __name__ == "__main__":
    unittest.main()
