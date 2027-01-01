#!/usr/bin/env python3
"""CPU contract tests for Task (A): prof_prefill_first_ split and B70_PREFILL_WARMUP."""

from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
QWEN35 = REPO_ROOT / "arcane/src/models/qwen35_graph.hpp"
QWEN4 = REPO_ROOT / "arcane/src/models/qwen4_graph.hpp"
MINICPMO_VIT = REPO_ROOT / "arcane/src/models/minicpmo_vision.hpp"


class TestPrefillWarmupAndProfCpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.q35 = QWEN35.read_text(encoding="utf-8")
        cls.q4 = QWEN4.read_text(encoding="utf-8")
        cls.vit = MINICPMO_VIT.read_text(encoding="utf-8")

    def test_qwen35_prof_prefill_first_split_and_report(self) -> None:
        self.assertIn('ProfAccum prof_prefill_first_{"qwen35_prefill_first", prof_on_};', self.q35)
        self.assertIn("bool prof_prefill_first_done_ = false;", self.q35)
        self.assertIn("if (gg->prefill_warmup_active_) return;", self.q35)
        self.assertIn(
            "acc = &a == &gg->prof_prefill_ && !gg->prof_prefill_first_done_ ? &gg->prof_prefill_first_ : &a;",
            self.q35,
        )
        self.assertIn("if (acc == &g->prof_prefill_first_) g->prof_prefill_first_done_ = true;", self.q35)
        self.assertIn("prof_prefill_first_.report(stderr);", self.q35)

    def test_qwen35_warmup_guards_and_reset(self) -> None:
        self.assertIn('b70::env_flag("B70_PREFILL_WARMUP", true)', self.q35)
        self.assertIn("warmup_prefill_kernels();", self.q35)
        self.assertIn("static constexpr int PREFILL_WARMUP_ROWS = 128;", self.q35)
        self.assertIn("require_valid_weight_layout();", self.q35)
        self.assertIn("if (rows < 2 || cur_pos != 0 || hidden_sink_ || logits_selection_active()) return;", self.q35)
        # Ensure layout validation and throwing queue barrier run before recoverable try block and reset() runs after catch.
        fn_start = self.q35.index("void warmup_prefill_kernels()")
        fn = self.q35[fn_start : fn_start + 2200]
        layout_pos = fn.index("require_valid_weight_layout();")
        barrier_pos = fn.index("for (auto& d : devs) d.q.wait_and_throw();")
        try_pos = fn.index("try {")
        reset_pos = fn.index("reset();")
        catch_pos = fn.index("} catch (...)")
        self.assertLess(layout_pos, try_pos)
        self.assertLess(barrier_pos, try_pos)
        self.assertGreater(reset_pos, catch_pos)

    def test_qwen4_prof_prefill_first_split_reset_and_raii_guard(self) -> None:
        self.assertIn('prof_prefill_first{"prefill_first", prof_on}', self.q4)
        self.assertIn("bool prof_prefill_first_done = false;", self.q4)
        self.assertIn("prof_prefill_first.report(stderr);", self.q4)
        self.assertIn("prof_prefill_first.reset_all();", self.q4)
        self.assertIn("prof_prefill_first_done = false;", self.q4)
        self.assertIn(
            "ProfAccum* next_prof = (M <= 1) ? &prof_decode : prof_prefill_first_done ? &prof_prefill : &prof_prefill_first;",
            self.q4,
        )
        self.assertIn("if (active_prof == &prof_prefill_first) prof_prefill_first_done = true;", self.q4)
        self.assertIn("struct ActiveProfGuard {", self.q4)
        self.assertIn("saved_host_rows = next_prof->host_rows;", self.q4)
        self.assertIn("active_prof = next_prof;", self.q4)
        self.assertIn("slot->host_rows = std::move(saved_host);", self.q4)
        self.assertIn("} active_prof_guard{active_prof, own_prof, saved_host_rows};", self.q4)
        self.assertLess(
            self.q4.index("saved_host_rows = next_prof->host_rows;"),
            self.q4.index("active_prof = next_prof;"),
        )

    def test_qwen4_warmup_guards_and_bcs_rethrow(self) -> None:
        self.assertIn('!env_flag("B70_PREFILL_WARMUP", true) || !env_flag("B70_PREWARM", true)', self.q4)
        self.assertIn("rewarm_prefill_kernels();", self.q4)
        self.assertIn("if (wide_slots > 1)", self.q4)
        self.assertIn("void sync_and_release_bcs_pipe(bool interrupted = false) noexcept", self.q4)
        self.assertIn("std::_Exit(1);", self.q4)
        fn_start = self.q4.index("void warmup_prefill_kernels()")
        fn = self.q4[fn_start : fn_start + 5500]
        barrier_pos = fn.index("for (auto& d : devs) d.q.wait_and_throw();")
        try_pos = fn.index("try {")
        self.assertLess(barrier_pos, try_pos)
        self.assertEqual(fn.count("vr->check_async_err();"), 2)
        self.assertIn("sync_and_release_bcs_pipe(true);", fn)
        self.assertIn("if (had_bcs && warmup_err) std::rethrow_exception(warmup_err);", fn)
        self.assertNotIn("bcs_pipe.release();", fn)

    def test_minicpmo_qkv_prepack72_present_and_disjoint(self) -> None:
        self.assertIn("struct QkvPrepack72Kernel", self.vit)
        self.assertIn("launch_qkv_prepack72(", self.vit)


if __name__ == "__main__":
    unittest.main()
