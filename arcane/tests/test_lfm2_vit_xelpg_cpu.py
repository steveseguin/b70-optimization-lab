"""Pure-CPU contract & kernel purity tests for Wave H Xe-LPG LFM2-VL ViT acceleration."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
VISION_HPP = ROOT / "src/models/lfm3_vision.hpp"


class TestLfm2VitXeLpgContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = VISION_HPP.read_text(encoding="utf-8")

    def test_xelpg_kernels_strictly_guarded_and_zero_dpas_esimd(self):
        # Xe2 B70 device bitcode must remain untouched: TiledGemm and TiledAttention live inside #ifdef B70_XE_LPG.
        m_ifdef = re.search(r"#ifdef\s+B70_XE_LPG\b.*?struct\s+TiledGemm\b.*?struct\s+TiledAttention\b.*?#endif",
                            self.src, re.S)
        self.assertIsNotNone(m_ifdef, "TiledGemm and TiledAttention must stay inside #ifdef B70_XE_LPG")
        block = m_ifdef.group(0)
        code_only = re.sub(r"//[^\n]*", "", block)
        for forbidden in ("dpas", "esimd", "joint_matrix", "it.barrier("):
            self.assertNotIn(forbidden, code_only.lower(), f"Forbidden token {forbidden!r} in Xe-LPG SIMT block")
        self.assertIn("grf_size<256>", block)
        self.assertIn("sub_group_size<SG>", block)
        self.assertIn("sycl::group_barrier(it.get_group())", block)
        self.assertIn("sycl::select_from_group", block)

    def test_tile_geometry_and_bank_conflict_padding(self):
        self.assertIn("static constexpr int BM = 64;", self.src)
        self.assertIn("static constexpr int BN = 64;", self.src)
        self.assertIn("static constexpr int BK = 16;", self.src)
        self.assertIn("static constexpr int SMW_STRIDE = BN + 1;", self.src)
        self.assertIn("static constexpr int SMK_STRIDE = BKV + 1;", self.src)

    def test_runtime_toggle_and_opt_in_stage_profiler(self):
        self.assertIn('env_flag("B70_LFM2_VIT_TILED", true)', self.src)
        self.assertIn('env_tri("B70_LFM2_VIT_TILED_ATTN")', self.src)
        self.assertIn('env_flag("B70_LFM2_VIT_PROF", false)', self.src)

    def test_lossless_policy_separates_exact_gemm_from_approx_attention(self):
        # #783: TiledAttention (bounded-approx) must not run by default in --mode lossless,
        # must follow vit_fast_fp16_enabled() unless explicitly overridden, and must tag
        # projector_identity() with identity_fast so cache rows never leak across modes.
        self.assertIn("bool use_tiled_attn() const noexcept", self.src)
        self.assertIn("return ::b70::vit_fast_fp16_enabled();", self.src)
        self.assertIn("return use_tiled_attn() ? identity_fast : identity;", self.src)
        self.assertIn("if (use_tiled_attn()) {", self.src)
        self.assertIn("if (use_tiled_gemm) {", self.src)
        self.assertIn("picture rows are not bit-exact", self.src)


if __name__ == "__main__":
    unittest.main()
