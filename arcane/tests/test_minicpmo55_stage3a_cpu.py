#!/usr/bin/env python3
"""Wave-75M3A host-only CPU unit tests (g++ / Python, zero SYCL/GPU).

Extracts production helpers directly from arcane/src/models/qwen35_graph.hpp and verifies all 4 levers:
  1. B70_QWEN35_GDN_SLM_PREFILL (esimd_gdn=false, tp==1, Forward, !gdn_xmx_active, S==128, M>=16)
  2. B70_QWEN35_STACK_GDN_PROJ (in_gdn_stack, gdn_stack_ready, alpha_beta_ready/prof spans, ti->file_ptr)
  3. B70_QWEN35_PLANAR_LM_HEAD (default off / opt-in, overflow-safe planar_lm_head_fits, nextn guard)
  4. B70_QWEN35_REUSE_XMX_SPLIT & B70_QWEN35_PREFILL_CHUNK (Q4->Q6 ok, Q6->Q4 false, Lossless capped at 256)
"""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ARCANE = Path(__file__).resolve().parents[1]
GRAPH_PATH = ARCANE / "src/models/qwen35_graph.hpp"
GRAPH = GRAPH_PATH.read_text(encoding="utf-8")
CXX = os.environ.get("CXX_HOST", "g++")
STRICT = ["-std=c++20", "-Wall", "-Wextra", "-Werror"]


def section(text: str, start: str, end: str) -> str:
    begin = text.index(start)
    return text[begin:text.index(end, begin)]


HELPERS_SRC = r"""
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

enum { GGML_Q4_K = 12, GGML_Q4_K_P = 1012, GGML_Q6_K = 14, GGML_Q6_K_P = 1014, GGML_Q8_0 = 8 };
struct GemvPlan { int simd_wide_max = 128; bool xmx_prefill = true; bool verify = false; };
GemvPlan g_plan;
namespace kernel_plan { inline GemvPlan gemv_runtime_plan() { return g_plan; } }
enum class QualityMode { Lossless, Balanced, Speed };
struct DenseWeight { uint32_t type = GGML_Q4_K; bool dense_dpas_repacked = false; };

struct GraphBase { virtual ~GraphBase() = default; virtual int max_prefill_chunk() const { return 256; } };
struct Graph : GraphBase {
    static constexpr int MAX_PREFILL_CHUNK = 256;
    static constexpr int PREFILL_CHUNK_LIMIT = 512;
    enum class GdnStackMode { None, QkvZAlphaBeta, ZAlphaBeta };
    struct LayerShard {
        DenseWeight wqkv, wgate_attn, w_ssm_alpha, w_ssm_beta, w_gdn_stacked;
        GdnStackMode gdn_stack_mode = GdnStackMode::None;
@IN_GDN_STACK@
    };
    int tp = 1, conv_dim_loc = 8192, v_dim_loc = 4096, hv_local = 32, prefill_chunk_ = 512;
    bool prism_active = false, reuse_xmx_split_enabled = true;
    QualityMode quality_mode = QualityMode::Balanced;

@WRITES_WIDE@
@PLANAR_FITS@
@CHOOSE_CHUNK@
@MAX_CHUNK@
@GDN_STACK_READY@
};

int main() {
    constexpr size_t GiB = size_t{1} << 30;
    constexpr size_t MiB = size_t{1} << 20;

    // 1. planar_lm_head_fits (exact, 1B short, limit<=used, overflow-safe near SIZE_MAX)
    CHECK(Graph::planar_lm_head_fits(1000 * MiB, 0, 488 * MiB));
    CHECK(!Graph::planar_lm_head_fits(1000 * MiB, 0, 488 * MiB + 1));
    CHECK(!Graph::planar_lm_head_fits(500 * MiB, 500 * MiB, 0));
    CHECK(!Graph::planar_lm_head_fits(400 * MiB, 500 * MiB, 0));
    CHECK(!Graph::planar_lm_head_fits(std::numeric_limits<size_t>::max(), 0,
                                      std::numeric_limits<size_t>::max() - 100 * MiB));
    CHECK(Graph::planar_lm_head_fits(std::numeric_limits<size_t>::max(), 0,
                                     std::numeric_limits<size_t>::max() - 512 * MiB));

    // 2. choose_prefill_chunk
    CHECK(Graph::choose_prefill_chunk(512, 32 * GiB, 20 * GiB) == 512);
    CHECK(Graph::choose_prefill_chunk(512, 21 * GiB, 20 * GiB) == 512);
    CHECK(Graph::choose_prefill_chunk(512, 21 * GiB - 1, 20 * GiB) == 256);
    CHECK(Graph::choose_prefill_chunk(512, 20 * GiB, 20 * GiB) == 256);
    CHECK(Graph::choose_prefill_chunk(1024, 32 * GiB, 20 * GiB) == 512);
    CHECK(Graph::choose_prefill_chunk(64, 32 * GiB, 20 * GiB) == 256);
    CHECK(Graph::choose_prefill_chunk(300, 32 * GiB, 20 * GiB) == 288);  // rounded down to 32-row tile

    // 3. max_prefill_chunk: Lossless capped at 256, Balanced/Speed use prefill_chunk_
    Graph g;
    g.quality_mode = QualityMode::Lossless;
    CHECK(g.max_prefill_chunk() == 256);
    g.quality_mode = QualityMode::Balanced;
    CHECK(g.max_prefill_chunk() == 512);
    g.quality_mode = QualityMode::Speed;
    CHECK(g.max_prefill_chunk() == 512);

    // 4. LayerShard::in_gdn_stack
    Graph::LayerShard lw;
    CHECK(!lw.in_gdn_stack(&lw.wqkv) && !lw.in_gdn_stack(&lw.wgate_attn) && !lw.in_gdn_stack(&lw.w_gdn_stacked));
    lw.gdn_stack_mode = Graph::GdnStackMode::ZAlphaBeta;
    CHECK(!lw.in_gdn_stack(&lw.wqkv));
    CHECK(lw.in_gdn_stack(&lw.wgate_attn) && lw.in_gdn_stack(&lw.w_ssm_alpha) &&
          lw.in_gdn_stack(&lw.w_ssm_beta) && lw.in_gdn_stack(&lw.w_gdn_stacked));
    lw.gdn_stack_mode = Graph::GdnStackMode::QkvZAlphaBeta;
    CHECK(lw.in_gdn_stack(&lw.wqkv) && lw.in_gdn_stack(&lw.w_gdn_stacked));

    // 5. gdn_stack_ready
    CHECK(g.gdn_stack_ready(lw, 1, false));
    CHECK(!g.gdn_stack_ready(lw, 2, false));
    CHECK(!g.gdn_stack_ready(lw, 1, true));
    g.tp = 2; CHECK(!g.gdn_stack_ready(lw, 1, false)); g.tp = 1;
    g.prism_active = true; CHECK(!g.gdn_stack_ready(lw, 1, false)); g.prism_active = false;
    g.hv_local = 30; CHECK(!g.gdn_stack_ready(lw, 1, false)); g.hv_local = 32;
    g.v_dim_loc = 4094; CHECK(!g.gdn_stack_ready(lw, 1, false)); g.v_dim_loc = 4096;
    g.conv_dim_loc = 8190; CHECK(!g.gdn_stack_ready(lw, 1, false)); g.conv_dim_loc = 8192;
    lw.gdn_stack_mode = Graph::GdnStackMode::ZAlphaBeta;
    CHECK(g.gdn_stack_ready(lw, 1, false));
    lw.gdn_stack_mode = Graph::GdnStackMode::None;
    CHECK(!g.gdn_stack_ready(lw, 1, false));

    // 6. writes_wide_xmx_split & can_reuse_xmx_split
    const DenseWeight q4{GGML_Q4_K, false}, q4p{GGML_Q4_K_P, false}, q6{GGML_Q6_K, false}, q6p{GGML_Q6_K_P, false};
    const DenseWeight q8{GGML_Q8_0, false}, q4d{GGML_Q4_K, true};
    CHECK(g.can_reuse_xmx_split(q4, 8192, q4, 512, 2048, 256));
    CHECK(g.can_reuse_xmx_split(q4, 8192, q6, 512, 2048, 256));
    CHECK(g.can_reuse_xmx_split(q4, 8192, q6p, 512, 2048, 256));
    CHECK(g.can_reuse_xmx_split(q4p, 8192, q4, 512, 2048, 256));
    CHECK(!g.can_reuse_xmx_split(q6, 8192, q4, 4096, 2048, 256));    // Q6_K writes no dSX sums
    CHECK(!g.can_reuse_xmx_split(q6p, 8192, q4, 4096, 2048, 256));
    CHECK(g.can_reuse_xmx_split(q6, 8192, q6, 512, 2048, 256));
    CHECK(!g.can_reuse_xmx_split(q4, 8192, q4, 512, 2048, 32));      // M <= 32
    CHECK(!g.can_reuse_xmx_split(q4, 8192, q4, 512, 2048, 256) == false);
    CHECK(!g.can_reuse_xmx_split(q8, 8192, q4, 512, 2048, 256));
    CHECK(!g.can_reuse_xmx_split(q4d, 8192, q4, 512, 2048, 256));
    CHECK(!g.can_reuse_xmx_split(q4, 8192, q4, 8, 2048, 256));       // N < 16
    CHECK(!g.can_reuse_xmx_split(q4, 8192, q4, 512, 192, 256));      // K % 256 != 0
    CHECK(!g.can_reuse_xmx_split(q4, 256, q4, 256, 2048, 64));       // simd_wide
    g.tp = 2; CHECK(!g.can_reuse_xmx_split(q4, 8192, q4, 512, 2048, 256)); g.tp = 1;
    g.prism_active = true; CHECK(!g.can_reuse_xmx_split(q4, 8192, q4, 512, 2048, 256)); g.prism_active = false;
    g.reuse_xmx_split_enabled = false;
    CHECK(!g.can_reuse_xmx_split(q4, 8192, q4, 512, 2048, 256));
    g.reuse_xmx_split_enabled = true;
    g_plan.verify = true; CHECK(!g.can_reuse_xmx_split(q4, 8192, q4, 512, 2048, 256)); g_plan.verify = false;
    g_plan.xmx_prefill = false; CHECK(!g.can_reuse_xmx_split(q4, 8192, q4, 512, 2048, 256)); g_plan.xmx_prefill = true;
    return 0;
}
"""


def build_helpers_src() -> str:
    in_gdn_stack = section(GRAPH, "        bool in_gdn_stack(", "\n    };\n\n    struct RankState")
    writes_wide = section(GRAPH, "    static bool writes_wide_xmx_split(", "\n    // reuse_p: only with")
    planar_fits = section(GRAPH, "    static constexpr bool planar_lm_head_fits(", "\n    // Whole 32-row XMX tiles")
    choose_chunk = section(GRAPH, "    static constexpr int choose_prefill_chunk(", "\n    static bool is_dense_dpas_eligible")
    max_chunk = section(GRAPH, "    int max_prefill_chunk() const override {", "\n    int32_t prefill_tokens(")
    gdn_stack_ready = section(GRAPH, "    bool gdn_stack_ready(", "\n    // alpha_beta_ready:")
    return (HELPERS_SRC
            .replace("@IN_GDN_STACK@", in_gdn_stack)
            .replace("@WRITES_WIDE@", writes_wide)
            .replace("@PLANAR_FITS@", planar_fits)
            .replace("@CHOOSE_CHUNK@", choose_chunk)
            .replace("@MAX_CHUNK@", max_chunk)
            .replace("@GDN_STACK_READY@", gdn_stack_ready))


class Stage3A(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = Path(tmp.name)
        cls.bin = cls.dir / "stage3a_helpers"
        src = build_helpers_src()
        with ThreadPoolExecutor(1) as pool:
            cls.build = pool.submit(
                subprocess.run,
                [CXX, *STRICT, "-x", "c++", "-", "-o", str(cls.bin)],
                input=src, text=True, capture_output=True,
            ).result()

    def test_extracted_helpers(self):
        self.assertEqual(self.build.returncode, 0, self.build.stderr)
        proc = subprocess.run([str(self.bin)], capture_output=True, text=True, timeout=30, env={})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_lever1_gdn_slm_prefill_guards(self):
        self.assertIn('env_flag("B70_QWEN35_GDN_SLM_PREFILL", true)', GRAPH)
        self.assertIn(
            "if (pass == GdnPass::Forward && tp == 1 && !gdn_xmx_active() && gdn_slm_prefill_enabled && S == 128 && M >= 16)",
            GRAPH,
        )
        self.assertIn("slm_plan.esimd_gdn = false;", GRAPH)
        self.assertIn("launch_gdn_chunkwise_prefill_128(", GRAPH)

    def test_lever2_stack_gdn_loader_and_skip_guards(self):
        self.assertIn('env_flag("B70_QWEN35_STACK_GDN_PROJ", true)', GRAPH)
        self.assertIn("devs[r].upload_bytes_staged(w.ptr, ti->host_ptr, w.nbytes, stage, ti->file_ptr);", GRAPH)
        self.assertIn("if (!lw.in_gdn_stack(&lw.wqkv)) to_planar(r, lw.wqkv);", GRAPH)
        self.assertIn("if (!lw.in_gdn_stack(&lw.wgate_attn)) to_planar(r, lw.wgate_attn);", GRAPH)
        self.assertIn("if (trunk_dense_dpas_enabled && !lw.in_gdn_stack(w))", GRAPH)
        self.assertIn("if (!replay && !project && !(alpha_beta_ready && fused))", GRAPH)

    def test_lever3_planar_lm_head_default_opt_in_and_guards(self):
        self.assertIn('env_flag("B70_QWEN35_PLANAR_LM_HEAD", false)', GRAPH)
        self.assertIn("cfg.nextn_predict_layers == 0", GRAPH)
        self.assertIn('static_assert(dense_kquant_iq4xs_dpas::block_bytes(GGML_Q6_K_P) == 0', GRAPH)

    def test_lever4_prefill_chunk_attach_mtp_and_lossless_cap(self):
        self.assertIn('env_int("B70_QWEN35_PREFILL_CHUNK", PREFILL_CHUNK_LIMIT)', GRAPH)
        self.assertIn("prefill_chunk_ = MAX_PREFILL_CHUNK;   // d_vnorm holds this many rows", GRAPH)
        self.assertIn("return hc_glue::prefill(*this, tokens, n, max_chunk, chunk_cap);", GRAPH)
        self.assertIn("const size_t chunk_size = std::clamp(max_chunk, 1, chunk_cap);", GRAPH)
        self.assertIn("if (M <= 0 || M > prefill_chunk_)", GRAPH)


if __name__ == "__main__":
    unittest.main()
