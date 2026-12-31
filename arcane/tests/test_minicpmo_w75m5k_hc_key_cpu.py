#!/usr/bin/env python3
"""CPU regression test for Wave 5 (W75M5K) Astra P1-1:
Host prefix cache isolation for raw expert-major MoE (moe_expert_major_eligible/active).

Extracts moe_expert_major_eligible, moe_expert_major_active, launch_moe_expert_major,
and hc_key directly from arcane/src/models/qwen35_graph.hpp, compiles a host C++20 probe,
and asserts:
  1. With ALL other mode-sensitive flags pinned off, Balanced/Speed + eligible raw MoE
     sets hc_key().quality_mode == QualityMode::Balanced (distinct from Lossless 0).
  2. Lossless ALWAYS yields hc_key().quality_mode == QualityMode::Lossless (0).
  3. Ineligible shapes (fused_moe_gu, Q8_0 down, packed layout, moe_xmx=0, moe_mt!=0,
     verify=1, has_moe=0, out-of-order queue, non-256-aligned E/FF, hi-lo>512) stay 0.
  4. Mutation check: stripping moe_expert_major_active() from hc_key() MUST fail the probe.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
GRAPH_PATH = REPO_ROOT / "arcane" / "src" / "models" / "qwen35_graph.hpp"


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//.*", "", src)
    return src


def extract_method(src: str, sig_pattern: str) -> str:
    m = re.search(sig_pattern, src)
    if not m:
        raise AssertionError(f"Method matching {sig_pattern!r} not found in qwen35_graph.hpp")
    open_idx = src.find("{", m.end() - 1)
    if open_idx < 0:
        raise AssertionError(f"Opening brace not found for {sig_pattern!r}")
    depth = 0
    for i in range(open_idx, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[m.start():i + 1]
    raise AssertionError(f"Closing brace not found for {sig_pattern!r}")


PROBE_TEMPLATE = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

enum class QualityMode : int { Lossless = 0, Balanced = 1, Speed = 2 };
enum class MoeReader : int { Raw = 0, Dense = 1, Kquant = 2 };

static constexpr uint32_t GGML_Q4_K = 12;
static constexpr uint32_t GGML_Q6_K = 14;
static constexpr uint32_t GGML_Q8_0 = 8;

struct HostCacheKey {
    int quality_mode = 0;
    bool q8_kv = false;
    bool esimd_hc_up = false;
    bool xebit4_int8 = false;
};

struct GemvPlan {
    bool xmx_prefill = false;
    bool moe_xmx = false;
    int moe_mt = 0;
    bool verify = false;
};

static GemvPlan g_plan{};

namespace kernel_plan {
inline GemvPlan gemv_runtime_plan() noexcept { return g_plan; }
inline bool gqa_splitk_esimd_enabled() noexcept { return false; }
}

namespace hc_glue {
inline HostCacheKey make_key(bool q8_kv) noexcept {
    HostCacheKey k{};
    k.q8_kv = q8_kv;
    k.esimd_hc_up = false;
    k.xebit4_int8 = false;
    return k;
}
}

namespace sycl {
struct queue {
    bool in_order = true;
    bool is_in_order() const noexcept { return in_order; }
};
}

struct Dev {
    sycl::queue q{};
};

struct Weight {
    uint32_t type = GGML_Q4_K;
    const void* ptr = reinterpret_cast<const void*>(0x1000);
};

struct MoeLayout {
    MoeReader down = MoeReader::Raw;
};

struct LayerShard {
    bool fused_moe_gu = false;
    Weight w_gate_exps{GGML_Q4_K, reinterpret_cast<const void*>(0x1000)};
    Weight w_up_exps{GGML_Q4_K, reinterpret_cast<const void*>(0x2000)};
    Weight w_down_exps{GGML_Q4_K, reinterpret_cast<const void*>(0x3000)};
    MoeLayout moe_layout{MoeReader::Raw};
};

struct RankState {
    bool uses_quality_dpas = false;
    std::vector<LayerShard> layers;
};

struct Cfg {
    int head_dim = 256;
    int expert_used_count = 8;
    int expert_ff_len = 512;
    int n_embd = 2048;
};

struct FakeGraph {
    Cfg cfg{};
    bool q8_kv = false;
    bool has_moe = true;
    bool prism_active = false;
    int tp = 1;
    int exp_local = 256;
    int h_local = 16;
    int kv_local = 2;
    QualityMode quality_mode = QualityMode::Lossless;
    std::vector<Dev> devs{Dev{}};
    std::vector<RankState> ranks{RankState{}};

    bool gdn_xmx_active() const noexcept { return false; }
    bool dense_pf_1plane_active() const noexcept { return false; }
    bool dense_pf_q6kp_active() const noexcept { return false; }

    @METHODS@
};

static FakeGraph make_eligible(QualityMode m, uint32_t down_type = GGML_Q4_K) {
    FakeGraph g;
    g.quality_mode = m;
    g.ranks[0].layers.push_back(LayerShard{});
    g.ranks[0].layers[0].w_down_exps.type = down_type;
    g_plan = GemvPlan{true, true, 0, false};
    return g;
}

int main() {
    int checks = 0;
    auto expect_km = [&](const FakeGraph& g, int want, const char* label) {
        ++checks;
        const int got = g.hc_key().quality_mode;
        if (got != want) {
            std::fprintf(stderr, "FAIL [%s]: got quality_mode=%d want=%d\n", label, got, want);
            return false;
        }
        return true;
    };

    bool ok = true;
    // 1. Eligible raw Q4_K / Q6_K across {Lossless, Balanced, Speed} with ALL other switches off.
    for (uint32_t dt : {GGML_Q4_K, GGML_Q6_K}) {
        ok &= expect_km(make_eligible(QualityMode::Lossless, dt), 0, "lossless raw");
        ok &= expect_km(make_eligible(QualityMode::Balanced, dt), 1, "balanced raw");
        ok &= expect_km(make_eligible(QualityMode::Speed, dt), 1, "speed raw");
    }

    // 2. Mode switch isolation: Balanced and Lossless keys differ even with all 8 other flags pinned off.
    {
        auto gb = make_eligible(QualityMode::Balanced, GGML_Q6_K);
        auto gl = make_eligible(QualityMode::Lossless, GGML_Q6_K);
        ++checks;
        if (gb.hc_key().quality_mode == gl.hc_key().quality_mode) {
            std::fprintf(stderr, "FAIL: Balanced and Lossless share identical hc_key()!\n");
            ok = false;
        }
    }

    // 3. Ineligible cases in Balanced must stay 0 (no spurious key split).
    {
        auto g = make_eligible(QualityMode::Balanced);
        g.ranks[0].layers[0].fused_moe_gu = true;
        ok &= expect_km(g, 0, "fused_moe_gu");
    }
    {
        auto g = make_eligible(QualityMode::Balanced);
        g.ranks[0].layers[0].w_down_exps.type = GGML_Q8_0;
        ok &= expect_km(g, 0, "Q8_0 down");
    }
    {
        auto g = make_eligible(QualityMode::Balanced);
        g.ranks[0].layers[0].moe_layout.down = MoeReader::Kquant;
        ok &= expect_km(g, 0, "packed moe layout");
    }
    {
        auto g = make_eligible(QualityMode::Balanced);
        g_plan.moe_xmx = false;
        ok &= expect_km(g, 0, "moe_xmx=0");
    }
    {
        auto g = make_eligible(QualityMode::Balanced);
        g_plan.moe_mt = 4;
        ok &= expect_km(g, 0, "moe_mt=4");
    }
    {
        auto g = make_eligible(QualityMode::Balanced);
        g_plan.verify = true;
        ok &= expect_km(g, 0, "verify=1");
    }
    {
        auto g = make_eligible(QualityMode::Balanced);
        g.has_moe = false;
        ok &= expect_km(g, 0, "has_moe=0");
    }
    {
        auto g = make_eligible(QualityMode::Balanced);
        g.devs[0].q.in_order = false;
        ok &= expect_km(g, 0, "out-of-order queue");
    }
    {
        auto g = make_eligible(QualityMode::Balanced);
        g.cfg.expert_ff_len = 384;
        ok &= expect_km(g, 0, "FF_exp % 256 != 0");
    }
    {
        auto g = make_eligible(QualityMode::Balanced);
        g.exp_local = 513;
        ok &= expect_km(g, 0, "hi - lo > 512");
    }
    // 4. Multi-layer mixed bank: one eligible raw layer makes the graph Balanced-keyed.
    {
        auto g = make_eligible(QualityMode::Balanced, GGML_Q8_0);
        LayerShard eligible;
        eligible.w_down_exps.type = GGML_Q6_K;
        g.ranks[0].layers.push_back(eligible);
        ok &= expect_km(g, 1, "mixed layers with one eligible raw Q6_K");
    }

    if (!ok) return 1;
    std::printf("W75M5K_HC_KEY_CPU checks=%d PASS\n", checks);
    return 0;
}
"""


def find_cxx() -> str:
    for c in ("g++", "clang++", "c++"):
        p = shutil.which(c)
        if p:
            return p
    raise RuntimeError("No host C++ compiler found")


def compile_and_run(methods_code: str, cxx: str, tmp: Path, tag: str) -> subprocess.CompletedProcess[str]:
    src = PROBE_TEMPLATE.replace("@METHODS@", methods_code)
    cpp = tmp / f"probe_{tag}.cpp"
    exe = tmp / f"probe_{tag}"
    cpp.write_text(src, encoding="utf-8")
    comp = subprocess.run([cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", str(cpp), "-o", str(exe)],
                          text=True, capture_output=True, timeout=60)
    if comp.returncode != 0:
        raise AssertionError(f"Compile failed ({tag}):\n{comp.stderr}")
    return subprocess.run([str(exe)], text=True, capture_output=True, timeout=30, env={})


class TestW75M5KHcKeyIsolation(unittest.TestCase):
    def test_hc_key_raw_moe_isolation_and_mutation(self) -> None:
        raw = GRAPH_PATH.read_text(encoding="utf-8")
        elig = extract_method(raw, r"bool moe_expert_major_eligible\([^)]*\)\s*const\s*noexcept\s*\{")
        active = extract_method(raw, r"bool moe_expert_major_active\(\)\s*const\s*noexcept\s*\{")
        hc = extract_method(raw, r"HostCacheKey hc_key\(\)\s*const\s*noexcept\s*\{")
        launch = extract_method(raw, r"bool launch_moe_expert_major\([\s\S]*?\)\s*const\s*\{")

        # Single source of truth: launch_moe_expert_major must call moe_expert_major_eligible.
        self.assertIn("moe_expert_major_eligible(lw, lo, hi)", strip_comments(launch))
        self.assertIn("moe_expert_major_active()", strip_comments(hc))

        cxx = find_cxx()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ok = compile_and_run("\n\n".join((elig, active, hc)), cxx, tmp, "real")
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            self.assertIn("W75M5K_HC_KEY_CPU", ok.stdout)

            # Mutation check: removing moe_expert_major_active() from hc_key() MUST fail.
            mut_hc = hc.replace("|| moe_expert_major_active()", "")
            self.assertNotEqual(mut_hc, hc, "mutation did not change hc_key()")
            bad = compile_and_run("\n\n".join((elig, active, mut_hc)), cxx, tmp, "mut")
            self.assertNotEqual(bad.returncode, 0, "Mutated hc_key() unexpectedly passed!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
