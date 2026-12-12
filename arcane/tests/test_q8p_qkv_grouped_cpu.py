#!/usr/bin/env python3
"""CPU geometry and dispatch tests for #295 grouped Q8_0_P Q/K/V DPAS verifier."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    grouped_src = (ROOT / "include/kernels/dpas/xe2_q8p_qkv_grouped_m8.hpp").read_text(encoding="utf-8")
    q8p_src = (ROOT / "include/kernels/dpas/xe2_q8p_dpas_m8.hpp").read_text(encoding="utf-8")
    qwen4_src = (ROOT / "src/models/qwen4_graph.hpp").read_text(encoding="utf-8")

    for tok in ("B70_Q8P_QKV_GROUPED_M8", "xe2_q8p_qkv_grouped_m8.hpp",
                "can_launch_q8p_qkv_grouped_m8", "launch_q8p_qkv_grouped_m8"):
        assert tok in qwen4_src, f"missing {tok} in qwen4_graph.hpp"

    select_wg_k = "inline int select_wg_k(" + q8p_src.split("inline int select_wg_k(", 1)[1].split("\n}\n", 1)[0] + "\n}"
    layout_struct = "struct GroupedQkvLayout {" + grouped_src.split("struct GroupedQkvLayout {", 1)[1].split("return p;\n}", 1)[0] + "return p;\n}"
    layout_struct = layout_struct.replace("b70::q8p_dpas::select_wg_k", "select_wg_k")
    match_flag = re.search(r"const bool q8p_qkv_grouped_enabled\s*=[^;]+;", qwen4_src)
    assert match_flag, "missing q8p_qkv_grouped_enabled in qwen4_graph.hpp"

    cpp = f"""
#include "platform.hpp"
#include <cassert>
#include <cstdlib>
#include <tuple>
#include <vector>
using namespace b70;

{select_wg_k}
{layout_struct}

static std::vector<int> map_tiles(const GroupedQkvLayout& p, int Nq, int Nk, int Nv) {{
    std::vector<int> seen(Nq + Nk + Nv, 0);
    for (int grp = 0; grp < p.g_total; ++grp) {{
        int n0 = 0, off = 0, N = 0;
        if (grp < p.g_q) {{
            n0 = grp * 16; off = 0; N = Nq;
        }} else if (grp < p.g_qk) {{
            n0 = (grp - p.g_q) * 16; off = Nq; N = Nk;
        }} else {{
            n0 = (grp - p.g_qk) * 16; off = Nq + Nk; N = Nv;
        }}
        for (int i = 0; i < 16 && n0 + i < N; ++i) seen[off + n0 + i] += 1;
    }}
    return seen;
}}

int main() {{
    // Qwen4 TP1 (4096, 512, 512), TP2 (2048, 256, 256), TP4 (1024, 256, 256) at K=2048
    for (auto [nq, nk, nv, k] : std::vector<std::tuple<int, int, int, int>>{{
            {{4096, 512, 512, 2048}},
            {{2048, 256, 256, 2048}},
            {{1024, 256, 256, 2048}},
            {{4100, 516, 520, 2048}}, // non-16-aligned partial tails
            {{4096, 512, 512, 4096}}}}) {{
        const auto p = plan_grouped_q8p_qkv(nq, nk, nv, k);
        assert(p.valid);
        assert(p.wg_k == select_wg_k(nq, k));
        assert(p.g_q == (nq + 15) / 16);
        assert(p.g_qk == p.g_q + (nk + 15) / 16);
        assert(p.g_total == p.g_qk + (nv + 15) / 16);
        const auto seen = map_tiles(p, nq, nk, nv);
        for (int c : seen) assert(c == 1);
    }}
    // Unequal WG_K rejection when one tensor crosses N >= 65536 (select_wg_k 8 vs 16)
    const auto bad_wgk = plan_grouped_q8p_qkv(65536, 512, 512, 2048);
    assert(!bad_wgk.valid);
    // Unaligned/too-small shapes rejected
    assert(!plan_grouped_q8p_qkv(12, 512, 512, 2048).valid);
    assert(!plan_grouped_q8p_qkv(4096, 512, 512, 128).valid);
    unsetenv("B70_Q8P_QKV_GROUPED_M8");
    {match_flag[0]}
    assert(q8p_qkv_grouped_enabled);
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "test_q8p_qkv_grouped"
        subprocess.run(
            shlex.split(os.environ.get("CXX", "c++"))
            + ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "include/runtime"),
               "-x", "c++", "-", "-o", str(exe)],
            input=cpp, text=True, check=True,
        )
        subprocess.run([exe], check=True)
    print("PASS: #295 grouped Q8_0_P Q/K/V cumulative tile geometry and WG_K guards")


if __name__ == "__main__":
    main()
