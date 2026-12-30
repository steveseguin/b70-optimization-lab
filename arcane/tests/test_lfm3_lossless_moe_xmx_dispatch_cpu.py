#!/usr/bin/env python3
"""Host-only ASan+UBSan production-dispatch test for Track 1(a) P0-1.

Extracts `launch_moe_gate_up_act`, `launch_moe_down_reduce`, and `launch_moe_ffn`
verbatim from `arcane/include/kernels/dpas/xe2_gemv.hpp` (plus real
`arcane/include/runtime/moe_xmx_policy.hpp`) and links them against recording stubs.
Asserts ZERO calls to all three XMX launchers under exact_fp32=true across all
supported types (including Q4_K_P/Q5_K_P/Q6_K_P, all 7 IQ types, mixed pairs, M=102),
positive XMX reachability under exact_fp32=false, AND a mutation self-check proving
dropping exact_fp32 forwarding in launch_moe_ffn fails loudly.
"""
from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
GEMV_HPP = ROOT / "arcane/include/kernels/dpas/xe2_gemv.hpp"
RUNTIME_INC = ROOT / "arcane/include/runtime"


def extract_block(text: str, start_sig: str) -> str:
    idx = text.index(start_sig)
    # Match the closing ')' of the parameter list first so default args like `GemvPlan{}` aren't mistaken for body `{`.
    p_open = text.index("(", idx)
    p_depth = 0
    p_close = p_open
    for i in range(p_open, len(text)):
        if text[i] == "(":
            p_depth += 1
        elif text[i] == ")":
            p_depth -= 1
            if p_depth == 0:
                p_close = i
                break
    brace = text.index("{", p_close)
    depth = 0
    end = brace
    for i in range(brace, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    return text[idx:end]


HARNESS = r"""
#include "moe_xmx_policy.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <optional>

namespace sycl { struct queue { bool in_order = true; bool is_in_order() const { return in_order; } }; }
namespace b70 {
static inline void prof_emit() {}
}
#define B70_MOE_MAX_EXP 256

enum {
    GGML_F16 = 1, GGML_Q4_K = 12, GGML_Q5_K = 13, GGML_Q6_K = 14, GGML_Q8_0 = 8, GGML_BF16 = 30,
    GGML_IQ1_S = 19, GGML_IQ1_M = 29, GGML_IQ2_XXS = 16, GGML_IQ2_XS = 17, GGML_IQ2_S = 22,
    GGML_IQ3_XXS = 18, GGML_IQ3_S = 21, GGML_IQ4_XS = 23,
    GGML_Q4_K_P = 1001, GGML_Q5_K_P = 1002, GGML_Q6_K_P = 1003, GGML_XEBIT4 = 1004
};

struct GemvPlan {
    bool xmx_prefill = true;
    bool moe_xmx = true;
    int moe_small_m_max = 64;
    bool gguf_fast_esimd = false;
    int xebit4 = 0;
    int family_rows(int M) const { return M; }
};

struct Counts {
    int ffn_xmx = 0, gu_xmx = 0, dn_xmx = 0;
    int gu_scalar = 0, dn_scalar = 0, small_m = 0;
    int xb_xmx = 0, xb_esimd = 0, dn_esimd = 0;
    void reset() { *this = Counts{}; }
    int any_xmx() const { return ffn_xmx + gu_xmx + dn_xmx + xb_xmx; }
} g_c;

static inline int gemv_xebit4_pool(const GemvPlan&) { return 0; }
static inline bool moe_xmx_launch_dims_ok(int M, int top_k, size_t, size_t, int, int, int = 0) { return M > 0 && top_k > 0; }
static inline bool moe_iquant_xmx_type_supported(uint32_t t) {
    return t == GGML_IQ1_S || t == GGML_IQ1_M || t == GGML_IQ2_XXS ||
           t == GGML_IQ2_XS || t == GGML_IQ2_S || t == GGML_IQ3_XXS || t == GGML_IQ3_S;
}
static inline bool moe_xmx_type_supported(uint32_t t, int, int) {
    return t == GGML_Q8_0 || t == GGML_BF16 || t == GGML_F16 ||
           t == GGML_Q4_K || t == GGML_Q5_K || t == GGML_Q6_K ||
           t == GGML_Q4_K_P || t == GGML_Q5_K_P || t == GGML_Q6_K_P ||
           moe_iquant_xmx_type_supported(t);
}
static inline bool moe_small_m_type_supported(uint32_t, int) { return false; } // force non-small-M fallback

template <class... A> static inline void launch_xebit4_moe_gate_up_act_esimd(A&&...) { ++g_c.xb_esimd; }
template <class... A> static inline void launch_xebit4_moe_down_reduce_esimd(A&&...) { ++g_c.xb_esimd; }
template <class... A> static inline void launch_moe_ffn_xebit4_xmx(A&&...) { ++g_c.xb_xmx; }
template <class... A> static inline bool try_launch_gguf_moe_down_esimd(A&&...) { return false; }
template <class... A> static inline void launch_moe_ffn_grouped_small_m(A&&...) { ++g_c.small_m; }
template <class... A> static inline void launch_moe_ffn_xmx(A&&...) { ++g_c.ffn_xmx; }
template <class... A> static inline void launch_moe_gate_up_act_xmx(A&&...) { ++g_c.gu_xmx; }
template <class... A> static inline void launch_moe_down_reduce_xmx(A&&...) { ++g_c.dn_xmx; }
template <class... A> static inline void launch_moe_gate_up_act_scalar(A&&...) { ++g_c.gu_scalar; }
template <class... A> static inline void launch_moe_down_reduce_scalar(A&&...) { ++g_c.dn_scalar; }

// ===== EXTRACTED PRODUCTION CODE =====
__PROD_CODE__
// ===== END EXTRACTED PRODUCTION CODE =====

int main() {
    sycl::queue q;
    GemvPlan plan;
    uint8_t dummy_u8[64] = {};
    float dummy_f[64] = {};
    int32_t dummy_i[64] = {};
    const uint32_t types[] = {
        GGML_Q8_0, GGML_BF16, GGML_F16,
        GGML_Q4_K, GGML_Q5_K, GGML_Q6_K,
        GGML_Q4_K_P, GGML_Q5_K_P, GGML_Q6_K_P,
        GGML_IQ1_S, GGML_IQ1_M, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_XXS, GGML_IQ3_S,
    };
    int checks = 0, fails = 0;
    auto chk = [&](bool ok, const char* msg, uint32_t wg, uint32_t wd, int M) {
        ++checks;
        if (!ok) {
            if (fails < 20) std::fprintf(stderr, "FAIL %s wg=%u wd=%u M=%d (ffn=%d gu=%d dn=%d)\n",
                                         msg, wg, wd, M, g_c.ffn_xmx, g_c.gu_xmx, g_c.dn_xmx);
            ++fails;
        }
    };
    for (uint32_t wg : types) {
        for (uint32_t wd : types) {
            for (int M : {4, 63, 64, 102, 128}) {
                // exact_fp32 = true -> ZERO calls to ANY XMX launcher, BOTH scalar stages run.
                g_c.reset();
                launch_moe_ffn(q, wg, wd, false, dummy_u8, dummy_u8, dummy_u8, dummy_f, dummy_i, dummy_f,
                               dummy_f, dummy_f, M, 4, 256, 256, false, 0, 64, 64, true, false, plan);
                chk(g_c.any_xmx() == 0 && g_c.gu_scalar == 1 && g_c.dn_scalar == 1,
                    "exact_fp32_blocks_all_xmx", wg, wd, M);

                // exact_fp32 = false -> positive XMX reachability (fused XMX runs).
                g_c.reset();
                launch_moe_ffn(q, wg, wd, false, dummy_u8, dummy_u8, dummy_u8, dummy_f, dummy_i, dummy_f,
                               dummy_f, dummy_f, M, 4, 256, 256, false, 0, 64, 64, false, false, plan);
                const bool iq = moe_iquant_xmx_type_supported(wg) || moe_iquant_xmx_type_supported(wd);
                if (!iq || M >= 64) {
                    chk(g_c.ffn_xmx == 1, "balanced_xmx_reachable", wg, wd, M);
                } else {
                    chk(g_c.ffn_xmx == 0, "iq_small_m_stays_off_fused_xmx", wg, wd, M);
                }
            }
        }
    }
    // FF_exp <= 0 must NOT enter fused XMX.
    g_c.reset();
    launch_moe_ffn(q, GGML_Q8_0, GGML_Q8_0, false, dummy_u8, dummy_u8, dummy_u8, dummy_f, dummy_i, dummy_f,
                   dummy_f, dummy_f, 102, 4, 0, 256, false, 0, 64, 64, false, false, plan);
    chk(g_c.ffn_xmx == 0, "ff_exp_zero_blocks_fused_xmx", GGML_Q8_0, GGML_Q8_0, 102);

    std::printf("LFM3_MOE_XMX_DISPATCH_CPU %s checks=%d failures=%d\n",
                fails == 0 ? "PASS" : "FAIL", checks, fails);
    return fails == 0 ? 0 : 1;
}
"""


def compile_and_run(prod_code: str, tmp: pathlib.Path, tag: str) -> subprocess.CompletedProcess[str]:
    src = tmp / f"{tag}.cpp"
    exe = tmp / tag
    src.write_text(HARNESS.replace("__PROD_CODE__", prod_code))
    cmd = [
        "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
        "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
        f"-I{RUNTIME_INC}", str(src), "-o", str(exe),
    ]
    b = subprocess.run(cmd, text=True, capture_output=True)
    if b.returncode != 0:
        raise RuntimeError(f"compile failed ({tag}):\n{b.stderr}")
    return subprocess.run([str(exe)], text=True, capture_output=True)


def main() -> int:
    text = GEMV_HPP.read_text()
    gu = extract_block(text, "inline void launch_moe_gate_up_act(")
    dn = extract_block(text, "inline void launch_moe_down_reduce(")
    ffn = extract_block(text, "inline void launch_moe_ffn(")
    prod = "\n\n".join((gu, dn, ffn))
    with tempfile.TemporaryDirectory(prefix="moe_xmx_disp_") as td:
        tmp = pathlib.Path(td)
        res = compile_and_run(prod, tmp, "prod")
        print(res.stdout.strip())
        if res.returncode != 0:
            print(res.stderr, file=sys.stderr)
            return 1
        # Mutation self-check: dropping exact_fp32 forwarding in launch_moe_ffn MUST FAIL loudly!
        mutated = prod.replace("plan, exact_fp32);", "plan);")
        if mutated == prod:
            raise RuntimeError("mutation target not found")
        mres = compile_and_run(mutated, tmp, "mutated")
        if mres.returncode == 0:
            print("FAIL: mutation dropping exact_fp32 forwarding unexpectedly passed!", file=sys.stderr)
            return 1
        print(f"MUTATION_SELF_CHECK PASS (dropped exact_fp32 caught, rc={mres.returncode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
